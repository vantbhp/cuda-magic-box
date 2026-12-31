# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit and integration tests for cuda-magic-box planner, presets, and emitter."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from cuda_box.hardware.mig import MigSliceRequest, solve_mig_placement
from cuda_box.hardware.profiles import get_hardware_profile
from cuda_box.planner.calculator import (
    ENGRAM_BYTES_PER_PARAM,
    QUANT_BYTES_PER_PARAM,
    load_stack_config,
    plan_stack,
    resolve_vm_backends,
)
from cuda_box.planner.emitter import emit_stack_artifacts
from cuda_box.planner.schema import (
    AiVmSpec,
    AttentionBackend,
    CudaSKU,
    GemmBackend,
    HypervisorStackConfig,
    IsolationMode,
    ModelWorkloadSpec,
    MoeBackend,
    PartitionMode,
    PlanResult,
    QuantFormat,
    Severity,
    VmStatus,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STACKS_DIR = REPO_ROOT / "configs" / "stacks"

ALL_PRESET_NAMES: tuple[str, ...] = (
    "vmware_1x_h100_mig_4g3g.yaml",
    "vmware_1x_h100nvl_mig_4vm.yaml",
    "vmware_1x_h200_mps_3vm.yaml",
    "vmware_1x_b300_mps_on_mig.yaml",
    "paired_2x_h100nvl_tp2.yaml",
    "hybrid_4x_h100nvl_pair_mig_mps.yaml",
    "dual_750b_8x_b300.yaml",
    "dual_750b_8x_b200.yaml",
    "dual_750b_8x_h200_hybrid.yaml",
)


def _sample_workload(
    *,
    params_b: float = 8.0,
    dtype: QuantFormat = QuantFormat.AWQ_INT4,
    is_mla: bool = False,
    num_experts: int | None = None,
    kv_bytes_per_token: float = 131072.0,
    target_context_tokens: int = 16384,
) -> ModelWorkloadSpec:
    return ModelWorkloadSpec(
        model_id="test-model",
        hf_repo="flamo-ai/test-model",
        backbone_params_b=params_b,
        weight_dtype=dtype,
        kv_bytes_per_token=kv_bytes_per_token,
        is_mla=is_mla,
        num_experts=num_experts,
        target_context_tokens=target_context_tokens,
    )


def test_quant_constants_exact() -> None:
    assert QUANT_BYTES_PER_PARAM == {
        QuantFormat.NVFP4: 0.5625,
        QuantFormat.MXFP4: 0.53125,
        QuantFormat.FP8_E4M3: 1.04,
        QuantFormat.AWQ_INT4: 0.5625,
        QuantFormat.BF16: 2.00,
    }
    assert ENGRAM_BYTES_PER_PARAM == {
        QuantFormat.BF16: 2.00,
        QuantFormat.FP8_E4M3: 1.00,
        QuantFormat.NVFP4: 0.5625,
        QuantFormat.MXFP4: 0.53125,
        QuantFormat.AWQ_INT4: 0.5625,
    }


@pytest.mark.parametrize("preset_name", ALL_PRESET_NAMES)
def test_all_9_presets_load_plan_and_emit(preset_name: str, tmp_path: Path) -> None:
    preset_path = STACKS_DIR / preset_name
    assert preset_path.is_file(), f"Missing preset file: {preset_path}"
    first_line = preset_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "# SPDX-License-Identifier: Apache-2.0"

    config = load_stack_config(preset_path)
    plan = plan_stack(config)
    assert plan.feasible is True, f"{preset_name} infeasible: {plan.diagnostics}"
    assert len(plan.vms) == len(config.vms)

    out_dir = tmp_path / preset_path.stem
    emitted = emit_stack_artifacts(config, plan, out_dir, fmt="all", allow_degraded=True)
    emitted_names = {p.name for p in emitted}

    assert "plan.json" in emitted_names
    assert "00_setup_hypervisor.sh" in emitted_names
    assert "docker-compose.yml" in emitted_names
    for vm_res in plan.vms:
        assert f"launch_{vm_res.vm_id}.sh" in emitted_names

    # Verify plan.json round-trips cleanly.
    reloaded = PlanResult.model_validate_json((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert reloaded == plan

    # Verify 00_setup_hypervisor.sh is executable and configures host properly.
    setup_path = out_dir / "00_setup_hypervisor.sh"
    setup_mode = os.stat(setup_path).st_mode
    assert setup_mode & stat.S_IXUSR
    syntax_check = subprocess.run(["bash", "-n", str(setup_path)], check=False, capture_output=True, text=True)
    assert syntax_check.returncode == 0, f"bash -n failed on {setup_path}: {syntax_check.stderr}"
    setup_text = setup_path.read_text(encoding="utf-8")
    assert "# SPDX-License-Identifier: Apache-2.0" in setup_text
    assert "nvidia-smi -pm 1" in setup_text
    assert "kernel.numa_balancing=0" in setup_text
    for gpu_plan in plan.gpu_plans:
        if gpu_plan.mig_enabled:
            cgi_csv = ",".join(gpu_plan.mig_cgi_ordered_profiles)
            assert f"nvidia-smi mig -i {gpu_plan.gpu_index} -cgi {cgi_csv} -C" in setup_text
            assert "nvidia-smi -L" in setup_text
        else:
            assert f"nvidia-smi -i {gpu_plan.gpu_index} -mig 0" in setup_text

    # Verify docker-compose.yml parses cleanly via yaml.safe_load and prevents GPU double-remapping.
    compose_raw = (out_dir / "docker-compose.yml").read_text(encoding="utf-8")
    assert compose_raw.startswith("# SPDX-License-Identifier: Apache-2.0")
    compose_data: dict[str, Any] = yaml.safe_load(compose_raw)
    assert "services" in compose_data
    services: dict[str, Any] = compose_data["services"]
    assert set(services.keys()) == {v.vm_id for v in plan.vms}

    for vm_res in plan.vms:
        svc = services[vm_res.vm_id]
        assert svc["runtime"] == "nvidia"
        env = svc["environment"]
        expected_cuda_vis = ",".join(str(i) for i in range(len(vm_res.gpu_indices)))
        assert env["CUDA_VISIBLE_DEVICES"] == expected_cuda_vis
        assert "NVIDIA_VISIBLE_DEVICES" in env
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert vm_res.vm_id in env["FLASHINFER_WORKSPACE_BASE"]
        assert plan.sm_arch.value in env["FLASHINFER_WORKSPACE_BASE"]

        is_mps = vm_res.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG)
        if is_mps or (vm_res.partition_mode == PartitionMode.EXCLUSIVE and len(vm_res.gpu_indices) > 1):
            assert svc.get("ipc") == "host"
        if is_mps:
            assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" in env
            assert env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"].startswith("0=")
            assert env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"].endswith("M")
            assert any(env["CUDA_MPS_PIPE_DIRECTORY"] in vol for vol in svc["volumes"])

        # Verify launch_<vm_id>.sh is executable and well-formed.
        launch_path = out_dir / f"launch_{vm_res.vm_id}.sh"
        assert os.stat(launch_path).st_mode & stat.S_IXUSR
        launch_syntax = subprocess.run(["bash", "-n", str(launch_path)], check=False, capture_output=True, text=True)
        assert launch_syntax.returncode == 0, f"bash -n failed on {launch_path}: {launch_syntax.stderr}"
        launch_text = launch_path.read_text(encoding="utf-8")
        assert "# SPDX-License-Identifier: Apache-2.0" in launch_text
        assert ".env.cuda_box" in launch_text
        assert "numactl" in launch_text
        assert "python3 -m sglang.launch_server" in launch_text


def test_preset_specific_invariants() -> None:
    # Dual-750B on 8x B300: both islands OPTIMAL, native NVFP4, zero degraded compute.
    b300_plan = plan_stack(load_stack_config(STACKS_DIR / "dual_750b_8x_b300.yaml"))
    assert b300_plan.feasible is True
    assert b300_plan.has_degraded_compute is False
    assert all(v.status == VmStatus.OPTIMAL for v in b300_plan.vms)
    engram_vm, loop_vm = b300_plan.vms
    assert engram_vm.engram_hbm_gib > 180.0
    assert engram_vm.engram_host_ram_gib == 0.0
    assert engram_vm.kv_replication_factor == 1  # DP attention enabled
    assert loop_vm.physical_layers == 78
    assert loop_vm.effective_layers == 106

    # Dual-750B on 8x B200: feasible, native NVFP4.
    b200_plan = plan_stack(load_stack_config(STACKS_DIR / "dual_750b_8x_b200.yaml"))
    assert b200_plan.feasible is True
    assert b200_plan.has_degraded_compute is False
    assert all(v.status in (VmStatus.OPTIMAL, VmStatus.FEASIBLE) for v in b200_plan.vms)

    # Dual-750B on 8x H200 hybrid: feasible, 48 GiB Engram cache, degraded compute flagged.
    h200_plan = plan_stack(load_stack_config(STACKS_DIR / "dual_750b_8x_h200_hybrid.yaml"))
    assert h200_plan.feasible is True
    assert h200_plan.has_degraded_compute is True
    assert h200_plan.vms[0].engram_hbm_gib == 48.0
    assert h200_plan.vms[0].engram_host_ram_gib > 180.0
    assert all(v.status == VmStatus.DEGRADED_COMPUTE for v in h200_plan.vms)
    assert any(d.code == "COMPUTE_DEGRADED_FP4_ON_HOPPER" for d in h200_plan.diagnostics)

    # 1x H100 NVL 4-VM MIG: exact ascending RT-05 placement order.
    mig4_plan = plan_stack(load_stack_config(STACKS_DIR / "vmware_1x_h100nvl_mig_4vm.yaml"))
    assert mig4_plan.feasible is True
    assert mig4_plan.gpu_plans[0].mig_cgi_ordered_profiles == (
        "2g.24gb",
        "1g.12gb",
        "1g.12gb",
        "3g.47gb",
    )

    # 1x H200 3-VM MPS: RT-03 mem_fraction_static < 0.50 for all 3 VMs.
    mps3_plan = plan_stack(load_stack_config(STACKS_DIR / "vmware_1x_h200_mps_3vm.yaml"))
    assert mps3_plan.feasible is True
    assert all(v.recommended_mem_fraction_static < 0.50 for v in mps3_plan.vms)

    # Paired 2x H100 NVL TP=2: 600 GB/s bridge pair.
    pair_plan = plan_stack(load_stack_config(STACKS_DIR / "paired_2x_h100nvl_tp2.yaml"))
    assert pair_plan.feasible is True
    assert pair_plan.vms[0].effective_interconnect_bw_gbps == 600.0

    # 1x B300 MIG + MPS-on-MIG hybrid: all 3 VMs OPTIMAL, native FP4/FP8.
    b300_mig_mps_plan = plan_stack(load_stack_config(STACKS_DIR / "vmware_1x_b300_mps_on_mig.yaml"))
    assert b300_mig_mps_plan.feasible is True
    assert b300_mig_mps_plan.has_degraded_compute is False
    assert all(v.status == VmStatus.OPTIMAL for v in b300_mig_mps_plan.vms)
    assert b300_mig_mps_plan.vms[1].domain_id == b300_mig_mps_plan.vms[2].domain_id

    # Hybrid 4x H100 NVL: EXCLUSIVE + MIG_HOST + MPS all coexist.
    hybrid_plan = plan_stack(load_stack_config(STACKS_DIR / "hybrid_4x_h100nvl_pair_mig_mps.yaml"))
    assert hybrid_plan.feasible is True
    tenancies = [gp.tenancy_class for gp in hybrid_plan.gpu_plans]
    assert tenancies == ["EXCLUSIVE", "EXCLUSIVE", "MIG_HOST", "MPS"]


def test_planner_package_lazy_exports() -> None:
    import cuda_box.planner as planner_pkg

    assert planner_pkg.load_stack_config is load_stack_config
    assert planner_pkg.plan_stack is plan_stack
    assert planner_pkg.resolve_vm_backends is resolve_vm_backends
    assert planner_pkg.emit_stack_artifacts is emit_stack_artifacts
    assert planner_pkg.QUANT_BYTES_PER_PARAM is QUANT_BYTES_PER_PARAM


@pytest.mark.parametrize(
    ("profiles", "expected_ordered"),
    [
        (["7g.80gb"], ("7g.80gb",)),
        (["4g.40gb", "3g.40gb"], ("4g.40gb", "3g.40gb")),
        (["3g.40gb", "3g.40gb"], ("3g.40gb", "3g.40gb")),
        (["4g.40gb", "2g.20gb", "1g.10gb"], ("4g.40gb", "2g.20gb", "1g.10gb")),
        (
            ["3g.40gb", "2g.20gb", "1g.10gb", "1g.10gb"],
            ("2g.20gb", "1g.10gb", "1g.10gb", "3g.40gb"),
        ),
        (
            ["3g.40gb", "1g.10gb", "1g.10gb", "1g.10gb", "1g.10gb"],
            ("1g.10gb", "1g.10gb", "1g.10gb", "1g.10gb", "3g.40gb"),
        ),
        (["2g.20gb", "2g.20gb", "2g.20gb", "1g.10gb"], ("2g.20gb", "2g.20gb", "2g.20gb", "1g.10gb")),
        (["1g.10gb"] * 7, ("1g.10gb",) * 7),
    ],
)
def test_mig_8slot_solver_valid_matrix(
    profiles: list[str],
    expected_ordered: tuple[str, ...],
) -> None:
    h100 = get_hardware_profile(CudaSKU.H100_SXM)
    requests = [
        MigSliceRequest(slice_id=f"s{idx}", profile_name=prof)
        for idx, prof in enumerate(profiles)
    ]
    res = solve_mig_placement(h100.mig_profiles, requests)
    assert res.valid is True, res.error
    assert res.cgi_profiles_ordered == expected_ordered
    starts = [p.placement_start for p in res.placements]
    assert starts == sorted(starts)


@pytest.mark.parametrize(
    "profiles",
    [
        ["4g.40gb", "4g.40gb"],
        ["3g.40gb", "3g.40gb", "1g.10gb"],
        ["2g.20gb", "2g.20gb", "2g.20gb", "2g.20gb"],
        ["2g.20gb", "2g.20gb", "1g.10gb", "1g.10gb", "1g.10gb", "1g.10gb"],
        ["1g.10gb"] * 8,
        ["4g.40gb", "2g.20gb", "2g.20gb"],
    ],
)
def test_mig_8slot_solver_invalid_matrix_and_planner_rejection(profiles: list[str]) -> None:
    h100 = get_hardware_profile(CudaSKU.H100_SXM)
    requests = [
        MigSliceRequest(slice_id=f"s{idx}", profile_name=prof)
        for idx, prof in enumerate(profiles)
    ]
    res = solve_mig_placement(h100.mig_profiles, requests)
    assert res.valid is False
    assert res.error is not None

    # End-to-end planner verification emits MIG_PLACEMENT_INVALID and feasible=False.
    vms = tuple(
        AiVmSpec(
            vm_id=f"vm_{idx}",
            name=f"VM {idx}",
            partition_mode=PartitionMode.MIG,
            gpu_indices=(0,),
            mig_profile=prof,
            mig_slice_id=f"slice_{idx}",
            http_port=8100 + idx,
            master_port=29600 + idx,
            cuda_graph_max_bs=16,
            workload=_sample_workload(params_b=4.0),
        )
        for idx, prof in enumerate(profiles)
    )
    cfg = HypervisorStackConfig(
        stack_name="invalid-mig-test",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=vms,
    )
    plan = plan_stack(cfg)
    assert plan.feasible is False
    assert any(
        d.code == "MIG_PLACEMENT_INVALID" and d.severity == Severity.ERROR
        for d in plan.diagnostics
    )


def test_rt01_multi_gpu_forbidden_for_mig_mps_and_mps_on_mig() -> None:
    wl = _sample_workload()

    with pytest.raises(ValidationError, match="MPS_MULTI_GPU_FORBIDDEN"):
        AiVmSpec(
            vm_id="bad_mps_tp",
            name="Bad MPS TP",
            partition_mode=PartitionMode.MPS,
            gpu_indices=(0,),
            mps_active_thread_pct=50.0,
            http_port=8000,
            master_port=29500,
            tp_size=2,
            workload=wl,
        )

    with pytest.raises(ValidationError, match="MPS_MULTI_GPU_FORBIDDEN"):
        AiVmSpec(
            vm_id="bad_mps_2gpu",
            name="Bad MPS 2 GPU",
            partition_mode=PartitionMode.MPS,
            gpu_indices=(0, 1),
            mps_active_thread_pct=50.0,
            http_port=8000,
            master_port=29500,
            tp_size=1,
            workload=wl,
        )

    with pytest.raises(ValidationError, match="MIG_MULTI_GPU_FORBIDDEN"):
        AiVmSpec(
            vm_id="bad_mig_tp",
            name="Bad MIG TP",
            partition_mode=PartitionMode.MIG,
            gpu_indices=(0,),
            mig_profile="4g.40gb",
            http_port=8000,
            master_port=29500,
            tp_size=2,
            workload=wl,
        )

    with pytest.raises(ValidationError, match="MIG_MULTI_GPU_FORBIDDEN"):
        AiVmSpec(
            vm_id="bad_mig_2gpu",
            name="Bad MIG 2 GPU",
            partition_mode=PartitionMode.MIG,
            gpu_indices=(0, 1),
            mig_profile="4g.40gb",
            http_port=8000,
            master_port=29500,
            tp_size=1,
            workload=wl,
        )

    with pytest.raises(ValidationError, match="MPS_MULTI_GPU_FORBIDDEN"):
        AiVmSpec(
            vm_id="bad_mps_mig_2gpu",
            name="Bad MPS-on-MIG 2 GPU",
            partition_mode=PartitionMode.MPS_ON_MIG,
            gpu_indices=(0, 1),
            mig_profile="4g.135gb",
            mig_slice_id="s0",
            mps_active_thread_pct=50.0,
            http_port=8000,
            master_port=29500,
            workload=wl,
        )


def test_rt03_mps_mem_fraction_static_and_cap_validation() -> None:
    wl_small = _sample_workload(params_b=8.0, dtype=QuantFormat.AWQ_INT4)
    # 3 equal co-tenants with proportional auto-split on H200 (140.40 GiB, daemon=0.60 -> 139.80 / 3 = 46.60 GiB)
    cfg = HypervisorStackConfig(
        stack_name="rt03-auto-split",
        sku=CudaSKU.H200_SXM,
        node_gpu_count=1,
        vms=(
            AiVmSpec(
                vm_id="mps_a",
                name="MPS A",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=30.0,
                http_port=8000,
                master_port=29500,
                cuda_graph_max_bs=32,
                workload=wl_small,
            ),
            AiVmSpec(
                vm_id="mps_b",
                name="MPS B",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=30.0,
                http_port=8001,
                master_port=29501,
                cuda_graph_max_bs=32,
                workload=wl_small,
            ),
            AiVmSpec(
                vm_id="mps_c",
                name="MPS C",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=30.0,
                http_port=8002,
                master_port=29502,
                cuda_graph_max_bs=32,
                workload=wl_small,
            ),
        ),
    )
    plan = plan_stack(cfg)
    assert plan.feasible is True
    for vm_res in plan.vms:
        assert vm_res.effective_hbm_budget_gib == pytest.approx(46.60, abs=0.02)
        expected_max_frac = round(
            (vm_res.effective_hbm_budget_gib - vm_res.private_overhead_gib) / 140.40,
            3,
        )
        assert vm_res.recommended_mem_fraction_static == expected_max_frac
        assert vm_res.recommended_mem_fraction_static < 0.50

    # Explicit mem_fraction_static exceeding pinned_limit / H_domain must trigger ERROR.
    bad_override_cfg = HypervisorStackConfig(
        stack_name="rt03-bad-override",
        sku=CudaSKU.H200_SXM,
        node_gpu_count=1,
        vms=(
            AiVmSpec(
                vm_id="mps_over",
                name="MPS Override Exceeds Cap",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=30.0,
                mps_pinned_mem_limit_gib=40.0,
                mem_fraction_static=0.50,  # 0.50 > 40/140.40 = 0.285
                http_port=8000,
                master_port=29500,
                cuda_graph_max_bs=32,
                workload=wl_small,
            ),
        ),
    )
    bad_plan = plan_stack(bad_override_cfg)
    assert bad_plan.feasible is False
    assert any(
        d.code == "MPS_MEM_FRACTION_EXCEEDS_CAP" and d.severity == Severity.ERROR
        for d in bad_plan.diagnostics
    )

    # Pinned caps overcommit triggers MPS_MEM_CAP_OVERCOMMIT ERROR.
    overcommit_cfg = HypervisorStackConfig(
        stack_name="rt03-cap-overcommit",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            AiVmSpec(
                vm_id="mps_1",
                name="MPS 1",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=60.0,
                mps_pinned_mem_limit_gib=50.0,
                http_port=8000,
                master_port=29500,
                workload=wl_small,
            ),
            AiVmSpec(
                vm_id="mps_2",
                name="MPS 2",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=60.0,
                mps_pinned_mem_limit_gib=40.0,
                http_port=8001,
                master_port=29501,
                workload=wl_small,
            ),
        ),
    )
    overcommit_plan = plan_stack(overcommit_cfg)
    assert overcommit_plan.feasible is False
    assert any(
        d.code == "MPS_MEM_CAP_OVERCOMMIT" and d.severity == Severity.ERROR
        for d in overcommit_plan.diagnostics
    )
    assert any(
        d.code == "MPS_SM_OVERSUBSCRIBED" and d.severity == Severity.WARN
        for d in overcommit_plan.diagnostics
    )


def test_mps_client_limit_exceeded_on_1g_mig_slice() -> None:
    # 1g MIG slice allows max 6 MPS clients; assigning 7 must fail with MPS_CLIENT_LIMIT_EXCEEDED.
    vms = tuple(
        AiVmSpec(
            vm_id=f"tiny_{i}",
            name=f"Tiny {i}",
            partition_mode=PartitionMode.MPS_ON_MIG,
            gpu_indices=(0,),
            mig_profile="1g.34gb",
            mig_slice_id="shared_1g",
            mps_active_thread_pct=10.0,
            mps_pinned_mem_limit_gib=4.0,
            http_port=8200 + i,
            master_port=29700 + i,
            disable_cuda_graph=True,
            min_kv_headroom_gib=0.5,
            workload=_sample_workload(params_b=2.0, dtype=QuantFormat.NVFP4),
        )
        for i in range(7)
    )
    cfg = HypervisorStackConfig(
        stack_name="mps-client-overflow",
        sku=CudaSKU.B300_SXM,
        node_gpu_count=1,
        vms=vms,
    )
    plan = plan_stack(cfg)
    assert plan.feasible is False
    assert any(
        d.code == "MPS_CLIENT_LIMIT_EXCEEDED" and d.severity == Severity.ERROR
        for d in plan.diagnostics
    )


def test_h100nvl_bridge_pair_topology_validation() -> None:
    wl_large = _sample_workload(params_b=70.0, dtype=QuantFormat.FP8_E4M3)

    # Split pair (1, 2) -> ERROR H100NVL_SPLIT_BRIDGE_PAIR.
    split_cfg = HypervisorStackConfig(
        stack_name="h100nvl-split-pair",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=4,
        vms=(
            AiVmSpec(
                vm_id="split_vm",
                name="Split Bridge VM",
                partition_mode=PartitionMode.EXCLUSIVE,
                gpu_indices=(1, 2),
                tp_size=2,
                http_port=8000,
                master_port=29500,
                workload=wl_large,
            ),
        ),
    )
    split_plan = plan_stack(split_cfg)
    assert split_plan.feasible is False
    assert any(
        d.code == "H100NVL_SPLIT_BRIDGE_PAIR" and d.severity == Severity.ERROR
        for d in split_plan.diagnostics
    )

    # Unpaired 4-GPU [0, 1, 2, 4] -> ERROR H100NVL_UNPAIRED_GPUS.
    unpaired_cfg = HypervisorStackConfig(
        stack_name="h100nvl-unpaired",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=8,
        vms=(
            AiVmSpec(
                vm_id="unpaired_vm",
                name="Unpaired 4-GPU VM",
                partition_mode=PartitionMode.EXCLUSIVE,
                gpu_indices=(0, 1, 2, 4),
                tp_size=4,
                http_port=8000,
                master_port=29500,
                workload=wl_large,
            ),
        ),
    )
    unpaired_plan = plan_stack(unpaired_cfg)
    assert unpaired_plan.feasible is False
    assert any(
        d.code == "H100NVL_UNPAIRED_GPUS" and d.severity == Severity.ERROR
        for d in unpaired_plan.diagnostics
    )

    # Complete pairs TP=4 [0, 1, 2, 3] -> WARN H100NVL_INTER_PAIR_PCIE_BOTTLENECK & 128.0 GB/s.
    tp4_cfg = HypervisorStackConfig(
        stack_name="h100nvl-tp4-pairs",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=4,
        vms=(
            AiVmSpec(
                vm_id="tp4_vm",
                name="TP4 Complete Pairs VM",
                partition_mode=PartitionMode.EXCLUSIVE,
                gpu_indices=(0, 1, 2, 3),
                tp_size=4,
                http_port=8000,
                master_port=29500,
                workload=wl_large,
            ),
        ),
    )
    tp4_plan = plan_stack(tp4_cfg)
    assert tp4_plan.feasible is True
    assert tp4_plan.vms[0].effective_interconnect_bw_gbps == 128.0
    assert any(
        d.code == "H100NVL_INTER_PAIR_PCIE_BOTTLENECK" and d.severity == Severity.WARN
        for d in tp4_plan.diagnostics
    )


@pytest.mark.parametrize("target_sku", [CudaSKU.H100_SXM, CudaSKU.H100_NVL])
def test_dual_750b_oom_on_h100_sxm_and_h100_nvl_refuses_emit(
    target_sku: CudaSKU,
    tmp_path: Path,
) -> None:
    cfg = load_stack_config(STACKS_DIR / "dual_750b_8x_b300.yaml")
    plan = plan_stack(cfg, sku_override=target_sku)
    assert plan.feasible is False
    assert all(v.status == VmStatus.OOM for v in plan.vms)
    oom_diags = [d for d in plan.diagnostics if d.code == "HBM_OOM" and d.severity == Severity.ERROR]
    assert len(oom_diags) == 2

    with pytest.raises(ValueError, match="infeasible"):
        emit_stack_artifacts(cfg, plan, tmp_path / "should_fail", fmt="all", allow_degraded=True)


def test_allow_degraded_false_refuses_h200_hybrid_emit(tmp_path: Path) -> None:
    cfg = load_stack_config(STACKS_DIR / "dual_750b_8x_h200_hybrid.yaml")
    plan = plan_stack(cfg)
    assert plan.feasible is True
    assert plan.has_degraded_compute is True

    with pytest.raises(ValueError, match="allow_degraded=False"):
        emit_stack_artifacts(cfg, plan, tmp_path / "blocked", fmt="all", allow_degraded=False)

    emitted = emit_stack_artifacts(cfg, plan, tmp_path / "allowed", fmt="all", allow_degraded=True)
    assert len(emitted) >= 4


def test_rt10_1g_mig_cuda_graph_overshoot_and_rt09_soft_mode() -> None:
    cfg = HypervisorStackConfig(
        stack_name="rt10-rt09-check",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        isolation_mode=IsolationMode.SOFT,
        vms=(
            AiVmSpec(
                vm_id="mig_1g_high_bs",
                name="1g MIG High BS",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="1g.10gb",
                mig_slice_id="slice_a",
                http_port=8000,
                master_port=29500,
                cuda_graph_max_bs=64,
                min_kv_headroom_gib=1.0,
                workload=_sample_workload(params_b=4.0, dtype=QuantFormat.AWQ_INT4),
            ),
        ),
    )
    plan = plan_stack(cfg)
    assert plan.feasible is True
    assert any(
        d.code == "MIG_1G_CUDA_GRAPH_OVERSHOOT" and d.severity == Severity.WARN
        for d in plan.diagnostics
    )
    env = plan.vms[0].env_vars
    assert env["CUDA_VISIBLE_DEVICES"] == "${MIG_GPU0_SLICE_A}"
    assert env["FLASHINFER_WORKSPACE_BASE"] == "/var/cache/cuda_box/sm_90a/mig_1g_high_bs/flashinfer"
    assert env["DG_JIT_CACHE_DIR"] == "/var/cache/cuda_box/sm_90a/mig_1g_high_bs/deepgemm"
    assert env["TRITON_CACHE_DIR"] == "/var/cache/cuda_box/sm_90a/mig_1g_high_bs/triton"
    assert env["CUDA_CACHE_PATH"] == "/var/cache/cuda_box/sm_90a/mig_1g_high_bs/nv_compute_cache"


def test_mixed_quant_backend_dispatcher_matrix_and_overrides() -> None:
    h100 = get_hardware_profile(CudaSKU.H100_SXM)
    b300 = get_hardware_profile(CudaSKU.B300_SXM)

    def _make_vm(
        dtype: QuantFormat,
        *,
        is_mla: bool = False,
        num_experts: int | None = None,
        attn: AttentionBackend = AttentionBackend.AUTO,
        gemm: GemmBackend = GemmBackend.AUTO,
        moe: MoeBackend = MoeBackend.AUTO,
    ) -> AiVmSpec:
        return AiVmSpec(
            vm_id="vm_test",
            name="VM Test",
            gpu_indices=(0,),
            http_port=8000,
            master_port=29500,
            attention_backend=attn,
            gemm_backend=gemm,
            moe_runner_backend=moe,
            workload=_sample_workload(dtype=dtype, is_mla=is_mla, num_experts=num_experts),
        )

    # Blackwell NVFP4 + MLA + MoE
    r_b300_nvfp4 = resolve_vm_backends(_make_vm(QuantFormat.NVFP4, is_mla=True, num_experts=128), b300)
    assert r_b300_nvfp4.attention_backend == AttentionBackend.TRTLLM_MLA
    assert r_b300_nvfp4.gemm_backend == GemmBackend.FLASHINFER_CUTLASS
    assert r_b300_nvfp4.moe_runner_backend == MoeBackend.FLASHINFER_CUTLASS
    assert r_b300_nvfp4.quantization_flag == "modelopt_fp4"
    assert r_b300_nvfp4.is_degraded_compute is False
    assert r_b300_nvfp4.uses_deepgemm_jit is False

    # Blackwell MXFP4 dense non-MLA
    r_b300_mxfp4 = resolve_vm_backends(_make_vm(QuantFormat.MXFP4, is_mla=False, num_experts=None), b300)
    assert r_b300_mxfp4.attention_backend == AttentionBackend.FLASHINFER
    assert r_b300_mxfp4.gemm_backend == GemmBackend.FLASHINFER_CUTLASS
    assert r_b300_mxfp4.moe_runner_backend is None
    assert r_b300_mxfp4.quantization_flag == "mxfp4"
    assert r_b300_mxfp4.is_degraded_compute is False

    # Hopper NVFP4 fallback -> Marlin W4A16 degraded
    r_h100_nvfp4 = resolve_vm_backends(_make_vm(QuantFormat.NVFP4, is_mla=True, num_experts=64), h100)
    assert r_h100_nvfp4.attention_backend == AttentionBackend.FA3
    assert r_h100_nvfp4.gemm_backend == GemmBackend.MARLIN
    assert r_h100_nvfp4.moe_runner_backend == MoeBackend.MARLIN
    assert r_h100_nvfp4.quantization_flag == "w4a16"
    assert r_h100_nvfp4.is_degraded_compute is True

    # FP8 on Hopper & Blackwell -> DeepGEMM JIT
    r_h100_fp8 = resolve_vm_backends(_make_vm(QuantFormat.FP8_E4M3, num_experts=64), h100)
    assert r_h100_fp8.attention_backend == AttentionBackend.FA3
    assert r_h100_fp8.gemm_backend == GemmBackend.DEEPGEMM
    assert r_h100_fp8.moe_runner_backend == MoeBackend.DEEPGEMM
    assert r_h100_fp8.quantization_flag == "fp8"
    assert r_h100_fp8.uses_deepgemm_jit is True

    r_b300_fp8_mla = resolve_vm_backends(_make_vm(QuantFormat.FP8_E4M3, is_mla=True), b300)
    assert r_b300_fp8_mla.attention_backend == AttentionBackend.TRTLLM_MLA
    assert r_b300_fp8_mla.uses_deepgemm_jit is True

    # AWQ_INT4 & BF16
    r_awq = resolve_vm_backends(_make_vm(QuantFormat.AWQ_INT4), h100)
    assert r_awq.gemm_backend == GemmBackend.MARLIN
    assert r_awq.quantization_flag == "awq_marlin"

    r_bf16 = resolve_vm_backends(_make_vm(QuantFormat.BF16, num_experts=8), b300)
    assert r_bf16.attention_backend == AttentionBackend.FLASHINFER
    assert r_bf16.gemm_backend == GemmBackend.CUBLASLT
    assert r_bf16.moe_runner_backend == MoeBackend.FLASHINFER_CUTLASS
    assert r_bf16.quantization_flag is None

    # Explicit overrides respected
    r_override = resolve_vm_backends(
        _make_vm(
            QuantFormat.NVFP4,
            attn=AttentionBackend.TRITON,
            gemm=GemmBackend.FLASHINFER_TRTLLM,
            moe=MoeBackend.FLASHINFER_TRTLLM,
        ),
        b300,
    )
    assert r_override.attention_backend == AttentionBackend.TRITON
    assert r_override.gemm_backend == GemmBackend.FLASHINFER_TRTLLM
    assert r_override.moe_runner_backend == MoeBackend.FLASHINFER_TRTLLM


def test_emitter_format_selection(tmp_path: Path) -> None:
    cfg = load_stack_config(STACKS_DIR / "paired_2x_h100nvl_tp2.yaml")
    plan = plan_stack(cfg)

    compose_only = emit_stack_artifacts(cfg, plan, tmp_path / "c", fmt="compose")
    assert {p.name for p in compose_only} == {
        "plan.json",
        "00_setup_hypervisor.sh",
        "docker-compose.yml",
    }

    scripts_only = emit_stack_artifacts(cfg, plan, tmp_path / "s", fmt="scripts")
    assert {p.name for p in scripts_only} == {
        "plan.json",
        "00_setup_hypervisor.sh",
        "launch_agent_123b_fp8.sh",
    }
