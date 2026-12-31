# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for Hardware Doctor (DOC-01..10), Backend Auditor, Log Scanner, and DispatchSpy."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from cuda_box.doctor import (
    VALID_MOCK_TOPOLOGIES,
    DoctorCheck,
    DoctorReport,
    parse_driver_version,
    run_doctor,
)
from cuda_box.fallback import (
    DispatchSpy,
    SilentFallbackError,
    audit_stack_backends,
    scan_sglang_log,
    scan_sglang_log_file,
)
from cuda_box.planner.schema import (
    AiVmSpec,
    AttentionBackend,
    CudaSKU,
    GemmBackend,
    HypervisorStackConfig,
    ModelWorkloadSpec,
    MoeBackend,
    PartitionMode,
    QuantFormat,
)


def _check_map(report: DoctorReport) -> dict[str, DoctorCheck]:
    return {c.check_id: c for c in report.checks}


def _make_workload(
    *,
    model_id: str = "test-fp8-70b",
    weight_dtype: QuantFormat = QuantFormat.FP8_E4M3,
    is_mla: bool = False,
    hidden_size: int | None = 8192,
    moe_intermediate_size: int | None = None,
    num_attention_heads: int | None = 64,
    num_experts: int | None = None,
) -> ModelWorkloadSpec:
    return ModelWorkloadSpec(
        model_id=model_id,
        hf_repo=f"org/{model_id}",
        backbone_params_b=70.0,
        weight_dtype=weight_dtype,
        kv_bytes_per_token=327680.0,
        is_mla=is_mla,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        num_attention_heads=num_attention_heads,
        num_experts=num_experts,
    )


def _make_vm(
    *,
    vm_id: str = "vm0",
    partition_mode: PartitionMode = PartitionMode.EXCLUSIVE,
    gpu_indices: tuple[int, ...] = (0,),
    numa_node: int = 0,
    mig_profile: str | None = None,
    mig_slice_id: str | None = None,
    mig_placement_start: int | None = None,
    mps_active_thread_pct: float | None = None,
    mps_pinned_mem_limit_gib: float | None = None,
    http_port: int = 30000,
    master_port: int = 29500,
    tp_size: int = 1,
    attention_backend: AttentionBackend = AttentionBackend.AUTO,
    gemm_backend: GemmBackend = GemmBackend.AUTO,
    moe_runner_backend: MoeBackend = MoeBackend.AUTO,
    cuda_graph_max_bs: int = 64,
    disable_cuda_graph: bool = False,
    mem_fraction_static: float | None = None,
    workload: ModelWorkloadSpec | None = None,
) -> AiVmSpec:
    return AiVmSpec(
        vm_id=vm_id,
        name=f"VM {vm_id}",
        partition_mode=partition_mode,
        gpu_indices=gpu_indices,
        numa_node=numa_node,
        mig_profile=mig_profile,
        mig_slice_id=mig_slice_id,
        mig_placement_start=mig_placement_start,
        mps_active_thread_pct=mps_active_thread_pct,
        mps_pinned_mem_limit_gib=mps_pinned_mem_limit_gib,
        http_port=http_port,
        master_port=master_port,
        tp_size=tp_size,
        attention_backend=attention_backend,
        gemm_backend=gemm_backend,
        moe_runner_backend=moe_runner_backend,
        cuda_graph_max_bs=cuda_graph_max_bs,
        disable_cuda_graph=disable_cuda_graph,
        mem_fraction_static=mem_fraction_static,
        workload=workload or _make_workload(),
    )


# ---------------------------------------------------------------------------
# Hardware Doctor tests (DOC-01 .. DOC-10 + live host absence)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("topology", "expected_sku", "expected_sm", "expected_overall"),
    [
        ("h100", "H100_SXM", "sm_90a", "PASS"),
        ("h100nvl", "H100_NVL", "sm_90a", "PASS"),
        ("h200", "H200_SXM", "sm_90a", "PASS"),
        ("b200", "B200_SXM", "sm_100a", "PASS"),
        ("b300", "B300_SXM", "sm_103a", "WARN"),  # DOC-07 sm_103a JIT readiness notice
    ],
)
def test_doctor_all_five_mock_topologies_clean(
    topology: str,
    expected_sku: str,
    expected_sm: str,
    expected_overall: str,
) -> None:
    assert topology in VALID_MOCK_TOPOLOGIES
    report = run_doctor(mock_topology=topology, env={})
    assert report.mode == "mock"
    assert report.sku == expected_sku
    assert report.sm_arch == expected_sm
    assert report.overall_status == expected_overall
    assert [c.check_id for c in report.checks] == [f"DOC-{i:02d}" for i in range(1, 11)]

    checks = _check_map(report)
    assert checks["DOC-01"].status == "PASS"
    if topology == "b300":
        assert checks["DOC-07"].status == "WARN"
        assert "sm_103a" in checks["DOC-07"].detail
    else:
        assert checks["DOC-07"].status == "PASS"


def test_doctor_invalid_mock_topology_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported mock_topology"):
        run_doctor(mock_topology="mi300x", env={})


def test_doctor_doc01_b300_driver_floor_and_semantic_tuple_comparison() -> None:
    # B300 requires >= 580.82.07; 575.51.03 MUST fail.
    fail_report = run_doctor(mock_topology="b300", env={"CUDA_BOX_MOCK_DRIVER": "575.51.03"})
    assert _check_map(fail_report)["DOC-01"].status == "FAIL"
    assert fail_report.overall_status == "FAIL"

    # Exact floor 580.82.07 MUST pass DOC-01.
    pass_report = run_doctor(mock_topology="b300", env={"CUDA_BOX_MOCK_DRIVER": "580.82.07"})
    assert _check_map(pass_report)["DOC-01"].status == "PASS"

    # Semantic numeric comparison (NOT lexicographical!):
    # "580.100.01" > "580.82.07" numerically, even though "100" < "82" lexicographically.
    newer_report = run_doctor(mock_topology="b300", env={"CUDA_BOX_MOCK_DRIVER": "580.100.01"})
    assert _check_map(newer_report)["DOC-01"].status == "PASS"

    # "580.9.0" < "580.82.07" numerically, even though "9" > "82" lexicographically.
    older_report = run_doctor(mock_topology="b300", env={"CUDA_BOX_MOCK_DRIVER": "580.9.0"})
    assert _check_map(older_report)["DOC-01"].status == "FAIL"

    assert parse_driver_version("580.82.07") == (580, 82, 7)
    assert parse_driver_version("invalid-drv") is None


def test_doctor_doc02_rocm_leak_mixed_mig_duplicates_and_device_order() -> None:
    # ROCR_VISIBLE_DEVICES leak -> FAIL
    r1 = run_doctor(mock_topology="h100", env={"ROCR_VISIBLE_DEVICES": "0,1"})
    assert _check_map(r1)["DOC-02"].status == "FAIL"

    # HIP_VISIBLE_DEVICES leak -> FAIL
    r2 = run_doctor(mock_topology="h100", env={"HIP_VISIBLE_DEVICES": "0"})
    assert _check_map(r2)["DOC-02"].status == "FAIL"

    # Mixed integer ordinal + MIG-<uuid> -> FAIL
    r3 = run_doctor(
        mock_topology="h100",
        env={"CUDA_VISIBLE_DEVICES": "0,MIG-11111111-2222-3333-4444-555555555555"},
    )
    assert _check_map(r3)["DOC-02"].status == "FAIL"
    assert "mixes" in _check_map(r3)["DOC-02"].detail.lower()

    # Duplicate ordinals -> FAIL
    r4 = run_doctor(mock_topology="h100", env={"CUDA_VISIBLE_DEVICES": "0,1,0"})
    assert _check_map(r4)["DOC-02"].status == "FAIL"

    # Out-of-range ordinal on 8-GPU node -> FAIL
    r5 = run_doctor(mock_topology="h100", env={"CUDA_VISIBLE_DEVICES": "0,8"})
    assert _check_map(r5)["DOC-02"].status == "FAIL"

    # Non-PCI_BUS_ID device order -> WARN
    r6 = run_doctor(
        mock_topology="h100",
        env={"CUDA_VISIBLE_DEVICES": "0,1", "CUDA_DEVICE_ORDER": "FASTEST_FIRST"},
    )
    assert _check_map(r6)["DOC-02"].status == "WARN"


def test_doctor_doc03_mig_placement_and_mock_mig_mode_guard() -> None:
    # Valid 8-slot non-greedy layout: 3g + 2g + 2x1g (7/7 compute, 8/8 memory)
    valid_stack = HypervisorStackConfig(
        stack_name="mig-valid",
        sku=CudaSKU.H200_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="mig3g",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="3g.71gb",
                http_port=30001,
                master_port=29501,
            ),
            _make_vm(
                vm_id="mig2g",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="2g.35gb",
                http_port=30002,
                master_port=29502,
            ),
            _make_vm(
                vm_id="mig1ga",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="1g.18gb",
                cuda_graph_max_bs=32,
                http_port=30003,
                master_port=29503,
            ),
            _make_vm(
                vm_id="mig1gb",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="1g.18gb",
                cuda_graph_max_bs=32,
                http_port=30004,
                master_port=29504,
            ),
        ),
    )
    ok_rep = run_doctor(
        mock_topology="h200",
        stack_config=valid_stack,
        env={"CUDA_BOX_MOCK_MIG_ENABLED": "1"},
    )
    assert _check_map(ok_rep)["DOC-03"].status == "PASS"

    # Mismatch: MIG stack on MIG-disabled host -> FAIL
    disabled_rep = run_doctor(
        mock_topology="h200",
        stack_config=valid_stack,
        env={"CUDA_BOX_MOCK_MIG_ENABLED": "0"},
    )
    assert _check_map(disabled_rep)["DOC-03"].status == "FAIL"

    # Invalid 8-slot overflow: 3g + 3g + 1g (9/8 memory slices) -> FAIL
    overflow_stack = HypervisorStackConfig(
        stack_name="mig-overflow",
        sku=CudaSKU.H200_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="m3a",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="3g.71gb",
                http_port=30001,
                master_port=29501,
            ),
            _make_vm(
                vm_id="m3b",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="3g.71gb",
                http_port=30002,
                master_port=29502,
            ),
            _make_vm(
                vm_id="m1a",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="1g.18gb",
                cuda_graph_max_bs=16,
                http_port=30003,
                master_port=29503,
            ),
        ),
    )
    overflow_rep = run_doctor(mock_topology="h200", stack_config=overflow_stack, env={})
    assert _check_map(overflow_rep)["DOC-03"].status == "FAIL"
    assert "9/8" in _check_map(overflow_rep)["DOC-03"].detail


def test_doctor_doc04_isolated_sm_keyed_jit_caches() -> None:
    # Shared /tmp cache -> FAIL
    tmp_rep = run_doctor(
        mock_topology="b200",
        env={"FLASHINFER_WORKSPACE_BASE": "/tmp/flashinfer_sm_100a"},
    )
    assert _check_map(tmp_rep)["DOC-04"].status == "FAIL"

    # Shared /root/.cache or ~/.cache -> FAIL
    root_rep = run_doctor(
        mock_topology="b200",
        env={"TRITON_CACHE_DIR": "/root/.cache/triton/sm_100a"},
    )
    assert _check_map(root_rep)["DOC-04"].status == "FAIL"

    home_rep = run_doctor(
        mock_topology="b200",
        env={"CUDA_CACHE_PATH": "~/.cache/nv/sm_100a"},
    )
    assert _check_map(home_rep)["DOC-04"].status == "FAIL"

    # Missing <sm_arch> tag -> FAIL
    no_sm_rep = run_doctor(
        mock_topology="b200",
        env={"DG_JIT_CACHE_DIR": "/var/cache/cuda_box/vm0/deepgemm"},
    )
    assert _check_map(no_sm_rep)["DOC-04"].status == "FAIL"

    # All 4 isolated and tagged with sm_100a -> PASS
    good_rep = run_doctor(
        mock_topology="b200",
        env={
            "FLASHINFER_WORKSPACE_BASE": "/var/cache/cuda_box/sm_100a/vm0/flashinfer",
            "DG_JIT_CACHE_DIR": "/var/cache/cuda_box/sm_100a/vm0/deepgemm",
            "TRITON_CACHE_DIR": "/var/cache/cuda_box/sm_100a/vm0/triton",
            "CUDA_CACHE_PATH": "/var/cache/cuda_box/sm_100a/vm0/cuda",
        },
    )
    assert _check_map(good_rep)["DOC-04"].status == "PASS"


def test_doctor_doc05_mps_limits_and_mem_fraction_static() -> None:
    # Out-of-bounds thread pct -> FAIL
    bad_pct = run_doctor(
        mock_topology="h100",
        env={"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "120"},
    )
    assert _check_map(bad_pct)["DOC-05"].status == "FAIL"

    # Exceeds full-GPU 48-client limit -> FAIL
    too_many_clients = run_doctor(
        mock_topology="h100",
        env={"CUDA_BOX_MOCK_MPS_CLIENTS": "49"},
    )
    assert _check_map(too_many_clients)["DOC-05"].status == "FAIL"

    # mem_fraction_static exceeds pinned_cap / domain_hbm (30 / 79.65 = 0.3766) -> FAIL
    bad_frac_stack = HypervisorStackConfig(
        stack_name="mps-bad-frac",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="mps0",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=50.0,
                mps_pinned_mem_limit_gib=30.0,
                mem_fraction_static=0.50,
                http_port=30001,
                master_port=29501,
            ),
        ),
    )
    bad_frac_rep = run_doctor(mock_topology="h100", stack_config=bad_frac_stack, env={})
    assert _check_map(bad_frac_rep)["DOC-05"].status == "FAIL"
    assert "MPS_MEM_LIMIT_OOM" in _check_map(bad_frac_rep)["DOC-05"].detail

    # Exceeds 1g MIG max_mps_clients (6) with 7 MPS_ON_MIG VMs -> FAIL
    seven_vms = tuple(
        _make_vm(
            vm_id=f"c{i}",
            partition_mode=PartitionMode.MPS_ON_MIG,
            gpu_indices=(0,),
            mig_profile="1g.10gb",
            mig_slice_id="slice0",
            mps_active_thread_pct=15.0,
            mps_pinned_mem_limit_gib=1.2,
            cuda_graph_max_bs=16,
            http_port=30100 + i,
            master_port=29600 + i,
        )
        for i in range(7)
    )
    overflow_mps_stack = HypervisorStackConfig(
        stack_name="mps-mig-7-clients",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=seven_vms,
    )
    overflow_mps_rep = run_doctor(mock_topology="h100", stack_config=overflow_mps_stack, env={})
    assert _check_map(overflow_mps_rep)["DOC-05"].status == "FAIL"
    assert "exceed hardware limit 6" in _check_map(overflow_mps_rep)["DOC-05"].detail


def test_doctor_doc06_debug_serialization_killers_and_nccl_p2p_warn() -> None:
    for banned in (
        "CUDA_LAUNCH_BLOCKING",
        "TORCH_USE_CUDA_DSA",
        "CUDA_FORCE_PTX_JIT",
        "SGLANG_DISABLE_CUDA_GRAPH",
    ):
        rep = run_doctor(mock_topology="h100", env={banned: "1"})
        assert _check_map(rep)["DOC-06"].status == "FAIL", f"{banned}=1 must fail DOC-06"

    multi_gpu_stack = HypervisorStackConfig(
        stack_name="tp2-stack",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=2,
        vms=(
            _make_vm(
                vm_id="tp2",
                partition_mode=PartitionMode.EXCLUSIVE,
                gpu_indices=(0, 1),
                tp_size=2,
                http_port=30001,
                master_port=29501,
            ),
        ),
    )
    nccl_warn = run_doctor(
        mock_topology="h100",
        stack_config=multi_gpu_stack,
        env={"NCCL_P2P_DISABLE": "1"},
    )
    assert _check_map(nccl_warn)["DOC-06"].status == "WARN"


def test_doctor_doc07_deepgemm_alignment_and_hopper_fp4_rules() -> None:
    # DeepGEMM FP8 non-128 hidden_size -> FAIL
    bad_align_stack = HypervisorStackConfig(
        stack_name="bad-dg",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="bad_dg",
                gemm_backend=GemmBackend.DEEPGEMM,
                workload=_make_workload(
                    weight_dtype=QuantFormat.FP8_E4M3,
                    hidden_size=4097,
                    moe_intermediate_size=1500,
                ),
            ),
        ),
    )
    dg_rep = run_doctor(mock_topology="h100", stack_config=bad_align_stack, env={})
    assert _check_map(dg_rep)["DOC-07"].status == "FAIL"
    assert "STAT-03" in _check_map(dg_rep)["DOC-07"].detail

    # Forced flashinfer_cutlass FP4 on Hopper sm_90a -> FAIL
    forced_fp4_stack = HypervisorStackConfig(
        stack_name="hopper-forced-fp4",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="fp4_forced",
                gemm_backend=GemmBackend.FLASHINFER_CUTLASS,
                workload=_make_workload(weight_dtype=QuantFormat.NVFP4),
            ),
        ),
    )
    forced_rep = run_doctor(mock_topology="h100", stack_config=forced_fp4_stack, env={})
    assert _check_map(forced_rep)["DOC-07"].status == "FAIL"

    # Unforced FP4 on Hopper sm_90a -> WARN (DEGRADED_COMPUTE)
    warn_fp4_stack = HypervisorStackConfig(
        stack_name="hopper-warn-fp4",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="fp4_auto",
                gemm_backend=GemmBackend.AUTO,
                workload=_make_workload(weight_dtype=QuantFormat.NVFP4),
            ),
        ),
    )
    warn_rep = run_doctor(mock_topology="h100", stack_config=warn_fp4_stack, env={})
    assert _check_map(warn_rep)["DOC-07"].status == "WARN"
    assert "DEGRADED_COMPUTE" in _check_map(warn_rep)["DOC-07"].detail


def test_doctor_doc08_fabricmanager_nvlink_and_h100nvl_bridge_pairs() -> None:
    # Multi-GPU B300 with nvidia-fabricmanager inactive -> FAIL
    fm_fail = run_doctor(
        mock_topology="b300",
        env={"CUDA_BOX_MOCK_FABRICMANAGER": "inactive"},
    )
    assert _check_map(fm_fail)["DOC-08"].status == "FAIL"
    assert "nvidia-fabricmanager" in _check_map(fm_fail)["DOC-08"].detail

    # Degraded NVLink count > 0 -> FAIL
    nvl_deg = run_doctor(
        mock_topology="b200",
        env={"CUDA_BOX_MOCK_NVLINK_DEGRADED": "2"},
    )
    assert _check_map(nvl_deg)["DOC-08"].status == "FAIL"

    # H100NVL split TP=2 pair (1, 2) -> FAIL
    split_pair_stack = HypervisorStackConfig(
        stack_name="nvl-split-pair",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=4,
        vms=(
            _make_vm(
                vm_id="split",
                gpu_indices=(1, 2),
                tp_size=2,
            ),
        ),
    )
    split_rep = run_doctor(mock_topology="h100nvl", stack_config=split_pair_stack, env={})
    assert _check_map(split_rep)["DOC-08"].status == "FAIL"

    # H100NVL unpaired 4 GPUs (1, 2, 3, 4) -> FAIL
    unpaired_4_stack = HypervisorStackConfig(
        stack_name="nvl-unpaired-4",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=8,
        vms=(
            _make_vm(
                vm_id="unpaired4",
                gpu_indices=(1, 2, 3, 4),
                tp_size=4,
            ),
        ),
    )
    unpaired_rep = run_doctor(mock_topology="h100nvl", stack_config=unpaired_4_stack, env={})
    assert _check_map(unpaired_rep)["DOC-08"].status == "FAIL"

    # H100NVL paired 4 GPUs (0, 1, 2, 3) -> WARN inter-pair PCIe Gen5 (128 GB/s)
    paired_4_stack = HypervisorStackConfig(
        stack_name="nvl-paired-4",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=4,
        vms=(
            _make_vm(
                vm_id="paired4",
                gpu_indices=(0, 1, 2, 3),
                tp_size=4,
            ),
        ),
    )
    paired_rep = run_doctor(mock_topology="h100nvl", stack_config=paired_4_stack, env={})
    assert _check_map(paired_rep)["DOC-08"].status == "WARN"
    assert "128 GB/s" in _check_map(paired_rep)["DOC-08"].detail

    # H100NVL single valid bridge pair (0, 1) -> PASS (and fabricmanager not required!)
    valid_pair_stack = HypervisorStackConfig(
        stack_name="nvl-good-pair",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        vms=(_make_vm(vm_id="pair01", gpu_indices=(0, 1), tp_size=2),),
    )
    pair_ok = run_doctor(
        mock_topology="h100nvl",
        stack_config=valid_pair_stack,
        env={"CUDA_BOX_MOCK_FABRICMANAGER": "inactive"},
    )
    assert _check_map(pair_ok)["DOC-08"].status == "PASS"


def test_doctor_doc09_numa_balancing_and_socket_affinity() -> None:
    numa_fail = run_doctor(
        mock_topology="h200",
        env={"CUDA_BOX_MOCK_NUMA_BALANCING": "1"},
    )
    assert _check_map(numa_fail)["DOC-09"].status == "FAIL"

    wrong_socket_stack = HypervisorStackConfig(
        stack_name="wrong-numa",
        sku=CudaSKU.H200_SXM,
        node_gpu_count=8,
        vms=(
            _make_vm(
                vm_id="island1",
                gpu_indices=(4, 5, 6, 7),
                numa_node=0,  # should be NUMA 1 for GPUs 4..7
                tp_size=4,
            ),
        ),
    )
    numa_warn = run_doctor(mock_topology="h200", stack_config=wrong_socket_stack, env={})
    assert _check_map(numa_warn)["DOC-09"].status == "WARN"
    assert "NUMA socket 1" in _check_map(numa_warn)["DOC-09"].detail


def test_doctor_doc10_1g_mig_graph_cap_and_persistence_mode() -> None:
    bad_mig_graph_stack = HypervisorStackConfig(
        stack_name="mig-1g-bs64",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="tiny1g",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="1g.10gb",
                cuda_graph_max_bs=64,
                disable_cuda_graph=False,
            ),
        ),
    )
    rep = run_doctor(mock_topology="h100", stack_config=bad_mig_graph_stack, env={})
    assert _check_map(rep)["DOC-10"].status == "WARN"

    # With cuda_graph_max_bs=32 -> PASS
    good_mig_graph_stack = HypervisorStackConfig(
        stack_name="mig-1g-bs32",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="tiny1g",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(0,),
                mig_profile="1g.10gb",
                cuda_graph_max_bs=32,
                disable_cuda_graph=False,
            ),
        ),
    )
    ok_rep = run_doctor(mock_topology="h100", stack_config=good_mig_graph_stack, env={})
    assert _check_map(ok_rep)["DOC-10"].status == "PASS"

    # Persistence mode disabled -> WARN
    pm_rep = run_doctor(
        mock_topology="h100",
        env={"CUDA_BOX_MOCK_PERSISTENCE_MODE": "disabled"},
    )
    assert _check_map(pm_rep)["DOC-10"].status == "WARN"


def test_doctor_live_mode_handles_absent_nvidiactl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "exists", lambda self: False)
    rep = run_doctor(mock_topology=None, env={})
    assert rep.mode == "live"
    checks = _check_map(rep)
    assert "HOST_NVIDIA_ABSENT" in checks
    assert checks["HOST_NVIDIA_ABSENT"].status == "WARN"
    assert rep.overall_status == "WARN"


# ---------------------------------------------------------------------------
# Static Backend Auditor tests (STAT-01 .. STAT-05)
# ---------------------------------------------------------------------------


def test_backend_auditor_all_static_rules() -> None:
    # STAT-01 ERROR: forced flashinfer_trtllm FP4 on Hopper
    # STAT-02 ERROR: trtllm_mla on Hopper + non-divisible heads + explicit triton
    # STAT-03 ERROR: DeepGEMM FP8 non-128 alignment
    # STAT-04 ERROR: Marlin AWQ-INT4 non-64 alignment
    # STAT-05 WARN: disable_cuda_graph=True + 1g MIG <= 24 GiB with cuda_graph_max_bs > 32
    stack = HypervisorStackConfig(
        stack_name="audit-all",
        sku=CudaSKU.H100_SXM,
        node_gpu_count=8,
        vms=(
            _make_vm(
                vm_id="vm_fp4_err",
                gpu_indices=(0,),
                gemm_backend=GemmBackend.FLASHINFER_TRTLLM,
                attention_backend=AttentionBackend.TRTLLM_MLA,
                workload=_make_workload(
                    weight_dtype=QuantFormat.NVFP4,
                    is_mla=False,
                ),
                http_port=30001,
                master_port=29501,
            ),
            _make_vm(
                vm_id="vm_heads_dg",
                gpu_indices=(1, 2, 3),
                tp_size=3,
                attention_backend=AttentionBackend.TRITON,
                gemm_backend=GemmBackend.DEEPGEMM,
                workload=_make_workload(
                    weight_dtype=QuantFormat.FP8_E4M3,
                    hidden_size=4090,
                    moe_intermediate_size=1500,
                    num_attention_heads=64,
                ),
                http_port=30002,
                master_port=29502,
            ),
            _make_vm(
                vm_id="vm_marlin",
                gpu_indices=(4,),
                gemm_backend=GemmBackend.MARLIN,
                disable_cuda_graph=True,
                workload=_make_workload(
                    weight_dtype=QuantFormat.AWQ_INT4,
                    hidden_size=4100,
                ),
                http_port=30003,
                master_port=29503,
            ),
            _make_vm(
                vm_id="vm_mig_1g",
                partition_mode=PartitionMode.MIG,
                gpu_indices=(5,),
                mig_profile="1g.10gb",
                cuda_graph_max_bs=64,
                workload=_make_workload(
                    weight_dtype=QuantFormat.MXFP4,
                    hidden_size=4096,
                ),
                http_port=30004,
                master_port=29504,
            ),
        ),
    )

    report = audit_stack_backends(stack)
    assert report.vms_audited == 4
    assert not report.passed
    assert report.error_count >= 5
    assert report.warn_count >= 4

    rule_ids = {f.rule_id for f in report.findings}
    assert {"STAT-01", "STAT-02", "STAT-03", "STAT-04", "STAT-05"} <= rule_ids


def test_backend_auditor_clean_blackwell_stack_passes() -> None:
    clean_b300 = HypervisorStackConfig(
        stack_name="clean-b300",
        sku=CudaSKU.B300_SXM,
        node_gpu_count=4,
        vms=(
            _make_vm(
                vm_id="ds_v3_nvfp4",
                gpu_indices=(0, 1, 2, 3),
                tp_size=4,
                attention_backend=AttentionBackend.TRTLLM_MLA,
                gemm_backend=GemmBackend.FLASHINFER_CUTLASS,
                moe_runner_backend=MoeBackend.FLASHINFER_TRTLLM,
                workload=_make_workload(
                    model_id="deepseek-v3-nvfp4",
                    weight_dtype=QuantFormat.NVFP4,
                    is_mla=True,
                    hidden_size=7168,
                    moe_intermediate_size=2048,
                    num_attention_heads=128,
                ),
            ),
        ),
    )
    report = audit_stack_backends(clean_b300)
    assert report.passed
    assert report.error_count == 0
    assert report.warn_count == 0


# ---------------------------------------------------------------------------
# Runtime Log Scanner tests (negative rules + positive anti-vacuous-pass)
# ---------------------------------------------------------------------------


def test_log_scanner_positive_confirmation_and_anti_vacuous_pass() -> None:
    clean_log = "\n".join(
        [
            "INFO host: kernel.numa_balancing = 0",
            "INFO sglang: Selected attention backend: flashinfer",
            "INFO sglang: Loaded DeepGEMM FP8 kernel for sm_100a",
            "INFO sglang: Using FlashAttention-3 (fa3) prefill kernel",
            "INFO sglang: Using trtllm_mla decode kernel",
            "INFO sglang: Capture cuda graph bs=[1, 2, 4, 8, 16, 32] completed",
        ]
    )
    rep = scan_sglang_log(clean_log, min_backend_hits=5)
    assert rep.passed
    assert rep.fallback_count == 0
    assert rep.backend_confirmed_hits == 5
    assert rep.backend_hits_by_engine == {
        "flashinfer": 1,
        "deepgemm": 1,
        "fa3": 1,
        "trtllm_mla": 1,
        "cuda_graph": 1,
    }
    assert rep.positive_confirmation_passed

    # Anti-vacuous-pass: empty/chatter log with min_backend_hits=1 MUST fail!
    vacuous = scan_sglang_log("INFO Server started on port 30000\nINFO Ready\n", min_backend_hits=1)
    assert vacuous.fallback_count == 0
    assert vacuous.backend_confirmed_hits == 0
    assert not vacuous.positive_confirmation_passed
    assert not vacuous.passed


def test_log_scanner_all_eleven_negative_rules_and_no_positive_credit_on_error_lines(
    tmp_path: Path,
) -> None:
    bad_log = "\n".join(
        [
            "WARN Falling back to cublas for FP8 GEMM",
            "WARN FlashInfer JIT compilation failed, falling back to triton",
            "ERROR CUDA graph capture failed; falling back to eager mode",
            "WARN Falling back to pytorch eager reference implementation",
            "WARN Hopper sm_90a detected: NVFP4 software dequant to BF16",
            "ERROR DeepGEMM JIT compilation failed due to alignment error",
            "ERROR ptxas fatal: Value 'sm_103a' is not defined for option 'gpu-name'",
            "WARN NCCL INFO Channel 00 : 0 -> 1 via SHM/direct/direct",
            "ERROR CUDA_MPS_PINNED_DEVICE_MEM_LIMIT out of memory during KV allocation",
            "WARN kernel.numa_balancing = 1 detected on host",
        ]
    )
    log_file = tmp_path / "sglang.log"
    log_file.write_text(bad_log, encoding="utf-8")

    rep = scan_sglang_log_file(log_file, min_backend_hits=1)
    assert not rep.passed
    assert rep.lines_scanned == 10
    # Zero positive hits may be credited on lines with negative findings!
    assert rep.backend_confirmed_hits == 0
    assert not rep.positive_confirmation_passed

    matched_rules = {f.rule_id for f in rep.findings}
    expected_rules = {
        "CUDA_CUBLAS_FALLBACK",
        "SGLANG_TRITON_FALLBACK",
        "CUDA_GRAPH_EAGER_FALLBACK",
        "PYTORCH_EAGER_FALLBACK",
        "FP4_SOFTWARE_DEQUANT",
        "DEEPGEMM_JIT_FAIL",
        "FLASHINFER_JIT_FALLBACK",
        "SM103A_PTXAS_UNSUPPORTED",
        "NCCL_PCIE_SHM_FALLBACK",
        "MPS_MEM_LIMIT_OOM",
        "OS_NUMA_BALANCING",
    }
    assert expected_rules <= matched_rules


# ---------------------------------------------------------------------------
# Runtime DispatchSpy tests
# ---------------------------------------------------------------------------


def test_dispatch_spy_zero_calls_anti_vacuous_pass() -> None:
    spy = DispatchSpy()
    with pytest.raises(SilentFallbackError, match="Zero kernel dispatches"):
        spy.verify()

    with pytest.raises(SilentFallbackError, match="Zero kernel dispatches"), DispatchSpy():
        pass


def test_dispatch_spy_fast_path_fallback_and_strict_modes() -> None:
    spy = DispatchSpy()
    for _ in range(9):
        spy.record("flashinfer", op="attention")
    spy.record("triton", op="attention")

    # 90% fast >= 80% threshold passes in non-strict mode
    summary = spy.verify(min_fast_pct=80.0, strict=False)
    assert summary.passed
    assert summary.total_calls == 10
    assert summary.fast_calls == 9
    assert summary.fallback_calls == 1
    assert summary.fast_pct == 90.0

    # Strict mode rejects ANY fallback dispatch (torch/triton/cublas_fallback/eager)
    with pytest.raises(SilentFallbackError, match="Strict dispatch policy"):
        spy.verify(min_fast_pct=80.0, strict=True)

    # Silent fallback below threshold fails even in non-strict mode
    for bad_backend in ("torch", "triton", "cublas_fallback", "eager"):
        bad_spy = DispatchSpy()
        bad_spy.record(bad_backend, op="gemm")
        with pytest.raises(SilentFallbackError):
            bad_spy.verify(min_fast_pct=80.0, strict=False)


def test_dispatch_spy_wrap_context_manager_and_thread_safety() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    with DispatchSpy(min_fast_pct=100.0, strict=True) as spy:
        wrapped_fi = spy.wrap(add, backend="flashinfer", op="attn_decode")
        wrapped_dg = spy.wrap(add, backend="deepgemm", op="fp8_gemm")

        results: list[int] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            val = wrapped_fi(idx, 1) if idx % 2 == 0 else wrapped_dg(idx, 2)
            with lock:
                results.append(val)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 40
        summary = spy.verify(min_fast_pct=100.0, strict=True)
        assert summary.total_calls == 40
        assert summary.fast_calls == 40
        assert summary.fallback_calls == 0
        assert summary.counts_by_backend == {"deepgemm": 20, "flashinfer": 20}


def test_doctor_distinguishes_h100_pcie_and_probes_live_nvlink_and_mps_overhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cuda_box import doctor as doc_mod

    # 1. H100 PCIe must NOT be misclassified as H100_SXM
    assert doc_mod._infer_sku_from_gpu_name("NVIDIA H100 PCIe") is None
    assert doc_mod._infer_sku_from_gpu_name("NVIDIA H100 80GB HBM3") == CudaSKU.H100_SXM
    assert doc_mod._infer_sku_from_gpu_name("NVIDIA H100 NVL") == CudaSKU.H100_NVL

    # 2. Live NVLink parser & MIG lgi parser
    nvlink_sample = "GPU 0: NVIDIA B300\n\t Link 0: 50 GB/s\n\t Link 1: <inactive>\n"
    assert doc_mod._parse_nvlink_degraded_count(nvlink_sample) == 1
    lgi_sample = "|   0  MIG 4g.40gb         5        1          0:4     |\n"
    assert doc_mod._parse_mig_lgi_output(lgi_sample) == {0: ("4g.40gb",)}

    # 3. Live host DOC-08 fails when live probe reports degraded NVLinks
    fake_probe = doc_mod._LiveHostProbe(
        nvidia_ctl_present=True,
        gpu_count=8,
        detected_sku=CudaSKU.H200_SXM,
        driver_version="580.82.07",
        mig_enabled_gpus=frozenset(),
        persistence_disabled_gpus=(),
        fabricmanager_state="active",
        detected_gpu_names=("NVIDIA H200",),
        is_h100_pcie_non_nvswitch=False,
        nvlink_degraded_count=2,
        mig_instances_by_gpu=None,
        mps_active_clients=0,
    )
    monkeypatch.setattr(doc_mod, "_probe_live_host", lambda: fake_probe)
    live_rep = run_doctor(mock_topology=None, env={})
    assert _check_map(live_rep)["DOC-08"].status == "FAIL"
    assert "inactive/degraded NVLink" in _check_map(live_rep)["DOC-08"].detail

    # 4. DOC-05 subtracts private_overhead_gib from MPS mem_fraction_static ceiling
    mps_borderline_stack = HypervisorStackConfig(
        stack_name="doc05-overhead",
        sku=CudaSKU.H200_SXM,
        node_gpu_count=1,
        vms=(
            _make_vm(
                vm_id="mps_ov",
                partition_mode=PartitionMode.MPS,
                gpu_indices=(0,),
                mps_active_thread_pct=50.0,
                mps_pinned_mem_limit_gib=40.0,
                mem_fraction_static=0.284,  # <= 40/140.4 (0.285), but > (40 - overhead)/140.4!
                cuda_graph_max_bs=64,
                workload=_make_workload(weight_dtype=QuantFormat.AWQ_INT4),
            ),
        ),
    )
    rep_mps = run_doctor(mock_topology="h200", stack_config=mps_borderline_stack, env={})
    assert _check_map(rep_mps)["DOC-05"].status == "FAIL"


def test_log_scanner_ignores_cli_argv_echo_lines_for_positive_confirmation() -> None:
    argv_only_log = "\n".join(
        [
            "INFO launch: python3 -m sglang.launch_server --attention-backend fa3 --fp8-gemm-backend deep_gemm --cuda-graph-max-bs 64",
            "INFO args: ServerArgs(attention_backend='trtllm_mla', moe_runner_backend='flashinfer_cutlass', cuda_graph_max_bs=64)",
            "INFO argv=['--attention-backend', 'flashinfer', '--fp4-gemm-backend', 'flashinfer_cutlass']",
        ]
    )
    rep = scan_sglang_log(argv_only_log, min_backend_hits=1)
    assert rep.fallback_count == 0
    assert rep.backend_confirmed_hits == 0
    assert rep.positive_confirmation_passed is False
    assert rep.passed is False
