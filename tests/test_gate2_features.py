# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Gate-2 unit and integration tests for G5, G6, G7, and G8 features."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from cuda_box import __version__
from cuda_box.cli import app
from cuda_box.hardware.profiles import get_hardware_profile
from cuda_box.planner.calculator import load_stack_config, plan_stack, resolve_vm_backends
from cuda_box.planner.emitter import emit_stack_artifacts
from cuda_box.planner.mesh_export import build_mesh_export_document
from cuda_box.planner.schema import (
    AiVmSpec,
    CudaSKU,
    HypervisorStackConfig,
    ModelWorkloadSpec,
    PartitionMode,
    QuantFormat,
    Severity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STACKS_DIR = REPO_ROOT / "configs" / "stacks"
CONTRACT_SCHEMA_PATH = REPO_ROOT / "contracts" / "magic-box-node.v1.schema.json"
COLOCATED_PRESET = STACKS_DIR / "colocated_2x_h100nvl_3model.yaml"

runner = CliRunner()


def _workload(
    *,
    model_id: str = "test-model",
    params_b: float = 30.0,
    dtype: QuantFormat = QuantFormat.NVFP4,
    num_experts: int | None = None,
    kv_bytes_per_token: float = 65536.0,
    target_context_tokens: int = 32768,
) -> ModelWorkloadSpec:
    return ModelWorkloadSpec(
        model_id=model_id,
        hf_repo=f"flamo-ai/{model_id}",
        backbone_params_b=params_b,
        weight_dtype=dtype,
        kv_bytes_per_token=kv_bytes_per_token,
        target_context_tokens=target_context_tokens,
        num_experts=num_experts,
        hidden_size=4096,
        num_attention_heads=32,
    )


# ---------------------------------------------------------------------------
# G5: SGLang >= 1.0 / dev-cu13 Flags, Cache Report, Hopper NVFP4, PLE, Parser, Extra Args
# ---------------------------------------------------------------------------


def test_g5_sglang_flags_cache_report_ple_reasoning_parser_and_extra_args(tmp_path: Path) -> None:
    cfg = HypervisorStackConfig(
        stack_name="g5-sglang-flags",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=1,
        vms=(
            AiVmSpec(
                vm_id="qwen4_ple",
                name="Qwen4 35B PLE Pinned",
                engine="sglang",
                gpu_indices=(0,),
                http_port=30002,
                master_port=29502,
                cuda_graph_max_bs=48,
                ple_offload_backend="pinned",
                reasoning_parser="qwen3",
                enable_cache_report=True,
                extra_args=["--trust-remote-code", "--chunked-prefill-size", "4096"],
                workload=_workload(
                    model_id="qwen4-35b",
                    params_b=35.0,
                    dtype=QuantFormat.NVFP4,
                    num_experts=128,
                ),
            ),
        ),
    )
    plan = plan_stack(cfg)
    assert plan.feasible is True
    vm_res = plan.vms[0]
    cmd = vm_res.launch_command

    # --cuda-graph-max-bs-decode replaces --cuda-graph-max-bs in launch_command
    assert "--cuda-graph-max-bs-decode" in cmd
    assert cmd[cmd.index("--cuda-graph-max-bs-decode") + 1] == "48"
    assert "--cuda-graph-max-bs" not in cmd

    # --enable-cache-report + --enable-metrics emitted by default
    assert "--enable-metrics" in cmd
    assert "--enable-cache-report" in cmd

    # Hopper sm_90a NVFP4 does NOT force --quantization moe_wna16 or awq_marlin
    assert vm_res.backends.quantization_flag is None
    assert "--quantization" not in cmd
    assert "moe_wna16" not in cmd
    assert "awq_marlin" not in cmd
    assert vm_res.backends.rationale is not None
    assert any(d.code == "HOPPER_NVFP4_MODELOPT_AUTO" for d in plan.diagnostics)

    # PLE offload & reasoning parser & extra_args
    assert "--ple-offload-embedding" in cmd
    assert cmd[cmd.index("--ple-offload-backend") + 1] == "pinned"
    assert cmd[cmd.index("--reasoning-parser") + 1] == "qwen3"
    assert "--trust-remote-code" in cmd
    assert cmd[cmd.index("--chunked-prefill-size") + 1] == "4096"

    # Check disable cache report option
    cfg_no_cache = cfg.model_copy(
        update={
            "vms": (
                cfg.vms[0].model_copy(update={"enable_cache_report": False}),
            )
        }
    )
    assert "--enable-cache-report" not in plan_stack(cfg_no_cache).vms[0].launch_command

    # Emit launch script and verify bash syntax + legacy SGLang < 1.0 auto-detect fallback
    out_dir = tmp_path / "g5_emit"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="scripts")
    launch_sh = out_dir / "launch_qwen4_ple.sh"
    assert subprocess.run(["bash", "-n", str(launch_sh)], check=False).returncode == 0
    launch_text = launch_sh.read_text(encoding="utf-8")
    assert "--cuda-graph-max-bs-decode" in launch_text
    assert "--cuda-graph-max-bs" in launch_text  # auto-detect fallback branch

    # Execute launch script with a mock python3 lacking --cuda-graph-max-bs-decode to verify fallback!
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    captured_args = tmp_path / "captured_args.txt"
    fake_py = fake_bin / "python3"
    fake_py.write_text(
        f"""#!/usr/bin/env bash
if [[ "$*" == *"--help"* ]]; then
  echo "usage: launch_server [--cuda-graph-max-bs MAX_BS]"
  exit 0
fi
printf '%s\\n' "$@" > {str(captured_args)!r}
exit 0
""",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    # Create a writable jit cache inside tmp_path
    cfg_tmp = cfg.model_copy(update={"jit_cache_root": str(tmp_path / "jit")})
    plan_tmp = plan_stack(cfg_tmp)
    out_tmp = tmp_path / "g5_run"
    emit_stack_artifacts(cfg_tmp, plan_tmp, out_tmp, fmt="scripts")
    res = subprocess.run(
        ["bash", str(out_tmp / "launch_qwen4_ple.sh")],
        env={"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    arg_lines = captured_args.read_text(encoding="utf-8").splitlines()
    assert "--cuda-graph-max-bs" in arg_lines
    assert "--cuda-graph-max-bs-decode" not in arg_lines


def test_g5_hopper_awq_int4_keeps_awq_marlin() -> None:
    h100_nvl = get_hardware_profile(CudaSKU.H100_NVL)
    awq_vm = AiVmSpec(
        vm_id="awq_vm",
        name="AWQ VM",
        gpu_indices=(0,),
        http_port=30010,
        master_port=29510,
        workload=_workload(model_id="awq-model", params_b=14.0, dtype=QuantFormat.AWQ_INT4),
    )
    res = resolve_vm_backends(awq_vm, h100_nvl)
    assert res.quantization_flag == "awq_marlin"
    assert res.is_degraded_compute is False


def test_g5_rejects_unsafe_reasoning_parser_and_extra_args_injection() -> None:
    wl = _workload(params_b=8.0)

    for bad_parser in ("", "qwen3;id", "$(whoami)", "--inject", "bad parser", "a/b"):
        with pytest.raises(ValidationError, match="reasoning_parser"):
            AiVmSpec(
                vm_id="bad_parser",
                name="Bad Parser",
                gpu_indices=(0,),
                http_port=30011,
                master_port=29511,
                reasoning_parser=bad_parser,
                workload=wl,
            )

    for bad_extra in (
        ["--foo;rm", "-rf"],
        ["--bar|cat"],
        ["--baz&bg"],
        ["`id`"],
        ["$(cat /etc/passwd)"],
        ["--line\ninject"],
        ["--cr\rinject"],
        ["--host", "0.0.0.0"],
        ["--host=0.0.0.0"],
        ["--port", "9999"],
        ["--api-key", "secret"],
        ["--allowed-local-media-path", "/"],
        ["--allow-local-media-files"],
        ["--dist-init-addr=0.0.0.0:1234"],
        [""],
    ):
        with pytest.raises(ValidationError, match="extra_args"):
            AiVmSpec(
                vm_id="bad_extra",
                name="Bad Extra",
                gpu_indices=(0,),
                http_port=30012,
                master_port=29512,
                extra_args=bad_extra,
                workload=wl,
            )


# ---------------------------------------------------------------------------
# G6: Deterministic Boot Order (TP > 1 First) & Free-VRAM-Relative Scaling
# ---------------------------------------------------------------------------


def test_g6_boot_order_tp2_before_tp1_even_when_listed_out_of_order(tmp_path: Path) -> None:
    # Deliberately list TP=1 VMs BEFORE the TP=2 VM in config.vms!
    cfg = HypervisorStackConfig(
        stack_name="g6-boot-order",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        jit_cache_root=str(tmp_path / "jit"),
        vms=(
            AiVmSpec(
                vm_id="tp1_gpu0",
                name="TP1 GPU 0",
                engine="sglang",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0,),
                http_port=30002,
                master_port=29502,
                tp_size=1,
                mem_fraction_static=0.34,
                workload=_workload(model_id="qwen4-35b", params_b=35.0, num_experts=128),
            ),
            AiVmSpec(
                vm_id="tp1_gpu1",
                name="TP1 GPU 1",
                engine="sglang",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(1,),
                http_port=30003,
                master_port=29503,
                tp_size=1,
                mem_fraction_static=0.34,
                workload=_workload(model_id="muse-30b", params_b=30.0, num_experts=128),
            ),
            AiVmSpec(
                vm_id="tp2_flagship",
                name="TP2 Flagship",
                engine="vllm",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0, 1),
                http_port=30001,
                master_port=29501,
                tp_size=2,
                mem_fraction_static=0.56,
                workload=_workload(model_id="nemochonk-95b", params_b=95.0),
            ),
        ),
    )

    plan = plan_stack(cfg)
    assert plan.feasible is True, plan.diagnostics
    by_id = {v.vm_id: v for v in plan.vms}

    # TP=2 MUST be stage 0, boot_order 0; TP=1 VMs MUST be stage 1 and depend on TP=2!
    assert by_id["tp2_flagship"].startup_stage == 0
    assert by_id["tp2_flagship"].boot_order == 0
    assert by_id["tp2_flagship"].depends_on_vms == ()

    assert by_id["tp1_gpu0"].startup_stage == 1
    assert by_id["tp1_gpu0"].boot_order > by_id["tp2_flagship"].boot_order
    assert by_id["tp1_gpu0"].depends_on_vms == ("tp2_flagship",)

    assert by_id["tp1_gpu1"].startup_stage == 1
    assert by_id["tp1_gpu1"].boot_order > by_id["tp2_flagship"].boot_order
    assert by_id["tp1_gpu1"].depends_on_vms == ("tp2_flagship",)

    # Free-VRAM-relative scaling physics check on H100 NVL (93.58 GiB usable per GPU):
    # Stage 0 vLLM TP=2: 0.56 * 93.58 = 52.40 GiB/GPU (104.80 GiB total); vLLM uses total-HBM frac 0.560.
    assert by_id["tp2_flagship"].prior_allocated_hbm_gib == 0.0
    assert by_id["tp2_flagship"].hbm_budget_gib == pytest.approx(104.80, abs=0.05)
    assert by_id["tp2_flagship"].mem_fraction_static == pytest.approx(0.560, abs=0.002)
    tp2_cmd = by_id["tp2_flagship"].launch_command
    assert tp2_cmd[tp2_cmd.index("--gpu-memory-utilization") + 1] == "0.560"

    # Stage 1 SGLang TP=1: prior=52.40 GiB -> free=41.18 GiB; desired=0.34*93.58=31.82 GiB
    # Scaled SGLang --mem-fraction-static = 31.82 / 41.18 = 0.773!
    assert by_id["tp1_gpu0"].prior_allocated_hbm_gib == pytest.approx(52.40, abs=0.05)
    assert by_id["tp1_gpu0"].free_vram_at_launch_gib == pytest.approx(41.18, abs=0.05)
    assert by_id["tp1_gpu0"].hbm_budget_gib == pytest.approx(31.82, abs=0.05)
    assert by_id["tp1_gpu0"].mem_fraction_static == pytest.approx(0.773, abs=0.002)
    tp1_cmd = by_id["tp1_gpu0"].launch_command
    assert tp1_cmd[tp1_cmd.index("--mem-fraction-static") + 1] == f"{by_id['tp1_gpu0'].mem_fraction_static:.3f}"

    # Emit artifacts & verify ordered startup in 00_setup_hypervisor.sh and docker-compose.yml
    out_dir = tmp_path / "deploy"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")

    setup_text = (out_dir / "00_setup_hypervisor.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(out_dir / "00_setup_hypervisor.sh")], check=False).returncode == 0
    assert 'curl -sf "$health_url"' in setup_text
    idx_tp2_launch = setup_text.index("launch_tp2_flagship.sh")
    idx_tp2_health = setup_text.index("http://127.0.0.1:30001/health")
    idx_tp1_launch = setup_text.index("launch_tp1_gpu0.sh")
    assert idx_tp2_launch < idx_tp2_health < idx_tp1_launch

    compose_doc: dict[str, Any] = yaml.safe_load((out_dir / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose_doc["services"]
    assert list(services.keys())[0] == "tp2_flagship"
    assert services["tp2_flagship"]["ipc"] == "host"
    assert "depends_on" not in services["tp2_flagship"]
    assert services["tp1_gpu0"]["depends_on"] == {"tp2_flagship": {"condition": "service_healthy"}}
    assert services["tp1_gpu1"]["depends_on"] == {"tp2_flagship": {"condition": "service_healthy"}}

    # Verify launch_tp1_gpu0.sh also waits on prerequisite http://127.0.0.1:30001/health
    tp1_launch_text = (out_dir / "launch_tp1_gpu0.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(out_dir / "launch_tp1_gpu0.sh")], check=False).returncode == 0
    assert "http://127.0.0.1:30001/health" in tp1_launch_text


def test_g6_static_colocated_94pct_cap_and_overcommit_fail_closed() -> None:
    # 1. Cumulative between 94% and 100% -> WARN STATIC_COLOCATED_HBM_ABOVE_94PCT + cap <= 0.94 * usable!
    near_cap_cfg = HypervisorStackConfig(
        stack_name="g6-above-94pct",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        vms=(
            AiVmSpec(
                vm_id="tp2",
                name="TP2",
                engine="vllm",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0, 1),
                http_port=30001,
                master_port=29501,
                tp_size=2,
                mem_fraction_static=0.58,
                workload=_workload(model_id="m1", params_b=80.0),
            ),
            AiVmSpec(
                vm_id="tp1",
                name="TP1",
                engine="sglang",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0,),
                http_port=30002,
                master_port=29502,
                tp_size=1,
                mem_fraction_static=0.39,  # 0.58 + 0.39 = 0.97 (> 0.94, <= 1.00)
                workload=_workload(model_id="m2", params_b=20.0),
            ),
        ),
    )
    near_plan = plan_stack(near_cap_cfg)
    assert near_plan.feasible is True
    assert any(
        d.code == "STATIC_COLOCATED_HBM_ABOVE_94PCT" and d.severity == Severity.WARN
        for d in near_plan.diagnostics
    )
    by_id = {v.vm_id: v for v in near_plan.vms}
    # Cumulative capped budget on GPU 0 must be <= 0.94 * 93.58 = 87.97 GiB
    gpu0_cum = (by_id["tp2"].hbm_budget_gib / 2.0) + by_id["tp1"].hbm_budget_gib
    assert gpu0_cum <= round(0.94 * 93.58, 2) + 0.02

    # 2. Cumulative > 100% -> ERROR STATIC_COLOCATED_HBM_OVERCOMMIT (fail-closed!)
    over_cfg = near_cap_cfg.model_copy(
        update={
            "vms": (
                near_cap_cfg.vms[0],
                near_cap_cfg.vms[1].model_copy(update={"mem_fraction_static": 0.48}),  # 0.58 + 0.48 = 1.06
            )
        }
    )
    over_plan = plan_stack(over_cfg)
    assert over_plan.feasible is False
    assert any(
        d.code == "STATIC_COLOCATED_HBM_OVERCOMMIT" and d.severity == Severity.ERROR
        for d in over_plan.diagnostics
    )


# ---------------------------------------------------------------------------
# G7: STATIC_COLOCATED Invariants, Asymmetric MPS SM-Cap, vLLM, Profiles & Mesh Export
# ---------------------------------------------------------------------------


def test_g7_static_colocated_forbids_mixing_with_exclusive_mig_mps() -> None:
    wl = _workload(params_b=8.0)
    coloc_vm = AiVmSpec(
        vm_id="coloc_a",
        name="Coloc A",
        partition_mode=PartitionMode.STATIC_COLOCATED,
        gpu_indices=(0,),
        http_port=30001,
        master_port=29501,
        workload=wl,
    )

    with pytest.raises(ValidationError, match="tenancy conflict"):
        HypervisorStackConfig(
            stack_name="mix-excl",
            sku=CudaSKU.H100_NVL,
            node_gpu_count=1,
            vms=(
                coloc_vm,
                AiVmSpec(
                    vm_id="excl_b",
                    name="Excl B",
                    partition_mode=PartitionMode.EXCLUSIVE,
                    gpu_indices=(0,),
                    http_port=30002,
                    master_port=29502,
                    workload=wl,
                ),
            ),
        )

    with pytest.raises(ValidationError, match="tenancy conflict"):
        HypervisorStackConfig(
            stack_name="mix-mig",
            sku=CudaSKU.H100_NVL,
            node_gpu_count=1,
            vms=(
                coloc_vm,
                AiVmSpec(
                    vm_id="mig_b",
                    name="MIG B",
                    partition_mode=PartitionMode.MIG,
                    gpu_indices=(0,),
                    mig_profile="4g.47gb",
                    http_port=30002,
                    master_port=29502,
                    workload=wl,
                ),
            ),
        )

    with pytest.raises(ValidationError, match="tenancy conflict"):
        HypervisorStackConfig(
            stack_name="mix-mps",
            sku=CudaSKU.H100_NVL,
            node_gpu_count=1,
            vms=(
                coloc_vm,
                AiVmSpec(
                    vm_id="mps_b",
                    name="MPS B",
                    partition_mode=PartitionMode.MPS,
                    gpu_indices=(0,),
                    mps_active_thread_pct=50.0,
                    http_port=30002,
                    master_port=29502,
                    workload=wl,
                ),
            ),
        )


def test_g7_asymmetric_mps_sm_cap_and_updated_hopper_images(tmp_path: Path) -> None:
    # Verify Hopper & Blackwell default SGLang images updated from stale v0.4.9.post2-cu126
    for sku in (CudaSKU.H100_SXM, CudaSKU.H100_NVL, CudaSKU.H200_SXM, CudaSKU.B200_SXM, CudaSKU.B300_SXM):
        prof = get_hardware_profile(sku)
        assert prof.default_sglang_image == "lmsysorg/sglang:dev-cu13"

    # Asymmetric SM caps: 75% for flagship TP=2 + 30% for neighbor TP=1 -> 105% warns MPS_SM_OVERSUBSCRIBED
    cfg = HypervisorStackConfig(
        stack_name="g7-asym-sm",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        allow_mps_sm_oversubscription=True,
        vms=(
            AiVmSpec(
                vm_id="flagship_tp2",
                name="Flagship TP2",
                engine="vllm",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0, 1),
                http_port=30001,
                master_port=29501,
                tp_size=2,
                mem_fraction_static=0.55,
                mps_active_thread_pct=75.0,
                workload=_workload(model_id="flagship-95b", params_b=95.0),
            ),
            AiVmSpec(
                vm_id="neighbor_tp1",
                name="Neighbor TP1",
                engine="sglang",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0,),
                http_port=30002,
                master_port=29502,
                tp_size=1,
                mem_fraction_static=0.35,
                mps_active_thread_pct=30.0,
                workload=_workload(model_id="neighbor-30b", params_b=30.0),
            ),
        ),
    )
    plan = plan_stack(cfg)
    assert plan.feasible is True
    assert any(
        d.code == "MPS_SM_OVERSUBSCRIBED" and d.severity == Severity.WARN
        for d in plan.diagnostics
    )
    by_id = {v.vm_id: v for v in plan.vms}
    assert by_id["flagship_tp2"].env_vars["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "75"
    assert by_id["neighbor_tp1"].env_vars["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "30"

    out_dir = tmp_path / "asym"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")
    compose_doc: dict[str, Any] = yaml.safe_load((out_dir / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose_doc["services"]["flagship_tp2"]["environment"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "75"
    assert compose_doc["services"]["neighbor_tp1"]["environment"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "30"
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=75" in (out_dir / "launch_flagship_tp2.sh").read_text(encoding="utf-8")
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=30" in (out_dir / "launch_neighbor_tp1.sh").read_text(encoding="utf-8")

    # Strict allow_mps_sm_oversubscription=False turns 105% into ERROR
    strict_plan = plan_stack(cfg.model_copy(update={"allow_mps_sm_oversubscription": False}))
    assert strict_plan.feasible is False
    assert any(
        d.code == "MPS_SM_OVERSUBSCRIBED" and d.severity == Severity.ERROR
        for d in strict_plan.diagnostics
    )


def test_g7_colocated_3model_preset_plan_emit_and_mesh_export_contract(tmp_path: Path) -> None:
    assert COLOCATED_PRESET.is_file()
    cfg = load_stack_config(COLOCATED_PRESET)
    plan = plan_stack(cfg)
    assert plan.feasible is True, plan.diagnostics
    assert len(plan.vms) == 3

    by_id = {v.vm_id: v for v in plan.vms}
    assert by_id["nemochonk_95b"].engine == "vllm"
    assert by_id["nemochonk_95b"].startup_stage == 0
    assert "--enable-prefix-caching" in by_id["nemochonk_95b"].launch_command
    assert "--tensor-parallel-size" in by_id["nemochonk_95b"].launch_command
    assert "--gpu-memory-utilization" in by_id["nemochonk_95b"].launch_command
    assert "--max-model-len" in by_id["nemochonk_95b"].launch_command
    assert "--served-model-name" in by_id["nemochonk_95b"].launch_command

    assert by_id["qwen4_35b"].engine == "sglang"
    assert by_id["qwen4_35b"].startup_stage == 1
    assert "--ple-offload-embedding" in by_id["qwen4_35b"].launch_command
    assert "--enable-cache-report" in by_id["qwen4_35b"].launch_command
    assert "--reasoning-parser" in by_id["qwen4_35b"].launch_command

    assert by_id["muse_glimmer_30b"].engine == "sglang"
    assert by_id["muse_glimmer_30b"].startup_stage == 1
    assert "--enable-cache-report" in by_id["muse_glimmer_30b"].launch_command

    # Advises about SM contention since TP=2 + TP=1 share GPU without mps_active_thread_pct
    assert any(
        d.code == "STATIC_COLOCATED_SM_CONTENTION_ADVISORY" and d.severity == Severity.INFO
        for d in plan.diagnostics
    )

    # Emit artifacts & verify all scripts pass bash -n
    out_dir = tmp_path / "coloc_deploy"
    emitted = emit_stack_artifacts(cfg, plan, out_dir, fmt="all", allow_degraded=True)
    for path in emitted:
        if path.suffix == ".sh":
            assert os.stat(path).st_mode & stat.S_IXUSR
            assert subprocess.run(["bash", "-n", str(path)], check=False).returncode == 0

    # Export standalone MeshConfig with --fail-fast-on-saturated via CLI
    out_mesh = tmp_path / "coloc.mesh.yaml"
    res_mesh = runner.invoke(
        app,
        [
            "export-mesh",
            str(COLOCATED_PRESET),
            "--node-id",
            "brev-h100nvl-01",
            "--tailscale-ip",
            "100.64.10.2",
            "--cost-tier",
            "workhorse",
            "--fail-fast-on-saturated",
            "--output",
            str(out_mesh),
        ],
    )
    assert res_mesh.exit_code == 0, res_mesh.output
    mesh_doc: dict[str, Any] = yaml.safe_load(out_mesh.read_text(encoding="utf-8"))
    assert mesh_doc["routing"]["normalization"]["fail_fast_on_all_saturated"] is True
    assert mesh_doc["metadata"]["revision"] == f"v{__version__}-gate2"

    pools_by_model = {p["model_id"]: p for p in mesh_doc["pools"]}
    assert pools_by_model["nemochonk-95b"]["engine"] == "vllm"
    assert pools_by_model["nemochonk-95b"]["slices"][0]["telemetry_adapter"] == "vllm_prometheus"
    assert pools_by_model["nemochonk-95b"]["slices"][0]["hardware_slice"]["kind"] == "nvidia_static_colocated"
    assert pools_by_model["qwen4-35b"]["engine"] == "sglang"
    assert pools_by_model["qwen4-35b"]["slices"][0]["telemetry_adapter"] == "sglang_prometheus"
    assert pools_by_model["qwen4-35b"]["slices"][0]["hardware_slice"]["kind"] == "nvidia_static_colocated"
    assert pools_by_model["muse-glimmer-30b"]["engine"] == "sglang"
    assert pools_by_model["muse-glimmer-30b"]["slices"][0]["telemetry_adapter"] == "sglang_prometheus"

    # Export --fragment and validate against contracts/magic-box-node.v1.schema.json!
    res_frag = runner.invoke(
        app,
        ["export-mesh", str(COLOCATED_PRESET), "--fragment", "--node-id", "brev-h100nvl-01"],
    )
    assert res_frag.exit_code == 0, res_frag.output
    frag: dict[str, Any] = yaml.safe_load(res_frag.stdout)
    contract: dict[str, Any] = json.loads(CONTRACT_SCHEMA_PATH.read_text(encoding="utf-8"))
    defs = contract["$defs"]

    assert frag["schema_version"] == "magic-box-node/v1"
    assert set(frag.keys()) == set(defs["NodeFragment"]["required"])
    for node in frag["nodes"]:
        assert set(defs["NodeConfig"]["required"]).issubset(node.keys())
        assert node["vendor"] in defs["Vendor"]["enum"]
        assert node["hypervisor"]["kind"] in defs["HypervisorKind"]["enum"]
        assert node["cost"]["cost_tier"] in defs["CostTier"]["enum"]
    for pool in frag["pools"]:
        assert set(defs["PoolConfig"]["required"]).issubset(pool.keys())
        assert pool["engine"] in defs["PoolConfig"]["properties"]["engine"]["enum"]
        assert pool["weight_dtype"] in defs["QuantFormat"]["enum"]
        assert pool["patch_mode"] in defs["PatchMode"]["enum"]
        for sl in pool["slices"]:
            assert set(defs["SliceConfig"]["required"]).issubset(sl.keys())
            assert sl["telemetry_adapter"] in defs["TelemetryAdapter"]["enum"]
            assert sl["hardware_slice"]["kind"] in defs["HardwareSliceKind"]["enum"]
            assert sl["hbm_budget_gib"] > 0
    for model in frag["models"]:
        assert set(defs["ModelConfig"]["required"]).issubset(model.keys())
        for proto in model["api_protocols"]:
            assert proto in defs["APIProtocol"]["enum"]

    # Default (without --fail-fast-on-saturated) sets fail_fast_on_all_saturated=False
    default_doc = build_mesh_export_document(cfg, plan, node_id="brev-h100nvl-01")
    assert default_doc["routing"]["normalization"]["fail_fast_on_all_saturated"] is False


# ---------------------------------------------------------------------------
# G8: OSS Safe-by-Default Hygiene (127.0.0.1, Local Media Disabled, SECURITY.md)
# ---------------------------------------------------------------------------


def test_g8_safe_by_default_bind_host_local_media_and_security_md(tmp_path: Path) -> None:
    cfg = HypervisorStackConfig(
        stack_name="g8-safe-defaults",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        vms=(
            AiVmSpec(
                vm_id="sglang_safe",
                name="SGLang Safe",
                engine="sglang",
                gpu_indices=(0,),
                http_port=30001,
                master_port=29501,
                workload=_workload(model_id="sglang-safe", params_b=14.0, dtype=QuantFormat.FP8_E4M3),
            ),
            AiVmSpec(
                vm_id="vllm_safe",
                name="vLLM Safe",
                engine="vllm",
                gpu_indices=(1,),
                http_port=30002,
                master_port=29502,
                workload=_workload(model_id="vllm-safe", params_b=14.0, dtype=QuantFormat.FP8_E4M3),
            ),
        ),
    )
    plan = plan_stack(cfg)
    assert plan.feasible is True

    sglang_vm, vllm_vm = plan.vms
    # Bind host strictly 127.0.0.1 by default (never 0.0.0.0)
    assert sglang_vm.launch_command[sglang_vm.launch_command.index("--host") + 1] == "127.0.0.1"
    assert vllm_vm.launch_command[vllm_vm.launch_command.index("--host") + 1] == "127.0.0.1"
    assert "0.0.0.0" not in sglang_vm.launch_command
    assert "0.0.0.0" not in vllm_vm.launch_command

    # Local media disabled by default
    assert sglang_vm.env_vars["SGLANG_ALLOW_LOCAL_MEDIA_FILES"] == "0"
    assert "--allowed-local-media-path" not in vllm_vm.launch_command

    # Emitted compose & launch scripts never bind 0.0.0.0 by default
    out_dir = tmp_path / "g8_deploy"
    emit_stack_artifacts(cfg, plan, out_dir, fmt="all")
    compose_raw = (out_dir / "docker-compose.yml").read_text(encoding="utf-8")
    assert "0.0.0.0" not in compose_raw
    assert "${CUDA_BOX_BIND_HOST:-127.0.0.1}:30001:30001" in compose_raw
    assert "${CUDA_BOX_BIND_HOST:-127.0.0.1}:30002:30002" in compose_raw

    sglang_launch = (out_dir / "launch_sglang_safe.sh").read_text(encoding="utf-8")
    assert "SGLANG_ALLOW_LOCAL_MEDIA_FILES=0" in sglang_launch
    assert "0.0.0.0" not in sglang_launch

    vllm_launch = (out_dir / "launch_vllm_safe.sh").read_text(encoding="utf-8")
    assert "--allowed-local-media-path" not in vllm_launch
    assert "0.0.0.0" not in vllm_launch

    # Enabling allow_local_media_files=True triggers explicit WARN; vLLM only passes path if allowlisted
    opt_in_cfg = HypervisorStackConfig(
        stack_name="g8-media-opt-in",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        vms=(
            AiVmSpec(
                vm_id="vllm_no_path",
                name="vLLM Media Without Path",
                engine="vllm",
                gpu_indices=(0,),
                http_port=30003,
                master_port=29503,
                allow_local_media_files=True,
                workload=_workload(model_id="vllm-nopath", params_b=8.0, dtype=QuantFormat.FP8_E4M3),
            ),
            AiVmSpec(
                vm_id="vllm_with_path",
                name="vLLM Media With Allowlist",
                engine="vllm",
                gpu_indices=(1,),
                http_port=30004,
                master_port=29504,
                allow_local_media_files=True,
                allowed_local_media_path="/srv/media_ro",
                workload=_workload(model_id="vllm-path", params_b=8.0, dtype=QuantFormat.FP8_E4M3),
            ),
        ),
    )
    opt_in_plan = plan_stack(opt_in_cfg)
    assert opt_in_plan.feasible is True
    warn_diags = [d for d in opt_in_plan.diagnostics if d.code == "LOCAL_MEDIA_FILES_ENABLED"]
    assert len(warn_diags) == 2
    assert "--allowed-local-media-path" not in opt_in_plan.vms[0].launch_command
    vllm_path_cmd = opt_in_plan.vms[1].launch_command
    assert vllm_path_cmd[vllm_path_cmd.index("--allowed-local-media-path") + 1] == "/srv/media_ro"

    # SECURITY.md exists and documents trust boundary, 127.0.0.1, local media default, and disclosure
    security_md = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "127.0.0.1" in security_md
    assert "allow_local_media_files" in security_md
    assert "vantbhp@gmail.com" in security_md
    assert "magic-box-mesh" in security_md


def test_g6_shell_mock_ordered_startup_waits_for_tp2_health_before_tp1(tmp_path: Path) -> None:
    """Execute 00_setup_hypervisor.sh --start-vms with mock curl/nvidia-smi to prove stage ordering."""
    cfg = load_stack_config(COLOCATED_PRESET).model_copy(
        update={
            "jit_cache_root": str(tmp_path / "jit"),
            "mps_pipe_root": str(tmp_path / "mps"),
        }
    )
    plan = plan_stack(cfg)
    deploy_dir = tmp_path / "deploy"
    emit_stack_artifacts(cfg, plan, deploy_dir, fmt="all")

    events_log = tmp_path / "boot_events.log"
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()

    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text(
        """#!/usr/bin/env bash
if [[ "$*" == *"--query-gpu=mig.mode.current,mig.mode.pending"* ]]; then
  echo "Disabled, Disabled"
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_smi.chmod(0o755)

    fake_sysctl = fake_bin / "sysctl"
    fake_sysctl.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_sysctl.chmod(0o755)

    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        f"""#!/usr/bin/env bash
printf 'health_ok %s\\n' "${{@: -1}}" >> {str(events_log)!r}
exit 0
""",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)

    # Replace launch scripts with lightweight event loggers to record exact invocation order
    for vm_res in plan.vms:
        stub = deploy_dir / f"launch_{vm_res.vm_id}.sh"
        stub.write_text(
            f"#!/usr/bin/env bash\nprintf 'launch %s\\n' {vm_res.vm_id!r} >> {str(events_log)!r}\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

    res = subprocess.run(
        ["bash", str(deploy_dir / "00_setup_hypervisor.sh"), "--start-vms"],
        env={
            "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(tmp_path),
            "CUDA_BOX_SKIP_MIG_APPLY": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    events = events_log.read_text(encoding="utf-8").splitlines()
    # Stage 0 TP=2 /health check MUST complete strictly before any Stage 1 TP=1 VM launches!
    idx_tp2_health = events.index("health_ok http://127.0.0.1:30001/health")
    idx_qwen_launch = events.index("launch qwen4_35b")
    idx_muse_launch = events.index("launch muse_glimmer_30b")
    assert idx_tp2_health < idx_qwen_launch
    assert idx_tp2_health < idx_muse_launch


def test_g6_g7_auto_budget_static_colocated_and_vllm_reasoning_parser() -> None:
    # Auto-budgeting when neither mem_fraction_static nor hbm_budget_gib is specified.
    cfg = HypervisorStackConfig(
        stack_name="g6-auto-coloc",
        sku=CudaSKU.H100_NVL,
        node_gpu_count=2,
        vms=(
            AiVmSpec(
                vm_id="flagship_vllm",
                name="Flagship vLLM",
                engine="vllm",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0, 1),
                http_port=30001,
                master_port=29501,
                tp_size=2,
                reasoning_parser="deepseek_r1",
                extra_args=["--trust-remote-code"],
                workload=_workload(model_id="flagship-vllm", params_b=70.0, dtype=QuantFormat.NVFP4),
            ),
            AiVmSpec(
                vm_id="helper_sglang",
                name="Helper SGLang",
                engine="sglang",
                partition_mode=PartitionMode.STATIC_COLOCATED,
                gpu_indices=(0,),
                http_port=30002,
                master_port=29502,
                tp_size=1,
                ple_offload_backend="cpu",
                workload=_workload(model_id="helper-sglang", params_b=20.0, dtype=QuantFormat.NVFP4),
            ),
        ),
    )
    plan = plan_stack(cfg)
    assert plan.feasible is True, plan.diagnostics
    vllm_vm, sglang_vm = plan.vms
    assert vllm_vm.launch_command[vllm_vm.launch_command.index("--reasoning-parser") + 1] == "deepseek_r1"
    assert "--trust-remote-code" in vllm_vm.launch_command
    assert sglang_vm.launch_command[sglang_vm.launch_command.index("--ple-offload-backend") + 1] == "cpu"
    assert sglang_vm.prior_allocated_hbm_gib > 0.0
    assert sglang_vm.free_vram_at_launch_gib < 93.58
    assert (vllm_vm.hbm_budget_gib / 2.0) + sglang_vm.hbm_budget_gib <= round(0.94 * 93.58, 2) + 0.05

