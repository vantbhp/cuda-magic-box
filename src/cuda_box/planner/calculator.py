# SPDX-License-Identifier: Apache-2.0
"""Deterministic GPU Hypervisor planner, mixed-quant dispatcher, and HBM/KV calculator."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import yaml

from cuda_box.hardware.mig import MigSliceRequest, solve_mig_placement
from cuda_box.hardware.profiles import HardwareProfile, get_hardware_profile, resolve_sku
from cuda_box.planner.schema import (
    BYTES_PER_GIB,
    DEC_GB_TO_GIB,
    AiVmSpec,
    AttentionBackend,
    CudaSKU,
    Diagnostic,
    EngramPlacement,
    GemmBackend,
    GpuPhysicalPlan,
    HypervisorStackConfig,
    InterconnectFabric,
    IsolationMode,
    MemoryDomainPlan,
    MigPlacement,
    MoeBackend,
    PartitionMode,
    PlanResult,
    QuantFormat,
    ResolvedBackends,
    Severity,
    SmArch,
    VmPlanResult,
    VmStatus,
)

QUANT_BYTES_PER_PARAM: dict[QuantFormat, float] = {
    QuantFormat.NVFP4: 0.5625,
    QuantFormat.MXFP4: 0.53125,
    QuantFormat.FP8_E4M3: 1.04,
    QuantFormat.AWQ_INT4: 0.5625,
    QuantFormat.BF16: 2.00,
}

ENGRAM_BYTES_PER_PARAM: dict[QuantFormat, float] = {
    QuantFormat.BF16: 2.00,
    QuantFormat.FP8_E4M3: 1.00,
    QuantFormat.NVFP4: 0.5625,
    QuantFormat.MXFP4: 0.53125,
    QuantFormat.AWQ_INT4: 0.5625,
}

_MIG_SLICE_RESERVE_GIB: float = 0.25
_MPS_DAEMON_OVERHEAD_GIB: float = 0.60
_MPS_ON_MIG_SHARED_OVERHEAD_GIB: float = _MPS_DAEMON_OVERHEAD_GIB + _MIG_SLICE_RESERVE_GIB
_ENV_VAR_SANITIZE_RE = re.compile(r"[^A-Za-z0-9]+")

# Canonical upstream SGLang ServerArgs CLI token mappings.
_SGLANG_MOE_RUNNER_CLI_MAP: dict[MoeBackend, str] = {
    MoeBackend.DEEPGEMM: "deep_gemm",
    MoeBackend.FLASHINFER_CUTLASS: "flashinfer_cutlass",
    MoeBackend.FLASHINFER_TRTLLM: "flashinfer_trtllm",
    MoeBackend.TRITON: "triton",
    # Upstream SGLang --moe-runner-backend has no 'marlin' choice; W4A16 MoE uses triton/moe_wna16.
    MoeBackend.MARLIN: "triton",
}

_SGLANG_FP8_GEMM_CLI_MAP: dict[GemmBackend, str] = {
    GemmBackend.DEEPGEMM: "deep_gemm",
    GemmBackend.FLASHINFER_TRTLLM: "flashinfer_trtllm",
    GemmBackend.FLASHINFER_CUTLASS: "cutlass",
    GemmBackend.TRITON: "triton",
    GemmBackend.CUBLASLT: "auto",
}

_SGLANG_FP4_GEMM_CLI_MAP: dict[GemmBackend, str] = {
    GemmBackend.FLASHINFER_CUTLASS: "flashinfer_cutlass",
    GemmBackend.FLASHINFER_TRTLLM: "flashinfer_trtllm",
    GemmBackend.TRITON: "auto",
}


def mig_slice_env_var(gpu_index: int, slice_id: str) -> str:
    """Return canonical .env.cuda_box variable name for a MIG slice UUID."""
    sanitized = _ENV_VAR_SANITIZE_RE.sub("_", slice_id).strip("_").upper()
    if not sanitized:
        sanitized = "SLICE"
    return f"MIG_GPU{gpu_index}_{sanitized}"


def load_stack_config(path: Path | str) -> HypervisorStackConfig:
    """Load and strictly validate a HypervisorStackConfig YAML file."""
    file_path = Path(path)
    raw_text = file_path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at top level in {file_path}, got {type(loaded).__name__}.")
    return HypervisorStackConfig.model_validate(loaded)


def resolve_vm_backends(vm: AiVmSpec, profile: HardwareProfile) -> ResolvedBackends:
    """Resolve concrete SGLang/vLLM attention, GEMM, and MoE kernels for a VM on a target SM arch."""
    weight_dtype = vm.workload.weight_dtype
    is_mla = vm.workload.is_mla
    is_moe = vm.workload.num_experts is not None
    is_hopper = profile.sm_arch == SmArch.SM_90A

    quant_flag: str | None
    is_degraded = False
    rationale: str | None = None

    if weight_dtype in (QuantFormat.NVFP4, QuantFormat.MXFP4):
        if is_hopper:
            # Hopper sm_90a lacks native tcgen05 FP4 Tensor Cores. Do NOT force
            # --quantization moe_wna16 or awq_marlin, which break ModelOpt MIXED_PRECISION
            # NVFP4 checkpoints on sm_90a; omit --quantization so the engine auto-selects
            # ModelOpt NVFP4 Marlin kernels from checkpoint config.json.
            default_attn = AttentionBackend.FA3
            default_gemm = GemmBackend.MARLIN
            default_moe: MoeBackend | None = MoeBackend.TRITON if is_moe else None
            quant_flag = None
            is_degraded = True
            rationale = (
                f"Hopper {profile.sm_arch.value} lacks native FP4 Tensor Cores; leaving "
                f"quantization_flag=None allows {vm.engine} to auto-select ModelOpt NVFP4 Marlin "
                "from checkpoint config.json without forcing moe_wna16 or awq_marlin."
            )
        else:
            default_attn = AttentionBackend.TRTLLM_MLA if is_mla else AttentionBackend.FLASHINFER
            default_gemm = GemmBackend.FLASHINFER_CUTLASS
            default_moe = MoeBackend.FLASHINFER_CUTLASS if is_moe else None
            quant_flag = "modelopt_fp4" if weight_dtype == QuantFormat.NVFP4 else "mxfp4"
    elif weight_dtype == QuantFormat.FP8_E4M3:
        if is_hopper:
            default_attn = AttentionBackend.FA3
        else:
            default_attn = AttentionBackend.TRTLLM_MLA if is_mla else AttentionBackend.FLASHINFER
        default_gemm = GemmBackend.DEEPGEMM
        default_moe = MoeBackend.DEEPGEMM if is_moe else None
        quant_flag = "fp8"
    elif weight_dtype == QuantFormat.AWQ_INT4:
        default_attn = AttentionBackend.FA3 if is_hopper else AttentionBackend.FLASHINFER
        default_gemm = GemmBackend.MARLIN
        default_moe = MoeBackend.TRITON if is_moe else None
        quant_flag = "awq_marlin"
    else:  # QuantFormat.BF16
        default_attn = AttentionBackend.FA3 if is_hopper else AttentionBackend.FLASHINFER
        default_gemm = GemmBackend.CUBLASLT
        default_moe = MoeBackend.FLASHINFER_CUTLASS if is_moe else None
        quant_flag = None

    resolved_attn = (
        default_attn if vm.attention_backend == AttentionBackend.AUTO else vm.attention_backend
    )
    resolved_gemm = (
        default_gemm if vm.gemm_backend == GemmBackend.AUTO else vm.gemm_backend
    )
    resolved_moe = (
        default_moe if vm.moe_runner_backend == MoeBackend.AUTO else vm.moe_runner_backend
    )
    uses_deepgemm_jit = (
        resolved_gemm == GemmBackend.DEEPGEMM or resolved_moe == MoeBackend.DEEPGEMM
    )

    return ResolvedBackends(
        attention_backend=resolved_attn,
        gemm_backend=resolved_gemm,
        moe_runner_backend=resolved_moe,
        quantization_flag=quant_flag,
        uses_deepgemm_jit=uses_deepgemm_jit,
        is_degraded_compute=is_degraded,
        rationale=rationale,
    )


def _compute_weights_gib(vm: AiVmSpec) -> tuple[float, float, float]:
    """Return (backbone_weights_gib, engram_hbm_gib, engram_host_ram_gib)."""
    wl = vm.workload
    engram_full_gib = 0.0
    engram_hbm_gib = 0.0
    engram_host_ram_gib = 0.0

    if wl.engram is not None:
        engram_bpp = ENGRAM_BYTES_PER_PARAM[wl.engram.dtype]
        engram_full_gib = wl.engram.params_b * engram_bpp * DEC_GB_TO_GIB
        if wl.engram.placement == EngramPlacement.HBM_FULL:
            engram_hbm_gib = engram_full_gib
            engram_host_ram_gib = 0.0
        elif wl.engram.placement == EngramPlacement.HYBRID_HBM_CACHE:
            engram_hbm_gib = min(engram_full_gib, wl.engram.hbm_cache_gib)
            engram_host_ram_gib = engram_full_gib
        else:  # HOST_OFFLOAD
            engram_hbm_gib = 0.0
            engram_host_ram_gib = engram_full_gib

    if wl.checkpoint_size_gb_override is not None:
        ckpt_gib = wl.checkpoint_size_gb_override * DEC_GB_TO_GIB
        if wl.engram is not None and wl.engram.included_in_checkpoint_override:
            backbone_gib = max(0.0, ckpt_gib - engram_full_gib)
        else:
            backbone_gib = ckpt_gib
    else:
        bpp = (
            wl.effective_bytes_per_param_override
            if wl.effective_bytes_per_param_override is not None
            else QUANT_BYTES_PER_PARAM[wl.weight_dtype]
        )
        backbone_gib = wl.backbone_params_b * bpp * DEC_GB_TO_GIB

    return (
        round(backbone_gib, 2),
        round(engram_hbm_gib, 2),
        round(engram_host_ram_gib, 2),
    )


def _compute_private_overhead_gib(vm: AiVmSpec, total_weights_hbm_gib: float) -> float:
    """Compute mode-aware private per-VM runtime + CUDA graph + activation workspace (GiB)."""
    num_gpus = len(vm.gpu_indices)
    per_gpu_weights = total_weights_hbm_gib / float(num_gpus)

    if vm.runtime_overhead_gib_per_gpu is not None:
        runtime_per_gpu = vm.runtime_overhead_gib_per_gpu
    elif vm.partition_mode in (PartitionMode.EXCLUSIVE, PartitionMode.STATIC_COLOCATED):
        runtime_per_gpu = 1.50 + (1.00 if vm.tp_size > 1 else 0.0)
    elif vm.partition_mode == PartitionMode.MIG:
        runtime_per_gpu = 1.00
    else:  # MPS or MPS_ON_MIG
        runtime_per_gpu = 0.45

    if vm.cuda_graph_workspace_gib_per_gpu is not None:
        cuda_graph_per_gpu = vm.cuda_graph_workspace_gib_per_gpu
    elif vm.disable_cuda_graph:
        cuda_graph_per_gpu = 0.0
    else:
        slope = 0.012 if per_gpu_weights < 15.0 else 0.045
        cuda_graph_per_gpu = round(min(8.0, 0.25 + slope * float(vm.cuda_graph_max_bs)), 2)

    if vm.activation_workspace_gib_per_gpu is not None:
        activation_per_gpu = vm.activation_workspace_gib_per_gpu
    else:
        activation_per_gpu = round(min(4.0, max(0.40, 0.04 * per_gpu_weights)), 2)

    return round(float(num_gpus) * (runtime_per_gpu + cuda_graph_per_gpu + activation_per_gpu), 2)


def compute_vm_private_overhead_gib(vm: AiVmSpec) -> float:
    """Compute mode-aware private per-VM runtime/graph/activation overhead (GiB) from a VM spec."""
    backbone_gib, engram_hbm_gib, _ = _compute_weights_gib(vm)
    return _compute_private_overhead_gib(vm, round(backbone_gib + engram_hbm_gib, 2))


def _build_static_colocated_domains(
    vms: tuple[AiVmSpec, ...],
) -> tuple[dict[str, str], dict[str, tuple[int, ...]]]:
    """Group STATIC_COLOCATED VMs sharing physical GPU indices into connected memory domains."""
    colocated_vms = [v for v in vms if v.partition_mode == PartitionMode.STATIC_COLOCATED]
    if not colocated_vms:
        return {}, {}

    gpu_to_vms: dict[int, list[str]] = defaultdict(list)
    vm_by_id: dict[str, AiVmSpec] = {}
    for v in colocated_vms:
        vm_by_id[v.vm_id] = v
        for g in v.gpu_indices:
            gpu_to_vms[g].append(v.vm_id)

    visited: set[str] = set()
    vm_domain_id: dict[str, str] = {}
    domain_gpus: dict[str, tuple[int, ...]] = {}

    for v in colocated_vms:
        if v.vm_id in visited:
            continue
        queue: list[str] = [v.vm_id]
        comp_vms: list[str] = []
        comp_gpu_set: set[int] = set()
        while queue:
            cur_id = queue.pop(0)
            if cur_id in visited:
                continue
            visited.add(cur_id)
            comp_vms.append(cur_id)
            cur_vm = vm_by_id[cur_id]
            for g in cur_vm.gpu_indices:
                comp_gpu_set.add(g)
                for neighbor_id in gpu_to_vms[g]:
                    if neighbor_id not in visited:
                        queue.append(neighbor_id)
        sorted_gpus = tuple(sorted(comp_gpu_set))
        if len(sorted_gpus) == 1:
            d_id = f"static-colocated-gpu{sorted_gpus[0]}"
        else:
            d_id = "static-colocated-gpus" + "-".join(str(g) for g in sorted_gpus)
        domain_gpus[d_id] = sorted_gpus
        for comp_vm_id in comp_vms:
            vm_domain_id[comp_vm_id] = d_id

    return vm_domain_id, domain_gpus


def _compute_boot_schedule(
    vms: tuple[AiVmSpec, ...],
) -> tuple[dict[str, int], dict[str, int], dict[str, tuple[str, ...]]]:
    """Assign deterministic boot_order, startup_stage, and shared-GPU dependencies.

    All multi-GPU (tp_size > 1 / len(gpu_indices) > 1) STATIC_COLOCATED VMs receive earlier
    startup_stage and boot_order than single-GPU (tp_size == 1) VMs sharing any physical GPU
    so TP > 1 engines initialize and pass /health before TP = 1 co-tenants allocate VRAM.
    """
    orig_index = {vm.vm_id: idx for idx, vm in enumerate(vms)}
    prioritized = sorted(
        vms,
        key=lambda v: (-len(v.gpu_indices), -v.tp_size, orig_index[v.vm_id]),
    )

    stage_by_vm: dict[str, int] = {}
    deps_by_vm: dict[str, tuple[str, ...]] = {}
    colocated_placed_on_gpu: dict[int, list[str]] = defaultdict(list)

    for vm in prioritized:
        if vm.partition_mode == PartitionMode.STATIC_COLOCATED:
            shared_prev: list[str] = []
            seen_prev: set[str] = set()
            for g in vm.gpu_indices:
                for prev_id in colocated_placed_on_gpu[g]:
                    if prev_id not in seen_prev:
                        seen_prev.add(prev_id)
                        shared_prev.append(prev_id)
            stage = (
                1 + max(stage_by_vm[prev_id] for prev_id in shared_prev)
                if shared_prev
                else 0
            )
            stage_by_vm[vm.vm_id] = stage
            deps_by_vm[vm.vm_id] = tuple(shared_prev)
            for g in vm.gpu_indices:
                colocated_placed_on_gpu[g].append(vm.vm_id)
        else:
            stage_by_vm[vm.vm_id] = 0
            deps_by_vm[vm.vm_id] = ()

    boot_sorted = sorted(
        vms,
        key=lambda v: (
            stage_by_vm[v.vm_id],
            -len(v.gpu_indices),
            -v.tp_size,
            orig_index[v.vm_id],
        ),
    )
    boot_order_by_vm = {vm.vm_id: order for order, vm in enumerate(boot_sorted)}
    # Sort dependency tuples in deterministic boot order.
    ordered_deps = {
        vm_id: tuple(sorted(deps, key=lambda dep_id: boot_order_by_vm[dep_id]))
        for vm_id, deps in deps_by_vm.items()
    }
    return boot_order_by_vm, stage_by_vm, ordered_deps


def _domain_id_for_vm(
    vm: AiVmSpec,
    static_colocated_domains: dict[str, str] | None = None,
) -> str:
    """Return deterministic, path-safe memory domain identifier for a VM."""
    if vm.partition_mode == PartitionMode.EXCLUSIVE:
        return f"exclusive-{vm.vm_id}"
    if vm.partition_mode == PartitionMode.STATIC_COLOCATED:
        if static_colocated_domains and vm.vm_id in static_colocated_domains:
            return static_colocated_domains[vm.vm_id]
        sorted_gpus = sorted(vm.gpu_indices)
        if len(sorted_gpus) == 1:
            return f"static-colocated-gpu{sorted_gpus[0]}"
        return "static-colocated-gpus" + "-".join(str(g) for g in sorted_gpus)
    gpu = vm.gpu_indices[0]
    if vm.partition_mode == PartitionMode.MPS:
        return f"mps-gpu{gpu}"
    slice_id = vm.mig_slice_id or vm.vm_id
    if vm.partition_mode == PartitionMode.MIG:
        return f"mig-gpu{gpu}-{slice_id}"
    return f"mps-mig-gpu{gpu}-{slice_id}"


def _build_env_vars(
    *,
    config: HypervisorStackConfig,
    profile: HardwareProfile,
    vm: AiVmSpec,
    backends: ResolvedBackends,
    domain_id: str,
    pinned_limit_gib: float | None,
    interconnect_is_pcie_bottlenecked: bool,
) -> dict[str, str]:
    """Build isolated SM-keyed JIT cache, CUDA visibility, safety, and MPS environment variables."""
    jit_base = f"{config.jit_cache_root.rstrip('/')}/{profile.sm_arch.value}/{vm.vm_id}"
    env: dict[str, str] = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "FLASHINFER_WORKSPACE_BASE": f"{jit_base}/flashinfer",
        "DG_JIT_CACHE_DIR": f"{jit_base}/deepgemm",
        "TRITON_CACHE_DIR": f"{jit_base}/triton",
        "CUDA_CACHE_PATH": f"{jit_base}/nv_compute_cache",
        "CUDA_BOX_USE_PATCH": "1" if vm.use_patch else "0",
    }
    if vm.engine == "sglang":
        env["SGLANG_ENABLE_JIT_DEEPGEMM"] = "1" if backends.uses_deepgemm_jit else "0"
        env["SGLANG_ALLOW_LOCAL_MEDIA_FILES"] = "1" if vm.allow_local_media_files else "0"

    if config.isolation_mode == IsolationMode.HARD:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(len(vm.gpu_indices)))
    elif vm.partition_mode == PartitionMode.MPS:
        # Host MPS daemon is launched with CUDA_VISIBLE_DEVICES=<gpu_index>, remapping it to ordinal 0.
        env["CUDA_VISIBLE_DEVICES"] = "0"
    elif vm.partition_mode == PartitionMode.MPS_ON_MIG:
        # Host MPS-on-MIG daemon is launched with CUDA_VISIBLE_DEVICES=<MIG_UUID>, remapping it to ordinal 0.
        env["CUDA_VISIBLE_DEVICES"] = "0"
    elif vm.partition_mode == PartitionMode.MIG:
        slice_id = vm.mig_slice_id or vm.vm_id
        env["CUDA_VISIBLE_DEVICES"] = f"${{{mig_slice_env_var(vm.gpu_indices[0], slice_id)}}}"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in vm.gpu_indices)

    if vm.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG):
        mps_pipe_dir = f"{config.mps_pipe_root.rstrip('/')}/{domain_id}"
        env["CUDA_MPS_PIPE_DIRECTORY"] = mps_pipe_dir
        env["CUDA_MPS_LOG_DIRECTORY"] = f"{mps_pipe_dir}/log"
        assert vm.mps_active_thread_pct is not None
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = f"{vm.mps_active_thread_pct:g}"
        assert pinned_limit_gib is not None
        limit_mib = max(1, int(pinned_limit_gib * 1024.0))
        env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={limit_mib}M"
    elif vm.partition_mode == PartitionMode.STATIC_COLOCATED and vm.mps_active_thread_pct is not None:
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = f"{vm.mps_active_thread_pct:g}"

    if vm.partition_mode in (PartitionMode.EXCLUSIVE, PartitionMode.STATIC_COLOCATED) and vm.tp_size > 1:
        if interconnect_is_pcie_bottlenecked:
            env["NCCL_P2P_LEVEL"] = "SYS"
        else:
            env["NCCL_P2P_DISABLE"] = "0"

    return env


def _build_launch_command(
    *,
    vm: AiVmSpec,
    backends: ResolvedBackends,
    mem_fraction_static: float,
) -> tuple[str, ...]:
    """Build deterministic SGLang or vLLM launch command arguments for an AI VM."""
    if vm.engine == "vllm":
        cmd: list[str] = [
            "python3",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            vm.workload.hf_repo,
            "--served-model-name",
            vm.workload.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(vm.http_port),
            "--tensor-parallel-size",
            str(vm.tp_size),
            "--gpu-memory-utilization",
            f"{mem_fraction_static:.3f}",
            "--max-model-len",
            str(vm.workload.target_context_tokens),
            "--enable-prefix-caching",
        ]
        if vm.workload.weight_dtype == QuantFormat.AWQ_INT4:
            cmd.extend(["--quantization", "awq_marlin"])
        if vm.disable_cuda_graph:
            cmd.append("--enforce-eager")
        if vm.reasoning_parser is not None:
            cmd.extend(["--reasoning-parser", vm.reasoning_parser])
        if vm.allow_local_media_files and vm.allowed_local_media_path is not None:
            cmd.extend(["--allowed-local-media-path", vm.allowed_local_media_path])
        if vm.extra_args:
            cmd.extend(vm.extra_args)
        return tuple(cmd)

    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        vm.workload.hf_repo,
        "--served-model-name",
        vm.workload.model_id,
        "--enable-metrics",
    ]
    if vm.enable_cache_report:
        cmd.append("--enable-cache-report")
    cmd.extend(
        [
            "--host",
            "127.0.0.1",
            "--port",
            str(vm.http_port),
            "--dist-init-addr",
            f"127.0.0.1:{vm.master_port}",
            "--tp-size",
            str(vm.tp_size),
        ]
    )
    if vm.ep_size > 1:
        cmd.extend(["--ep-size", str(vm.ep_size)])
    if vm.enable_dp_attention:
        cmd.append("--enable-dp-attention")
        if vm.tp_size > 1:
            cmd.extend(["--dp-size", str(vm.tp_size)])

    cmd.extend(["--attention-backend", backends.attention_backend.value])
    if backends.quantization_flag is not None:
        cmd.extend(["--quantization", backends.quantization_flag])
    if vm.workload.weight_dtype == QuantFormat.FP8_E4M3:
        fp8_gemm_cli = _SGLANG_FP8_GEMM_CLI_MAP.get(backends.gemm_backend)
        if fp8_gemm_cli is not None:
            cmd.extend(["--fp8-gemm-backend", fp8_gemm_cli])
    elif (
        vm.workload.weight_dtype in (QuantFormat.NVFP4, QuantFormat.MXFP4)
        and not backends.is_degraded_compute
    ):
        fp4_gemm_cli = _SGLANG_FP4_GEMM_CLI_MAP.get(backends.gemm_backend)
        if fp4_gemm_cli is not None:
            cmd.extend(["--fp4-gemm-backend", fp4_gemm_cli])
    if backends.moe_runner_backend is not None:
        moe_cli = _SGLANG_MOE_RUNNER_CLI_MAP.get(
            backends.moe_runner_backend, backends.moe_runner_backend.value
        )
        cmd.extend(["--moe-runner-backend", moe_cli])

    cmd.extend(
        [
            "--page-size",
            str(vm.page_size),
            "--mem-fraction-static",
            f"{mem_fraction_static:.3f}",
            "--context-length",
            str(vm.workload.target_context_tokens),
        ]
    )
    if vm.disable_cuda_graph:
        cmd.append("--disable-cuda-graph")
    else:
        cmd.extend(["--cuda-graph-max-bs-decode", str(vm.cuda_graph_max_bs)])

    if vm.ple_offload_backend != "none":
        cmd.extend(["--ple-offload-embedding", "--ple-offload-backend", vm.ple_offload_backend])
    if vm.reasoning_parser is not None:
        cmd.extend(["--reasoning-parser", vm.reasoning_parser])
    if vm.extra_args:
        cmd.extend(vm.extra_args)

    return tuple(cmd)


def plan_stack(
    config: HypervisorStackConfig,
    sku_override: CudaSKU | str | None = None,
) -> PlanResult:
    """Compute the complete deterministic GPU Hypervisor plan for a stack configuration."""
    effective_sku = resolve_sku(sku_override) if sku_override is not None else config.sku
    profile = get_hardware_profile(effective_sku)
    cuda_image = config.cuda_image or profile.default_sglang_image

    all_diagnostics: list[Diagnostic] = []
    vm_diagnostics: dict[str, list[Diagnostic]] = {vm.vm_id: [] for vm in config.vms}

    def _record_diag(diag: Diagnostic) -> None:
        all_diagnostics.append(diag)
        if diag.vm_id is not None and diag.vm_id in vm_diagnostics:
            vm_diagnostics[diag.vm_id].append(diag)

    # 0. Compute deterministic boot order (TP > 1 before TP = 1 on shared GPUs) & co-located domains.
    boot_order_by_vm, startup_stage_by_vm, depends_on_by_vm = _compute_boot_schedule(config.vms)
    static_colocated_vm_domains, static_colocated_domain_gpus = _build_static_colocated_domains(
        config.vms
    )

    # 1. Group VMs by physical GPU and solve exact 8-slot MIG hardware placement per MIG_HOST GPU.
    gpu_vms: dict[int, list[AiVmSpec]] = defaultdict(list)
    for vm in config.vms:
        for gpu in vm.gpu_indices:
            gpu_vms[gpu].append(vm)

    mig_placements_by_key: dict[tuple[int, str], MigPlacement] = {}
    gpu_plans: list[GpuPhysicalPlan] = []

    for gpu in range(config.node_gpu_count):
        assigned = gpu_vms.get(gpu, [])
        if not assigned:
            gpu_plans.append(
                GpuPhysicalPlan(
                    gpu_index=gpu,
                    tenancy_class="IDLE",
                    mig_enabled=False,
                )
            )
            continue

        first_mode = assigned[0].partition_mode
        if first_mode == PartitionMode.EXCLUSIVE:
            gpu_plans.append(
                GpuPhysicalPlan(
                    gpu_index=gpu,
                    tenancy_class="EXCLUSIVE",
                    mig_enabled=False,
                    assigned_vm_ids=tuple(v.vm_id for v in assigned),
                )
            )
            continue

        if first_mode == PartitionMode.STATIC_COLOCATED:
            ordered_assigned = sorted(assigned, key=lambda v: boot_order_by_vm[v.vm_id])
            gpu_plans.append(
                GpuPhysicalPlan(
                    gpu_index=gpu,
                    tenancy_class="STATIC_COLOCATED",
                    mig_enabled=False,
                    assigned_vm_ids=tuple(v.vm_id for v in ordered_assigned),
                )
            )
            continue

        if first_mode == PartitionMode.MPS:
            mps_domain_id = f"mps-gpu{gpu}"
            gpu_plans.append(
                GpuPhysicalPlan(
                    gpu_index=gpu,
                    tenancy_class="MPS",
                    mig_enabled=False,
                    mps_domains=(mps_domain_id,),
                    assigned_vm_ids=tuple(v.vm_id for v in assigned),
                )
            )
            continue

        # MIG_HOST (MIG and/or MPS_ON_MIG)
        slice_requests_map: dict[str, tuple[str, int | None]] = {}
        slice_mps_domains: set[str] = set()
        slice_conflict_error = False

        for vm in assigned:
            slice_id = vm.mig_slice_id or vm.vm_id
            assert vm.mig_profile is not None
            if vm.partition_mode == PartitionMode.MPS_ON_MIG:
                slice_mps_domains.add(f"mps-mig-gpu{gpu}-{slice_id}")

            existing_req = slice_requests_map.get(slice_id)
            if existing_req is None:
                slice_requests_map[slice_id] = (vm.mig_profile, vm.mig_placement_start)
            else:
                prev_prof, prev_start = existing_req
                if (
                    prev_start is not None
                    and vm.mig_placement_start is not None
                    and prev_start != vm.mig_placement_start
                ):
                    slice_conflict_error = True
                    _record_diag(
                        Diagnostic(
                            code="MIG_PLACEMENT_INVALID",
                            severity=Severity.ERROR,
                            vm_id=vm.vm_id,
                            gpu_index=gpu,
                            message=(
                                f"Conflicting mig_placement_start ({prev_start} vs "
                                f"{vm.mig_placement_start}) for shared MIG slice {slice_id!r} "
                                f"on GPU {gpu}."
                            ),
                            remediation="Align mig_placement_start across co-tenants of the same MIG slice.",
                        )
                    )
                elif prev_start is None and vm.mig_placement_start is not None:
                    slice_requests_map[slice_id] = (prev_prof, vm.mig_placement_start)

        mig_requests = [
            MigSliceRequest(slice_id=s_id, profile_name=prof, preferred_start=pref_start)
            for s_id, (prof, pref_start) in slice_requests_map.items()
        ]
        solve_res = solve_mig_placement(profile.mig_profiles, mig_requests)

        if not solve_res.valid:
            _record_diag(
                Diagnostic(
                    code="MIG_PLACEMENT_INVALID",
                    severity=Severity.ERROR,
                    gpu_index=gpu,
                    message=solve_res.error or f"Invalid 8-slot MIG layout on GPU {gpu}.",
                    remediation=(
                        "Adjust MIG slice profiles so total compute <= 7, total memory <= 8, "
                        "and hardware Half-0/Half-1 slot alignment is satisfiable."
                    ),
                )
            )
            for vm in assigned:
                _record_diag(
                    Diagnostic(
                        code="MIG_PLACEMENT_INVALID",
                        severity=Severity.ERROR,
                        vm_id=vm.vm_id,
                        gpu_index=gpu,
                        message=(
                            f"VM {vm.vm_id} cannot be placed on GPU {gpu}: "
                            f"{solve_res.error or 'invalid MIG geometry'}."
                        ),
                    )
                )
        elif not slice_conflict_error:
            for placement in solve_res.placements:
                mig_placements_by_key[(gpu, placement.slice_id)] = placement

        gpu_plans.append(
            GpuPhysicalPlan(
                gpu_index=gpu,
                tenancy_class="MIG_HOST",
                mig_enabled=True,
                mig_placements=solve_res.placements if solve_res.valid else (),
                mig_cgi_ordered_profiles=solve_res.cgi_profiles_ordered if solve_res.valid else (),
                mps_domains=tuple(sorted(slice_mps_domains)),
                assigned_vm_ids=tuple(v.vm_id for v in assigned),
            )
        )

    # 2. Group VMs into Memory Domains for exact HBM / MPS / STATIC_COLOCATED accounting.
    domain_vms_map: dict[str, list[AiVmSpec]] = defaultdict(list)
    domain_order: list[str] = []
    for vm in config.vms:
        d_id = _domain_id_for_vm(vm, static_colocated_vm_domains)
        if d_id not in domain_vms_map:
            domain_order.append(d_id)
        domain_vms_map[d_id].append(vm)

    # Pre-compute weights, overheads, and resolved backends per VM.
    vm_weights: dict[str, tuple[float, float, float]] = {}
    vm_private_overhead: dict[str, float] = {}
    vm_backends: dict[str, ResolvedBackends] = {}

    for vm in config.vms:
        backbone_gib, engram_hbm_gib, engram_host_gib = _compute_weights_gib(vm)
        vm_weights[vm.vm_id] = (backbone_gib, engram_hbm_gib, engram_host_gib)
        total_w_hbm = round(backbone_gib + engram_hbm_gib, 2)
        vm_private_overhead[vm.vm_id] = _compute_private_overhead_gib(vm, total_w_hbm)
        backends = resolve_vm_backends(vm, profile)
        vm_backends[vm.vm_id] = backends

        if backends.is_degraded_compute:
            _record_diag(
                Diagnostic(
                    code="COMPUTE_DEGRADED_FP4_ON_HOPPER",
                    severity=Severity.WARN,
                    vm_id=vm.vm_id,
                    gpu_index=vm.gpu_indices[0],
                    message=(
                        f"VM {vm.vm_id} requests {vm.workload.weight_dtype.value} on Hopper "
                        f"{profile.sm_arch.value} ({profile.sku.value}), which lacks native FP4 "
                        "Tensor Cores; falling back to Marlin W4A16 dequantized compute."
                    ),
                    remediation=(
                        "Deploy on Blackwell (B200 sm_100a / B300 sm_103a) for native FP4 or "
                        "use an FP8_E4M3 checkpoint on Hopper."
                    ),
                )
            )
        if backends.rationale is not None:
            _record_diag(
                Diagnostic(
                    code="HOPPER_NVFP4_MODELOPT_AUTO",
                    severity=Severity.INFO,
                    vm_id=vm.vm_id,
                    gpu_index=vm.gpu_indices[0],
                    message=f"VM {vm.vm_id}: {backends.rationale}",
                )
            )

        if vm.allow_local_media_files:
            if vm.engine == "vllm" and vm.allowed_local_media_path is None:
                media_msg = (
                    f"VM {vm.vm_id} sets allow_local_media_files=True on vLLM without "
                    "allowed_local_media_path; omitting --allowed-local-media-path to prevent "
                    "unscoped host filesystem reads."
                )
                media_rem = (
                    "Set allowed_local_media_path to a dedicated read-only directory or revert "
                    "allow_local_media_files=False."
                )
            else:
                media_msg = (
                    f"VM {vm.vm_id} enables local filesystem media access "
                    "(allow_local_media_files=True); ensure only trusted callers can reach this endpoint."
                )
                media_rem = (
                    "Keep allow_local_media_files=False unless local media ingestion is explicitly required."
                )
            _record_diag(
                Diagnostic(
                    code="LOCAL_MEDIA_FILES_ENABLED",
                    severity=Severity.WARN,
                    vm_id=vm.vm_id,
                    gpu_index=vm.gpu_indices[0],
                    message=media_msg,
                    remediation=media_rem,
                )
            )

        if vm.engine == "vllm" and vm.ple_offload_backend != "none":
            _record_diag(
                Diagnostic(
                    code="PLE_OFFLOAD_SGLANG_ONLY",
                    severity=Severity.WARN,
                    vm_id=vm.vm_id,
                    gpu_index=vm.gpu_indices[0],
                    message=(
                        f"VM {vm.vm_id} sets ple_offload_backend={vm.ple_offload_backend!r} on "
                        "engine='vllm'; --ple-offload-embedding flags are only emitted for SGLang."
                    ),
                    remediation="Use engine='sglang' for PLE offload or set ple_offload_backend='none'.",
                )
            )

        if vm.workload.engram is not None and vm.workload.engram.placement in (
            EngramPlacement.HYBRID_HBM_CACHE,
            EngramPlacement.HOST_OFFLOAD,
        ):
            _record_diag(
                Diagnostic(
                    code="ENGRAM_HOST_PCIE_OFFLOAD",
                    severity=Severity.INFO,
                    vm_id=vm.vm_id,
                    gpu_index=vm.gpu_indices[0],
                    message=(
                        f"VM {vm.vm_id} uses Engram placement={vm.workload.engram.placement.value} "
                        f"(HBM cache={engram_hbm_gib:.2f} GiB, host RAM={engram_host_gib:.2f} GiB); "
                        "cache misses traverse host PCIe."
                    ),
                )
            )

    # 3. Evaluate each Memory Domain and build MemoryDomainPlan + VmPlanResult entries.
    memory_domains: list[MemoryDomainPlan] = []
    vm_results_by_id: dict[str, VmPlanResult] = {}

    valid_bridge_pairs = {tuple(sorted(pair)) for pair in profile.nvlink_bridge_pairs}

    for domain_id in domain_order:
        d_vms_raw = domain_vms_map[domain_id]
        lead_vm = d_vms_raw[0]
        mode = lead_vm.partition_mode
        d_vms = (
            sorted(d_vms_raw, key=lambda v: boot_order_by_vm[v.vm_id])
            if mode == PartitionMode.STATIC_COLOCATED
            else d_vms_raw
        )

        domain_placement: MigPlacement | None = None
        domain_gpus: tuple[int, ...] = lead_vm.gpu_indices
        if mode == PartitionMode.EXCLUSIVE:
            domain_total = round(len(lead_vm.gpu_indices) * profile.hbm_gib_per_gpu, 2)
            shared_daemon = 0.0
            max_mps_clients: int | None = None
            mig_profile_name: str | None = None
            mig_slice_id: str | None = None
        elif mode == PartitionMode.STATIC_COLOCATED:
            domain_gpus = static_colocated_domain_gpus.get(domain_id, lead_vm.gpu_indices)
            domain_total = round(len(domain_gpus) * profile.hbm_gib_per_gpu, 2)
            shared_daemon = 0.0
            max_mps_clients = None
            mig_profile_name = None
            mig_slice_id = None
        elif mode == PartitionMode.MIG:
            gpu = lead_vm.gpu_indices[0]
            mig_slice_id = lead_vm.mig_slice_id or lead_vm.vm_id
            mig_profile_name = lead_vm.mig_profile
            domain_placement = mig_placements_by_key.get((gpu, mig_slice_id))
            if domain_placement is not None:
                domain_total = domain_placement.usable_hbm_gib
            elif mig_profile_name is not None and mig_profile_name in profile.mig_profiles:
                domain_total = profile.mig_profiles[mig_profile_name].usable_hbm_gib
            else:
                domain_total = 0.0
            shared_daemon = _MIG_SLICE_RESERVE_GIB
            max_mps_clients = None
        elif mode == PartitionMode.MPS:
            domain_total = profile.hbm_gib_per_gpu
            shared_daemon = _MPS_DAEMON_OVERHEAD_GIB
            max_mps_clients = profile.max_mps_clients_full_gpu
            mig_profile_name = None
            mig_slice_id = None
        else:  # PartitionMode.MPS_ON_MIG
            gpu = lead_vm.gpu_indices[0]
            mig_slice_id = lead_vm.mig_slice_id or lead_vm.vm_id
            mig_profile_name = lead_vm.mig_profile
            domain_placement = mig_placements_by_key.get((gpu, mig_slice_id))
            if domain_placement is not None:
                domain_total = domain_placement.usable_hbm_gib
                max_mps_clients = domain_placement.max_mps_clients
            elif mig_profile_name is not None and mig_profile_name in profile.mig_profiles:
                spec = profile.mig_profiles[mig_profile_name]
                domain_total = spec.usable_hbm_gib
                max_mps_clients = spec.max_mps_clients
            else:
                domain_total = 0.0
                max_mps_clients = 0
            shared_daemon = _MPS_ON_MIG_SHARED_OVERHEAD_GIB

        is_mps_domain = mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG)
        is_static_colocated = mode == PartitionMode.STATIC_COLOCATED
        pinned_limits_by_vm: dict[str, float] = {}
        total_thread_pct = 0.0

        # Pre-compute per-GPU HBM budgets & validations for STATIC_COLOCATED domains.
        colocated_requested_per_gpu: dict[str, float] = {}
        colocated_prior_on_gpu: dict[int, float] = {g: 0.0 for g in domain_gpus}
        colocated_safe_cap_per_gpu = round(0.94 * profile.hbm_gib_per_gpu, 2)
        colocated_total_budget_sum = 0.0

        if is_static_colocated:
            usable_per_gpu = profile.hbm_gib_per_gpu
            explicit_ids: set[str] = set()
            base_per_gpu: dict[str, float] = {}
            kv_demand_per_gpu: dict[str, float] = {}

            for v in d_vms:
                b_gib, e_gib, _ = vm_weights[v.vm_id]
                w_gib = round(b_gib + e_gib, 2)
                ov_gib = vm_private_overhead[v.vm_id]
                n_g = float(len(v.gpu_indices))
                base_per_gpu[v.vm_id] = round((w_gib + ov_gib) / n_g, 2)
                target_kv_gib = (
                    float(v.workload.target_context_tokens) * v.workload.kv_bytes_per_token
                ) / float(BYTES_PER_GIB)
                kv_demand_per_gpu[v.vm_id] = max(v.min_kv_headroom_gib, target_kv_gib) / n_g

                if v.hbm_budget_gib is not None:
                    colocated_requested_per_gpu[v.vm_id] = round(v.hbm_budget_gib / n_g, 2)
                    explicit_ids.add(v.vm_id)
                elif v.mem_fraction_static is not None:
                    colocated_requested_per_gpu[v.vm_id] = round(
                        v.mem_fraction_static * usable_per_gpu, 2
                    )
                    explicit_ids.add(v.vm_id)

            auto_vms = [v for v in d_vms if v.vm_id not in explicit_ids]
            if auto_vms:
                # Pass 1: compute balanced per-GPU share for multi-GPU auto VMs first.
                gpu_candidate_by_vm: dict[str, list[float]] = defaultdict(list)
                for g in domain_gpus:
                    explicit_on_g = sum(
                        colocated_requested_per_gpu[v.vm_id]
                        for v in d_vms
                        if v.vm_id in explicit_ids and g in v.gpu_indices
                    )
                    auto_on_g = [v for v in auto_vms if g in v.gpu_indices]
                    if not auto_on_g:
                        continue
                    base_sum_g = sum(base_per_gpu[v.vm_id] for v in auto_on_g)
                    spare_g = max(0.0, colocated_safe_cap_per_gpu - explicit_on_g - base_sum_g)
                    demand_sum_g = sum(kv_demand_per_gpu[v.vm_id] for v in auto_on_g)
                    for v in auto_on_g:
                        share = (
                            kv_demand_per_gpu[v.vm_id] / demand_sum_g
                            if demand_sum_g > 0.0
                            else 1.0 / float(len(auto_on_g))
                        )
                        gpu_candidate_by_vm[v.vm_id].append(
                            round(base_per_gpu[v.vm_id] + spare_g * share, 2)
                        )

                # Lock multi-GPU auto VMs to their bottleneck GPU so TP ranks stay balanced.
                for v in auto_vms:
                    if len(v.gpu_indices) > 1:
                        colocated_requested_per_gpu[v.vm_id] = min(gpu_candidate_by_vm[v.vm_id])

                # Pass 2: assign single-GPU auto VMs using remaining capacity on each GPU.
                for g in domain_gpus:
                    fixed_on_g = sum(
                        colocated_requested_per_gpu[v.vm_id]
                        for v in d_vms
                        if v.vm_id in colocated_requested_per_gpu and g in v.gpu_indices
                    )
                    single_auto_on_g = [
                        v
                        for v in auto_vms
                        if len(v.gpu_indices) == 1 and v.gpu_indices[0] == g
                    ]
                    if not single_auto_on_g:
                        continue
                    base_sum_g = sum(base_per_gpu[v.vm_id] for v in single_auto_on_g)
                    spare_g = max(0.0, colocated_safe_cap_per_gpu - fixed_on_g - base_sum_g)
                    demand_sum_g = sum(kv_demand_per_gpu[v.vm_id] for v in single_auto_on_g)
                    for v in single_auto_on_g:
                        share = (
                            kv_demand_per_gpu[v.vm_id] / demand_sum_g
                            if demand_sum_g > 0.0
                            else 1.0 / float(len(single_auto_on_g))
                        )
                        colocated_requested_per_gpu[v.vm_id] = round(
                            base_per_gpu[v.vm_id] + spare_g * share, 2
                        )

            # Validate per-GPU cumulative HBM & asymmetric MPS SM-cap across all co-tenants.
            for g in domain_gpus:
                gpu_vm_list = [v for v in d_vms if g in v.gpu_indices]
                total_req_gpu = round(
                    sum(colocated_requested_per_gpu[v.vm_id] for v in gpu_vm_list), 2
                )
                if total_req_gpu > usable_per_gpu + 1e-6:
                    _record_diag(
                        Diagnostic(
                            code="STATIC_COLOCATED_HBM_OVERCOMMIT",
                            severity=Severity.ERROR,
                            gpu_index=g,
                            message=(
                                f"GPU {g} STATIC_COLOCATED cumulative HBM request "
                                f"({total_req_gpu:.2f} GiB across {[v.vm_id for v in gpu_vm_list]}) "
                                f"exceeds usable GPU HBM ({usable_per_gpu:.2f} GiB)."
                            ),
                            remediation=(
                                "Lower mem_fraction_static or hbm_budget_gib across co-tenants "
                                f"so GPU {g} total stays <= {colocated_safe_cap_per_gpu:.2f} GiB (94%)."
                            ),
                        )
                    )
                elif total_req_gpu > colocated_safe_cap_per_gpu + 1e-6:
                    _record_diag(
                        Diagnostic(
                            code="STATIC_COLOCATED_HBM_ABOVE_94PCT",
                            severity=Severity.WARN,
                            gpu_index=g,
                            message=(
                                f"GPU {g} STATIC_COLOCATED cumulative HBM ({total_req_gpu:.2f} GiB) "
                                f"exceeds 94% safety ceiling ({colocated_safe_cap_per_gpu:.2f} GiB "
                                f"of {usable_per_gpu:.2f} GiB); capping later-stage co-tenants to "
                                "preserve CUDA context/fragmentation headroom."
                            ),
                            remediation=(
                                f"Keep cumulative per-GPU allocation <= {colocated_safe_cap_per_gpu:.2f} GiB "
                                "(<= 0.94 * usable_hbm_gib)."
                            ),
                        )
                    )

                sm_capped_vms = [v for v in gpu_vm_list if v.mps_active_thread_pct is not None]
                if sm_capped_vms:
                    gpu_sm_sum = round(
                        sum(v.mps_active_thread_pct or 0.0 for v in sm_capped_vms), 2
                    )
                    if gpu_sm_sum > 100.0 + 1e-6:
                        _record_diag(
                            Diagnostic(
                                code="MPS_SM_OVERSUBSCRIBED",
                                severity=(
                                    Severity.WARN
                                    if config.allow_mps_sm_oversubscription
                                    else Severity.ERROR
                                ),
                                gpu_index=g,
                                message=(
                                    f"GPU {g} STATIC_COLOCATED active thread percentages sum to "
                                    f"{gpu_sm_sum:.1f}% (> 100%)."
                                ),
                                remediation=(
                                    "Adjust asymmetric mps_active_thread_pct caps across co-tenants "
                                    "on this GPU or allow_mps_sm_oversubscription=true."
                                ),
                            )
                        )
                elif any(v.tp_size > 1 for v in gpu_vm_list) and any(
                    v.tp_size == 1 for v in gpu_vm_list
                ):
                    _record_diag(
                        Diagnostic(
                            code="STATIC_COLOCATED_SM_CONTENTION_ADVISORY",
                            severity=Severity.INFO,
                            gpu_index=g,
                            message=(
                                f"GPU {g} co-locates TP > 1 and TP = 1 VMs without MPS SM caps "
                                "(mps_active_thread_pct unset); workloads share SMs competitively."
                            ),
                            remediation=(
                                "Set asymmetric mps_active_thread_pct (e.g. 75% flagship / 30% "
                                "co-tenant) with an MPS daemon if strict SM isolation is needed."
                            ),
                        )
                    )

            total_pinned_sum = 0.0
        elif is_mps_domain:
            client_count = len(d_vms)
            gpu = lead_vm.gpu_indices[0]
            assert max_mps_clients is not None

            if client_count > max_mps_clients:
                _record_diag(
                    Diagnostic(
                        code="MPS_CLIENT_LIMIT_EXCEEDED",
                        severity=Severity.ERROR,
                        gpu_index=gpu,
                        message=(
                            f"MPS domain {domain_id} assigns {client_count} clients, exceeding "
                            f"hardware maximum of {max_mps_clients} clients."
                        ),
                        remediation="Reduce MPS co-tenant count or move VMs onto a larger MIG slice/GPU.",
                    )
                )

            _record_diag(
                Diagnostic(
                    code="MPS_SHARED_FAULT_DOMAIN",
                    severity=Severity.WARN if client_count > 1 else Severity.INFO,
                    gpu_index=gpu,
                    message=(
                        f"MPS domain {domain_id} shares a single GPU fault/error domain across "
                        f"{client_count} VM(s); an unrecoverable CUDA fault in one tenant can "
                        "impact co-tenants in this domain."
                    ),
                    remediation="Use pure MIG slices for strict hardware fault isolation.",
                )
            )

            total_thread_pct = round(
                sum(v.mps_active_thread_pct or 0.0 for v in d_vms),
                2,
            )
            if total_thread_pct > 100.0 + 1e-6:
                _record_diag(
                    Diagnostic(
                        code="MPS_SM_OVERSUBSCRIBED",
                        severity=(
                            Severity.WARN
                            if config.allow_mps_sm_oversubscription
                            else Severity.ERROR
                        ),
                        gpu_index=gpu,
                        message=(
                            f"MPS domain {domain_id} active thread percentages sum to "
                            f"{total_thread_pct:.1f}% (> 100%)."
                        ),
                        remediation=(
                            "Reduce mps_active_thread_pct across co-tenants or keep "
                            "allow_mps_sm_oversubscription=true if intentional burst sharing."
                        ),
                    )
                )

            # Compute per-VM pinned HBM limits (explicit or proportional split of remaining HBM).
            allocatable_hbm = max(0.0, domain_total - shared_daemon)
            explicit_sum = sum(
                v.mps_pinned_mem_limit_gib
                for v in d_vms
                if v.mps_pinned_mem_limit_gib is not None
            )
            unspec_vms = [v for v in d_vms if v.mps_pinned_mem_limit_gib is None]
            unspec_pct_sum = sum(v.mps_active_thread_pct or 0.0 for v in unspec_vms)
            remaining_for_unspec = max(0.0, allocatable_hbm - explicit_sum)

            for v in d_vms:
                if v.mps_pinned_mem_limit_gib is not None:
                    pinned_limits_by_vm[v.vm_id] = round(v.mps_pinned_mem_limit_gib, 2)
                else:
                    weight_share = (
                        (v.mps_active_thread_pct or 0.0) / unspec_pct_sum
                        if unspec_pct_sum > 0.0
                        else 1.0 / float(len(unspec_vms))
                    )
                    pinned_limits_by_vm[v.vm_id] = round(remaining_for_unspec * weight_share, 2)

            total_pinned_sum = round(sum(pinned_limits_by_vm.values()), 2)
            if total_pinned_sum + shared_daemon > domain_total + 1e-6:
                _record_diag(
                    Diagnostic(
                        code="MPS_MEM_CAP_OVERCOMMIT",
                        severity=Severity.ERROR,
                        gpu_index=gpu,
                        message=(
                            f"MPS domain {domain_id} pinned memory caps ({total_pinned_sum:.2f} GiB) "
                            f"+ shared daemon overhead ({shared_daemon:.2f} GiB) = "
                            f"{total_pinned_sum + shared_daemon:.2f} GiB exceeds domain HBM "
                            f"({domain_total:.2f} GiB)."
                        ),
                        remediation="Lower mps_pinned_mem_limit_gib across co-tenants in this MPS domain.",
                    )
                )
        else:
            total_pinned_sum = 0.0

        # Per-VM calculation inside this domain.
        domain_weights_and_overhead = shared_daemon
        for vm in d_vms:
            backbone_gib, engram_hbm_gib, engram_host_gib = vm_weights[vm.vm_id]
            total_weights_hbm_gib = round(backbone_gib + engram_hbm_gib, 2)
            total_weights_gb_dec = round(total_weights_hbm_gib / DEC_GB_TO_GIB, 2)
            private_overhead_gib = vm_private_overhead[vm.vm_id]
            backends = vm_backends[vm.vm_id]
            domain_weights_and_overhead += total_weights_hbm_gib + private_overhead_gib

            # RT-10: 1g MIG CUDA graph overshoot check.
            if (
                mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG)
                and vm.mig_profile is not None
                and vm.mig_profile.startswith("1g.")
                and domain_total > 0.0
                and domain_total <= 24.0
                and not vm.disable_cuda_graph
                and vm.cuda_graph_max_bs > 32
            ):
                _record_diag(
                    Diagnostic(
                        code="MIG_1G_CUDA_GRAPH_OVERSHOOT",
                        severity=Severity.WARN,
                        vm_id=vm.vm_id,
                        gpu_index=vm.gpu_indices[0],
                        message=(
                            f"VM {vm.vm_id} uses 1g MIG profile {vm.mig_profile} "
                            f"({domain_total:.2f} GiB <= 24 GiB) with cuda_graph_max_bs="
                            f"{vm.cuda_graph_max_bs} (> 32), risking CUDA graph capture OOM."
                        ),
                        remediation="Set cuda_graph_max_bs <= 32 or disable_cuda_graph=true.",
                    )
                )

            # Interconnect topology validation (including H100 NVL bridge-pair checks).
            interconnect_is_pcie_bottlenecked = False
            if len(vm.gpu_indices) == 1:
                effective_bw_gbps = 0.0
            elif profile.interconnect_fabric == InterconnectFabric.NVLINK_BRIDGE_PAIR:
                sorted_gpus = tuple(sorted(vm.gpu_indices))
                if len(sorted_gpus) == 2:
                    if sorted_gpus in valid_bridge_pairs:
                        effective_bw_gbps = profile.intra_domain_bw_gbps
                    else:
                        effective_bw_gbps = profile.inter_pair_pcie_bw_gbps or 128.0
                        interconnect_is_pcie_bottlenecked = True
                        _record_diag(
                            Diagnostic(
                                code="H100NVL_SPLIT_BRIDGE_PAIR",
                                severity=Severity.ERROR,
                                vm_id=vm.vm_id,
                                gpu_index=sorted_gpus[0],
                                message=(
                                    f"VM {vm.vm_id} assigns GPUs {list(sorted_gpus)} on H100_NVL, "
                                    "which splits across physical NVLink bridge pairs "
                                    f"{[list(p) for p in profile.nvlink_bridge_pairs]}."
                                ),
                                remediation=(
                                    "Assign a valid NVLink-bridged pair such as [0, 1], [2, 3], "
                                    "[4, 5], or [6, 7]."
                                ),
                            )
                        )
                else:
                    gpu_set = set(sorted_gpus)
                    covered: set[int] = set()
                    for pair_a, pair_b in valid_bridge_pairs:
                        if pair_a in gpu_set and pair_b in gpu_set:
                            covered.add(pair_a)
                            covered.add(pair_b)
                    effective_bw_gbps = profile.inter_pair_pcie_bw_gbps or 128.0
                    interconnect_is_pcie_bottlenecked = True
                    if covered != gpu_set:
                        _record_diag(
                            Diagnostic(
                                code="H100NVL_UNPAIRED_GPUS",
                                severity=Severity.ERROR,
                                vm_id=vm.vm_id,
                                gpu_index=sorted_gpus[0],
                                message=(
                                    f"VM {vm.vm_id} assigns GPUs {list(sorted_gpus)} on H100_NVL, "
                                    "which is not composed of complete NVLink bridge pairs."
                                ),
                                remediation=(
                                    "Compose multi-GPU H100_NVL groups strictly from complete "
                                    "NVLink bridge pairs."
                                ),
                            )
                        )
                    else:
                        _record_diag(
                            Diagnostic(
                                code="H100NVL_INTER_PAIR_PCIE_BOTTLENECK",
                                severity=Severity.WARN,
                                vm_id=vm.vm_id,
                                gpu_index=sorted_gpus[0],
                                message=(
                                    f"VM {vm.vm_id} spans multiple H100_NVL bridge pairs "
                                    f"({list(sorted_gpus)}); inter-pair collectives drop from "
                                    f"{profile.intra_domain_bw_gbps:.0f} GB/s NVLink to "
                                    f"{effective_bw_gbps:.0f} GB/s PCIe Gen5."
                                ),
                                remediation=(
                                    "Prefer TP=2 per NVLink bridge pair on H100_NVL, or move "
                                    "TP>=4 workloads to NVSwitch SKUs (H100_SXM/H200/B200/B300)."
                                ),
                            )
                        )
            else:
                effective_bw_gbps = profile.intra_domain_bw_gbps

            # HBM budget, KV headroom, and mode-aware mem_fraction_static calculation.
            pinned_limit: float | None = None
            prior_allocated_per_gpu = 0.0
            free_vram_per_gpu = round(domain_total / float(len(vm.gpu_indices)), 2)
            static_pool_gib: float | None = None

            if is_static_colocated:
                usable_per_gpu = profile.hbm_gib_per_gpu
                prior_allocated_per_gpu = round(
                    max(colocated_prior_on_gpu[g] for g in vm.gpu_indices), 2
                )
                free_vram_per_gpu = round(max(0.0, usable_per_gpu - prior_allocated_per_gpu), 2)
                desired_per_gpu = colocated_requested_per_gpu[vm.vm_id]
                max_cum_on_gpus = max(
                    colocated_prior_on_gpu[g] + desired_per_gpu for g in vm.gpu_indices
                )
                if (
                    colocated_safe_cap_per_gpu + 1e-6
                    < max_cum_on_gpus
                    <= usable_per_gpu + 1e-6
                ):
                    capped_per_gpu = round(
                        max(0.0, colocated_safe_cap_per_gpu - prior_allocated_per_gpu), 2
                    )
                else:
                    capped_per_gpu = desired_per_gpu

                effective_hbm_budget_gib = round(capped_per_gpu * float(len(vm.gpu_indices)), 2)
                shared_overhead_share_gib = 0.0
                colocated_total_budget_sum = round(
                    colocated_total_budget_sum + effective_hbm_budget_gib, 2
                )

                # Scale --mem-fraction-static against free VRAM for SGLang, or total HBM for vLLM.
                if vm.engine == "vllm":
                    effective_mem_frac = round(
                        max(0.03, min(0.92, capped_per_gpu / usable_per_gpu)), 3
                    )
                    static_pool_gib = round(
                        effective_mem_frac * usable_per_gpu * float(len(vm.gpu_indices)), 2
                    )
                else:
                    if free_vram_per_gpu > 0.0:
                        effective_mem_frac = round(
                            max(0.03, min(0.92, capped_per_gpu / free_vram_per_gpu)), 3
                        )
                    else:
                        effective_mem_frac = 0.03
                    static_pool_gib = round(
                        effective_mem_frac * free_vram_per_gpu * float(len(vm.gpu_indices)), 2
                    )
                recommended_mem_frac = effective_mem_frac

                physical_available_kv_gib = round(
                    effective_hbm_budget_gib - total_weights_hbm_gib - private_overhead_gib,
                    2,
                )
                static_kv_gib = round(static_pool_gib - total_weights_hbm_gib, 2)
                available_kv_gib = round(min(physical_available_kv_gib, static_kv_gib), 2)

                for g in vm.gpu_indices:
                    colocated_prior_on_gpu[g] = round(
                        colocated_prior_on_gpu[g] + capped_per_gpu, 2
                    )
            else:
                if is_mps_domain:
                    pinned_limit = pinned_limits_by_vm[vm.vm_id]
                    effective_hbm_budget_gib = pinned_limit
                    shared_overhead_share_gib = round(shared_daemon / float(len(d_vms)), 3)
                elif mode == PartitionMode.MIG:
                    effective_hbm_budget_gib = round(max(0.0, domain_total - shared_daemon), 2)
                    shared_overhead_share_gib = shared_daemon
                else:  # EXCLUSIVE
                    effective_hbm_budget_gib = domain_total
                    shared_overhead_share_gib = 0.0

                physical_available_kv_gib = round(
                    effective_hbm_budget_gib - total_weights_hbm_gib - private_overhead_gib,
                    2,
                )
                if vm.mem_fraction_static is not None and domain_total > 0.0:
                    static_pool_gib = vm.mem_fraction_static * domain_total
                    static_kv_gib = round(static_pool_gib - total_weights_hbm_gib, 2)
                    available_kv_gib = round(min(physical_available_kv_gib, static_kv_gib), 2)
                else:
                    static_pool_gib = None
                    available_kv_gib = physical_available_kv_gib

                # RT-03: mem_fraction_static against H_domain (cudaMemGetInfo sees full GPU/MIG slice).
                if domain_total > 0.0:
                    if is_mps_domain:
                        raw_frac = round(
                            (total_weights_hbm_gib + max(0.0, physical_available_kv_gib))
                            / domain_total,
                            3,
                        )
                        upper_cap = max(
                            0.03,
                            round(
                                (effective_hbm_budget_gib - private_overhead_gib) / domain_total, 3
                            ),
                        )
                        upper_cap = min(0.92, upper_cap)
                        recommended_mem_frac = round(max(0.03, min(raw_frac, upper_cap)), 3)

                        max_allowed_override = max(
                            0.0,
                            (effective_hbm_budget_gib - private_overhead_gib) / domain_total,
                        )
                        if (
                            vm.mem_fraction_static is not None
                            and vm.mem_fraction_static > round(max_allowed_override, 3) + 1e-6
                        ):
                            _record_diag(
                                Diagnostic(
                                    code="MPS_MEM_FRACTION_EXCEEDS_CAP",
                                    severity=Severity.ERROR,
                                    vm_id=vm.vm_id,
                                    gpu_index=vm.gpu_indices[0],
                                    message=(
                                        f"VM {vm.vm_id} sets mem_fraction_static="
                                        f"{vm.mem_fraction_static:.3f}, which exceeds its safe MPS "
                                        f"ceiling {max_allowed_override:.3f} "
                                        f"(({effective_hbm_budget_gib:.2f} - {private_overhead_gib:.2f})/"
                                        f"{domain_total:.2f} GiB) because cudaMemGetInfo() reports "
                                        "full domain HBM under MPS and private runtime/graph overhead "
                                        "must remain inside the pinned cap."
                                    ),
                                    remediation=(
                                        f"Set mem_fraction_static <= {recommended_mem_frac:.3f} or "
                                        "leave it unset for automatic RT-03 calculation."
                                    ),
                                )
                            )
                    else:
                        raw_frac = round(
                            (total_weights_hbm_gib + max(0.0, physical_available_kv_gib))
                            / domain_total,
                            3,
                        )
                        recommended_mem_frac = round(max(0.03, min(raw_frac, 0.92)), 3)
                else:
                    recommended_mem_frac = 0.03

                effective_mem_frac = (
                    vm.mem_fraction_static
                    if vm.mem_fraction_static is not None
                    else recommended_mem_frac
                )

            pre_kv_used_gib = total_weights_hbm_gib + private_overhead_gib
            pre_kv_utilization_pct = (
                round((pre_kv_used_gib / effective_hbm_budget_gib) * 100.0, 2)
                if effective_hbm_budget_gib > 0.0
                else 100.0
            )

            # KV replication & token capacity.
            if (
                vm.workload.kv_is_mla_replicated_under_tp
                and vm.tp_size > 1
                and not vm.enable_dp_attention
            ):
                kv_replication_factor = vm.tp_size
                _record_diag(
                    Diagnostic(
                        code="MLA_KV_REPLICATED_UNDER_TP",
                        severity=Severity.INFO,
                        vm_id=vm.vm_id,
                        gpu_index=vm.gpu_indices[0],
                        message=(
                            f"VM {vm.vm_id} replicates MLA latent KV cache across {vm.tp_size} TP "
                            "ranks because enable_dp_attention=false."
                        ),
                        remediation="Enable enable_dp_attention=true to eliminate TP KV replication.",
                    )
                )
            else:
                kv_replication_factor = 1

            if available_kv_gib <= 0.0:
                max_kv_tokens = 0
            else:
                effective_kv_bpt = vm.workload.kv_bytes_per_token * float(kv_replication_factor)
                max_kv_tokens = int((available_kv_gib * float(BYTES_PER_GIB)) // effective_kv_bpt)

            # OOM / headroom / status classification.
            if available_kv_gib < 0.0:
                if (
                    static_pool_gib is not None
                    and static_pool_gib < total_weights_hbm_gib
                ):
                    oom_msg = (
                        f"VM {vm.vm_id} HBM OOM: effective static fraction="
                        f"{effective_mem_frac:.3f} caps static pool to "
                        f"{static_pool_gib:.2f} GiB, below model weights "
                        f"({total_weights_hbm_gib:.2f} GiB) on {profile.sku.value}."
                    )
                else:
                    oom_msg = (
                        f"VM {vm.vm_id} HBM OOM: weights ({total_weights_hbm_gib:.2f} GiB) + "
                        f"overhead ({private_overhead_gib:.2f} GiB) = {pre_kv_used_gib:.2f} GiB "
                        f"exceeds budget {effective_hbm_budget_gib:.2f} GiB on {profile.sku.value}."
                    )
                _record_diag(
                    Diagnostic(
                        code="HBM_OOM",
                        severity=Severity.ERROR,
                        vm_id=vm.vm_id,
                        gpu_index=vm.gpu_indices[0],
                        message=oom_msg,
                        remediation=(
                            "Increase mem_fraction_static or hbm_budget_gib (within safe HBM "
                            "headroom), move to a higher-HBM SKU, increase GPU count, enable "
                            "Engram offload, or choose a lower-bit quantization."
                        ),
                    )
                )
                status = VmStatus.OOM
            elif available_kv_gib < vm.min_kv_headroom_gib:
                _record_diag(
                    Diagnostic(
                        code="HBM_KV_HEADROOM_BELOW_MIN",
                        severity=Severity.ERROR,
                        vm_id=vm.vm_id,
                        gpu_index=vm.gpu_indices[0],
                        message=(
                            f"VM {vm.vm_id} remaining KV headroom ({available_kv_gib:.2f} GiB) is "
                            f"below min_kv_headroom_gib ({vm.min_kv_headroom_gib:.2f} GiB)."
                        ),
                        remediation="Increase HBM budget, reduce model footprint, or lower min_kv_headroom_gib.",
                    )
                )
                status = VmStatus.OOM
            else:
                if max_kv_tokens < vm.workload.target_context_tokens:
                    _record_diag(
                        Diagnostic(
                            code="KV_BELOW_TARGET_CONTEXT",
                            severity=Severity.WARN,
                            vm_id=vm.vm_id,
                            gpu_index=vm.gpu_indices[0],
                            message=(
                                f"VM {vm.vm_id} max_kv_tokens ({max_kv_tokens:,}) is below "
                                f"target_context_tokens ({vm.workload.target_context_tokens:,})."
                            ),
                            remediation="Increase HBM budget or lower target_context_tokens.",
                        )
                    )
                if backends.is_degraded_compute:
                    status = VmStatus.DEGRADED_COMPUTE
                elif (
                    pre_kv_utilization_pct >= 85.0
                    or max_kv_tokens < vm.workload.target_context_tokens
                ):
                    status = VmStatus.TIGHT
                elif pre_kv_utilization_pct >= 75.0:
                    status = VmStatus.FEASIBLE
                else:
                    status = VmStatus.OPTIMAL

            env_vars = _build_env_vars(
                config=config,
                profile=profile,
                vm=vm,
                backends=backends,
                domain_id=domain_id,
                pinned_limit_gib=pinned_limit,
                interconnect_is_pcie_bottlenecked=interconnect_is_pcie_bottlenecked,
            )
            launch_cmd = _build_launch_command(
                vm=vm,
                backends=backends,
                mem_fraction_static=effective_mem_frac,
            )

            physical_layers = (
                vm.workload.loop_spec.physical_layers if vm.workload.loop_spec is not None else None
            )
            effective_layers = (
                vm.workload.loop_spec.effective_layers if vm.workload.loop_spec is not None else None
            )
            vm_container_image = (
                vm.container_image
                or config.cuda_image
                or (
                    profile.default_vllm_image
                    if vm.engine == "vllm"
                    else profile.default_sglang_image
                )
            )

            vm_results_by_id[vm.vm_id] = VmPlanResult(
                vm_id=vm.vm_id,
                name=vm.name,
                engine=vm.engine,
                container_image=vm_container_image,
                sla_tier=vm.sla_tier,
                partition_mode=mode,
                gpu_indices=vm.gpu_indices,
                numa_node=vm.numa_node,
                boot_order=boot_order_by_vm[vm.vm_id],
                startup_stage=startup_stage_by_vm[vm.vm_id],
                depends_on_vms=depends_on_by_vm[vm.vm_id],
                mig_profile=vm.mig_profile,
                mig_slice_id=mig_slice_id,
                mig_placement_start=(
                    domain_placement.placement_start if domain_placement is not None else None
                ),
                mps_active_thread_pct=vm.mps_active_thread_pct,
                mps_pinned_mem_limit_gib=pinned_limit,
                domain_id=domain_id,
                domain_total_hbm_gib=domain_total,
                hbm_budget_gib=effective_hbm_budget_gib,
                effective_hbm_budget_gib=effective_hbm_budget_gib,
                prior_allocated_hbm_gib=prior_allocated_per_gpu,
                free_vram_at_launch_gib=free_vram_per_gpu,
                backbone_weights_gib=backbone_gib,
                engram_hbm_gib=engram_hbm_gib,
                engram_host_ram_gib=engram_host_gib,
                total_weights_hbm_gib=total_weights_hbm_gib,
                total_weights_gb_dec=total_weights_gb_dec,
                private_overhead_gib=private_overhead_gib,
                shared_overhead_share_gib=shared_overhead_share_gib,
                available_kv_gib=available_kv_gib,
                pre_kv_utilization_pct=pre_kv_utilization_pct,
                mem_fraction_static=effective_mem_frac,
                recommended_mem_fraction_static=recommended_mem_frac,
                kv_replication_factor=kv_replication_factor,
                max_kv_tokens=max_kv_tokens,
                effective_interconnect_bw_gbps=effective_bw_gbps,
                physical_layers=physical_layers,
                effective_layers=effective_layers,
                backends=backends,
                status=status,
                env_vars=env_vars,
                launch_command=launch_cmd,
                diagnostics=tuple(vm_diagnostics[vm.vm_id]),
            )

        domain_weights_and_overhead_rounded = round(domain_weights_and_overhead, 2)
        if is_mps_domain:
            remaining_unallocated = round(domain_total - shared_daemon - total_pinned_sum, 2)
        elif is_static_colocated:
            remaining_unallocated = round(domain_total - colocated_total_budget_sum, 2)
        else:
            remaining_unallocated = round(domain_total - domain_weights_and_overhead_rounded, 2)

        memory_domains.append(
            MemoryDomainPlan(
                domain_id=domain_id,
                gpu_indices=domain_gpus,
                partition_mode=mode,
                mig_profile=mig_profile_name,
                mig_slice_id=mig_slice_id,
                total_hbm_gib=domain_total,
                shared_daemon_overhead_gib=shared_daemon,
                allocated_weights_and_overhead_gib=domain_weights_and_overhead_rounded,
                allocated_pinned_caps_gib=(
                    colocated_total_budget_sum if is_static_colocated else total_pinned_sum
                ),
                remaining_unallocated_gib=remaining_unallocated,
                mps_client_count=len(d_vms) if is_mps_domain else 0,
                mps_max_clients=max_mps_clients,
                mps_total_thread_pct=total_thread_pct if is_mps_domain else 0.0,
                vm_ids=tuple(v.vm_id for v in d_vms),
            )
        )

    ordered_vms = tuple(vm_results_by_id[vm.vm_id] for vm in config.vms)
    feasible = not any(d.severity == Severity.ERROR for d in all_diagnostics)
    has_degraded = any(vm_res.backends.is_degraded_compute for vm_res in ordered_vms)

    return PlanResult(
        stack_name=config.stack_name,
        sku=effective_sku,
        sm_arch=profile.sm_arch,
        node_gpu_count=config.node_gpu_count,
        cuda_image=cuda_image,
        isolation_mode=config.isolation_mode,
        gpu_plans=tuple(gpu_plans),
        memory_domains=tuple(memory_domains),
        vms=ordered_vms,
        feasible=feasible,
        has_degraded_compute=has_degraded,
        diagnostics=tuple(all_diagnostics),
    )
