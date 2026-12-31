# SPDX-License-Identifier: Apache-2.0
"""Static CUDA backend contract auditor (STAT-01 .. STAT-05) for SGLang VM stacks."""

from __future__ import annotations

from typing import Literal

from cuda_box.hardware.profiles import get_hardware_profile, resolve_sku
from cuda_box.planner.schema import (
    AttentionBackend,
    CudaSKU,
    GemmBackend,
    HypervisorStackConfig,
    MoeBackend,
    PartitionMode,
    QuantFormat,
    SmArch,
    StrictModel,
)


class BackendFinding(StrictModel):
    """Single static backend audit finding for an AI VM."""

    rule_id: str
    severity: Literal["WARN", "ERROR"]
    vm_id: str
    detail: str
    remediation: str


class BackendAuditReport(StrictModel):
    """Aggregated static backend audit report across all VMs in a stack."""

    sku: str
    sm_arch: str
    vms_audited: int
    findings: tuple[BackendFinding, ...]
    error_count: int
    warn_count: int

    @property
    def passed(self) -> bool:
        """Return True iff zero ERROR-severity findings were detected."""
        return self.error_count == 0


def audit_stack_backends(
    config: HypervisorStackConfig,
    sku_override: CudaSKU | str | None = None,
) -> BackendAuditReport:
    """Audit SGLang attention, GEMM, MoE, alignment, and CUDA Graph contracts statically."""
    target_sku = resolve_sku(sku_override) if sku_override is not None else config.sku
    profile = get_hardware_profile(target_sku)
    sm_arch = profile.sm_arch
    findings: list[BackendFinding] = []

    for vm in config.vms:
        workload = vm.workload
        is_fp4 = workload.weight_dtype in (QuantFormat.NVFP4, QuantFormat.MXFP4)
        is_hopper = sm_arch == SmArch.SM_90A

        # STAT-01: FP4 on Hopper (sm_90a) software-unpack degradation vs forced Blackwell kernels.
        forced_blackwell_fp4 = vm.gemm_backend in (
            GemmBackend.FLASHINFER_CUTLASS,
            GemmBackend.FLASHINFER_TRTLLM,
        ) or vm.moe_runner_backend in (
            MoeBackend.FLASHINFER_CUTLASS,
            MoeBackend.FLASHINFER_TRTLLM,
        )
        forced_trtllm_gemm = (
            vm.gemm_backend == GemmBackend.FLASHINFER_TRTLLM
            or vm.moe_runner_backend == MoeBackend.FLASHINFER_TRTLLM
        )
        if is_hopper and is_fp4:
            if forced_blackwell_fp4:
                findings.append(
                    BackendFinding(
                        rule_id="STAT-01",
                        severity="ERROR",
                        vm_id=vm.vm_id,
                        detail=(
                            f"Forced Blackwell FP4 backend (gemm={vm.gemm_backend.value}, "
                            f"moe={vm.moe_runner_backend.value}) with {workload.weight_dtype.value} "
                            f"on Hopper {sm_arch.value}; {profile.sku.value} lacks native tcgen05 "
                            "FP4 tensor cores."
                        ),
                        remediation=(
                            "Use Blackwell (B200/B300) for native NVFP4/MXFP4 kernels, or switch "
                            "to FP8_E4M3 / AWQ_INT4 (or AUTO fallback) on Hopper sm_90a."
                        ),
                    )
                )
            else:
                findings.append(
                    BackendFinding(
                        rule_id="STAT-01",
                        severity="WARN",
                        vm_id=vm.vm_id,
                        detail=(
                            f"DEGRADED_COMPUTE: {workload.weight_dtype.value} on Hopper "
                            f"{sm_arch.value} ({profile.sku.value}) lacks native FP4 tensor cores "
                            "and falls back to W4A16 software unpack."
                        ),
                        remediation=(
                            "Prefer FP8_E4M3 (native Hopper Tensor Core) or deploy FP4 workloads "
                            "on Blackwell B200 (sm_100a) / B300 (sm_103a)."
                        ),
                    )
                )
        elif is_hopper and forced_trtllm_gemm:
            findings.append(
                BackendFinding(
                    rule_id="STAT-01",
                    severity="ERROR",
                    vm_id=vm.vm_id,
                    detail=(
                        f"Forced Blackwell-only flashinfer_trtllm backend on Hopper {sm_arch.value} "
                        f"(gemm={vm.gemm_backend.value}, moe={vm.moe_runner_backend.value})."
                    ),
                    remediation=(
                        "Use deepgemm, marlin, cublaslt, or auto on Hopper sm_90a."
                    ),
                )
            )

        # STAT-02: Attention x SM x MLA compatibility & explicit Triton fallback check.
        if is_hopper and vm.attention_backend in (
            AttentionBackend.TRTLLM_MLA,
            AttentionBackend.TRTLLM_MHA,
        ):
            findings.append(
                BackendFinding(
                    rule_id="STAT-02",
                    severity="ERROR",
                    vm_id=vm.vm_id,
                    detail=(
                        f"Attention backend {vm.attention_backend.value!r} requires Blackwell "
                        f"(sm_100a/sm_103a) and is unsupported on Hopper {sm_arch.value}."
                    ),
                    remediation="Select fa3, flashinfer, or auto attention_backend on Hopper sm_90a.",
                )
            )

        if vm.attention_backend == AttentionBackend.TRTLLM_MLA and not workload.is_mla:
            findings.append(
                BackendFinding(
                    rule_id="STAT-02",
                    severity="ERROR",
                    vm_id=vm.vm_id,
                    detail=(
                        f"Attention backend 'trtllm_mla' requires an MLA model (is_mla=True), "
                        f"but {workload.model_id!r} has is_mla=False."
                    ),
                    remediation="Use trtllm_mha, flashinfer, fa3, or auto for non-MLA models.",
                )
            )

        if (
            workload.num_attention_heads is not None
            and workload.num_attention_heads % vm.tp_size != 0
        ):
            findings.append(
                BackendFinding(
                    rule_id="STAT-02",
                    severity="ERROR",
                    vm_id=vm.vm_id,
                    detail=(
                        f"num_attention_heads ({workload.num_attention_heads}) is not divisible "
                        f"by tp_size ({vm.tp_size}) for model {workload.model_id!r}."
                    ),
                    remediation=(
                        f"Choose tp_size dividing {workload.num_attention_heads} evenly."
                    ),
                )
            )

        explicit_triton_layers: list[str] = []
        if vm.attention_backend == AttentionBackend.TRITON:
            explicit_triton_layers.append("attention_backend=triton")
        if vm.gemm_backend == GemmBackend.TRITON:
            explicit_triton_layers.append("gemm_backend=triton")
        if vm.moe_runner_backend == MoeBackend.TRITON:
            explicit_triton_layers.append("moe_runner_backend=triton")
        if explicit_triton_layers:
            findings.append(
                BackendFinding(
                    rule_id="STAT-02",
                    severity="WARN",
                    vm_id=vm.vm_id,
                    detail=(
                        f"Explicit Triton fallback configured ({', '.join(explicit_triton_layers)}), "
                        "bypassing native CUDA FlashInfer/FA3/DeepGEMM/TRT-LLM kernels."
                    ),
                    remediation=(
                        "Switch to auto, fa3, flashinfer, trtllm_mla/trtllm_mha, or deepgemm "
                        "unless debugging a known kernel bug."
                    ),
                )
            )

        # STAT-03: DeepGEMM FP8 128-element tile alignment.
        uses_deepgemm_gemm = vm.gemm_backend == GemmBackend.DEEPGEMM or (
            workload.weight_dtype == QuantFormat.FP8_E4M3
            and vm.gemm_backend == GemmBackend.AUTO
        )
        uses_deepgemm_moe = vm.moe_runner_backend == MoeBackend.DEEPGEMM or (
            workload.weight_dtype == QuantFormat.FP8_E4M3
            and vm.moe_runner_backend == MoeBackend.AUTO
            and (workload.moe_intermediate_size is not None or workload.num_experts is not None)
        )
        if uses_deepgemm_gemm or uses_deepgemm_moe:
            if workload.hidden_size is not None and workload.hidden_size % 128 != 0:
                findings.append(
                    BackendFinding(
                        rule_id="STAT-03",
                        severity="ERROR",
                        vm_id=vm.vm_id,
                        detail=(
                            f"DeepGEMM FP8 requires hidden_size % 128 == 0, but "
                            f"{workload.model_id!r} has hidden_size={workload.hidden_size}."
                        ),
                        remediation=(
                            "Switch gemm_backend to cublaslt (or pad checkpoint dimensions to "
                            "multiples of 128) for non-128-aligned FP8 models."
                        ),
                    )
                )
            if (
                workload.moe_intermediate_size is not None
                and workload.moe_intermediate_size % 128 != 0
            ):
                findings.append(
                    BackendFinding(
                        rule_id="STAT-03",
                        severity="ERROR",
                        vm_id=vm.vm_id,
                        detail=(
                            f"DeepGEMM FP8 MoE requires moe_intermediate_size % 128 == 0, but "
                            f"{workload.model_id!r} has "
                            f"moe_intermediate_size={workload.moe_intermediate_size}."
                        ),
                        remediation=(
                            "Switch moe_runner_backend away from deepgemm (e.g. flashinfer_cutlass "
                            "or marlin) or align moe_intermediate_size to 128."
                        ),
                    )
                )

        # STAT-04: Marlin AWQ-INT4 64-element alignment.
        uses_marlin = (
            vm.gemm_backend == GemmBackend.MARLIN
            or vm.moe_runner_backend == MoeBackend.MARLIN
            or (
                workload.weight_dtype == QuantFormat.AWQ_INT4
                and vm.gemm_backend == GemmBackend.AUTO
            )
        )
        if uses_marlin and workload.hidden_size is not None and workload.hidden_size % 64 != 0:
            findings.append(
                BackendFinding(
                    rule_id="STAT-04",
                    severity="ERROR",
                    vm_id=vm.vm_id,
                    detail=(
                        f"Marlin AWQ-INT4 requires hidden_size % 64 == 0, but "
                        f"{workload.model_id!r} has hidden_size={workload.hidden_size}."
                    ),
                    remediation=(
                        "Use a 64-aligned checkpoint or select a compatible GEMM backend "
                        "(e.g. cublaslt with BF16/FP8 weights)."
                    ),
                )
            )

        # STAT-05: CUDA Graph disabled or 1g MIG (<=24 GiB) cuda_graph_max_bs > 32.
        if vm.disable_cuda_graph:
            findings.append(
                BackendFinding(
                    rule_id="STAT-05",
                    severity="WARN",
                    vm_id=vm.vm_id,
                    detail=(
                        "CUDA Graph capture is disabled (disable_cuda_graph=True), increasing "
                        "host Python dispatch overhead during decode."
                    ),
                    remediation=(
                        "Enable CUDA Graphs with bounded cuda_graph_max_bs (<=32 on <=24 GiB "
                        "1g MIG slices) unless explicitly debugging capture failures."
                    ),
                )
            )
        elif (
            vm.partition_mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG)
            and vm.mig_profile is not None
        ):
            mig_spec = profile.mig_profiles.get(vm.mig_profile)
            if (
                mig_spec is not None
                and mig_spec.compute_slices == 1
                and mig_spec.usable_hbm_gib <= 24.0
                and vm.cuda_graph_max_bs > 32
            ):
                findings.append(
                    BackendFinding(
                        rule_id="STAT-05",
                        severity="WARN",
                        vm_id=vm.vm_id,
                        detail=(
                            f"1g MIG profile {mig_spec.name!r} ({mig_spec.usable_hbm_gib:.2f} GiB "
                            f"<= 24 GiB) sets cuda_graph_max_bs={vm.cuda_graph_max_bs} > 32, "
                            "risking CUDA Graph pool OOM."
                        ),
                        remediation=(
                            "Cap cuda_graph_max_bs <= 32 (or set disable_cuda_graph=True) on "
                            "1g MIG slices with <= 24 GiB HBM."
                        ),
                    )
                )

    error_count = sum(1 for item in findings if item.severity == "ERROR")
    warn_count = sum(1 for item in findings if item.severity == "WARN")
    return BackendAuditReport(
        sku=profile.sku.value,
        sm_arch=sm_arch.value,
        vms_audited=len(config.vms),
        findings=tuple(findings),
        error_count=error_count,
        warn_count=warn_count,
    )
