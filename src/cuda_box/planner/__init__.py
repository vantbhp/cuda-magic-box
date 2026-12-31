# SPDX-License-Identifier: Apache-2.0
"""GPU Hypervisor planner schema, HBM/KV/MIG/MPS calculator, and deployment artifact emitter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cuda_box.planner.schema import (
    BYTES_PER_GB_DEC,
    BYTES_PER_GIB,
    DEC_GB_TO_GIB,
    AiVmSpec,
    AttentionBackend,
    CudaSKU,
    Diagnostic,
    EngramPlacement,
    EngramSpec,
    GemmBackend,
    GpuPhysicalPlan,
    HypervisorStackConfig,
    InterconnectFabric,
    IsolationMode,
    LoopTransformerSpec,
    MemoryDomainPlan,
    MigPlacement,
    ModelWorkloadSpec,
    MoeBackend,
    PartitionMode,
    PlanResult,
    QuantFormat,
    ResolvedBackends,
    Severity,
    SmArch,
    StrictModel,
    VmPlanResult,
    VmStatus,
)

if TYPE_CHECKING:
    from cuda_box.planner.calculator import (
        ENGRAM_BYTES_PER_PARAM,
        QUANT_BYTES_PER_PARAM,
        compute_vm_private_overhead_gib,
        load_stack_config,
        mig_slice_env_var,
        plan_stack,
        resolve_vm_backends,
    )
    from cuda_box.planner.emitter import EmitFormat, emit_stack_artifacts
    from cuda_box.planner.mesh_export import (
        build_mesh_export_document,
        export_mesh_file,
        render_mesh_export_yaml,
    )

_LAZY_CALCULATOR_EXPORTS: frozenset[str] = frozenset(
    {
        "ENGRAM_BYTES_PER_PARAM",
        "QUANT_BYTES_PER_PARAM",
        "compute_vm_private_overhead_gib",
        "load_stack_config",
        "mig_slice_env_var",
        "plan_stack",
        "resolve_vm_backends",
    }
)
_LAZY_EMITTER_EXPORTS: frozenset[str] = frozenset({"EmitFormat", "emit_stack_artifacts"})
_LAZY_MESH_EXPORTS: frozenset[str] = frozenset(
    {"build_mesh_export_document", "export_mesh_file", "render_mesh_export_yaml"}
)


def __getattr__(name: str) -> Any:
    """Lazily resolve calculator/emitter/mesh_export symbols to avoid import cycles."""
    if name in _LAZY_CALCULATOR_EXPORTS:
        from cuda_box.planner import calculator

        return getattr(calculator, name)
    if name in _LAZY_EMITTER_EXPORTS:
        from cuda_box.planner import emitter

        return getattr(emitter, name)
    if name in _LAZY_MESH_EXPORTS:
        from cuda_box.planner import mesh_export

        return getattr(mesh_export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AiVmSpec",
    "AttentionBackend",
    "BYTES_PER_GB_DEC",
    "BYTES_PER_GIB",
    "CudaSKU",
    "DEC_GB_TO_GIB",
    "Diagnostic",
    "ENGRAM_BYTES_PER_PARAM",
    "EmitFormat",
    "EngramPlacement",
    "EngramSpec",
    "GemmBackend",
    "GpuPhysicalPlan",
    "HypervisorStackConfig",
    "InterconnectFabric",
    "IsolationMode",
    "LoopTransformerSpec",
    "MemoryDomainPlan",
    "MigPlacement",
    "ModelWorkloadSpec",
    "MoeBackend",
    "PartitionMode",
    "PlanResult",
    "QUANT_BYTES_PER_PARAM",
    "QuantFormat",
    "ResolvedBackends",
    "Severity",
    "SmArch",
    "StrictModel",
    "VmPlanResult",
    "VmStatus",
    "build_mesh_export_document",
    "compute_vm_private_overhead_gib",
    "emit_stack_artifacts",
    "export_mesh_file",
    "load_stack_config",
    "mig_slice_env_var",
    "plan_stack",
    "render_mesh_export_yaml",
    "resolve_vm_backends",
]
