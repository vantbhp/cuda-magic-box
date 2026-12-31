# SPDX-License-Identifier: Apache-2.0
"""Offline Gate-1 CUDA SASS auditor and single-source C++20 CPU parity bridge."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cuda_box.verifier.parity_bridge import (
        CpuParityBridge,
        DtypeMode,
        GateMode,
        ShardMode,
        compile_cpu_parity_bridge,
        get_parity_bridge,
    )
    from cuda_box.verifier.sass_auditor import (
        CubinAuditReport,
        KernelSassAudit,
        OpcodeStats,
        PtxasKernelStats,
        SassRuleResult,
        audit_cubin,
        audit_kernel,
        audit_sass_and_resources,
        compute_hopper_blackwell_occupancy,
        parse_cuobjdump_res_usage,
        parse_ptxas_log,
        parse_sass,
    )

__all__ = [
    "CpuParityBridge",
    "CubinAuditReport",
    "DtypeMode",
    "GateMode",
    "KernelSassAudit",
    "OpcodeStats",
    "PtxasKernelStats",
    "SassRuleResult",
    "ShardMode",
    "audit_cubin",
    "audit_kernel",
    "audit_sass_and_resources",
    "compile_cpu_parity_bridge",
    "compute_hopper_blackwell_occupancy",
    "get_parity_bridge",
    "parse_cuobjdump_res_usage",
    "parse_ptxas_log",
    "parse_sass",
]

_EXPORTS: dict[str, str] = {
    "CpuParityBridge": "cuda_box.verifier.parity_bridge",
    "DtypeMode": "cuda_box.verifier.parity_bridge",
    "GateMode": "cuda_box.verifier.parity_bridge",
    "ShardMode": "cuda_box.verifier.parity_bridge",
    "compile_cpu_parity_bridge": "cuda_box.verifier.parity_bridge",
    "get_parity_bridge": "cuda_box.verifier.parity_bridge",
    "CubinAuditReport": "cuda_box.verifier.sass_auditor",
    "KernelSassAudit": "cuda_box.verifier.sass_auditor",
    "OpcodeStats": "cuda_box.verifier.sass_auditor",
    "PtxasKernelStats": "cuda_box.verifier.sass_auditor",
    "SassRuleResult": "cuda_box.verifier.sass_auditor",
    "audit_cubin": "cuda_box.verifier.sass_auditor",
    "audit_kernel": "cuda_box.verifier.sass_auditor",
    "audit_sass_and_resources": "cuda_box.verifier.sass_auditor",
    "compute_hopper_blackwell_occupancy": "cuda_box.verifier.sass_auditor",
    "parse_cuobjdump_res_usage": "cuda_box.verifier.sass_auditor",
    "parse_ptxas_log": "cuda_box.verifier.sass_auditor",
    "parse_sass": "cuda_box.verifier.sass_auditor",
}


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    return getattr(mod, name)
