# SPDX-License-Identifier: Apache-2.0
"""Surgical SGLang patch kill-switch, idempotent registry, and 5 CUDA Graph capture guards."""

from __future__ import annotations

from cuda_box.patch.engram_patch import (
    DEFAULT_ENGRAM_TARGET_ATTR,
    DEFAULT_ENGRAM_TARGET_MODULE,
    build_engram_patch_spec,
    engram_hbm_gather_patched,
)
from cuda_box.patch.glm_loop_patch import (
    DEFAULT_GLM_LOOP_TARGET_ATTR,
    DEFAULT_GLM_LOOP_TARGET_MODULE,
    build_glm_loop_patch_spec,
    glm_loop_fused_pass_patched,
)
from cuda_box.patch.killswitch import (
    ENV_AUTOPATCH,
    ENV_PATCH_ENGRAM,
    ENV_PATCH_GLM_LOOP,
    ENV_STRICT_CUDA_GRAPH,
    ENV_USE_PATCH,
    PatchConfig,
)
from cuda_box.patch.registry import (
    NATIVE_FP4_ARCHES,
    SUPPORTED_CUDA_ARCHES,
    CudaGraphGuard,
    CudaGraphGuardError,
    PatchHandle,
    PatchRegistry,
    PatchSpec,
    PatchTelemetry,
    PatchTelemetrySnapshot,
)
from cuda_box.planner.schema import SmArch


def create_default_registry(
    *,
    engram_target: str | object = DEFAULT_ENGRAM_TARGET_MODULE,
    glm_loop_target: str | object = DEFAULT_GLM_LOOP_TARGET_MODULE,
    sm_arch: str = SmArch.SM_103A.value,
    require_explicit_stream: bool = False,
) -> PatchRegistry:
    """Create a PatchRegistry pre-registered with Engram and GLM-Loop patch specs."""
    registry = PatchRegistry()
    registry.register(
        build_engram_patch_spec(
            target_module=engram_target,
            sm_arch=sm_arch,
            require_explicit_stream=require_explicit_stream,
        )
    )
    registry.register(
        build_glm_loop_patch_spec(
            target_module=glm_loop_target,
            sm_arch=sm_arch,
            require_explicit_stream=require_explicit_stream,
        )
    )
    return registry


__all__ = [
    "DEFAULT_ENGRAM_TARGET_ATTR",
    "DEFAULT_ENGRAM_TARGET_MODULE",
    "DEFAULT_GLM_LOOP_TARGET_ATTR",
    "DEFAULT_GLM_LOOP_TARGET_MODULE",
    "ENV_AUTOPATCH",
    "ENV_PATCH_ENGRAM",
    "ENV_PATCH_GLM_LOOP",
    "ENV_STRICT_CUDA_GRAPH",
    "ENV_USE_PATCH",
    "NATIVE_FP4_ARCHES",
    "SUPPORTED_CUDA_ARCHES",
    "CudaGraphGuard",
    "CudaGraphGuardError",
    "PatchConfig",
    "PatchHandle",
    "PatchRegistry",
    "PatchSpec",
    "PatchTelemetry",
    "PatchTelemetrySnapshot",
    "build_engram_patch_spec",
    "build_glm_loop_patch_spec",
    "create_default_registry",
    "engram_hbm_gather_patched",
    "glm_loop_fused_pass_patched",
]
