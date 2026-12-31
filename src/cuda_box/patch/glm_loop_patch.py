# SPDX-License-Identifier: Apache-2.0
"""Surgical SGLang patch spec factory for GLM-5.4 fused looped-Transformer pass on CUDA.

Gate-1 Scope Notice:
  This module provides the Gate-1 kill-switch framework, CUDA Graph capture guard
  enforcement (CG-01..CG-05), fail-closed version/signature/SHA-256 verification
  plumbing, and a CPU NumPy reference handler (`glm_loop_fused_pass_patched`).
  Binding live upstream SGLang module hooks (`sglang.srt.models.*`) to compiled
  `.cubin` device kernels is deferred to Gate-2 once target SGLang container
  versions and function signatures are locked on physical NVIDIA Brev silicon.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from cuda_box.patch.registry import (
    NATIVE_FP4_ARCHES,
    SUPPORTED_CUDA_ARCHES,
    CudaGraphGuard,
    PatchSpec,
)
from cuda_box.planner.schema import SmArch

DEFAULT_GLM_LOOP_TARGET_MODULE = "sglang.srt.models.glm4_moe"
DEFAULT_GLM_LOOP_TARGET_ATTR = "glm_loop_fused_pass"


def glm_loop_fused_pass_patched(
    hidden_states: Any,
    *,
    pass_index: int = 0,
    mask_buffer: Any = None,
    output_buffer: Any = None,
    residual_scale: float = 1.0,
    stream: object = None,
    is_default_stream: bool = False,
    is_capturing: bool = False,
    eager_loaded: bool = True,
    has_python_tensor_branch: bool = False,
    workspace_preallocated: bool = True,
    dynamic_alloc_during_capture: bool = False,
    requires_native_fp4: bool = False,
    sm_arch: str | None = None,
) -> Any:
    """CPU-safe static-pass GLM loop step with zero Python tensor branching."""
    del (
        stream,
        is_default_stream,
        is_capturing,
        eager_loaded,
        has_python_tensor_branch,
        workspace_preallocated,
        dynamic_alloc_during_capture,
        requires_native_fp4,
        sm_arch,
    )
    states = np.asarray(hidden_states, dtype=np.float32)
    step_scale = np.float32(residual_scale / float(pass_index + 1))
    result = states + (states * step_scale)
    if mask_buffer is not None:
        mask_arr = np.asarray(mask_buffer, dtype=np.float32)
        result = result * mask_arr
    if output_buffer is not None and isinstance(output_buffer, np.ndarray):
        np.copyto(output_buffer, result)
        return output_buffer
    return result


def _extract_glm_loop_guard_context(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Extract CUDA Graph capture guard fields from glm_loop_fused_pass call arguments."""
    del args
    ctx: dict[str, Any] = {
        "eager_loaded": kwargs.get("eager_loaded", True),
        "is_capturing": kwargs.get("is_capturing", False),
        "stream": kwargs.get("stream"),
        "is_default_stream": kwargs.get("is_default_stream", False),
        "pass_index": kwargs.get("pass_index", 0),
        "mask_buffer": kwargs.get("mask_buffer"),
        "has_python_tensor_branch": kwargs.get("has_python_tensor_branch", False),
        "output_buffer": kwargs.get("output_buffer"),
        "workspace_preallocated": kwargs.get("workspace_preallocated", True),
        "dynamic_alloc_during_capture": kwargs.get("dynamic_alloc_during_capture", False),
        "requires_native_fp4": kwargs.get("requires_native_fp4", False),
    }
    if kwargs.get("sm_arch") is not None:
        ctx["sm_arch"] = kwargs["sm_arch"]
    return ctx


def build_glm_loop_patch_spec(
    target_module: str | object = DEFAULT_GLM_LOOP_TARGET_MODULE,
    target_attr: str = DEFAULT_GLM_LOOP_TARGET_ATTR,
    *,
    patched_fn: Callable[..., Any] | None = None,
    sm_arch: str = SmArch.SM_103A.value,
    sm_arch_resolver: Callable[[], str] | None = None,
    backend_available: Callable[[], bool] | None = None,
    precondition_check: Callable[..., bool] | None = None,
    require_explicit_stream: bool = False,
    supported_arches: frozenset[str] = SUPPORTED_CUDA_ARCHES,
    native_fp4_arches: frozenset[str] = NATIVE_FP4_ARCHES,
    expected_package: str | None = None,
    min_version: str | None = None,
    max_version: str | None = None,
    expected_params: tuple[str, ...] | None = None,
    target_sha256: str | None = None,
    version_resolver: Callable[[str], str | None] | None = None,
) -> PatchSpec:
    """Create a PatchSpec binding glm_loop_fused_pass onto a target module or object."""
    guard = CudaGraphGuard(
        require_explicit_stream=require_explicit_stream,
        supported_arches=supported_arches,
        native_fp4_arches=native_fp4_arches,
    )
    return PatchSpec(
        name="glm_loop",
        target_module=target_module,
        target_attr=target_attr,
        patched_fn=glm_loop_fused_pass_patched if patched_fn is None else patched_fn,
        supported_arches=supported_arches,
        sm_arch=sm_arch,
        sm_arch_resolver=sm_arch_resolver,
        backend_available=backend_available,
        precondition_check=precondition_check,
        cuda_graph_guard=guard,
        guard_context_extractor=_extract_glm_loop_guard_context,
        expected_package=expected_package,
        min_version=min_version,
        max_version=max_version,
        expected_params=expected_params,
        target_sha256=target_sha256,
        version_resolver=version_resolver,
    )
