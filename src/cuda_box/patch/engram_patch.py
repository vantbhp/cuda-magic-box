# SPDX-License-Identifier: Apache-2.0
"""Surgical SGLang patch spec factory for DeepSeek Engram HBM gather on NVIDIA Hopper/Blackwell.

Gate-1 Scope Notice:
  This module provides the Gate-1 kill-switch framework, CUDA Graph capture guard
  enforcement (CG-01..CG-05), fail-closed version/signature/SHA-256 verification
  plumbing, and a CPU NumPy reference handler (`engram_hbm_gather_patched`).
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

DEFAULT_ENGRAM_TARGET_MODULE = "sglang.srt.models.deepseek_v2"
DEFAULT_ENGRAM_TARGET_ATTR = "engram_hbm_gather"


def engram_hbm_gather_patched(
    table: Any,
    indices: Any,
    *,
    weights: Any = None,
    output_buffer: Any = None,
    stream: object = None,
    is_default_stream: bool = False,
    is_capturing: bool = False,
    eager_loaded: bool = True,
    pass_index: int = 0,
    mask_buffer: object = None,
    has_python_tensor_branch: bool = False,
    workspace_preallocated: bool = True,
    dynamic_alloc_during_capture: bool = False,
    requires_native_fp4: bool = False,
    sm_arch: str | None = None,
) -> Any:
    """CPU-safe vectorized Engram HBM gather kernel with in-place output_buffer support."""
    del (
        stream,
        is_default_stream,
        is_capturing,
        eager_loaded,
        pass_index,
        mask_buffer,
        has_python_tensor_branch,
        workspace_preallocated,
        dynamic_alloc_during_capture,
        requires_native_fp4,
        sm_arch,
    )
    table_arr = np.asarray(table)
    idx_arr = np.asarray(indices, dtype=np.int64)
    gathered = table_arr[idx_arr]
    if weights is not None:
        weight_arr = np.asarray(weights, dtype=gathered.dtype)
        while weight_arr.ndim < gathered.ndim:
            weight_arr = weight_arr[..., np.newaxis]
        gathered = gathered * weight_arr
    if output_buffer is not None and isinstance(output_buffer, np.ndarray):
        np.copyto(output_buffer, gathered)
        return output_buffer
    return gathered


def _extract_engram_guard_context(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Extract CUDA Graph capture guard fields from engram_hbm_gather call arguments."""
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


def build_engram_patch_spec(
    target_module: str | object = DEFAULT_ENGRAM_TARGET_MODULE,
    target_attr: str = DEFAULT_ENGRAM_TARGET_ATTR,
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
    """Create a PatchSpec binding engram_hbm_gather onto a target module or object."""
    guard = CudaGraphGuard(
        require_explicit_stream=require_explicit_stream,
        supported_arches=supported_arches,
        native_fp4_arches=native_fp4_arches,
    )
    return PatchSpec(
        name="engram",
        target_module=target_module,
        target_attr=target_attr,
        patched_fn=engram_hbm_gather_patched if patched_fn is None else patched_fn,
        supported_arches=supported_arches,
        sm_arch=sm_arch,
        sm_arch_resolver=sm_arch_resolver,
        backend_available=backend_available,
        precondition_check=precondition_check,
        cuda_graph_guard=guard,
        guard_context_extractor=_extract_engram_guard_context,
        expected_package=expected_package,
        min_version=min_version,
        max_version=max_version,
        expected_params=expected_params,
        target_sha256=target_sha256,
        version_resolver=version_resolver,
    )
