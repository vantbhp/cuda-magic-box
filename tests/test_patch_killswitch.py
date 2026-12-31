# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SGLang CUDA patch kill-switch, idempotent registry, and 5 CUDA Graph guards."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cuda_box.patch import (
    ENV_AUTOPATCH,
    ENV_PATCH_ENGRAM,
    ENV_PATCH_GLM_LOOP,
    ENV_STRICT_CUDA_GRAPH,
    ENV_USE_PATCH,
    NATIVE_FP4_ARCHES,
    SUPPORTED_CUDA_ARCHES,
    CudaGraphGuard,
    CudaGraphGuardError,
    PatchConfig,
    PatchRegistry,
    build_engram_patch_spec,
    build_glm_loop_patch_spec,
    create_default_registry,
)
from cuda_box.planner.schema import SmArch


def _make_fake_modules() -> tuple[
    SimpleNamespace, SimpleNamespace, Callable[..., Any], Callable[..., Any]
]:
    def orig_engram(table: Any, indices: Any, **kwargs: Any) -> str:
        del table, indices, kwargs
        return "vanilla_engram"

    def orig_glm(hidden_states: Any, **kwargs: Any) -> str:
        del hidden_states, kwargs
        return "vanilla_glm"

    mod_engram = SimpleNamespace(engram_hbm_gather=orig_engram)
    mod_glm = SimpleNamespace(glm_loop_fused_pass=orig_glm)
    return mod_engram, mod_glm, orig_engram, orig_glm


def test_patch_config_defaults_and_granular_toggles() -> None:
    default_cfg = PatchConfig.from_env({})
    assert default_cfg.use_patch is False
    assert default_cfg.patch_engram is True
    assert default_cfg.patch_glm_loop is True
    assert default_cfg.strict_cuda_graph is True
    assert default_cfg.autopatch is False
    assert default_cfg.is_kernel_enabled("engram") is False
    assert default_cfg.is_kernel_enabled("glm_loop") is False
    assert default_cfg.is_enabled("custom_fp4") is False

    master_off = PatchConfig.from_env(
        {
            ENV_USE_PATCH: "0",
            ENV_PATCH_ENGRAM: "1",
            ENV_PATCH_GLM_LOOP: "1",
            "CUDA_BOX_PATCH_CUSTOM_FP4": "1",
        }
    )
    assert master_off.is_kernel_enabled("engram") is False
    assert master_off.is_kernel_enabled("glm_loop") is False
    assert master_off.is_enabled("custom_fp4") is False

    granular = PatchConfig.from_env(
        {
            ENV_USE_PATCH: "1",
            ENV_PATCH_ENGRAM: "0",
            ENV_PATCH_GLM_LOOP: "1",
            ENV_AUTOPATCH: "true",
            ENV_STRICT_CUDA_GRAPH: "0",
            "CUDA_BOX_PATCH_DEEPGEMM_FP8": "0",
            "CUDA_BOX_PATCH_FLASHINFER_NVFP4": "yes",
        }
    )
    assert granular.use_patch is True
    assert granular.autopatch is True
    assert granular.strict_cuda_graph is False
    assert granular.is_kernel_enabled("engram") is False
    assert granular.is_enabled("engram_hbm_gather") is False
    assert granular.is_kernel_enabled("glm_loop") is True
    assert granular.is_enabled("glm_loop_fused_pass") is True
    assert granular.is_kernel_enabled("deepgemm_fp8") is False
    assert granular.is_enabled("flashinfer_nvfp4") is True
    assert granular.is_kernel_enabled("unlisted_kernel") is True


def test_killswitch_default_unset_and_zero_route_to_vanilla() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    registry = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
        sm_arch=SmArch.SM_103A.value,
    )

    table = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    indices = np.array([2, 0], dtype=np.int64)
    hidden = np.array([2.0, 4.0], dtype=np.float32)

    # Unset env -> default OFF -> 100% vanilla bypass
    registry.apply(env={})
    assert registry.status() == {
        "engram": "bypassed_killswitch",
        "glm_loop": "bypassed_killswitch",
    }
    assert mod_engram.engram_hbm_gather(table, indices) == "vanilla_engram"
    assert mod_glm.glm_loop_fused_pass(hidden, pass_index=0) == "vanilla_glm"

    # Explicit CUDA_BOX_USE_PATCH=0 -> 100% vanilla bypass
    registry.apply(env={ENV_USE_PATCH: "0"})
    assert mod_engram.engram_hbm_gather(table, indices) == "vanilla_engram"
    assert mod_glm.glm_loop_fused_pass(hidden, pass_index=0) == "vanilla_glm"

    tel = registry.all_telemetry()
    assert tel["engram"].vanilla_killswitch_calls == 2
    assert tel["engram"].patched_calls == 0
    assert tel["engram"].total_calls == 2
    assert tel["glm_loop"].vanilla_killswitch_calls == 2
    assert tel["glm_loop"].patched_calls == 0
    assert tel["glm_loop"].total_calls == 2

    # Hot-flip master kill-switch = 1 -> patched kernels active without re-wrapping
    registry.apply(env={ENV_USE_PATCH: "1"})
    assert registry.status() == {"engram": "applied", "glm_loop": "applied"}

    out_buf = np.zeros((2, 2), dtype=np.float32)
    gathered = mod_engram.engram_hbm_gather(
        table,
        indices,
        weights=np.array([2.0, 0.5], dtype=np.float32),
        output_buffer=out_buf,
    )
    assert gathered is out_buf
    np.testing.assert_allclose(gathered, np.array([[10.0, 12.0], [0.5, 1.0]], dtype=np.float32))

    looped = mod_glm.glm_loop_fused_pass(hidden, pass_index=1, residual_scale=1.0)
    np.testing.assert_allclose(looped, np.array([3.0, 6.0], dtype=np.float32))

    tel2 = registry.all_telemetry()
    assert tel2["engram"].patched_calls == 1
    assert tel2["engram"].total_calls == 3
    assert tel2["glm_loop"].patched_calls == 1
    assert tel2["glm_loop"].total_calls == 3


def test_per_kernel_granular_toggle_bypasses_only_disabled_kernel() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    registry = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
        sm_arch=SmArch.SM_100A.value,
    )

    registry.apply(
        env={
            ENV_USE_PATCH: "1",
            ENV_PATCH_ENGRAM: "0",
            ENV_PATCH_GLM_LOOP: "1",
        }
    )
    assert registry.status() == {
        "engram": "bypassed_killswitch",
        "glm_loop": "applied",
    }

    table = np.ones((2, 2), dtype=np.float32)
    assert mod_engram.engram_hbm_gather(table, [0]) == "vanilla_engram"

    hidden = np.array([4.0, 8.0], dtype=np.float32)
    looped = mod_glm.glm_loop_fused_pass(hidden, pass_index=0)
    np.testing.assert_allclose(looped, np.array([8.0, 16.0], dtype=np.float32))

    tel = registry.all_telemetry()
    assert tel["engram"].vanilla_killswitch_calls == 1
    assert tel["engram"].patched_calls == 0
    assert tel["glm_loop"].patched_calls == 1
    assert tel["glm_loop"].vanilla_killswitch_calls == 0


def test_idempotent_repeated_apply_hot_flip_and_exact_revert() -> None:
    mod_engram, mod_glm, orig_engram, orig_glm = _make_fake_modules()
    registry = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
    )

    handles_1 = registry.apply(env={ENV_USE_PATCH: "1"})
    wrapped_engram_1 = mod_engram.engram_hbm_gather
    wrapped_glm_1 = mod_glm.glm_loop_fused_pass
    assert getattr(wrapped_engram_1, "_cuda_box_patch_name", None) == "engram"
    assert getattr(wrapped_glm_1, "_cuda_box_patch_name", None) == "glm_loop"

    # Repeated apply must NOT double-wrap
    handles_2 = registry.apply(env={ENV_USE_PATCH: "1"})
    assert mod_engram.engram_hbm_gather is wrapped_engram_1
    assert mod_glm.glm_loop_fused_pass is wrapped_glm_1
    assert getattr(mod_engram.engram_hbm_gather, "__wrapped__", None) is orig_engram
    assert getattr(mod_glm.glm_loop_fused_pass, "__wrapped__", None) is orig_glm
    assert handles_1[0].wrapped_fn is handles_2[0].wrapped_fn

    # Hot-flip kill-switch OFF without re-wrapping
    registry.apply(env={ENV_USE_PATCH: "0"})
    assert mod_engram.engram_hbm_gather is wrapped_engram_1
    assert mod_engram.engram_hbm_gather(np.zeros((2, 2), dtype=np.float32), [0]) == "vanilla_engram"
    assert registry.get_telemetry("engram").vanilla_killswitch_calls == 1

    # Hot-flip back ON without re-wrapping; single call increments patched_calls by exactly 1
    registry.apply(env={ENV_USE_PATCH: "1"})
    assert mod_engram.engram_hbm_gather is wrapped_engram_1
    mod_engram.engram_hbm_gather(np.zeros((2, 2), dtype=np.float32), [0])
    assert registry.get_telemetry("engram").patched_calls == 1

    # Exact revert restores original function identity (`is`)
    registry.revert()
    assert mod_engram.engram_hbm_gather is orig_engram
    assert mod_glm.glm_loop_fused_pass is orig_glm
    assert registry.status() == {"engram": "reverted", "glm_loop": "reverted"}
    assert mod_engram.engram_hbm_gather(np.zeros((2, 2)), [0]) == "vanilla_engram"


def test_failsafe_fallbacks_and_missing_sglang_target_unavailable() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    registry = PatchRegistry()
    # Stage 2 fallback: unsupported SM arch (Ampere sm_80)
    registry.register(build_engram_patch_spec(target_module=mod_engram, sm_arch="sm_80"))
    # Stage 3 fallback: backend unavailable
    registry.register(
        build_glm_loop_patch_spec(
            target_module=mod_glm,
            sm_arch=SmArch.SM_103A.value,
            backend_available=lambda: False,
        )
    )

    registry.apply(env={ENV_USE_PATCH: "1"})
    assert mod_engram.engram_hbm_gather(np.ones((2, 2)), [0]) == "vanilla_engram"
    assert mod_glm.glm_loop_fused_pass(np.ones((2,)), pass_index=0) == "vanilla_glm"

    tel = registry.all_telemetry()
    assert tel["engram"].vanilla_fallback_calls == 1
    assert tel["engram"].patched_calls == 0
    assert tel["glm_loop"].vanilla_fallback_calls == 1
    assert tel["glm_loop"].patched_calls == 0

    # Stage 4 precondition fallback
    mod_pre, _, _, _ = _make_fake_modules()
    pre_reg = PatchRegistry()
    pre_reg.register(
        build_engram_patch_spec(
            target_module=mod_pre,
            sm_arch=SmArch.SM_100A.value,
            precondition_check=lambda *a, **kw: False,
        )
    )
    pre_reg.apply(env={ENV_USE_PATCH: "1"})
    assert mod_pre.engram_hbm_gather(np.ones((2, 2)), [0]) == "vanilla_engram"
    assert pre_reg.get_telemetry("engram").vanilla_fallback_calls == 1

    # Missing live SGLang module fails gracefully with status="target_unavailable"
    live_reg = create_default_registry()
    handles = live_reg.apply(env={ENV_USE_PATCH: "1"})
    assert all(not h.active for h in handles)
    assert live_reg.status() == {
        "engram": "target_unavailable",
        "glm_loop": "target_unavailable",
    }


def test_all_5_cuda_graph_guards_direct() -> None:
    assert isinstance(SUPPORTED_CUDA_ARCHES, frozenset)
    assert isinstance(NATIVE_FP4_ARCHES, frozenset)
    assert set(SUPPORTED_CUDA_ARCHES) == {"sm_90a", "sm_100a", "sm_103a"}
    assert set(NATIVE_FP4_ARCHES) == {"sm_100a", "sm_103a"}

    guard = CudaGraphGuard(require_explicit_stream=True)
    fake_stream = object()
    nonzero_raw_stream = 0x7F001234
    out_buf = np.zeros((4,), dtype=np.float32)
    mask_buf = np.ones((4,), dtype=np.float32)

    # Valid Blackwell capture call with native FP4 passes all 5 guards
    guard.validate(
        sm_arch="sm_103a",
        eager_loaded=True,
        is_capturing=True,
        stream=fake_stream,
        is_default_stream=False,
        pass_index=1,
        mask_buffer=mask_buf,
        has_python_tensor_branch=False,
        output_buffer=out_buf,
        workspace_preallocated=True,
        dynamic_alloc_during_capture=False,
        requires_native_fp4=True,
    )
    # Valid Hopper capture call without native FP4 and non-zero integer stream passes
    guard.validate(
        sm_arch="sm_90a",
        eager_loaded=True,
        is_capturing=True,
        stream=nonzero_raw_stream,
        output_buffer=out_buf,
        requires_native_fp4=False,
    )

    # CG-01: lazy JIT (eager_loaded=False) under capture
    with pytest.raises(CudaGraphGuardError, match="CG-01"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=False,
            is_capturing=True,
            stream=fake_stream,
            output_buffer=out_buf,
        )

    # CG-02a: stream=None
    with pytest.raises(CudaGraphGuardError, match="CG-02"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=True,
            is_capturing=False,
            stream=None,
        )

    # CG-02b: legacy CUDA default stream 0
    with pytest.raises(CudaGraphGuardError, match="CG-02"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=True,
            is_capturing=True,
            stream=0,
            output_buffer=out_buf,
        )

    # CG-02c: explicit is_default_stream=True
    with pytest.raises(CudaGraphGuardError, match="CG-02"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=True,
            is_capturing=True,
            stream=fake_stream,
            is_default_stream=True,
            output_buffer=out_buf,
        )

    # CG-03a: Python tensor branch
    with pytest.raises(CudaGraphGuardError, match="CG-03"):
        guard.validate(
            sm_arch="sm_103a",
            stream=fake_stream,
            has_python_tensor_branch=True,
        )

    # CG-03b: bool pass_index (rejected even though bool subclasses int)
    with pytest.raises(CudaGraphGuardError, match="CG-03"):
        guard.validate(
            sm_arch="sm_103a",
            stream=fake_stream,
            pass_index=True,
        )

    # CG-03c: negative int and non-int pass_index
    with pytest.raises(CudaGraphGuardError, match="CG-03"):
        guard.validate(
            sm_arch="sm_103a",
            stream=fake_stream,
            pass_index=-1,
        )
    with pytest.raises(CudaGraphGuardError, match="CG-03"):
        guard.validate(
            sm_arch="sm_103a",
            stream=fake_stream,
            pass_index=1.5,
        )

    # CG-03d: bool mask_buffer
    with pytest.raises(CudaGraphGuardError, match="CG-03"):
        guard.validate(
            sm_arch="sm_103a",
            stream=fake_stream,
            mask_buffer=False,
        )

    # CG-04a: missing output_buffer under capture
    with pytest.raises(CudaGraphGuardError, match="CG-04"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=True,
            is_capturing=True,
            stream=fake_stream,
            output_buffer=None,
        )

    # CG-04b: workspace_preallocated=False under capture
    with pytest.raises(CudaGraphGuardError, match="CG-04"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=True,
            is_capturing=True,
            stream=fake_stream,
            output_buffer=out_buf,
            workspace_preallocated=False,
        )

    # CG-04c: dynamic_alloc_during_capture=True under capture
    with pytest.raises(CudaGraphGuardError, match="CG-04"):
        guard.validate(
            sm_arch="sm_103a",
            eager_loaded=True,
            is_capturing=True,
            stream=fake_stream,
            output_buffer=out_buf,
            dynamic_alloc_during_capture=True,
        )

    # CG-05a: unsupported Ampere sm_80
    with pytest.raises(CudaGraphGuardError, match="CG-05"):
        guard.validate(
            sm_arch="sm_80",
            stream=fake_stream,
        )

    # CG-05b: Hopper sm_90a lacks native FP4 Tensor Cores
    with pytest.raises(CudaGraphGuardError, match="CG-05"):
        guard.validate(
            sm_arch="sm_90a",
            stream=fake_stream,
            requires_native_fp4=True,
        )


@pytest.mark.parametrize(
    ("guard_tag", "bad_kwargs", "spec_arch"),
    [
        (
            "CG-01",
            {"is_capturing": True, "eager_loaded": False, "stream": object(), "output_buffer": np.zeros((4,), dtype=np.float32)},
            SmArch.SM_103A.value,
        ),
        (
            "CG-02",
            {"is_capturing": True, "stream": None, "output_buffer": np.zeros((4,), dtype=np.float32)},
            SmArch.SM_103A.value,
        ),
        (
            "CG-02",
            {"is_capturing": True, "stream": 0, "output_buffer": np.zeros((4,), dtype=np.float32)},
            SmArch.SM_103A.value,
        ),
        (
            "CG-02",
            {"is_capturing": True, "stream": object(), "is_default_stream": True, "output_buffer": np.zeros((4,), dtype=np.float32)},
            SmArch.SM_103A.value,
        ),
        (
            "CG-03",
            {"stream": object(), "has_python_tensor_branch": True},
            SmArch.SM_103A.value,
        ),
        (
            "CG-03",
            {"stream": object(), "pass_index": True},
            SmArch.SM_103A.value,
        ),
        (
            "CG-03",
            {"stream": object(), "mask_buffer": True},
            SmArch.SM_103A.value,
        ),
        (
            "CG-04",
            {"is_capturing": True, "stream": object(), "output_buffer": None},
            SmArch.SM_103A.value,
        ),
        (
            "CG-04",
            {"is_capturing": True, "stream": object(), "output_buffer": np.zeros((4,), dtype=np.float32), "workspace_preallocated": False},
            SmArch.SM_103A.value,
        ),
        (
            "CG-04",
            {"is_capturing": True, "stream": object(), "output_buffer": np.zeros((4,), dtype=np.float32), "dynamic_alloc_during_capture": True},
            SmArch.SM_103A.value,
        ),
        (
            "CG-05",
            {"stream": object(), "sm_arch": "sm_80"},
            SmArch.SM_103A.value,
        ),
        (
            "CG-05",
            {"stream": object(), "requires_native_fp4": True},
            SmArch.SM_90A.value,
        ),
    ],
)
def test_all_5_cuda_graph_guards_via_registry_strict_and_fallback(
    guard_tag: str,
    bad_kwargs: dict[str, Any],
    spec_arch: str,
) -> None:
    _, mod_glm, _, _ = _make_fake_modules()
    reg = PatchRegistry()
    reg.register(
        build_glm_loop_patch_spec(
            target_module=mod_glm,
            sm_arch=spec_arch,
            require_explicit_stream=True,
        )
    )

    hidden = np.ones((4,), dtype=np.float32)

    # Strict CUDA Graph mode (default=1) -> raises CudaGraphGuardError with CG-0X tag
    reg.apply(env={ENV_USE_PATCH: "1", ENV_STRICT_CUDA_GRAPH: "1"})
    with pytest.raises(CudaGraphGuardError, match=guard_tag):
        mod_glm.glm_loop_fused_pass(hidden, **bad_kwargs)
    assert reg.get_telemetry("glm_loop").patched_calls == 0
    assert reg.get_telemetry("glm_loop").vanilla_fallback_calls == 0

    # Non-strict mode (CUDA_BOX_STRICT_CUDA_GRAPH=0) -> falls back cleanly to vanilla
    reg.apply(env={ENV_USE_PATCH: "1", ENV_STRICT_CUDA_GRAPH: "0"})
    res = mod_glm.glm_loop_fused_pass(hidden, **bad_kwargs)
    assert res == "vanilla_glm"
    assert reg.get_telemetry("glm_loop").vanilla_fallback_calls == 1
    assert reg.get_telemetry("glm_loop").patched_calls == 0


def test_engram_and_glm_valid_capture_call_via_registry() -> None:
    mod_engram, mod_glm, _, _ = _make_fake_modules()
    reg = create_default_registry(
        engram_target=mod_engram,
        glm_loop_target=mod_glm,
        sm_arch=SmArch.SM_103A.value,
        require_explicit_stream=True,
    )
    reg.apply(env={ENV_USE_PATCH: "1", ENV_STRICT_CUDA_GRAPH: "1"})

    fake_stream = object()
    engram_out = np.zeros((2, 2), dtype=np.float32)
    table = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    res_engram = mod_engram.engram_hbm_gather(
        table,
        [1, 0],
        output_buffer=engram_out,
        stream=fake_stream,
        is_capturing=True,
        eager_loaded=True,
        workspace_preallocated=True,
        dynamic_alloc_during_capture=False,
        requires_native_fp4=True,
    )
    assert res_engram is engram_out
    np.testing.assert_allclose(res_engram, np.array([[3.0, 4.0], [1.0, 2.0]], dtype=np.float32))

    glm_out = np.zeros((4,), dtype=np.float32)
    mask_buf = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
    res_glm = mod_glm.glm_loop_fused_pass(
        np.ones((4,), dtype=np.float32),
        pass_index=1,
        mask_buffer=mask_buf,
        output_buffer=glm_out,
        stream=fake_stream,
        is_capturing=True,
        eager_loaded=True,
        workspace_preallocated=True,
        dynamic_alloc_during_capture=False,
        requires_native_fp4=True,
    )
    assert res_glm is glm_out
    np.testing.assert_allclose(res_glm, np.array([1.5, 0.0, 1.5, 1.5], dtype=np.float32))

    tel = reg.all_telemetry()
    assert tel["engram"].patched_calls == 1
    assert tel["glm_loop"].patched_calls == 1


def test_patch_spec_fail_closed_version_signature_and_sha256_checks() -> None:
    import hashlib
    import inspect

    mod_engram, _, orig_engram, _ = _make_fake_modules()
    exact_sha256 = hashlib.sha256(inspect.getsource(orig_engram).encode("utf-8")).hexdigest()

    # 1. Version mismatch fails closed and does NOT mutate target attribute
    reg_ver = PatchRegistry()
    reg_ver.register(
        build_engram_patch_spec(
            target_module=mod_engram,
            expected_package="sglang",
            min_version="0.4.9",
            max_version="0.5.0",
            version_resolver=lambda _pkg: "0.4.2",
        )
    )
    h_ver = reg_ver.apply(env={ENV_USE_PATCH: "1"})
    assert h_ver[0].active is False
    assert h_ver[0].status == "version_mismatch"
    assert mod_engram.engram_hbm_gather is orig_engram

    # 2. Missing expected parameter fails closed via inspect.signature
    reg_sig = PatchRegistry()
    reg_sig.register(
        build_engram_patch_spec(
            target_module=mod_engram,
            expected_params=("table", "indices", "nonexistent_param"),
        )
    )
    h_sig = reg_sig.apply(env={ENV_USE_PATCH: "1"})
    assert h_sig[0].active is False
    assert h_sig[0].status == "signature_mismatch"
    assert mod_engram.engram_hbm_gather is orig_engram

    # 3. Wrong SHA-256 fails closed
    reg_sha = PatchRegistry()
    reg_sha.register(
        build_engram_patch_spec(
            target_module=mod_engram,
            target_sha256="0" * 64,
        )
    )
    h_sha = reg_sha.apply(env={ENV_USE_PATCH: "1"})
    assert h_sha[0].active is False
    assert h_sha[0].status == "checksum_mismatch"
    assert mod_engram.engram_hbm_gather is orig_engram

    # 4. All 3 checks matching -> applies cleanly
    reg_ok = PatchRegistry()
    reg_ok.register(
        build_engram_patch_spec(
            target_module=mod_engram,
            expected_package="sglang",
            min_version="0.4.9",
            max_version="0.5.0",
            expected_params=("table", "indices"),
            target_sha256=exact_sha256,
            version_resolver=lambda _pkg: "0.4.9.post2",
        )
    )
    h_ok = reg_ok.apply(env={ENV_USE_PATCH: "1"})
    assert h_ok[0].active is True
    assert h_ok[0].status == "applied"
    reg_ok.revert()
    assert mod_engram.engram_hbm_gather is orig_engram
