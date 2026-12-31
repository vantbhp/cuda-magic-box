# SPDX-License-Identifier: Apache-2.0
"""Typed ctypes bridge to the single-source ISO C++20 CPU parity library.

Automatically locates or compiles `build/libcmb_cpu_parity.{so,dylib}` using
`c++`/`clang++`/`g++` with strict IEEE 754 flags:
  `-std=c++20 -O2 -Wall -Wextra -Wpedantic -ffp-contract=off -fno-fast-math -shared -fPIC`
and transparently rebuilds if `kernels/cpu_parity_bridge.cpp` or
`kernels/include/cmb_math_core.hpp` is newer than the compiled shared object.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class DtypeMode(IntEnum):
    """Engram table storage dtype matching `cmb::DtypeMode`."""

    BF16 = 0
    FP16 = 1
    FP8_OCP_E4M3 = 2


class GateMode(IntEnum):
    """Engram fused activation/gating mode matching `cmb::GateMode`."""

    NONE = 0
    SILU = 1
    SIGMOID = 2


class ShardMode(IntEnum):
    """Engram distributed table sharding mode matching `cmb::ShardMode`."""

    COLUMN = 0
    ROW = 1


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _shared_lib_filename() -> str:
    return "libcmb_cpu_parity.dylib" if sys.platform == "darwin" else "libcmb_cpu_parity.so"


def _find_cxx_compiler() -> str:
    env_cxx = os.environ.get("CXX")
    candidates: list[str] = []
    if env_cxx:
        candidates.append(env_cxx)
    candidates.extend(["c++", "clang++", "g++"])
    for cand in candidates:
        resolved = shutil.which(cand)
        if resolved is not None:
            return resolved
    raise RuntimeError("No ISO C++20 compiler found (checked CXX, c++, clang++, g++).")


def compile_cpu_parity_bridge(
    repo_root: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Ensure `build/libcmb_cpu_parity.{so,dylib}` exists and is newer than C++ sources."""
    root = repo_root if repo_root is not None else _default_repo_root()
    kernels_dir = root / "kernels"
    src_cpp = kernels_dir / "cpu_parity_bridge.cpp"
    hdr_hpp = kernels_dir / "include" / "cmb_math_core.hpp"

    if not src_cpp.is_file():
        raise FileNotFoundError(f"CPU parity bridge source missing: {src_cpp}")
    if not hdr_hpp.is_file():
        raise FileNotFoundError(f"Single-source math core header missing: {hdr_hpp}")

    build_dir = root / "build"
    lib_path = build_dir / _shared_lib_filename()

    if not force and lib_path.is_file():
        lib_mtime = lib_path.stat().st_mtime
        newest_src = max(src_cpp.stat().st_mtime, hdr_hpp.stat().st_mtime)
        if lib_mtime >= newest_src:
            return lib_path

    build_dir.mkdir(parents=True, exist_ok=True)
    cxx = _find_cxx_compiler()
    tmp_out = build_dir / f".tmp_{os.getpid()}_{_shared_lib_filename()}"
    cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-shared",
        "-fPIC",
        "-I",
        str(kernels_dir),
        str(src_cpp),
        "-o",
        str(tmp_out),
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        if tmp_out.exists():
            tmp_out.unlink()
        raise RuntimeError(
            f"Timed out compiling CPU parity bridge with {cxx} after 120s."
        ) from exc
    if proc.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink()
        raise RuntimeError(
            f"Failed to compile CPU parity bridge with {cxx} (exit {proc.returncode}):\n"
            f"{proc.stderr.strip()}"
        )
    os.replace(tmp_out, lib_path)
    return lib_path


def _validate_array_dtype(arr: npt.NDArray[Any], expected_dtype: type[np.generic], name: str) -> None:
    if arr.dtype != np.dtype(expected_dtype):
        raise ValueError(
            f"{name} must have dtype {np.dtype(expected_dtype)}, got {arr.dtype}."
        )


def _validate_glm_optional_buffers(
    *,
    num_tokens: int,
    hidden_dim: int,
    gate_per_token: npt.NDArray[np.float32] | None,
    norm_weight: npt.NDArray[np.float32] | None,
    kv_reuse_mask: npt.NDArray[np.uint8] | None,
    kv_cache_bf16: npt.NDArray[np.uint16] | None,
) -> tuple[
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.uint8] | None,
]:
    gates: npt.NDArray[np.float32] | None = None
    if gate_per_token is not None:
        _validate_array_dtype(gate_per_token, np.float32, "gate_per_token")
        if gate_per_token.ndim != 1 or gate_per_token.shape != (num_tokens,):
            raise ValueError(
                f"gate_per_token must have shape ({num_tokens},), got {gate_per_token.shape}."
            )
        gates = np.ascontiguousarray(gate_per_token, dtype=np.float32)

    weights: npt.NDArray[np.float32] | None = None
    if norm_weight is not None:
        _validate_array_dtype(norm_weight, np.float32, "norm_weight")
        if norm_weight.ndim != 1 or norm_weight.shape != (hidden_dim,):
            raise ValueError(
                f"norm_weight must have shape ({hidden_dim},), got {norm_weight.shape}."
            )
        weights = np.ascontiguousarray(norm_weight, dtype=np.float32)

    mask: npt.NDArray[np.uint8] | None = None
    if kv_reuse_mask is not None:
        _validate_array_dtype(kv_reuse_mask, np.uint8, "kv_reuse_mask")
        if kv_reuse_mask.ndim != 1 or kv_reuse_mask.shape != (num_tokens,):
            raise ValueError(
                f"kv_reuse_mask must have shape ({num_tokens},), got {kv_reuse_mask.shape}."
            )
        mask = np.ascontiguousarray(kv_reuse_mask, dtype=np.uint8)

    if kv_cache_bf16 is not None and (
        kv_cache_bf16.dtype != np.uint16
        or not kv_cache_bf16.flags["C_CONTIGUOUS"]
        or kv_cache_bf16.shape != (num_tokens, hidden_dim)
    ):
        raise ValueError(
            "kv_cache_bf16 must be a C-contiguous uint16 array of shape (num_tokens, hidden_dim)"
        )

    return gates, weights, mask


def _ptr_u8(arr: npt.NDArray[np.uint8] | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(arr.ctypes.data)


def _ptr_u16(arr: npt.NDArray[np.uint16] | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(arr.ctypes.data)


def _ptr_u64(arr: npt.NDArray[np.uint64] | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(arr.ctypes.data)


def _ptr_f32(arr: npt.NDArray[np.float32] | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(arr.ctypes.data)


class CpuParityBridge:
    """Strictly typed wrapper over `libcmb_cpu_parity.{so,dylib}`."""

    def __init__(
        self,
        lib_path: Path | None = None,
        *,
        repo_root: Path | None = None,
    ) -> None:
        resolved = lib_path if lib_path is not None else compile_cpu_parity_bridge(repo_root)
        self.lib_path: Path = resolved
        self._lib: Any = ctypes.CDLL(str(resolved))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        c_u8 = ctypes.c_uint8
        c_u16 = ctypes.c_uint16
        c_u32 = ctypes.c_uint32
        c_u64 = ctypes.c_uint64
        c_f32 = ctypes.c_float
        c_vp = ctypes.c_void_p

        self._lib.cmb_cpu_bf16_to_f32.argtypes = [c_u16]
        self._lib.cmb_cpu_bf16_to_f32.restype = c_f32

        self._lib.cmb_cpu_bf16_to_f32_bits.argtypes = [c_u16]
        self._lib.cmb_cpu_bf16_to_f32_bits.restype = c_u32

        self._lib.cmb_cpu_f32_to_bf16_rne.argtypes = [c_f32]
        self._lib.cmb_cpu_f32_to_bf16_rne.restype = c_u16

        self._lib.cmb_cpu_f32_bits_to_bf16_rne.argtypes = [c_u32]
        self._lib.cmb_cpu_f32_bits_to_bf16_rne.restype = c_u16

        self._lib.cmb_cpu_fp16_to_f32.argtypes = [c_u16]
        self._lib.cmb_cpu_fp16_to_f32.restype = c_f32

        self._lib.cmb_cpu_fp16_to_f32_bits.argtypes = [c_u16]
        self._lib.cmb_cpu_fp16_to_f32_bits.restype = c_u32

        self._lib.cmb_cpu_fp8_e4m3_to_f32.argtypes = [c_u8]
        self._lib.cmb_cpu_fp8_e4m3_to_f32.restype = c_f32

        self._lib.cmb_cpu_fp8_e4m3_to_f32_bits.argtypes = [c_u8]
        self._lib.cmb_cpu_fp8_e4m3_to_f32_bits.restype = c_u32

        self._lib.cmb_cpu_e8m0_to_f32.argtypes = [c_u8]
        self._lib.cmb_cpu_e8m0_to_f32.restype = c_f32

        self._lib.cmb_cpu_e8m0_to_f32_bits.argtypes = [c_u8]
        self._lib.cmb_cpu_e8m0_to_f32_bits.restype = c_u32

        self._lib.cmb_cpu_e2m1_to_f32.argtypes = [c_u32]
        self._lib.cmb_cpu_e2m1_to_f32.restype = c_f32

        self._lib.cmb_cpu_e2m1_to_f32_bits.argtypes = [c_u32]
        self._lib.cmb_cpu_e2m1_to_f32_bits.restype = c_u32

        self._lib.cmb_cpu_e2m1x8_to_f32x8.argtypes = [c_u32, ctypes.POINTER(c_f32)]
        self._lib.cmb_cpu_e2m1x8_to_f32x8.restype = None

        self._lib.cmb_cpu_e2m1x8_to_f32x8_bits.argtypes = [c_u32, ctypes.POINTER(c_u32)]
        self._lib.cmb_cpu_e2m1x8_to_f32x8_bits.restype = None

        self._lib.cmb_cpu_nvfp4_eff_scale.argtypes = [c_u8, c_f32]
        self._lib.cmb_cpu_nvfp4_eff_scale.restype = c_f32

        self._lib.cmb_cpu_nvfp4_eff_scale_bits.argtypes = [c_u8, c_f32]
        self._lib.cmb_cpu_nvfp4_eff_scale_bits.restype = c_u32

        self._lib.cmb_cpu_convex_blend_f32.argtypes = [c_f32, c_f32, c_f32]
        self._lib.cmb_cpu_convex_blend_f32.restype = c_f32

        self._lib.cmb_cpu_sigmoid_f32.argtypes = [c_f32]
        self._lib.cmb_cpu_sigmoid_f32.restype = c_f32

        self._lib.cmb_cpu_silu_f32.argtypes = [c_f32]
        self._lib.cmb_cpu_silu_f32.restype = c_f32

        self._lib.cmb_cpu_inv_rms_f32.argtypes = [c_f32, c_f32]
        self._lib.cmb_cpu_inv_rms_f32.restype = c_f32

        self._lib.cmb_cpu_splitmix64.argtypes = [c_u64]
        self._lib.cmb_cpu_splitmix64.restype = c_u64

        self._lib.cmb_cpu_engram_hbm_gather.argtypes = [
            c_vp,  # table_bytes
            c_vp,  # token_keys
            c_vp,  # row_scales
            c_vp,  # gate_in
            c_vp,  # out_bf16
            c_u32,  # num_tokens
            c_u32,  # hidden_dim
            c_u64,  # local_table_rows
            c_u64,  # hash_salt
            c_u32,  # dtype_mode
            c_u32,  # gate_mode
            c_u32,  # shard_mode
            c_u32,  # shard_rank
            c_u32,  # shard_count
            c_u32,  # use_prehashed
            c_u32,  # aligned_16
        ]
        self._lib.cmb_cpu_engram_hbm_gather.restype = None

        self._lib.cmb_cpu_glm_loop_fused_pass_bf16.argtypes = [
            c_vp,  # x1_bf16
            c_vp,  # x2_bf16
            c_vp,  # gate_per_token
            c_vp,  # norm_weight
            c_vp,  # kv_reuse_mask
            c_vp,  # out_bf16
            c_vp,  # kv_cache_bf16
            c_u32,  # num_tokens
            c_u32,  # hidden_dim
            c_f32,  # eps
            c_u32,  # aligned_16
        ]
        self._lib.cmb_cpu_glm_loop_fused_pass_bf16.restype = None

        self._lib.cmb_cpu_glm_loop_fused_pass_mxfp4.argtypes = [
            c_vp,  # x1_fp4
            c_vp,  # x1_e8m0_scales
            c_vp,  # x2_fp4
            c_vp,  # x2_e8m0_scales
            c_vp,  # gate_per_token
            c_vp,  # norm_weight
            c_vp,  # kv_reuse_mask
            c_vp,  # out_bf16
            c_vp,  # kv_cache_bf16
            c_u32,  # num_tokens
            c_u32,  # hidden_dim
            c_f32,  # eps
            c_u32,  # aligned_16
        ]
        self._lib.cmb_cpu_glm_loop_fused_pass_mxfp4.restype = None

        self._lib.cmb_cpu_glm_loop_fused_pass_nvfp4.argtypes = [
            c_vp,  # x1_fp4
            c_vp,  # x1_e4m3_scales
            c_f32,  # x1_global_scale
            c_vp,  # x2_fp4
            c_vp,  # x2_e4m3_scales
            c_f32,  # x2_global_scale
            c_vp,  # gate_per_token
            c_vp,  # norm_weight
            c_vp,  # kv_reuse_mask
            c_vp,  # out_bf16
            c_vp,  # kv_cache_bf16
            c_u32,  # num_tokens
            c_u32,  # hidden_dim
            c_f32,  # eps
            c_u32,  # aligned_16
        ]
        self._lib.cmb_cpu_glm_loop_fused_pass_nvfp4.restype = None

    # -----------------------------------------------------------------------
    # Scalar & vector codecs
    # -----------------------------------------------------------------------

    def bf16_to_f32(self, b: int) -> float:
        return float(self._lib.cmb_cpu_bf16_to_f32(b & 0xFFFF))

    def bf16_to_f32_bits(self, b: int) -> int:
        return int(self._lib.cmb_cpu_bf16_to_f32_bits(b & 0xFFFF))

    def f32_to_bf16_rne(self, x: float) -> int:
        return int(self._lib.cmb_cpu_f32_to_bf16_rne(float(x)))

    def f32_bits_to_bf16_rne(self, u: int) -> int:
        return int(self._lib.cmb_cpu_f32_bits_to_bf16_rne(u & 0xFFFFFFFF))

    def fp16_to_f32(self, h: int) -> float:
        return float(self._lib.cmb_cpu_fp16_to_f32(h & 0xFFFF))

    def fp16_to_f32_bits(self, h: int) -> int:
        return int(self._lib.cmb_cpu_fp16_to_f32_bits(h & 0xFFFF))

    def fp8_e4m3_to_f32(self, x: int) -> float:
        return float(self._lib.cmb_cpu_fp8_e4m3_to_f32(x & 0xFF))

    def fp8_e4m3_to_f32_bits(self, x: int) -> int:
        return int(self._lib.cmb_cpu_fp8_e4m3_to_f32_bits(x & 0xFF))

    def e8m0_to_f32(self, scale: int) -> float:
        return float(self._lib.cmb_cpu_e8m0_to_f32(scale & 0xFF))

    def e8m0_to_f32_bits(self, scale: int) -> int:
        return int(self._lib.cmb_cpu_e8m0_to_f32_bits(scale & 0xFF))

    def e2m1_to_f32(self, nib: int) -> float:
        return float(self._lib.cmb_cpu_e2m1_to_f32(nib & 0xF))

    def e2m1_to_f32_bits(self, nib: int) -> int:
        return int(self._lib.cmb_cpu_e2m1_to_f32_bits(nib & 0xF))

    def e2m1x8_to_f32x8(self, packed8: int) -> tuple[float, ...]:
        buf = (ctypes.c_float * 8)()
        self._lib.cmb_cpu_e2m1x8_to_f32x8(packed8 & 0xFFFFFFFF, buf)
        return tuple(float(buf[i]) for i in range(8))

    def e2m1x8_to_f32x8_bits(self, packed8: int) -> tuple[int, ...]:
        buf = (ctypes.c_uint32 * 8)()
        self._lib.cmb_cpu_e2m1x8_to_f32x8_bits(packed8 & 0xFFFFFFFF, buf)
        return tuple(int(buf[i]) for i in range(8))

    def nvfp4_eff_scale(self, e4m3_scale: int, global_scale: float) -> float:
        return float(self._lib.cmb_cpu_nvfp4_eff_scale(e4m3_scale & 0xFF, float(global_scale)))

    def nvfp4_eff_scale_bits(self, e4m3_scale: int, global_scale: float) -> int:
        return int(self._lib.cmb_cpu_nvfp4_eff_scale_bits(e4m3_scale & 0xFF, float(global_scale)))

    def convex_blend_f32(self, x1: float, x2: float, g: float) -> float:
        return float(self._lib.cmb_cpu_convex_blend_f32(float(x1), float(x2), float(g)))

    def sigmoid_f32(self, x: float) -> float:
        return float(self._lib.cmb_cpu_sigmoid_f32(float(x)))

    def silu_f32(self, x: float) -> float:
        return float(self._lib.cmb_cpu_silu_f32(float(x)))

    def inv_rms_f32(self, mean_sq: float, eps: float) -> float:
        return float(self._lib.cmb_cpu_inv_rms_f32(float(mean_sq), float(eps)))

    def splitmix64(self, x: int) -> int:
        return int(self._lib.cmb_cpu_splitmix64(x & 0xFFFFFFFFFFFFFFFF))

    # -----------------------------------------------------------------------
    # Kernel Mirrors
    # -----------------------------------------------------------------------

    def engram_hbm_gather(
        self,
        table_bytes: npt.NDArray[np.uint8],
        token_keys: npt.NDArray[np.uint64],
        *,
        hidden_dim: int,
        local_table_rows: int,
        dtype_mode: DtypeMode = DtypeMode.BF16,
        gate_mode: GateMode = GateMode.NONE,
        shard_mode: ShardMode = ShardMode.COLUMN,
        shard_rank: int = 0,
        shard_count: int = 1,
        use_prehashed: bool = True,
        hash_salt: int = 0,
        row_scales: npt.NDArray[np.float32] | None = None,
        gate_in: npt.NDArray[np.float32] | None = None,
        aligned_16: bool = True,
    ) -> npt.NDArray[np.uint16]:
        """Run CPU mirror of `engram_hbm_gather` returning `[num_tokens, hidden_dim]` BF16."""
        if hidden_dim < 0:
            raise ValueError(f"hidden_dim must be >= 0, got {hidden_dim}.")
        if local_table_rows < 0 or local_table_rows > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"local_table_rows must fit in uint64, got {local_table_rows}.")
        if shard_rank < 0 or shard_count < 0:
            raise ValueError(
                f"shard_rank ({shard_rank}) and shard_count ({shard_count}) must be >= 0."
            )

        _validate_array_dtype(table_bytes, np.uint8, "table_bytes")
        _validate_array_dtype(token_keys, np.uint64, "token_keys")
        if token_keys.ndim != 1:
            raise ValueError(f"token_keys must be 1D, got shape {token_keys.shape}.")

        tbl = np.ascontiguousarray(table_bytes, dtype=np.uint8)
        keys = np.ascontiguousarray(token_keys, dtype=np.uint64)
        num_tokens = int(keys.shape[0])

        # Validate table_bytes capacity unless ROW shard overflow guard makes table unreachable.
        row_shard_overflow_or_invalid = (
            shard_mode == ShardMode.ROW
            and (
                shard_count == 0
                or shard_rank >= shard_count
                or (local_table_rows > (0xFFFFFFFFFFFFFFFF // shard_count))
            )
        )
        if not row_shard_overflow_or_invalid and local_table_rows > 0 and hidden_dim > 0:
            elem_bytes = 1 if dtype_mode == DtypeMode.FP8_OCP_E4M3 else 2
            min_table_bytes = local_table_rows * hidden_dim * elem_bytes
            if tbl.nbytes < min_table_bytes:
                raise ValueError(
                    f"table_bytes too small ({tbl.nbytes} B < required {min_table_bytes} B "
                    f"for {local_table_rows} rows x {hidden_dim} x {elem_bytes} B)."
                )

        scales: npt.NDArray[np.float32] | None = None
        if row_scales is not None:
            _validate_array_dtype(row_scales, np.float32, "row_scales")
            if row_scales.ndim != 1 or (
                not row_shard_overflow_or_invalid and row_scales.shape[0] < local_table_rows
            ):
                raise ValueError(
                    f"row_scales must be 1D with length >= {local_table_rows}, got {row_scales.shape}."
                )
            scales = np.ascontiguousarray(row_scales, dtype=np.float32)

        gates: npt.NDArray[np.float32] | None = None
        if gate_in is not None:
            _validate_array_dtype(gate_in, np.float32, "gate_in")
            if gate_in.ndim != 1 or gate_in.shape[0] < num_tokens:
                raise ValueError(
                    f"gate_in must be 1D with length >= {num_tokens}, got {gate_in.shape}."
                )
            gates = np.ascontiguousarray(gate_in, dtype=np.float32)

        out = np.empty((num_tokens, hidden_dim), dtype=np.uint16)

        self._lib.cmb_cpu_engram_hbm_gather(
            _ptr_u8(tbl),
            _ptr_u64(keys),
            _ptr_f32(scales),
            _ptr_f32(gates),
            _ptr_u16(out),
            num_tokens,
            hidden_dim,
            local_table_rows,
            hash_salt & 0xFFFFFFFFFFFFFFFF,
            int(dtype_mode),
            int(gate_mode),
            int(shard_mode),
            shard_rank,
            shard_count,
            1 if use_prehashed else 0,
            1 if aligned_16 else 0,
        )
        return out

    def glm_loop_fused_pass_bf16(
        self,
        x1_bf16: npt.NDArray[np.uint16],
        x2_bf16: npt.NDArray[np.uint16],
        *,
        gate_per_token: npt.NDArray[np.float32] | None = None,
        norm_weight: npt.NDArray[np.float32] | None = None,
        kv_reuse_mask: npt.NDArray[np.uint8] | None = None,
        kv_cache_bf16: npt.NDArray[np.uint16] | None = None,
        eps: float = 1e-6,
        aligned_16: bool = True,
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint16] | None]:
        """Run CPU mirror of `glm_loop_fused_pass_bf16` (mutates `kv_cache_bf16` in place if given)."""
        _validate_array_dtype(x1_bf16, np.uint16, "x1_bf16")
        _validate_array_dtype(x2_bf16, np.uint16, "x2_bf16")
        x1 = np.ascontiguousarray(x1_bf16, dtype=np.uint16)
        x2 = np.ascontiguousarray(x2_bf16, dtype=np.uint16)
        if x1.ndim != 2 or x1.shape != x2.shape:
            raise ValueError(f"Expected matching 2D shapes for x1/x2, got {x1.shape} vs {x2.shape}")
        num_tokens, hidden_dim = int(x1.shape[0]), int(x1.shape[1])

        gates, weights, mask = _validate_glm_optional_buffers(
            num_tokens=num_tokens,
            hidden_dim=hidden_dim,
            gate_per_token=gate_per_token,
            norm_weight=norm_weight,
            kv_reuse_mask=kv_reuse_mask,
            kv_cache_bf16=kv_cache_bf16,
        )

        out = np.empty((num_tokens, hidden_dim), dtype=np.uint16)
        self._lib.cmb_cpu_glm_loop_fused_pass_bf16(
            _ptr_u16(x1),
            _ptr_u16(x2),
            _ptr_f32(gates),
            _ptr_f32(weights),
            _ptr_u8(mask),
            _ptr_u16(out),
            _ptr_u16(kv_cache_bf16),
            num_tokens,
            hidden_dim,
            float(eps),
            1 if aligned_16 else 0,
        )
        return out, kv_cache_bf16

    def glm_loop_fused_pass_mxfp4(
        self,
        x1_fp4: npt.NDArray[np.uint8],
        x1_e8m0_scales: npt.NDArray[np.uint8],
        x2_fp4: npt.NDArray[np.uint8],
        x2_e8m0_scales: npt.NDArray[np.uint8],
        *,
        hidden_dim: int,
        gate_per_token: npt.NDArray[np.float32] | None = None,
        norm_weight: npt.NDArray[np.float32] | None = None,
        kv_reuse_mask: npt.NDArray[np.uint8] | None = None,
        kv_cache_bf16: npt.NDArray[np.uint16] | None = None,
        eps: float = 1e-6,
        aligned_16: bool = True,
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint16] | None]:
        """Run CPU mirror of `glm_loop_fused_pass_mxfp4` (block=32, E8M0 scales)."""
        if hidden_dim < 0:
            raise ValueError(f"hidden_dim must be >= 0, got {hidden_dim}.")
        _validate_array_dtype(x1_fp4, np.uint8, "x1_fp4")
        _validate_array_dtype(x2_fp4, np.uint8, "x2_fp4")
        _validate_array_dtype(x1_e8m0_scales, np.uint8, "x1_e8m0_scales")
        _validate_array_dtype(x2_e8m0_scales, np.uint8, "x2_e8m0_scales")

        p1 = np.ascontiguousarray(x1_fp4, dtype=np.uint8)
        s1 = np.ascontiguousarray(x1_e8m0_scales, dtype=np.uint8)
        p2 = np.ascontiguousarray(x2_fp4, dtype=np.uint8)
        s2 = np.ascontiguousarray(x2_e8m0_scales, dtype=np.uint8)
        if p1.ndim != 2 or p1.shape != p2.shape:
            raise ValueError(f"Expected matching 2D shapes for x1_fp4/x2_fp4, got {p1.shape} vs {p2.shape}.")
        num_tokens = int(p1.shape[0])
        expected_packed = (hidden_dim + 1) // 2
        expected_scales = (hidden_dim + 31) // 32
        if p1.shape[1] != expected_packed:
            raise ValueError(
                f"x1_fp4/x2_fp4 second dim must be {expected_packed} for hidden_dim={hidden_dim}, got {p1.shape[1]}."
            )
        if s1.shape != (num_tokens, expected_scales) or s2.shape != (num_tokens, expected_scales):
            raise ValueError(
                f"x1_e8m0_scales/x2_e8m0_scales must have shape ({num_tokens}, {expected_scales}), "
                f"got {s1.shape} and {s2.shape}."
            )

        gates, weights, mask = _validate_glm_optional_buffers(
            num_tokens=num_tokens,
            hidden_dim=hidden_dim,
            gate_per_token=gate_per_token,
            norm_weight=norm_weight,
            kv_reuse_mask=kv_reuse_mask,
            kv_cache_bf16=kv_cache_bf16,
        )

        out = np.empty((num_tokens, hidden_dim), dtype=np.uint16)
        self._lib.cmb_cpu_glm_loop_fused_pass_mxfp4(
            _ptr_u8(p1),
            _ptr_u8(s1),
            _ptr_u8(p2),
            _ptr_u8(s2),
            _ptr_f32(gates),
            _ptr_f32(weights),
            _ptr_u8(mask),
            _ptr_u16(out),
            _ptr_u16(kv_cache_bf16),
            num_tokens,
            hidden_dim,
            float(eps),
            1 if aligned_16 else 0,
        )
        return out, kv_cache_bf16

    def glm_loop_fused_pass_nvfp4(
        self,
        x1_fp4: npt.NDArray[np.uint8],
        x1_e4m3_scales: npt.NDArray[np.uint8],
        x1_global_scale: float,
        x2_fp4: npt.NDArray[np.uint8],
        x2_e4m3_scales: npt.NDArray[np.uint8],
        x2_global_scale: float,
        *,
        hidden_dim: int,
        gate_per_token: npt.NDArray[np.float32] | None = None,
        norm_weight: npt.NDArray[np.float32] | None = None,
        kv_reuse_mask: npt.NDArray[np.uint8] | None = None,
        kv_cache_bf16: npt.NDArray[np.uint16] | None = None,
        eps: float = 1e-6,
        aligned_16: bool = True,
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint16] | None]:
        """Run CPU mirror of `glm_loop_fused_pass_nvfp4` (block=16, E4M3 + FP32 global_scale)."""
        if hidden_dim < 0:
            raise ValueError(f"hidden_dim must be >= 0, got {hidden_dim}.")
        _validate_array_dtype(x1_fp4, np.uint8, "x1_fp4")
        _validate_array_dtype(x2_fp4, np.uint8, "x2_fp4")
        _validate_array_dtype(x1_e4m3_scales, np.uint8, "x1_e4m3_scales")
        _validate_array_dtype(x2_e4m3_scales, np.uint8, "x2_e4m3_scales")

        p1 = np.ascontiguousarray(x1_fp4, dtype=np.uint8)
        s1 = np.ascontiguousarray(x1_e4m3_scales, dtype=np.uint8)
        p2 = np.ascontiguousarray(x2_fp4, dtype=np.uint8)
        s2 = np.ascontiguousarray(x2_e4m3_scales, dtype=np.uint8)
        if p1.ndim != 2 or p1.shape != p2.shape:
            raise ValueError(f"Expected matching 2D shapes for x1_fp4/x2_fp4, got {p1.shape} vs {p2.shape}.")
        num_tokens = int(p1.shape[0])
        expected_packed = (hidden_dim + 1) // 2
        expected_scales = (hidden_dim + 15) // 16
        if p1.shape[1] != expected_packed:
            raise ValueError(
                f"x1_fp4/x2_fp4 second dim must be {expected_packed} for hidden_dim={hidden_dim}, got {p1.shape[1]}."
            )
        if s1.shape != (num_tokens, expected_scales) or s2.shape != (num_tokens, expected_scales):
            raise ValueError(
                f"x1_e4m3_scales/x2_e4m3_scales must have shape ({num_tokens}, {expected_scales}), "
                f"got {s1.shape} and {s2.shape}."
            )

        gates, weights, mask = _validate_glm_optional_buffers(
            num_tokens=num_tokens,
            hidden_dim=hidden_dim,
            gate_per_token=gate_per_token,
            norm_weight=norm_weight,
            kv_reuse_mask=kv_reuse_mask,
            kv_cache_bf16=kv_cache_bf16,
        )

        out = np.empty((num_tokens, hidden_dim), dtype=np.uint16)
        self._lib.cmb_cpu_glm_loop_fused_pass_nvfp4(
            _ptr_u8(p1),
            _ptr_u8(s1),
            float(x1_global_scale),
            _ptr_u8(p2),
            _ptr_u8(s2),
            float(x2_global_scale),
            _ptr_f32(gates),
            _ptr_f32(weights),
            _ptr_u8(mask),
            _ptr_u16(out),
            _ptr_u16(kv_cache_bf16),
            num_tokens,
            hidden_dim,
            float(eps),
            1 if aligned_16 else 0,
        )
        return out, kv_cache_bf16


_DEFAULT_BRIDGE: CpuParityBridge | None = None


def get_parity_bridge() -> CpuParityBridge:
    """Return a lazily initialized singleton CpuParityBridge."""
    global _DEFAULT_BRIDGE
    if _DEFAULT_BRIDGE is None:
        _DEFAULT_BRIDGE = CpuParityBridge()
    return _DEFAULT_BRIDGE
