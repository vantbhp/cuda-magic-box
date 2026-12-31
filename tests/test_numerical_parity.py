# SPDX-License-Identifier: Apache-2.0
"""Exhaustive 0-ULP FP64 codec tests and full odd-shape kernel parity suite (RT-10)."""

from __future__ import annotations

import math
import struct

import numpy as np
import numpy.typing as npt
import pytest

from cuda_box.verifier.parity_bridge import (
    CpuParityBridge,
    DtypeMode,
    GateMode,
    ShardMode,
    get_parity_bridge,
)

ODD_AND_BOUNDARY_DIMS: tuple[int, ...] = (
    1,
    7,
    13,
    15,
    17,
    31,
    33,
    63,
    65,
    127,
    193,
    2049,
    4097,
    6143,
    6144,
    6145,
    8192,
    8199,
)

# ---------------------------------------------------------------------------
# Independent Pure-Python FP64 Reference Decoders / Encoders
# ---------------------------------------------------------------------------


def _f32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", val))[0])


def _bits_to_f32(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def _ref_fp8_e4m3_f64(byte_val: int) -> float:
    sign = -1.0 if (byte_val & 0x80) else 1.0
    exp = (byte_val >> 3) & 0x0F
    mant = byte_val & 0x07
    if exp == 15 and mant == 7:
        return math.copysign(math.nan, sign)
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * float(mant) * (2.0**-9)
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))


def _ref_e8m0_f64(scale: int) -> float:
    if scale == 0xFF:
        return math.nan
    return float(2.0 ** (scale - 127))


def _ref_e2m1_f64(nib: int) -> float:
    n = nib & 0xF
    sign = -1.0 if (n & 0x8) else 1.0
    mag_lut = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    val = mag_lut[n & 0x7]
    return math.copysign(val, sign)


def _ref_fp16_f64(h: int) -> float:
    sign = -1.0 if (h & 0x8000) else 1.0
    exp = (h >> 10) & 0x1F
    mant = h & 0x03FF
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * float(mant) * (2.0**-24)
    if exp == 0x1F:
        if mant == 0:
            return math.copysign(math.inf, sign)
        return math.copysign(math.nan, sign)
    return sign * (1.0 + float(mant) / 1024.0) * (2.0 ** (exp - 15))


def _ref_bf16_to_f64(b: int) -> float:
    return float(_bits_to_f32((b & 0xFFFF) << 16))


def _ref_f64_to_bf16_rne(x: float) -> int:
    if math.isnan(x):
        return 0x7FC0
    if math.isinf(x):
        return 0xFF80 if x < 0.0 else 0x7F80
    u = _f32_bits(float(np.float32(x)))
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _ref_sigmoid_f64(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _ref_silu_f64(x: float) -> float:
    return x * _ref_sigmoid_f64(x)


def _ref_splitmix64(x: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def _bf16_arr_to_f64(arr: npt.NDArray[np.uint16]) -> npt.NDArray[np.float64]:
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def _f32_arr_to_bf16_u16(arr: npt.NDArray[np.float32]) -> npt.NDArray[np.uint16]:
    u32 = arr.astype(np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    nan_q = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_q, rounded).astype(np.uint16)


@pytest.fixture(scope="module")
def bridge() -> CpuParityBridge:
    return get_parity_bridge()


# ---------------------------------------------------------------------------
# 1. Exhaustive 0-ULP Codec Tests
# ---------------------------------------------------------------------------


def test_exhaustive_256_fp8_ocp_e4m3(bridge: CpuParityBridge) -> None:
    for code in range(256):
        got_bits = bridge.fp8_e4m3_to_f32_bits(code)
        got_f32 = _bits_to_f32(got_bits)
        ref = _ref_fp8_e4m3_f64(code)
        if code in (0x7F, 0xFF):
            assert math.isnan(got_f32), f"FP8 code {code:#04x} must decode to qNaN"
            assert (got_bits & 0x7FC00000) == 0x7FC00000
        else:
            ref_bits = _f32_bits(ref)
            assert got_bits == ref_bits, (
                f"FP8 {code:#04x}: got {got_bits:#010x} ({got_f32}), expected {ref_bits:#010x} ({ref})"
            )
    assert bridge.fp8_e4m3_to_f32(0x7E) == 448.0
    assert bridge.fp8_e4m3_to_f32(0xFE) == -448.0
    assert bridge.fp8_e4m3_to_f32_bits(0x00) == 0x00000000
    assert bridge.fp8_e4m3_to_f32_bits(0x80) == 0x80000000


def test_exhaustive_256_e8m0_scales(bridge: CpuParityBridge) -> None:
    # 0x00 must be exact 2^-127 F32 subnormal 0x00400000 (NOT 0.0!)
    assert bridge.e8m0_to_f32_bits(0x00) == 0x00400000
    assert bridge.e8m0_to_f32(0x00) == 2.0**-127

    # 0xFF must be exact canonical qNaN 0x7FC00000
    assert bridge.e8m0_to_f32_bits(0xFF) == 0x7FC00000
    assert math.isnan(bridge.e8m0_to_f32(0xFF))

    for s in range(1, 255):
        got_bits = bridge.e8m0_to_f32_bits(s)
        expected_bits = s << 23
        assert got_bits == expected_bits
        assert _bits_to_f32(got_bits) == _ref_e8m0_f64(s)


def test_exhaustive_256_e2m1x2_bytes_and_packed8(bridge: CpuParityBridge) -> None:
    for nib in range(16):
        got_bits = bridge.e2m1_to_f32_bits(nib)
        ref = _ref_e2m1_f64(nib)
        assert got_bits == _f32_bits(ref), f"E2M1 nib {nib:#x}: got {got_bits:#010x}"

    # Verify -0.0 bit pattern explicitly at nibble 0x8
    assert bridge.e2m1_to_f32_bits(0x8) == 0x80000000

    # Test all 256 E2M1x2 bytes packed into 32-bit quads via e2m1x8_to_f32x8
    for base in range(0, 256, 4):
        packed = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24)
        got_bits_8 = bridge.e2m1x8_to_f32x8_bits(packed)
        for lane in range(8):
            nib = (packed >> (lane * 4)) & 0xF
            assert got_bits_8[lane] == _f32_bits(_ref_e2m1_f64(nib))


def test_exhaustive_65536_bf16_and_snan_preservation(bridge: CpuParityBridge) -> None:
    for code in range(65536):
        got_bits = bridge.bf16_to_f32_bits(code)
        assert got_bits == (code << 16)
        rt = bridge.f32_bits_to_bf16_rne(got_bits)
        is_nan = ((code & 0x7FFF) > 0x7F80)
        if is_nan:
            # Must stay NaN with quiet bit 0x0040 set (never collapse to Inf)
            assert (rt & 0x7FFF) > 0x7F80
            assert (rt & 0x0040) == 0x0040
        else:
            assert rt == code

    # Explicit sNaN payloads ONLY in low 16 bits MUST NOT collapse to +/-Inf!
    for snan_bits in (0x7F800001, 0xFF800001, 0x7F80FFFF, 0xFF80FFFF, 0x7FBFFFFF, 0xFFBFFFFF):
        out_bf16 = bridge.f32_bits_to_bf16_rne(snan_bits)
        assert (out_bf16 & 0x7FFF) > 0x7F80, f"sNaN {snan_bits:#010x} collapsed to Inf ({out_bf16:#06x})"
        assert (out_bf16 & 0x0040) == 0x0040

    # IEEE 754 RNE tie-to-even boundaries
    assert bridge.f32_bits_to_bf16_rne(0x3F808000) == 0x3F80  # even tie -> stays 0x3F80
    assert bridge.f32_bits_to_bf16_rne(0x3F808001) == 0x3F81  # above tie -> rounds up
    assert bridge.f32_bits_to_bf16_rne(0x3F818000) == 0x3F82  # odd tie -> rounds to even
    assert bridge.f32_bits_to_bf16_rne(0x3F817FFF) == 0x3F81  # below tie -> stays
    assert bridge.f32_bits_to_bf16_rne(0x7F7F7FFF) == 0x7F7F  # max normal BF16
    assert bridge.f32_bits_to_bf16_rne(0x7F7F8000) == 0x7F80  # tie to +Inf


def test_exhaustive_65536_fp16(bridge: CpuParityBridge) -> None:
    for h in range(65536):
        got_bits = bridge.fp16_to_f32_bits(h)
        ref = _ref_fp16_f64(h)
        if math.isnan(ref):
            assert math.isnan(_bits_to_f32(got_bits))
            assert (got_bits & 0x7FC00000) == 0x7FC00000
        else:
            assert got_bits == _f32_bits(ref), (
                f"FP16 {h:#06x}: got {got_bits:#010x}, expected {_f32_bits(ref):#010x}"
            )


def test_nvfp4_eff_scale_nan_poisoning_even_with_zero_global_scale(bridge: CpuParityBridge) -> None:
    for nan_code in (0x7F, 0xFF):
        for g_scale in (0.0, -0.0, 1.0, 448.0, 1e-6):
            val = bridge.nvfp4_eff_scale(nan_code, g_scale)
            assert math.isnan(val), (
                f"NVFP4 E4M3={nan_code:#04x} with global_scale={g_scale} failed to poison with NaN"
            )
    assert bridge.nvfp4_eff_scale(0x38, 2.5) == pytest.approx(2.5, abs=0.0)
    assert bridge.nvfp4_eff_scale(0x7E, 0.5) == pytest.approx(224.0, abs=0.0)


def test_convex_blend_cancellation_sigmoid_silu_inv_rms_splitmix(bridge: CpuParityBridge) -> None:
    # Cancellation safety at g=1.0 and g=0.0 with extreme +/-1e4 vs 1e-6
    assert bridge.convex_blend_f32(1e4, 1e-6, 1.0) == _bits_to_f32(_f32_bits(1e-6))
    assert bridge.convex_blend_f32(-1e4, 1e-6, 1.0) == _bits_to_f32(_f32_bits(1e-6))
    assert bridge.convex_blend_f32(1e-6, 1e4, 0.0) == _bits_to_f32(_f32_bits(1e-6))
    assert bridge.convex_blend_f32(1e-6, -1e4, 0.0) == _bits_to_f32(_f32_bits(1e-6))

    # Overflow safety for sigmoid / silu at extreme +/-1e4
    assert bridge.sigmoid_f32(1e4) == 1.0
    assert bridge.sigmoid_f32(-1e4) == 0.0
    assert bridge.silu_f32(1e4) == 1e4
    assert bridge.silu_f32(-1e4) == 0.0
    assert math.isfinite(bridge.silu_f32(-1e4))

    for x in (-88.0, -20.0, -2.5, -0.5, 0.0, 0.5, 2.5, 20.0, 88.0):
        got_sig = bridge.sigmoid_f32(x)
        ref_sig = _ref_sigmoid_f64(x)
        assert math.isfinite(got_sig)
        assert got_sig == pytest.approx(ref_sig, rel=1e-6, abs=1e-37)
        got_silu = bridge.silu_f32(x)
        ref_silu = _ref_silu_f64(x)
        assert math.isfinite(got_silu)
        assert got_silu == pytest.approx(ref_silu, rel=1e-6, abs=1e-35)

    # inv_rms_f32 exactness (IEEE 754 float32 sqrt + div)
    for mean_sq in (0.0, 1e-8, 1e-4, 0.25, 1.0, 16.0, 1e4, 1e8):
        got = bridge.inv_rms_f32(mean_sq, 1e-6)
        summed = np.array([mean_sq], dtype=np.float32) + np.array([1e-6], dtype=np.float32)
        ref_f32 = float((np.array([1.0], dtype=np.float32) / np.sqrt(summed))[0])
        assert _f32_bits(got) == _f32_bits(ref_f32)

    # splitmix64 determinism & bit-exact parity
    for seed in (0, 1, 42, 0xDEADBEEFCAFEBABE, 0xFFFFFFFFFFFFFFFF):
        assert bridge.splitmix64(seed) == _ref_splitmix64(seed)


# ---------------------------------------------------------------------------
# 2. Engram HBM Gather Parity: Odd Shapes, All Dtypes/Gates, Row & Column Shards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden_dim", ODD_AND_BOUNDARY_DIMS)
@pytest.mark.parametrize("dtype_mode", [DtypeMode.BF16, DtypeMode.FP16, DtypeMode.FP8_OCP_E4M3])
def test_engram_gather_odd_shapes_all_dtypes_vs_fp64(
    bridge: CpuParityBridge,
    hidden_dim: int,
    dtype_mode: DtypeMode,
) -> None:
    rng = np.random.default_rng(1000 + hidden_dim * 7 + int(dtype_mode))
    num_rows = 6
    num_tokens = 3
    keys = np.array([17, 9999991, 42], dtype=np.uint64)
    salt = 0x123456789ABCDEF0

    if dtype_mode == DtypeMode.BF16:
        raw_f32 = rng.uniform(-12.0, 12.0, size=(num_rows, hidden_dim)).astype(np.float32)
        tbl_u16 = _f32_arr_to_bf16_u16(raw_f32)
        table_bytes = tbl_u16.view(np.uint8).reshape(num_rows, hidden_dim * 2)
        table_f64 = _bf16_arr_to_f64(tbl_u16)
    elif dtype_mode == DtypeMode.FP16:
        raw_f16 = rng.uniform(-12.0, 12.0, size=(num_rows, hidden_dim)).astype(np.float16)
        table_bytes = raw_f16.view(np.uint8).reshape(num_rows, hidden_dim * 2)
        table_f64 = raw_f16.astype(np.float64)
    else:
        # Exclude 0x7F and 0xFF NaN codes for regular value parity test
        valid_codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
        idx = rng.integers(0, len(valid_codes), size=(num_rows, hidden_dim))
        table_bytes = valid_codes[idx]
        lut = np.array([_ref_fp8_e4m3_f64(c) for c in range(256)], dtype=np.float64)
        table_f64 = lut[table_bytes]

    row_scales = rng.uniform(0.25, 2.0, size=(num_rows,)).astype(np.float32)
    gate_in = np.array([1e4, -1e4, 0.75], dtype=np.float32)

    for gate_mode in (GateMode.NONE, GateMode.SILU, GateMode.SIGMOID):
        out_bf16 = bridge.engram_hbm_gather(
            table_bytes=table_bytes,
            token_keys=keys,
            hidden_dim=hidden_dim,
            local_table_rows=num_rows,
            dtype_mode=dtype_mode,
            gate_mode=gate_mode,
            shard_mode=ShardMode.COLUMN,
            shard_rank=0,
            shard_count=1,
            use_prehashed=False,
            hash_salt=salt,
            row_scales=row_scales,
            gate_in=gate_in,
            aligned_16=(hidden_dim % 16 == 0),
        )
        got_f64 = _bf16_arr_to_f64(out_bf16)

        for t in range(num_tokens):
            row = _ref_splitmix64(int(keys[t]) ^ salt) % num_rows
            ref = table_f64[row] * float(row_scales[row])
            if gate_mode == GateMode.SILU:
                ref = ref * _ref_silu_f64(float(gate_in[t]))
            elif gate_mode == GateMode.SIGMOID:
                ref = ref * _ref_sigmoid_f64(float(gate_in[t]))
            expected_bf16 = _f32_arr_to_bf16_u16(ref.astype(np.float32))
            expected_f64 = _bf16_arr_to_f64(expected_bf16)
            np.testing.assert_allclose(got_f64[t], expected_f64, rtol=1e-2, atol=1e-6)
            assert np.all(np.isfinite(got_f64[t]))


def test_engram_gather_elementwise_gate_without_gate_in_and_sharding(
    bridge: CpuParityBridge,
) -> None:
    rng = np.random.default_rng(2026)
    shard_count = 4
    rows_per_rank = 8
    total_rows = shard_count * rows_per_rank
    hidden_dim = 65  # odd non-aligned hidden_dim

    full_f32 = rng.uniform(-5.0, 5.0, size=(total_rows, hidden_dim)).astype(np.float32)
    full_bf16 = _f32_arr_to_bf16_u16(full_f32)
    full_bytes = full_bf16.view(np.uint8).reshape(total_rows, hidden_dim * 2)
    keys = np.arange(total_rows, dtype=np.uint64)

    # Unsharded baseline with elementwise SiLU (gate_in=None)
    baseline = bridge.engram_hbm_gather(
        table_bytes=full_bytes,
        token_keys=keys,
        hidden_dim=hidden_dim,
        local_table_rows=total_rows,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.SILU,
        shard_mode=ShardMode.COLUMN,
        shard_rank=0,
        shard_count=1,
        use_prehashed=True,
        gate_in=None,
        aligned_16=False,
    )

    # ROW sharding: sum across all 4 ranks MUST equal unsharded baseline bit-for-bit!
    row_sum = np.zeros((total_rows, hidden_dim), dtype=np.float32)
    for rank in range(shard_count):
        local_slice = full_bytes[rank * rows_per_rank : (rank + 1) * rows_per_rank]
        part = bridge.engram_hbm_gather(
            table_bytes=local_slice,
            token_keys=keys,
            hidden_dim=hidden_dim,
            local_table_rows=rows_per_rank,
            dtype_mode=DtypeMode.BF16,
            gate_mode=GateMode.SILU,
            shard_mode=ShardMode.ROW,
            shard_rank=rank,
            shard_count=shard_count,
            use_prehashed=True,
            gate_in=None,
            aligned_16=False,
        )
        # Rows outside [rank*8, (rank+1)*8) must be exact 0x0000
        for r in range(total_rows):
            if not (rank * rows_per_rank <= r < (rank + 1) * rows_per_rank):
                assert np.all(part[r] == 0)
        row_sum += _bf16_arr_to_f64(part).astype(np.float32)
    np.testing.assert_array_equal(_f32_arr_to_bf16_u16(row_sum), baseline)

    # COLUMN sharding: concatenate 4 column shards (width 17 each -> total 68)
    col_local_dim = 17
    col_total_dim = col_local_dim * shard_count
    col_tbl = _f32_arr_to_bf16_u16(
        rng.uniform(-4.0, 4.0, size=(12, col_total_dim)).astype(np.float32)
    )
    col_keys = np.array([0, 3, 7, 11], dtype=np.uint64)
    col_gate = np.array([0.5, -1.2, 3.0, 0.0], dtype=np.float32)
    col_baseline = bridge.engram_hbm_gather(
        table_bytes=col_tbl.view(np.uint8).reshape(12, col_total_dim * 2),
        token_keys=col_keys,
        hidden_dim=col_total_dim,
        local_table_rows=12,
        dtype_mode=DtypeMode.BF16,
        gate_mode=GateMode.SIGMOID,
        shard_mode=ShardMode.COLUMN,
        shard_rank=0,
        shard_count=1,
        use_prehashed=True,
        gate_in=col_gate,
        aligned_16=False,
    )
    col_parts = []
    for rank in range(shard_count):
        sub = np.ascontiguousarray(col_tbl[:, rank * col_local_dim : (rank + 1) * col_local_dim])
        col_parts.append(
            bridge.engram_hbm_gather(
                table_bytes=sub.view(np.uint8).reshape(12, col_local_dim * 2),
                token_keys=col_keys,
                hidden_dim=col_local_dim,
                local_table_rows=12,
                dtype_mode=DtypeMode.BF16,
                gate_mode=GateMode.SIGMOID,
                shard_mode=ShardMode.COLUMN,
                shard_rank=rank,
                shard_count=shard_count,
                use_prehashed=True,
                gate_in=col_gate,
                aligned_16=False,
            )
        )
    np.testing.assert_array_equal(np.concatenate(col_parts, axis=1), col_baseline)


# ---------------------------------------------------------------------------
# 3. GLM Loop Fused Pass Parity (BF16, MXFP4, NVFP4) + Hybrid KV 0xBEEF Sentinel
# ---------------------------------------------------------------------------


def _ref_rms_pass_f64(
    x1_f64: npt.NDArray[np.float64],
    x2_f64: npt.NDArray[np.float64],
    gate: npt.NDArray[np.float64],
    weight: npt.NDArray[np.float64],
    eps: float,
) -> npt.NDArray[np.float64]:
    blended = gate[:, None] * x2_f64 + (1.0 - gate[:, None]) * x1_f64
    mean_sq = np.mean(blended * blended, axis=1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps)
    return blended * inv_rms * weight[None, :]


@pytest.mark.parametrize("hidden_dim", ODD_AND_BOUNDARY_DIMS)
def test_glm_loop_fused_pass_bf16_odd_shapes_and_kv_sentinel(
    bridge: CpuParityBridge,
    hidden_dim: int,
) -> None:
    rng = np.random.default_rng(3000 + hidden_dim)
    num_tokens = 4
    eps = 1e-6

    x1_bf16 = _f32_arr_to_bf16_u16(rng.uniform(-4.0, 4.0, size=(num_tokens, hidden_dim)).astype(np.float32))
    x2_bf16 = _f32_arr_to_bf16_u16(rng.uniform(-4.0, 4.0, size=(num_tokens, hidden_dim)).astype(np.float32))
    gate = np.array([0.0, 0.35, 0.75, 1.0], dtype=np.float32)
    weight = rng.uniform(0.5, 1.5, size=(hidden_dim,)).astype(np.float32)
    kv_mask = np.array([0, 1, 0, 1], dtype=np.uint8)
    kv_cache = np.full((num_tokens, hidden_dim), 0xBEEF, dtype=np.uint16)

    out_bf16, kv_out = bridge.glm_loop_fused_pass_bf16(
        x1_bf16,
        x2_bf16,
        gate_per_token=gate,
        norm_weight=weight,
        kv_reuse_mask=kv_mask,
        kv_cache_bf16=kv_cache,
        eps=eps,
        aligned_16=(hidden_dim % 8 == 0),
    )
    assert kv_out is kv_cache

    ref_f64 = _ref_rms_pass_f64(
        _bf16_arr_to_f64(x1_bf16),
        _bf16_arr_to_f64(x2_bf16),
        gate.astype(np.float64),
        weight.astype(np.float64),
        eps,
    )
    got_f64 = _bf16_arr_to_f64(out_bf16)
    # BF16 has 7 mantissa bits (~0.78% step); verify tight match to FP64 reference
    np.testing.assert_allclose(got_f64, ref_f64, rtol=1e-2, atol=2e-2)

    # Hybrid KV sentinel verification
    for t in range(num_tokens):
        if kv_mask[t] == 0:
            np.testing.assert_array_equal(kv_cache[t], out_bf16[t])
        else:
            assert np.all(kv_cache[t] == 0xBEEF), f"Token {t} reused KV overwritten!"


def test_glm_loop_bf16_g1_extreme_cancellation_safety(bridge: CpuParityBridge) -> None:
    hidden_dim = 64
    x1 = _f32_arr_to_bf16_u16(np.full((2, hidden_dim), 1e4, dtype=np.float32))
    x1[1, :] = _f32_arr_to_bf16_u16(np.full(hidden_dim, -1e4, dtype=np.float32))
    x2 = _f32_arr_to_bf16_u16(np.full((2, hidden_dim), 1e-6, dtype=np.float32))
    gate = np.array([1.0, 1.0], dtype=np.float32)
    weight = np.ones(hidden_dim, dtype=np.float32)

    out_bf16, _ = bridge.glm_loop_fused_pass_bf16(
        x1, x2, gate_per_token=gate, norm_weight=weight, eps=0.0, aligned_16=True
    )
    # When g=1.0 and eps=0.0, blended == x2 == +1e-6 everywhere -> x2 / rms(x2) == +1.0 exactly!
    got = _bf16_arr_to_f64(out_bf16)
    np.testing.assert_allclose(got, np.ones((2, hidden_dim)), rtol=1e-2, atol=1e-3)


def _pack_e2m1_nibbles(nibbles: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Pack [T, D] 4-bit nibbles into [T, ceil(D/2)] bytes (low nibble=even, high=odd)."""
    num_tokens, hidden_dim = nibbles.shape
    packed_bytes = (hidden_dim + 1) // 2
    out = np.zeros((num_tokens, packed_bytes), dtype=np.uint8)
    out[:, : (hidden_dim + 1) // 2] = nibbles[:, 0::2] & np.uint8(0x0F)
    if hidden_dim > 1:
        odd_cols = nibbles[:, 1::2]
        out[:, : odd_cols.shape[1]] |= (odd_cols & np.uint8(0x0F)) << np.uint8(4)
    return out


@pytest.mark.parametrize("hidden_dim", (*ODD_AND_BOUNDARY_DIMS, 8224))
def test_glm_loop_fused_pass_mxfp4_odd_shapes_and_kv_sentinel(
    bridge: CpuParityBridge,
    hidden_dim: int,
) -> None:
    rng = np.random.default_rng(5000 + hidden_dim)
    num_tokens = 4
    eps = 1e-6
    n_blocks = (hidden_dim + 31) // 32

    n1 = rng.integers(0, 16, size=(num_tokens, hidden_dim), dtype=np.uint8)
    n2 = rng.integers(0, 16, size=(num_tokens, hidden_dim), dtype=np.uint8)
    p1 = _pack_e2m1_nibbles(n1)
    p2 = _pack_e2m1_nibbles(n2)
    # Normal E8M0 scales around 2^-3..2^3 (124..130)
    s1 = rng.integers(124, 131, size=(num_tokens, n_blocks), dtype=np.uint8)
    s2 = rng.integers(124, 131, size=(num_tokens, n_blocks), dtype=np.uint8)
    gate = np.array([0.2, 0.5, 0.8, 1.0], dtype=np.float32)
    weight = rng.uniform(0.5, 1.5, size=(hidden_dim,)).astype(np.float32)
    kv_mask = np.array([0, 1, 1, 0], dtype=np.uint8)
    kv_cache = np.full((num_tokens, hidden_dim), 0xBEEF, dtype=np.uint16)

    out_bf16, _ = bridge.glm_loop_fused_pass_mxfp4(
        p1,
        s1,
        p2,
        s2,
        hidden_dim=hidden_dim,
        gate_per_token=gate,
        norm_weight=weight,
        kv_reuse_mask=kv_mask,
        kv_cache_bf16=kv_cache,
        eps=eps,
        aligned_16=(hidden_dim % 32 == 0),
    )

    e2m1_lut = np.array([_ref_e2m1_f64(i) for i in range(16)], dtype=np.float64)
    e8m0_lut = np.array([_ref_e8m0_f64(i) for i in range(256)], dtype=np.float64)
    blk_idx = np.arange(hidden_dim) // 32
    x1_f64 = e2m1_lut[n1] * e8m0_lut[s1[:, blk_idx]]
    x2_f64 = e2m1_lut[n2] * e8m0_lut[s2[:, blk_idx]]
    ref_f64 = _ref_rms_pass_f64(x1_f64, x2_f64, gate.astype(np.float64), weight.astype(np.float64), eps)

    got_f64 = _bf16_arr_to_f64(out_bf16)
    np.testing.assert_allclose(got_f64, ref_f64, rtol=1e-2, atol=2e-2)

    for t in range(num_tokens):
        if kv_mask[t] == 0:
            np.testing.assert_array_equal(kv_cache[t], out_bf16[t])
        else:
            assert np.all(kv_cache[t] == 0xBEEF)


def test_mxfp4_e8m0_subnormal_0x00_and_nan_0xff_poisoning(bridge: CpuParityBridge) -> None:
    hidden_dim = 64
    # Token 0: scale 0x00 (2^-127 subnormal), non-zero nibbles -> must NOT flush to zero!
    # Token 1: scale 0xFF (qNaN) in block 1 -> poisons entire token RMSNorm output with NaN!
    n1 = np.full((2, hidden_dim), 0x2, dtype=np.uint8)  # +1.0
    n2 = np.full((2, hidden_dim), 0x2, dtype=np.uint8)  # +1.0
    p1 = _pack_e2m1_nibbles(n1)
    p2 = _pack_e2m1_nibbles(n2)
    s1 = np.array([[0x00, 0x00], [0x7F, 0xFF]], dtype=np.uint8)
    s2 = np.array([[0x00, 0x00], [0x7F, 0x7F]], dtype=np.uint8)
    gate = np.array([0.0, 0.0], dtype=np.float32)

    # Token 0: E8M0=0x00 (2^-127 subnormal) stays finite without NaN/Inf under eps=1e-6;
    # Token 1: E8M0=0xFF (qNaN) in block 1 poisons the entire token RMSNorm output with NaN.
    out_bf16, _ = bridge.glm_loop_fused_pass_mxfp4(
        p1, s1, p2, s2, hidden_dim=hidden_dim, gate_per_token=gate, eps=1e-6, aligned_16=True
    )
    tok0 = _bf16_arr_to_f64(out_bf16[0])
    tok1 = _bf16_arr_to_f64(out_bf16[1])
    assert np.all(np.isfinite(tok0))
    assert np.all(np.isnan(tok1)), "E8M0=0xFF must poison the entire token output with NaN!"

    # Also verify E8M0=0x00 (2^-127) with a large norm_weight (2^120) produces non-zero BF16 output
    # proving subnormal 2^-127 was NOT flushed to zero before multiplying!
    s1_sub = np.array([[0x00, 0x00]], dtype=np.uint8)
    s2_sub = np.array([[0x00, 0x00]], dtype=np.uint8)
    big_w = np.full(hidden_dim, 2.0**120, dtype=np.float32)
    out_sub, _ = bridge.glm_loop_fused_pass_mxfp4(
        p1[:1],
        s1_sub,
        p2[:1],
        s2_sub,
        hidden_dim=hidden_dim,
        gate_per_token=np.array([0.0], dtype=np.float32),
        norm_weight=big_w,
        eps=1.0,  # inv_rms = 1.0 -> y = 1.0 * 2^-127 * 2^120 = 2^-7
        aligned_16=True,
    )
    got_sub = _bf16_arr_to_f64(out_sub[0])
    np.testing.assert_allclose(got_sub, np.full(hidden_dim, 2.0**-7), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("hidden_dim", (*ODD_AND_BOUNDARY_DIMS, 8224))
def test_glm_loop_fused_pass_nvfp4_odd_shapes_and_kv_sentinel(
    bridge: CpuParityBridge,
    hidden_dim: int,
) -> None:
    rng = np.random.default_rng(7000 + hidden_dim)
    num_tokens = 4
    eps = 1e-6
    n_blocks = (hidden_dim + 15) // 16

    n1 = rng.integers(0, 16, size=(num_tokens, hidden_dim), dtype=np.uint8)
    n2 = rng.integers(0, 16, size=(num_tokens, hidden_dim), dtype=np.uint8)
    p1 = _pack_e2m1_nibbles(n1)
    p2 = _pack_e2m1_nibbles(n2)
    # Valid non-NaN positive E4M3 scales in [0.25, 4.0] (codes 0x28..0x48)
    s1 = rng.integers(0x28, 0x49, size=(num_tokens, n_blocks), dtype=np.uint8)
    s2 = rng.integers(0x28, 0x49, size=(num_tokens, n_blocks), dtype=np.uint8)
    g_scale_1 = 0.75
    g_scale_2 = 1.25
    gate = np.array([0.1, 0.5, 0.9, 1.0], dtype=np.float32)
    weight = rng.uniform(0.5, 1.5, size=(hidden_dim,)).astype(np.float32)
    kv_mask = np.array([1, 0, 1, 0], dtype=np.uint8)
    kv_cache = np.full((num_tokens, hidden_dim), 0xBEEF, dtype=np.uint16)

    out_bf16, _ = bridge.glm_loop_fused_pass_nvfp4(
        p1,
        s1,
        g_scale_1,
        p2,
        s2,
        g_scale_2,
        hidden_dim=hidden_dim,
        gate_per_token=gate,
        norm_weight=weight,
        kv_reuse_mask=kv_mask,
        kv_cache_bf16=kv_cache,
        eps=eps,
        aligned_16=(hidden_dim % 32 == 0),
    )

    e2m1_lut = np.array([_ref_e2m1_f64(i) for i in range(16)], dtype=np.float64)
    e4m3_lut = np.array([_ref_fp8_e4m3_f64(i) for i in range(256)], dtype=np.float64)
    blk_idx = np.arange(hidden_dim) // 16
    x1_f64 = e2m1_lut[n1] * (e4m3_lut[s1[:, blk_idx]] * g_scale_1)
    x2_f64 = e2m1_lut[n2] * (e4m3_lut[s2[:, blk_idx]] * g_scale_2)
    ref_f64 = _ref_rms_pass_f64(x1_f64, x2_f64, gate.astype(np.float64), weight.astype(np.float64), eps)

    got_f64 = _bf16_arr_to_f64(out_bf16)
    np.testing.assert_allclose(got_f64, ref_f64, rtol=1e-2, atol=2e-2)

    for t in range(num_tokens):
        if kv_mask[t] == 0:
            np.testing.assert_array_equal(kv_cache[t], out_bf16[t])
        else:
            assert np.all(kv_cache[t] == 0xBEEF)


@pytest.mark.parametrize("nan_code", [0x7F, 0xFF])
@pytest.mark.parametrize("hidden_dim", [32, 33])
def test_nvfp4_e4m3_nan_poisoning_when_global_scale_is_zero(
    bridge: CpuParityBridge,
    nan_code: int,
    hidden_dim: int,
) -> None:
    n_blocks = (hidden_dim + 15) // 16
    p1 = _pack_e2m1_nibbles(np.full((1, hidden_dim), 0x2, dtype=np.uint8))
    p2 = _pack_e2m1_nibbles(np.full((1, hidden_dim), 0x2, dtype=np.uint8))
    s1 = np.full((1, n_blocks), 0x38, dtype=np.uint8)
    s1[0, 0] = nan_code
    s2 = np.full((1, n_blocks), 0x38, dtype=np.uint8)
    gate = np.array([0.0], dtype=np.float32)

    out_bf16, _ = bridge.glm_loop_fused_pass_nvfp4(
        p1,
        s1,
        0.0,  # global_scale == 0.0 MUST NOT mask E4M3 NaN!
        p2,
        s2,
        1.0,
        hidden_dim=hidden_dim,
        gate_per_token=gate,
        eps=1e-6,
        aligned_16=(hidden_dim % 32 == 0),
    )
    got = _bf16_arr_to_f64(out_bf16)
    assert np.all(np.isnan(got)), (
        f"NVFP4 E4M3={nan_code:#04x} with global_scale=0.0 failed to poison output (D={hidden_dim})"
    )


def test_engram_uint64_overflow_and_zero_shard_guard(bridge: CpuParityBridge) -> None:
    """Verify ROW shard uint64_t overflow and invalid shard params safely return zeroed output."""
    hidden_dim = 16
    tbl = np.zeros((2, hidden_dim * 2), dtype=np.uint8)
    keys = np.array([1, 2, 3], dtype=np.uint64)

    # local_table_rows * shard_count would overflow uint64_t to 0 -> must NOT divide by zero!
    out_overflow = bridge.engram_hbm_gather(
        table_bytes=tbl,
        token_keys=keys,
        hidden_dim=hidden_dim,
        local_table_rows=1 << 63,
        dtype_mode=DtypeMode.BF16,
        shard_mode=ShardMode.ROW,
        shard_rank=0,
        shard_count=2,
        use_prehashed=False,
        aligned_16=True,
    )
    assert np.all(out_overflow == 0)

    # shard_rank >= shard_count or shard_count == 0 -> must return zeros safely
    out_bad_rank = bridge.engram_hbm_gather(
        table_bytes=tbl,
        token_keys=keys,
        hidden_dim=hidden_dim,
        local_table_rows=2,
        dtype_mode=DtypeMode.BF16,
        shard_mode=ShardMode.ROW,
        shard_rank=2,
        shard_count=2,
        use_prehashed=False,
    )
    assert np.all(out_bad_rank == 0)


def test_parity_bridge_validates_numpy_dtypes_and_sizes(bridge: CpuParityBridge) -> None:
    """Truncated or wrong-dtype NumPy arrays must be rejected before calling into C++."""
    with pytest.raises(ValueError, match="table_bytes too small"):
        bridge.engram_hbm_gather(
            table_bytes=np.zeros((1, 4), dtype=np.uint8),
            token_keys=np.array([0], dtype=np.uint64),
            hidden_dim=16,
            local_table_rows=4,
            dtype_mode=DtypeMode.BF16,
        )

    with pytest.raises(ValueError, match="dtype"):
        bridge.glm_loop_fused_pass_bf16(
            np.zeros((2, 16), dtype=np.float32),  # type: ignore[arg-type]
            np.zeros((2, 16), dtype=np.uint16),
        )

    with pytest.raises(ValueError, match="norm_weight"):
        bridge.glm_loop_fused_pass_bf16(
            np.zeros((2, 16), dtype=np.uint16),
            np.zeros((2, 16), dtype=np.uint16),
            norm_weight=np.ones((8,), dtype=np.float32),
        )

    with pytest.raises(ValueError, match="x1_e8m0_scales"):
        bridge.glm_loop_fused_pass_mxfp4(
            np.zeros((2, 16), dtype=np.uint8),
            np.zeros((2, 4), dtype=np.uint8),  # expected (2, 1)
            np.zeros((2, 16), dtype=np.uint8),
            np.zeros((2, 1), dtype=np.uint8),
            hidden_dim=32,
        )


def test_silicon_parity_harness_dry_run() -> None:
    """Gate-2 silicon parity harness runs cleanly in --dry-run mode on CPU hosts."""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    harness_path = Path(__file__).resolve().parent.parent / "scripts" / "run_silicon_parity_harness.py"
    assert harness_path.is_file()
    spec = importlib.util.spec_from_file_location("cmb_silicon_harness_test", harness_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    rc, report = mod.run_harness(
        arch=mod.SmArch.SM_90A,
        build_dir=Path(__file__).resolve().parent.parent / "build",
        dry_run=True,
    )
    assert rc == 0
    assert report["status"] == "DRY_RUN_READY"
    assert report["cpu_reference_shapes"]["engram_fp8_silu"] == [4, 256]
    assert report["cpu_reference_shapes"]["glm_bf16"] == [4, 256]
    assert report["cpu_reference_shapes"]["glm_mxfp4"] == [4, 256]
    assert report["cpu_reference_shapes"]["glm_nvfp4"] == [4, 256]
    assert json.loads(json.dumps(report))["arch"] == "sm_90a"
