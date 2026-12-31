// SPDX-License-Identifier: Apache-2.0
// DeepSeek Engram HBM streaming gather kernel (v0.1.1-gate1, RT-07, RT-08).
// Unified entrypoint supporting BF16, FP16, and OCP FP8 E4M3FN tables, fused
// NONE/SILU/SIGMOID gating, COLUMN/ROW sharding, prehashed or SplitMix64 keys,
// 128-bit streaming loads (__ldcs -> LDG.E.EF.128 / LDG.E.128) & 128-bit BF16
// stores (STG.E.128), 0 B static SMEM, 0 spills, overflow-safe shard indexing,
// and 16-byte pointer alignment guards preserving global address space (SASS-05).

#include <cstdint>

#include "include/cmb_math_core.hpp"

namespace {

template <typename T>
__device__ __forceinline__ bool is_aligned_16(const T* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(0xFu)) == 0u;
}

__device__ __forceinline__ uint4 pack_bf16x8(
    uint16_t b0,
    uint16_t b1,
    uint16_t b2,
    uint16_t b3,
    uint16_t b4,
    uint16_t b5,
    uint16_t b6,
    uint16_t b7) noexcept {
    uint4 out;
    out.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
    out.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u);
    out.z = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16u);
    out.w = static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16u);
    return out;
}

__device__ __forceinline__ float apply_engram_elem_transform(
    float val,
    bool has_row_scale,
    float row_scale,
    uint32_t gate_mode,
    bool has_gate_scalar,
    float gate_factor) noexcept {
    if (has_row_scale) {
        val *= row_scale;
    }
    if (gate_mode == static_cast<uint32_t>(cmb::GateMode::NONE)) {
        return val;
    }
    if (has_gate_scalar) {
        return val * gate_factor;
    }
    if (gate_mode == static_cast<uint32_t>(cmb::GateMode::SILU)) {
        return cmb::silu_f32(val);
    }
    return cmb::sigmoid_f32(val);
}

__device__ __forceinline__ uint4 transform_f32x8_to_bf16_u4(
    float v0,
    float v1,
    float v2,
    float v3,
    float v4,
    float v5,
    float v6,
    float v7,
    bool has_row_scale,
    float row_scale,
    uint32_t gate_mode,
    bool has_gate_scalar,
    float gate_factor) noexcept {
    const uint16_t b0 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v0, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b1 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v1, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b2 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v2, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b3 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v3, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b4 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v4, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b5 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v5, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b6 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v6, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    const uint16_t b7 = cmb::f32_to_bf16_rne(
        apply_engram_elem_transform(v7, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
    return pack_bf16x8(b0, b1, b2, b3, b4, b5, b6, b7);
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void engram_hbm_gather(
    const uint8_t* __restrict__ table_bytes,
    const uint64_t* __restrict__ token_keys,
    const float* __restrict__ row_scales,
    const float* __restrict__ gate_in,
    uint16_t* __restrict__ out_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    uint64_t local_table_rows,
    uint64_t hash_salt,
    uint32_t dtype_mode,
    uint32_t gate_mode,
    uint32_t shard_mode,
    uint32_t shard_rank,
    uint32_t shard_count,
    uint32_t use_prehashed,
    uint32_t aligned_16) {
    const uint32_t token_idx = blockIdx.x;
    if (token_idx >= num_tokens || hidden_dim == 0u || out_bf16 == nullptr) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t out_row_off = static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(hidden_dim);
    const bool out_aligned_16 = (aligned_16 != 0u) && is_aligned_16(out_bf16);

    // Resolve global -> local row mapping under COLUMN or ROW sharding with uint64_t overflow guards.
    bool owns_row = false;
    uint64_t local_row = 0ULL;
    if (local_table_rows > 0ULL && shard_count > 0u && token_keys != nullptr && table_bytes != nullptr) {
        const bool is_row_shard = (shard_mode == static_cast<uint32_t>(cmb::ShardMode::ROW));
        bool shard_bounds_valid = true;
        uint64_t total_rows = local_table_rows;
        if (is_row_shard) {
            const uint64_t sc64 = static_cast<uint64_t>(shard_count);
            constexpr uint64_t kMaxU64 = ~static_cast<uint64_t>(0ULL);
            if (shard_rank >= shard_count || local_table_rows > (kMaxU64 / sc64)) {
                shard_bounds_valid = false;
            } else {
                total_rows = local_table_rows * sc64;
            }
        }
        if (shard_bounds_valid && total_rows > 0ULL) {
            const uint64_t raw_key = token_keys[token_idx];
            const uint64_t global_row =
                (use_prehashed != 0u)
                    ? raw_key
                    : (cmb::splitmix64(raw_key ^ hash_salt) % total_rows);

            if (is_row_shard) {
                const uint64_t row_start = local_table_rows * static_cast<uint64_t>(shard_rank);
                if (global_row >= row_start && (global_row - row_start) < local_table_rows) {
                    owns_row = true;
                    local_row = global_row - row_start;
                }
            } else if (global_row < local_table_rows) {
                owns_row = true;
                local_row = global_row;
            }
        }
    }

    // Row-shard miss or OOB key: emit exact +0.0 BF16 ready for cross-rank AllReduce(SUM).
    if (!owns_row) {
        if (out_aligned_16 && ((hidden_dim & 7u) == 0u)) {
            const uint32_t n_vec = hidden_dim >> 3u;
            uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
            const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t v = tid; v < n_vec; v += blockDim.x) {
                out_u4[v] = zero_u4;
            }
        } else {
            for (uint32_t d = tid; d < hidden_dim; d += blockDim.x) {
                out_bf16[out_row_off + d] = 0x0000u;
            }
        }
        return;
    }

    const bool ptrs_aligned_16 = out_aligned_16 && is_aligned_16(table_bytes);

    const bool has_row_scale = (row_scales != nullptr);
    const float row_scale = has_row_scale ? row_scales[local_row] : 1.0f;

    const bool has_gate_scalar = (gate_in != nullptr);
    float gate_factor = 1.0f;
    if (has_gate_scalar && gate_mode != static_cast<uint32_t>(cmb::GateMode::NONE)) {
        const float g_logit = gate_in[token_idx];
        gate_factor = (gate_mode == static_cast<uint32_t>(cmb::GateMode::SILU))
                          ? cmb::silu_f32(g_logit)
                          : cmb::sigmoid_f32(g_logit);
    }

    if (dtype_mode == static_cast<uint32_t>(cmb::DtypeMode::BF16)) {
        const uint64_t row_byte_off = local_row * static_cast<uint64_t>(hidden_dim) * 2ULL;
        if (ptrs_aligned_16 && ((hidden_dim & 7u) == 0u)) {
            const uint32_t n_vec = hidden_dim >> 3u;
            const uint4* __restrict__ src_u4 =
                reinterpret_cast<const uint4*>(table_bytes + row_byte_off);
            uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
            for (uint32_t v = tid; v < n_vec; v += blockDim.x) {
                const uint4 raw = __ldcs(src_u4 + v);
                const float v0 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                const float v1 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
                const float v2 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                const float v3 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.y >> 16u));
                const float v4 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
                const float v5 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.z >> 16u));
                const float v6 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
                const float v7 = cmb::bf16_to_f32(static_cast<uint16_t>(raw.w >> 16u));
                dst_u4[v] = transform_f32x8_to_bf16_u4(
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                    has_row_scale,
                    row_scale,
                    gate_mode,
                    has_gate_scalar,
                    gate_factor);
            }
        } else {
            const uint16_t* __restrict__ src_u16 =
                reinterpret_cast<const uint16_t*>(table_bytes + row_byte_off);
            for (uint32_t d = tid; d < hidden_dim; d += blockDim.x) {
                const float val = cmb::bf16_to_f32(__ldcs(src_u16 + d));
                out_bf16[out_row_off + d] = cmb::f32_to_bf16_rne(
                    apply_engram_elem_transform(
                        val, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
            }
        }
        return;
    }

    if (dtype_mode == static_cast<uint32_t>(cmb::DtypeMode::FP16)) {
        const uint64_t row_byte_off = local_row * static_cast<uint64_t>(hidden_dim) * 2ULL;
        if (ptrs_aligned_16 && ((hidden_dim & 7u) == 0u)) {
            const uint32_t n_vec = hidden_dim >> 3u;
            const uint4* __restrict__ src_u4 =
                reinterpret_cast<const uint4*>(table_bytes + row_byte_off);
            uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
            for (uint32_t v = tid; v < n_vec; v += blockDim.x) {
                const uint4 raw = __ldcs(src_u4 + v);
                const float v0 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                const float v1 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
                const float v2 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                const float v3 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.y >> 16u));
                const float v4 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
                const float v5 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.z >> 16u));
                const float v6 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
                const float v7 = cmb::fp16_to_f32(static_cast<uint16_t>(raw.w >> 16u));
                dst_u4[v] = transform_f32x8_to_bf16_u4(
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                    has_row_scale,
                    row_scale,
                    gate_mode,
                    has_gate_scalar,
                    gate_factor);
            }
        } else {
            const uint16_t* __restrict__ src_u16 =
                reinterpret_cast<const uint16_t*>(table_bytes + row_byte_off);
            for (uint32_t d = tid; d < hidden_dim; d += blockDim.x) {
                const float val = cmb::fp16_to_f32(__ldcs(src_u16 + d));
                out_bf16[out_row_off + d] = cmb::f32_to_bf16_rne(
                    apply_engram_elem_transform(
                        val, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
            }
        }
        return;
    }

    // DtypeMode::FP8_OCP_E4M3 (1 byte/elem: 1x uint4 load = 16 FP8 -> 2x uint4 BF16 stores)
    const uint64_t row_byte_off = local_row * static_cast<uint64_t>(hidden_dim);
    if (ptrs_aligned_16 && ((hidden_dim & 15u) == 0u)) {
        const uint32_t n_vec16 = hidden_dim >> 4u;
        const uint4* __restrict__ src_u4 =
            reinterpret_cast<const uint4*>(table_bytes + row_byte_off);
        uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
        for (uint32_t v = tid; v < n_vec16; v += blockDim.x) {
            const uint4 raw = __ldcs(src_u4 + v);
            const float v0 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>(raw.x & 0xFFu));
            const float v1 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.x >> 8u) & 0xFFu));
            const float v2 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.x >> 16u) & 0xFFu));
            const float v3 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.x >> 24u) & 0xFFu));
            const float v4 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>(raw.y & 0xFFu));
            const float v5 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.y >> 8u) & 0xFFu));
            const float v6 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.y >> 16u) & 0xFFu));
            const float v7 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.y >> 24u) & 0xFFu));
            dst_u4[v * 2u] = transform_f32x8_to_bf16_u4(
                v0,
                v1,
                v2,
                v3,
                v4,
                v5,
                v6,
                v7,
                has_row_scale,
                row_scale,
                gate_mode,
                has_gate_scalar,
                gate_factor);

            const float v8 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>(raw.z & 0xFFu));
            const float v9 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.z >> 8u) & 0xFFu));
            const float v10 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.z >> 16u) & 0xFFu));
            const float v11 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.z >> 24u) & 0xFFu));
            const float v12 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>(raw.w & 0xFFu));
            const float v13 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.w >> 8u) & 0xFFu));
            const float v14 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.w >> 16u) & 0xFFu));
            const float v15 = cmb::fp8_e4m3_to_f32(static_cast<uint8_t>((raw.w >> 24u) & 0xFFu));
            dst_u4[v * 2u + 1u] = transform_f32x8_to_bf16_u4(
                v8,
                v9,
                v10,
                v11,
                v12,
                v13,
                v14,
                v15,
                has_row_scale,
                row_scale,
                gate_mode,
                has_gate_scalar,
                gate_factor);
        }
    } else {
        const uint8_t* __restrict__ src_u8 = table_bytes + row_byte_off;
        for (uint32_t d = tid; d < hidden_dim; d += blockDim.x) {
            const float val = cmb::fp8_e4m3_to_f32(__ldcs(src_u8 + d));
            out_bf16[out_row_off + d] = cmb::f32_to_bf16_rne(
                apply_engram_elem_transform(
                    val, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
        }
    }
}
