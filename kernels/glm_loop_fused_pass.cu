// SPDX-License-Identifier: Apache-2.0
// Fused GLM-5.4 Looped Transformer residual-blend + RMSNorm + Hybrid KV cache pass
// (v0.1.1-gate1, RT-02, RT-08, RT-10).
// Three __launch_bounds__(256, 2) entrypoints: BF16, MXFP4 (E8M0, block=32),
// and NVFP4 (E4M3 + FP32 global_scale, block=16).
// Exact 32 B static SMEM (__shared__ float s_warp_sq[8]), 1 single __syncthreads(),
// Warp32 shuffle reduction, ZERO dynamic/indexed local arrays, blockDim.x==256
// guard, and 16-byte pointer alignment guards preserving global address space (SASS-05).

#include <cstdint>

#include "include/cmb_math_core.hpp"

namespace {

template <typename T>
__device__ __forceinline__ bool is_aligned_16(const T* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(0xFu)) == 0u;
}

__device__ __forceinline__ float block_reduce_sum_sq(
    float local_sq,
    float (&s_warp_sq)[8]) noexcept {
    // Intra-warp Warp32 butterfly reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, off);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        s_warp_sq[warp] = local_sq;
    }
    __syncthreads();

    // Every warp reduces s_warp_sq[0..7] and broadcasts from lane 0 without a second barrier.
    float w_val = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
    w_val += __shfl_xor_sync(0xFFFFFFFFu, w_val, 4);
    w_val += __shfl_xor_sync(0xFFFFFFFFu, w_val, 2);
    w_val += __shfl_xor_sync(0xFFFFFFFFu, w_val, 1);
    return __shfl_sync(0xFFFFFFFFu, w_val, 0);
}

__device__ __forceinline__ uint4 norm_and_pack_f4x2_to_bf16_u4(
    float4 a,
    float4 b,
    float inv_rms,
    const float4* __restrict__ w_f4,
    uint32_t f4_base_idx) noexcept {
    float4 w0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 w1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (w_f4 != nullptr) {
        w0 = w_f4[f4_base_idx];
        w1 = w_f4[f4_base_idx + 1u];
    }
    const uint16_t b0 = cmb::f32_to_bf16_rne((a.x * inv_rms) * w0.x);
    const uint16_t b1 = cmb::f32_to_bf16_rne((a.y * inv_rms) * w0.y);
    const uint16_t b2 = cmb::f32_to_bf16_rne((a.z * inv_rms) * w0.z);
    const uint16_t b3 = cmb::f32_to_bf16_rne((a.w * inv_rms) * w0.w);
    const uint16_t b4 = cmb::f32_to_bf16_rne((b.x * inv_rms) * w1.x);
    const uint16_t b5 = cmb::f32_to_bf16_rne((b.y * inv_rms) * w1.y);
    const uint16_t b6 = cmb::f32_to_bf16_rne((b.z * inv_rms) * w1.z);
    const uint16_t b7 = cmb::f32_to_bf16_rne((b.w * inv_rms) * w1.w);

    uint4 out;
    out.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
    out.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u);
    out.z = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16u);
    out.w = static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16u);
    return out;
}

__device__ __forceinline__ float accum_sq_f4x2(float sq, float4 a, float4 b) noexcept {
    sq += a.x * a.x;
    sq += a.y * a.y;
    sq += a.z * a.z;
    sq += a.w * a.w;
    sq += b.x * b.x;
    sq += b.y * b.y;
    sq += b.z * b.z;
    sq += b.w * b.w;
    return sq;
}

__device__ __forceinline__ void decode_blend_bf16_u4(
    uint4 r1,
    uint4 r2,
    float g,
    float4& out_a,
    float4& out_b) noexcept {
    out_a.x = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.x & 0xFFFFu)),
        g);
    out_a.y = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.x >> 16u)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.x >> 16u)),
        g);
    out_a.z = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.y & 0xFFFFu)),
        g);
    out_a.w = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.y >> 16u)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.y >> 16u)),
        g);
    out_b.x = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.z & 0xFFFFu)),
        g);
    out_b.y = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.z >> 16u)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.z >> 16u)),
        g);
    out_b.z = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.w & 0xFFFFu)),
        g);
    out_b.w = cmb::convex_blend_f32(
        cmb::bf16_to_f32(static_cast<uint16_t>(r1.w >> 16u)),
        cmb::bf16_to_f32(static_cast<uint16_t>(r2.w >> 16u)),
        g);
}

__device__ __forceinline__ void decode_blend_e2m1x8(
    uint32_t p1,
    uint32_t p2,
    float s1,
    float s2,
    float g,
    float4& out_a,
    float4& out_b) noexcept {
    float u0, u1, u2, u3, u4, u5, u6, u7;
    float v0, v1, v2, v3, v4, v5, v6, v7;
    cmb::e2m1x8_to_f32x8(p1, u0, u1, u2, u3, u4, u5, u6, u7);
    cmb::e2m1x8_to_f32x8(p2, v0, v1, v2, v3, v4, v5, v6, v7);
    out_a.x = cmb::convex_blend_f32(u0 * s1, v0 * s2, g);
    out_a.y = cmb::convex_blend_f32(u1 * s1, v1 * s2, g);
    out_a.z = cmb::convex_blend_f32(u2 * s1, v2 * s2, g);
    out_a.w = cmb::convex_blend_f32(u3 * s1, v3 * s2, g);
    out_b.x = cmb::convex_blend_f32(u4 * s1, v4 * s2, g);
    out_b.y = cmb::convex_blend_f32(u5 * s1, v5 * s2, g);
    out_b.z = cmb::convex_blend_f32(u6 * s1, v6 * s2, g);
    out_b.w = cmb::convex_blend_f32(u7 * s1, v7 * s2, g);
}

}  // namespace

// ===========================================================================
// 1. BF16 Fused Loop Pass (Register-cached for D <= 6144, streaming > 6144,
//    scalar fallback for odd/unaligned hidden_dim)
// ===========================================================================

extern "C" __global__ __launch_bounds__(256, 2) void glm_loop_fused_pass_bf16(
    const uint16_t* __restrict__ x1_bf16,
    const uint16_t* __restrict__ x2_bf16,
    const float* __restrict__ gate_per_token,
    const float* __restrict__ norm_weight,
    const uint8_t* __restrict__ kv_reuse_mask,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16) {
    __shared__ float s_warp_sq[8];

    if (blockDim.x != 256u) {
        return;
    }

    const uint32_t token_id = blockIdx.x;
    if (token_id >= num_tokens || hidden_dim == 0u || x1_bf16 == nullptr || x2_bf16 == nullptr ||
        out_bf16 == nullptr) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const float g = (gate_per_token != nullptr) ? gate_per_token[token_id] : 0.5f;
    const bool write_kv =
        (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
    const uint64_t row_off = static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);

    const bool ptrs_aligned = is_aligned_16(x1_bf16) && is_aligned_16(x2_bf16) &&
                              is_aligned_16(out_bf16) &&
                              (norm_weight == nullptr || is_aligned_16(norm_weight)) &&
                              (!write_kv || is_aligned_16(kv_cache_bf16));
    const bool vec_aligned = (aligned_16 != 0u) && ((hidden_dim & 7u) == 0u) && ptrs_aligned;
    const bool use_reg_cache = vec_aligned && (hidden_dim <= 6144u);

    // Explicit named registers for D <= 6144 (3 vector strides x 8 elems = 24 floats, ZERO arrays)
    float4 r0a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r0b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r2a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r2b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float local_sq = 0.0f;

    if (use_reg_cache) {
        const uint32_t n_vec = hidden_dim >> 3u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_bf16 + row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_bf16 + row_off);

        const uint32_t v0 = tid;
        if (v0 < n_vec) {
            decode_blend_bf16_u4(x1_u4[v0], x2_u4[v0], g, r0a, r0b);
            local_sq = accum_sq_f4x2(local_sq, r0a, r0b);
        }
        const uint32_t v1 = tid + 256u;
        if (v1 < n_vec) {
            decode_blend_bf16_u4(x1_u4[v1], x2_u4[v1], g, r1a, r1b);
            local_sq = accum_sq_f4x2(local_sq, r1a, r1b);
        }
        const uint32_t v2 = tid + 512u;
        if (v2 < n_vec) {
            decode_blend_bf16_u4(x1_u4[v2], x2_u4[v2], g, r2a, r2b);
            local_sq = accum_sq_f4x2(local_sq, r2a, r2b);
        }
    } else if (vec_aligned) {
        const uint32_t n_vec = hidden_dim >> 3u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_bf16 + row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_bf16 + row_off);
        for (uint32_t v = tid; v < n_vec; v += 256u) {
            float4 ta, tb;
            decode_blend_bf16_u4(x1_u4[v], x2_u4[v], g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const float b = cmb::convex_blend_f32(
                cmb::bf16_to_f32(x1_bf16[row_off + d]),
                cmb::bf16_to_f32(x2_bf16[row_off + d]),
                g);
            local_sq += b * b;
        }
    }

    // Single Warp32 + 32 B SMEM block reduction (1 single __syncthreads())
    const float total_sq = block_reduce_sum_sq(local_sq, s_warp_sq);
    const float inv_rms = cmb::inv_rms_f32(total_sq / static_cast<float>(hidden_dim), eps);

    if (use_reg_cache) {
        const uint32_t n_vec = hidden_dim >> 3u;
        const float4* __restrict__ w_f4 =
            (norm_weight != nullptr) ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
        uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + row_off);
        uint4* __restrict__ kv_u4 =
            write_kv ? reinterpret_cast<uint4*>(kv_cache_bf16 + row_off) : nullptr;

        const uint32_t v0 = tid;
        if (v0 < n_vec) {
            const uint4 packed = norm_and_pack_f4x2_to_bf16_u4(r0a, r0b, inv_rms, w_f4, v0 * 2u);
            out_u4[v0] = packed;
            if (kv_u4 != nullptr) {
                kv_u4[v0] = packed;
            }
        }
        const uint32_t v1 = tid + 256u;
        if (v1 < n_vec) {
            const uint4 packed = norm_and_pack_f4x2_to_bf16_u4(r1a, r1b, inv_rms, w_f4, v1 * 2u);
            out_u4[v1] = packed;
            if (kv_u4 != nullptr) {
                kv_u4[v1] = packed;
            }
        }
        const uint32_t v2 = tid + 512u;
        if (v2 < n_vec) {
            const uint4 packed = norm_and_pack_f4x2_to_bf16_u4(r2a, r2b, inv_rms, w_f4, v2 * 2u);
            out_u4[v2] = packed;
            if (kv_u4 != nullptr) {
                kv_u4[v2] = packed;
            }
        }
    } else if (vec_aligned) {
        const uint32_t n_vec = hidden_dim >> 3u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_bf16 + row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_bf16 + row_off);
        const float4* __restrict__ w_f4 =
            (norm_weight != nullptr) ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
        uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + row_off);
        uint4* __restrict__ kv_u4 =
            write_kv ? reinterpret_cast<uint4*>(kv_cache_bf16 + row_off) : nullptr;

        for (uint32_t v = tid; v < n_vec; v += 256u) {
            float4 ta, tb;
            decode_blend_bf16_u4(x1_u4[v], x2_u4[v], g, ta, tb);
            const uint4 packed = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, v * 2u);
            out_u4[v] = packed;
            if (kv_u4 != nullptr) {
                kv_u4[v] = packed;
            }
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const float b = cmb::convex_blend_f32(
                cmb::bf16_to_f32(x1_bf16[row_off + d]),
                cmb::bf16_to_f32(x2_bf16[row_off + d]),
                g);
            const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
            const uint16_t out_b = cmb::f32_to_bf16_rne((b * inv_rms) * w);
            out_bf16[row_off + d] = out_b;
            if (write_kv) {
                kv_cache_bf16[row_off + d] = out_b;
            }
        }
    }
}

// ===========================================================================
// 2. MXFP4 Fused Loop Pass (block=32, E8M0 scale; 1x uint4 = 32 FP4 elems)
//    Register-cached for D <= 8192 via explicit b0..b7 (ZERO local arrays)
// ===========================================================================

extern "C" __global__ __launch_bounds__(256, 2) void glm_loop_fused_pass_mxfp4(
    const uint8_t* __restrict__ x1_fp4,
    const uint8_t* __restrict__ x1_e8m0_scales,
    const uint8_t* __restrict__ x2_fp4,
    const uint8_t* __restrict__ x2_e8m0_scales,
    const float* __restrict__ gate_per_token,
    const float* __restrict__ norm_weight,
    const uint8_t* __restrict__ kv_reuse_mask,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16) {
    __shared__ float s_warp_sq[8];

    if (blockDim.x != 256u) {
        return;
    }

    const uint32_t token_id = blockIdx.x;
    if (token_id >= num_tokens || hidden_dim == 0u || x1_fp4 == nullptr ||
        x1_e8m0_scales == nullptr || x2_fp4 == nullptr || x2_e8m0_scales == nullptr ||
        out_bf16 == nullptr) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const float g = (gate_per_token != nullptr) ? gate_per_token[token_id] : 0.5f;
    const bool write_kv =
        (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
    const uint64_t out_row_off = static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
    const uint64_t packed_row_bytes = static_cast<uint64_t>((hidden_dim + 1u) >> 1u);
    const uint64_t fp4_row_off = static_cast<uint64_t>(token_id) * packed_row_bytes;
    const uint64_t scales_per_row = static_cast<uint64_t>((hidden_dim + 31u) >> 5u);
    const uint64_t scale_row_off = static_cast<uint64_t>(token_id) * scales_per_row;

    const bool ptrs_aligned = is_aligned_16(x1_fp4) && is_aligned_16(x2_fp4) &&
                              is_aligned_16(out_bf16) &&
                              (norm_weight == nullptr || is_aligned_16(norm_weight)) &&
                              (!write_kv || is_aligned_16(kv_cache_bf16));
    const bool vec_aligned = (aligned_16 != 0u) && ((hidden_dim & 31u) == 0u) && ptrs_aligned;
    const bool use_reg_cache = vec_aligned && (hidden_dim <= 8192u);

    // Explicit named registers b0..b7 (32 floats = 1 full 32-elem MXFP4 block per thread)
    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b5 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b6 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b7 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float local_sq = 0.0f;

    if (use_reg_cache) {
        const uint32_t n_blocks = hidden_dim >> 5u;
        if (tid < n_blocks) {
            const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_fp4 + fp4_row_off);
            const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_fp4 + fp4_row_off);
            const uint4 r1 = x1_u4[tid];
            const uint4 r2 = x2_u4[tid];
            const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + tid]);
            const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + tid]);

            decode_blend_e2m1x8(r1.x, r2.x, s1, s2, g, b0, b1);
            local_sq = accum_sq_f4x2(local_sq, b0, b1);
            decode_blend_e2m1x8(r1.y, r2.y, s1, s2, g, b2, b3);
            local_sq = accum_sq_f4x2(local_sq, b2, b3);
            decode_blend_e2m1x8(r1.z, r2.z, s1, s2, g, b4, b5);
            local_sq = accum_sq_f4x2(local_sq, b4, b5);
            decode_blend_e2m1x8(r1.w, r2.w, s1, s2, g, b6, b7);
            local_sq = accum_sq_f4x2(local_sq, b6, b7);
        }
    } else if (vec_aligned) {
        const uint32_t n_blocks = hidden_dim >> 5u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_fp4 + fp4_row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_fp4 + fp4_row_off);
        for (uint32_t blk = tid; blk < n_blocks; blk += 256u) {
            const uint4 r1 = x1_u4[blk];
            const uint4 r2 = x2_u4[blk];
            const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + blk]);
            const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + blk]);
            float4 ta, tb;
            decode_blend_e2m1x8(r1.x, r2.x, s1, s2, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
            decode_blend_e2m1x8(r1.y, r2.y, s1, s2, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
            decode_blend_e2m1x8(r1.z, r2.z, s1, s2, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
            decode_blend_e2m1x8(r1.w, r2.w, s1, s2, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const uint32_t byte_idx = d >> 1u;
            const uint32_t shift = (d & 1u) << 2u;
            const uint32_t nib1 = (static_cast<uint32_t>(x1_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t nib2 = (static_cast<uint32_t>(x2_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t blk = d >> 5u;
            const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + blk]);
            const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + blk]);
            const float b = cmb::convex_blend_f32(
                cmb::e2m1_to_f32_alu(nib1) * s1,
                cmb::e2m1_to_f32_alu(nib2) * s2,
                g);
            local_sq += b * b;
        }
    }

    const float total_sq = block_reduce_sum_sq(local_sq, s_warp_sq);
    const float inv_rms = cmb::inv_rms_f32(total_sq / static_cast<float>(hidden_dim), eps);

    if (use_reg_cache) {
        const uint32_t n_blocks = hidden_dim >> 5u;
        if (tid < n_blocks) {
            const float4* __restrict__ w_f4 =
                (norm_weight != nullptr) ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
            uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
            uint4* __restrict__ kv_u4 =
                write_kv ? reinterpret_cast<uint4*>(kv_cache_bf16 + out_row_off) : nullptr;

            const uint32_t out_base = tid * 4u;
            const uint32_t w_base = tid * 8u;
            const uint4 p0 = norm_and_pack_f4x2_to_bf16_u4(b0, b1, inv_rms, w_f4, w_base);
            const uint4 p1 = norm_and_pack_f4x2_to_bf16_u4(b2, b3, inv_rms, w_f4, w_base + 2u);
            const uint4 p2 = norm_and_pack_f4x2_to_bf16_u4(b4, b5, inv_rms, w_f4, w_base + 4u);
            const uint4 p3 = norm_and_pack_f4x2_to_bf16_u4(b6, b7, inv_rms, w_f4, w_base + 6u);
            out_u4[out_base] = p0;
            out_u4[out_base + 1u] = p1;
            out_u4[out_base + 2u] = p2;
            out_u4[out_base + 3u] = p3;
            if (kv_u4 != nullptr) {
                kv_u4[out_base] = p0;
                kv_u4[out_base + 1u] = p1;
                kv_u4[out_base + 2u] = p2;
                kv_u4[out_base + 3u] = p3;
            }
        }
    } else if (vec_aligned) {
        const uint32_t n_blocks = hidden_dim >> 5u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_fp4 + fp4_row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_fp4 + fp4_row_off);
        const float4* __restrict__ w_f4 =
            (norm_weight != nullptr) ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
        uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
        uint4* __restrict__ kv_u4 =
            write_kv ? reinterpret_cast<uint4*>(kv_cache_bf16 + out_row_off) : nullptr;

        for (uint32_t blk = tid; blk < n_blocks; blk += 256u) {
            const uint4 r1 = x1_u4[blk];
            const uint4 r2 = x2_u4[blk];
            const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + blk]);
            const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + blk]);
            const uint32_t out_base = blk * 4u;
            const uint32_t w_base = blk * 8u;
            float4 ta, tb;

            decode_blend_e2m1x8(r1.x, r2.x, s1, s2, g, ta, tb);
            const uint4 p0 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base);
            decode_blend_e2m1x8(r1.y, r2.y, s1, s2, g, ta, tb);
            const uint4 p1 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base + 2u);
            decode_blend_e2m1x8(r1.z, r2.z, s1, s2, g, ta, tb);
            const uint4 p2 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base + 4u);
            decode_blend_e2m1x8(r1.w, r2.w, s1, s2, g, ta, tb);
            const uint4 p3 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base + 6u);

            out_u4[out_base] = p0;
            out_u4[out_base + 1u] = p1;
            out_u4[out_base + 2u] = p2;
            out_u4[out_base + 3u] = p3;
            if (kv_u4 != nullptr) {
                kv_u4[out_base] = p0;
                kv_u4[out_base + 1u] = p1;
                kv_u4[out_base + 2u] = p2;
                kv_u4[out_base + 3u] = p3;
            }
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const uint32_t byte_idx = d >> 1u;
            const uint32_t shift = (d & 1u) << 2u;
            const uint32_t nib1 = (static_cast<uint32_t>(x1_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t nib2 = (static_cast<uint32_t>(x2_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t blk = d >> 5u;
            const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + blk]);
            const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + blk]);
            const float b = cmb::convex_blend_f32(
                cmb::e2m1_to_f32_alu(nib1) * s1,
                cmb::e2m1_to_f32_alu(nib2) * s2,
                g);
            const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
            const uint16_t out_b = cmb::f32_to_bf16_rne((b * inv_rms) * w);
            out_bf16[out_row_off + d] = out_b;
            if (write_kv) {
                kv_cache_bf16[out_row_off + d] = out_b;
            }
        }
    }
}

// ===========================================================================
// 3. NVFP4 Fused Loop Pass (block=16, E4M3 scale + FP32 global_scale;
//    1x uint4 = 2 consecutive 16-elem blocks = 32 FP4 elems)
//    Register-cached for D <= 8192 via explicit b0..b7 (ZERO local arrays)
// ===========================================================================

extern "C" __global__ __launch_bounds__(256, 2) void glm_loop_fused_pass_nvfp4(
    const uint8_t* __restrict__ x1_fp4,
    const uint8_t* __restrict__ x1_e4m3_scales,
    float x1_global_scale,
    const uint8_t* __restrict__ x2_fp4,
    const uint8_t* __restrict__ x2_e4m3_scales,
    float x2_global_scale,
    const float* __restrict__ gate_per_token,
    const float* __restrict__ norm_weight,
    const uint8_t* __restrict__ kv_reuse_mask,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16) {
    __shared__ float s_warp_sq[8];

    if (blockDim.x != 256u) {
        return;
    }

    const uint32_t token_id = blockIdx.x;
    if (token_id >= num_tokens || hidden_dim == 0u || x1_fp4 == nullptr ||
        x1_e4m3_scales == nullptr || x2_fp4 == nullptr || x2_e4m3_scales == nullptr ||
        out_bf16 == nullptr) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const float g = (gate_per_token != nullptr) ? gate_per_token[token_id] : 0.5f;
    const bool write_kv =
        (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
    const uint64_t out_row_off = static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
    const uint64_t packed_row_bytes = static_cast<uint64_t>((hidden_dim + 1u) >> 1u);
    const uint64_t fp4_row_off = static_cast<uint64_t>(token_id) * packed_row_bytes;
    const uint64_t scales_per_row = static_cast<uint64_t>((hidden_dim + 15u) >> 4u);
    const uint64_t scale_row_off = static_cast<uint64_t>(token_id) * scales_per_row;

    const bool ptrs_aligned = is_aligned_16(x1_fp4) && is_aligned_16(x2_fp4) &&
                              is_aligned_16(out_bf16) &&
                              (norm_weight == nullptr || is_aligned_16(norm_weight)) &&
                              (!write_kv || is_aligned_16(kv_cache_bf16));
    const bool vec_aligned = (aligned_16 != 0u) && ((hidden_dim & 31u) == 0u) && ptrs_aligned;
    const bool use_reg_cache = vec_aligned && (hidden_dim <= 8192u);

    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b5 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b6 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b7 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float local_sq = 0.0f;

    if (use_reg_cache) {
        const uint32_t n_vec32 = hidden_dim >> 5u;
        if (tid < n_vec32) {
            const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_fp4 + fp4_row_off);
            const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_fp4 + fp4_row_off);
            const uint4 r1 = x1_u4[tid];
            const uint4 r2 = x2_u4[tid];

            const uint64_t sc_lo = scale_row_off + static_cast<uint64_t>(tid) * 2ULL;
            const uint64_t sc_hi = sc_lo + 1ULL;
            const float s1_lo = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_lo], x1_global_scale);
            const float s2_lo = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_lo], x2_global_scale);
            const float s1_hi = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_hi], x1_global_scale);
            const float s2_hi = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_hi], x2_global_scale);

            decode_blend_e2m1x8(r1.x, r2.x, s1_lo, s2_lo, g, b0, b1);
            local_sq = accum_sq_f4x2(local_sq, b0, b1);
            decode_blend_e2m1x8(r1.y, r2.y, s1_lo, s2_lo, g, b2, b3);
            local_sq = accum_sq_f4x2(local_sq, b2, b3);
            decode_blend_e2m1x8(r1.z, r2.z, s1_hi, s2_hi, g, b4, b5);
            local_sq = accum_sq_f4x2(local_sq, b4, b5);
            decode_blend_e2m1x8(r1.w, r2.w, s1_hi, s2_hi, g, b6, b7);
            local_sq = accum_sq_f4x2(local_sq, b6, b7);
        }
    } else if (vec_aligned) {
        const uint32_t n_vec32 = hidden_dim >> 5u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_fp4 + fp4_row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_fp4 + fp4_row_off);
        for (uint32_t vec = tid; vec < n_vec32; vec += 256u) {
            const uint4 r1 = x1_u4[vec];
            const uint4 r2 = x2_u4[vec];
            const uint64_t sc_lo = scale_row_off + static_cast<uint64_t>(vec) * 2ULL;
            const uint64_t sc_hi = sc_lo + 1ULL;
            const float s1_lo = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_lo], x1_global_scale);
            const float s2_lo = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_lo], x2_global_scale);
            const float s1_hi = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_hi], x1_global_scale);
            const float s2_hi = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_hi], x2_global_scale);

            float4 ta, tb;
            decode_blend_e2m1x8(r1.x, r2.x, s1_lo, s2_lo, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
            decode_blend_e2m1x8(r1.y, r2.y, s1_lo, s2_lo, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
            decode_blend_e2m1x8(r1.z, r2.z, s1_hi, s2_hi, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
            decode_blend_e2m1x8(r1.w, r2.w, s1_hi, s2_hi, g, ta, tb);
            local_sq = accum_sq_f4x2(local_sq, ta, tb);
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const uint32_t byte_idx = d >> 1u;
            const uint32_t shift = (d & 1u) << 2u;
            const uint32_t nib1 = (static_cast<uint32_t>(x1_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t nib2 = (static_cast<uint32_t>(x2_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t blk16 = d >> 4u;
            const float s1 = cmb::nvfp4_eff_scale(x1_e4m3_scales[scale_row_off + blk16], x1_global_scale);
            const float s2 = cmb::nvfp4_eff_scale(x2_e4m3_scales[scale_row_off + blk16], x2_global_scale);
            const float b = cmb::convex_blend_f32(
                cmb::e2m1_to_f32_alu(nib1) * s1,
                cmb::e2m1_to_f32_alu(nib2) * s2,
                g);
            local_sq += b * b;
        }
    }

    const float total_sq = block_reduce_sum_sq(local_sq, s_warp_sq);
    const float inv_rms = cmb::inv_rms_f32(total_sq / static_cast<float>(hidden_dim), eps);

    if (use_reg_cache) {
        const uint32_t n_vec32 = hidden_dim >> 5u;
        if (tid < n_vec32) {
            const float4* __restrict__ w_f4 =
                (norm_weight != nullptr) ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
            uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
            uint4* __restrict__ kv_u4 =
                write_kv ? reinterpret_cast<uint4*>(kv_cache_bf16 + out_row_off) : nullptr;

            const uint32_t out_base = tid * 4u;
            const uint32_t w_base = tid * 8u;
            const uint4 p0 = norm_and_pack_f4x2_to_bf16_u4(b0, b1, inv_rms, w_f4, w_base);
            const uint4 p1 = norm_and_pack_f4x2_to_bf16_u4(b2, b3, inv_rms, w_f4, w_base + 2u);
            const uint4 p2 = norm_and_pack_f4x2_to_bf16_u4(b4, b5, inv_rms, w_f4, w_base + 4u);
            const uint4 p3 = norm_and_pack_f4x2_to_bf16_u4(b6, b7, inv_rms, w_f4, w_base + 6u);
            out_u4[out_base] = p0;
            out_u4[out_base + 1u] = p1;
            out_u4[out_base + 2u] = p2;
            out_u4[out_base + 3u] = p3;
            if (kv_u4 != nullptr) {
                kv_u4[out_base] = p0;
                kv_u4[out_base + 1u] = p1;
                kv_u4[out_base + 2u] = p2;
                kv_u4[out_base + 3u] = p3;
            }
        }
    } else if (vec_aligned) {
        const uint32_t n_vec32 = hidden_dim >> 5u;
        const uint4* __restrict__ x1_u4 = reinterpret_cast<const uint4*>(x1_fp4 + fp4_row_off);
        const uint4* __restrict__ x2_u4 = reinterpret_cast<const uint4*>(x2_fp4 + fp4_row_off);
        const float4* __restrict__ w_f4 =
            (norm_weight != nullptr) ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
        uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out_bf16 + out_row_off);
        uint4* __restrict__ kv_u4 =
            write_kv ? reinterpret_cast<uint4*>(kv_cache_bf16 + out_row_off) : nullptr;

        for (uint32_t vec = tid; vec < n_vec32; vec += 256u) {
            const uint4 r1 = x1_u4[vec];
            const uint4 r2 = x2_u4[vec];
            const uint64_t sc_lo = scale_row_off + static_cast<uint64_t>(vec) * 2ULL;
            const uint64_t sc_hi = sc_lo + 1ULL;
            const float s1_lo = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_lo], x1_global_scale);
            const float s2_lo = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_lo], x2_global_scale);
            const float s1_hi = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_hi], x1_global_scale);
            const float s2_hi = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_hi], x2_global_scale);

            const uint32_t out_base = vec * 4u;
            const uint32_t w_base = vec * 8u;
            float4 ta, tb;

            decode_blend_e2m1x8(r1.x, r2.x, s1_lo, s2_lo, g, ta, tb);
            const uint4 p0 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base);
            decode_blend_e2m1x8(r1.y, r2.y, s1_lo, s2_lo, g, ta, tb);
            const uint4 p1 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base + 2u);
            decode_blend_e2m1x8(r1.z, r2.z, s1_hi, s2_hi, g, ta, tb);
            const uint4 p2 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base + 4u);
            decode_blend_e2m1x8(r1.w, r2.w, s1_hi, s2_hi, g, ta, tb);
            const uint4 p3 = norm_and_pack_f4x2_to_bf16_u4(ta, tb, inv_rms, w_f4, w_base + 6u);

            out_u4[out_base] = p0;
            out_u4[out_base + 1u] = p1;
            out_u4[out_base + 2u] = p2;
            out_u4[out_base + 3u] = p3;
            if (kv_u4 != nullptr) {
                kv_u4[out_base] = p0;
                kv_u4[out_base + 1u] = p1;
                kv_u4[out_base + 2u] = p2;
                kv_u4[out_base + 3u] = p3;
            }
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const uint32_t byte_idx = d >> 1u;
            const uint32_t shift = (d & 1u) << 2u;
            const uint32_t nib1 = (static_cast<uint32_t>(x1_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t nib2 = (static_cast<uint32_t>(x2_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
            const uint32_t blk16 = d >> 4u;
            const float s1 = cmb::nvfp4_eff_scale(x1_e4m3_scales[scale_row_off + blk16], x1_global_scale);
            const float s2 = cmb::nvfp4_eff_scale(x2_e4m3_scales[scale_row_off + blk16], x2_global_scale);
            const float b = cmb::convex_blend_f32(
                cmb::e2m1_to_f32_alu(nib1) * s1,
                cmb::e2m1_to_f32_alu(nib2) * s2,
                g);
            const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
            const uint16_t out_b = cmb::f32_to_bf16_rne((b * inv_rms) * w);
            out_bf16[out_row_off + d] = out_b;
            if (write_kv) {
                kv_cache_bf16[out_row_off + d] = out_b;
            }
        }
    }
}
