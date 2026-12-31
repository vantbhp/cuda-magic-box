// SPDX-License-Identifier: Apache-2.0
// Pure ISO C++20 host parity bridge for cuda-magic-box (v0.1.0-gate1, RT-10).
// Compiles cleanly with g++/clang++ (-std=c++20 -O2 -ffp-contract=off -fno-fast-math)
// using the single-source cmb_math_core.hpp header and mirrors all 4 production CUDA
// kernels bit-for-bit, including exact 256-lane Warp32 butterfly reduction order.

#include <cstdint>
#include <cstring>
#include <vector>

#include "include/cmb_math_core.hpp"

namespace {

template <typename T>
inline bool is_aligned_16(const T* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(0xFu)) == 0u;
}

inline float apply_engram_elem_transform_cpu(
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

// Exact bit-for-bit mirror of CUDA Warp32 __shfl_xor_sync + s_warp_sq[8] butterfly reduction.
inline float cpu_warp32_block_reduce_sum(const float lane_sq[256]) noexcept {
    float warp_sums[8];
    for (uint32_t w = 0u; w < 8u; ++w) {
        float buf[32];
        for (uint32_t l = 0u; l < 32u; ++l) {
            buf[l] = lane_sq[w * 32u + l];
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float next[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                next[l] = buf[l] + buf[l ^ off];
            }
            for (uint32_t l = 0u; l < 32u; ++l) {
                buf[l] = next[l];
            }
        }
        warp_sums[w] = buf[0];
    }

    float buf8[8];
    for (uint32_t l = 0u; l < 8u; ++l) {
        buf8[l] = warp_sums[l];
    }
    for (uint32_t off = 4u; off > 0u; off >>= 1u) {
        float next8[8];
        for (uint32_t l = 0u; l < 8u; ++l) {
            next8[l] = buf8[l] + buf8[l ^ off];
        }
        for (uint32_t l = 0u; l < 8u; ++l) {
            buf8[l] = next8[l];
        }
    }
    return buf8[0];
}

inline uint32_t load_u32_le(const uint8_t* ptr) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

inline void decode_blend_e2m1x8_cpu(
    uint32_t p1,
    uint32_t p2,
    float s1,
    float s2,
    float g,
    float out8[8]) noexcept {
    float u0, u1, u2, u3, u4, u5, u6, u7;
    float v0, v1, v2, v3, v4, v5, v6, v7;
    cmb::e2m1x8_to_f32x8(p1, u0, u1, u2, u3, u4, u5, u6, u7);
    cmb::e2m1x8_to_f32x8(p2, v0, v1, v2, v3, v4, v5, v6, v7);
    out8[0] = cmb::convex_blend_f32(u0 * s1, v0 * s2, g);
    out8[1] = cmb::convex_blend_f32(u1 * s1, v1 * s2, g);
    out8[2] = cmb::convex_blend_f32(u2 * s1, v2 * s2, g);
    out8[3] = cmb::convex_blend_f32(u3 * s1, v3 * s2, g);
    out8[4] = cmb::convex_blend_f32(u4 * s1, v4 * s2, g);
    out8[5] = cmb::convex_blend_f32(u5 * s1, v5 * s2, g);
    out8[6] = cmb::convex_blend_f32(u6 * s1, v6 * s2, g);
    out8[7] = cmb::convex_blend_f32(u7 * s1, v7 * s2, g);
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Scalar & vector codec exports
// ---------------------------------------------------------------------------

float cmb_cpu_bf16_to_f32(uint16_t b) {
    return cmb::bf16_to_f32(b);
}

uint32_t cmb_cpu_bf16_to_f32_bits(uint16_t b) {
    return cmb::f32_to_u32(cmb::bf16_to_f32(b));
}

uint16_t cmb_cpu_f32_to_bf16_rne(float x) {
    return cmb::f32_to_bf16_rne(x);
}

uint16_t cmb_cpu_f32_bits_to_bf16_rne(uint32_t u) {
    return cmb::f32_to_bf16_rne(cmb::u32_to_f32(u));
}

float cmb_cpu_fp16_to_f32(uint16_t h) {
    return cmb::fp16_to_f32(h);
}

uint32_t cmb_cpu_fp16_to_f32_bits(uint16_t h) {
    return cmb::f32_to_u32(cmb::fp16_to_f32(h));
}

float cmb_cpu_fp8_e4m3_to_f32(uint8_t x) {
    return cmb::fp8_e4m3_to_f32(x);
}

uint32_t cmb_cpu_fp8_e4m3_to_f32_bits(uint8_t x) {
    return cmb::f32_to_u32(cmb::fp8_e4m3_to_f32(x));
}

float cmb_cpu_e8m0_to_f32(uint8_t scale) {
    return cmb::e8m0_to_f32(scale);
}

uint32_t cmb_cpu_e8m0_to_f32_bits(uint8_t scale) {
    return cmb::f32_to_u32(cmb::e8m0_to_f32(scale));
}

float cmb_cpu_e2m1_to_f32(uint32_t nib) {
    return cmb::e2m1_to_f32_alu(nib);
}

uint32_t cmb_cpu_e2m1_to_f32_bits(uint32_t nib) {
    return cmb::f32_to_u32(cmb::e2m1_to_f32_alu(nib));
}

void cmb_cpu_e2m1x8_to_f32x8(uint32_t packed8, float* out8) {
    cmb::e2m1x8_to_f32x8(
        packed8, out8[0], out8[1], out8[2], out8[3], out8[4], out8[5], out8[6], out8[7]);
}

void cmb_cpu_e2m1x8_to_f32x8_bits(uint32_t packed8, uint32_t* out8) {
    float f0, f1, f2, f3, f4, f5, f6, f7;
    cmb::e2m1x8_to_f32x8(packed8, f0, f1, f2, f3, f4, f5, f6, f7);
    out8[0] = cmb::f32_to_u32(f0);
    out8[1] = cmb::f32_to_u32(f1);
    out8[2] = cmb::f32_to_u32(f2);
    out8[3] = cmb::f32_to_u32(f3);
    out8[4] = cmb::f32_to_u32(f4);
    out8[5] = cmb::f32_to_u32(f5);
    out8[6] = cmb::f32_to_u32(f6);
    out8[7] = cmb::f32_to_u32(f7);
}

float cmb_cpu_nvfp4_eff_scale(uint8_t e4m3_scale, float global_scale) {
    return cmb::nvfp4_eff_scale(e4m3_scale, global_scale);
}

uint32_t cmb_cpu_nvfp4_eff_scale_bits(uint8_t e4m3_scale, float global_scale) {
    return cmb::f32_to_u32(cmb::nvfp4_eff_scale(e4m3_scale, global_scale));
}

float cmb_cpu_convex_blend_f32(float x1, float x2, float g) {
    return cmb::convex_blend_f32(x1, x2, g);
}

float cmb_cpu_sigmoid_f32(float x) {
    return cmb::sigmoid_f32(x);
}

float cmb_cpu_silu_f32(float x) {
    return cmb::silu_f32(x);
}

float cmb_cpu_inv_rms_f32(float mean_sq, float eps) {
    return cmb::inv_rms_f32(mean_sq, eps);
}

uint64_t cmb_cpu_splitmix64(uint64_t x) {
    return cmb::splitmix64(x);
}

// ---------------------------------------------------------------------------
// Kernel Mirror 1: engram_hbm_gather
// ---------------------------------------------------------------------------

void cmb_cpu_engram_hbm_gather(
    const uint8_t* table_bytes,
    const uint64_t* token_keys,
    const float* row_scales,
    const float* gate_in,
    uint16_t* out_bf16,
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
    (void)aligned_16;
    if (hidden_dim == 0u || out_bf16 == nullptr) {
        return;
    }

    for (uint32_t token_idx = 0u; token_idx < num_tokens; ++token_idx) {
        const uint64_t out_row_off =
            static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(hidden_dim);

        bool owns_row = false;
        uint64_t local_row = 0ULL;
        if (local_table_rows > 0ULL && shard_count > 0u && token_keys != nullptr &&
            table_bytes != nullptr) {
            const bool is_row_shard =
                (shard_mode == static_cast<uint32_t>(cmb::ShardMode::ROW));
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
                    const uint64_t row_start =
                        local_table_rows * static_cast<uint64_t>(shard_rank);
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

        if (!owns_row) {
            for (uint32_t d = 0u; d < hidden_dim; ++d) {
                out_bf16[out_row_off + d] = 0x0000u;
            }
            continue;
        }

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
            for (uint32_t d = 0u; d < hidden_dim; ++d) {
                uint16_t raw = 0u;
                std::memcpy(&raw, table_bytes + row_byte_off + static_cast<uint64_t>(d) * 2ULL, 2u);
                const float val = cmb::bf16_to_f32(raw);
                out_bf16[out_row_off + d] = cmb::f32_to_bf16_rne(
                    apply_engram_elem_transform_cpu(
                        val, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
            }
        } else if (dtype_mode == static_cast<uint32_t>(cmb::DtypeMode::FP16)) {
            const uint64_t row_byte_off = local_row * static_cast<uint64_t>(hidden_dim) * 2ULL;
            for (uint32_t d = 0u; d < hidden_dim; ++d) {
                uint16_t raw = 0u;
                std::memcpy(&raw, table_bytes + row_byte_off + static_cast<uint64_t>(d) * 2ULL, 2u);
                const float val = cmb::fp16_to_f32(raw);
                out_bf16[out_row_off + d] = cmb::f32_to_bf16_rne(
                    apply_engram_elem_transform_cpu(
                        val, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
            }
        } else {
            const uint64_t row_byte_off = local_row * static_cast<uint64_t>(hidden_dim);
            for (uint32_t d = 0u; d < hidden_dim; ++d) {
                const uint8_t raw = table_bytes[row_byte_off + d];
                const float val = cmb::fp8_e4m3_to_f32(raw);
                out_bf16[out_row_off + d] = cmb::f32_to_bf16_rne(
                    apply_engram_elem_transform_cpu(
                        val, has_row_scale, row_scale, gate_mode, has_gate_scalar, gate_factor));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Mirror 2: glm_loop_fused_pass_bf16
// ---------------------------------------------------------------------------

void cmb_cpu_glm_loop_fused_pass_bf16(
    const uint16_t* x1_bf16,
    const uint16_t* x2_bf16,
    const float* gate_per_token,
    const float* norm_weight,
    const uint8_t* kv_reuse_mask,
    uint16_t* out_bf16,
    uint16_t* kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16) {
    if (hidden_dim == 0u || x1_bf16 == nullptr || x2_bf16 == nullptr || out_bf16 == nullptr) {
        return;
    }

    const bool base_ptrs_aligned = is_aligned_16(x1_bf16) && is_aligned_16(x2_bf16) &&
                                   is_aligned_16(out_bf16) &&
                                   (norm_weight == nullptr || is_aligned_16(norm_weight));
    const bool vec_aligned =
        (aligned_16 != 0u) && ((hidden_dim & 7u) == 0u) && base_ptrs_aligned &&
        (kv_cache_bf16 == nullptr || is_aligned_16(kv_cache_bf16));
    std::vector<float> blended(hidden_dim);

    for (uint32_t token_id = 0u; token_id < num_tokens; ++token_id) {
        const float g = (gate_per_token != nullptr) ? gate_per_token[token_id] : 0.5f;
        const bool write_kv =
            (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
        const uint64_t row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);

        float lane_sq[256];
        for (uint32_t t = 0u; t < 256u; ++t) {
            lane_sq[t] = 0.0f;
        }

        if (vec_aligned) {
            const uint32_t n_vec = hidden_dim >> 3u;
            for (uint32_t tid = 0u; tid < 256u; ++tid) {
                float sq = 0.0f;
                for (uint32_t v = tid; v < n_vec; v += 256u) {
                    const uint32_t base = v << 3u;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint32_t d = base + k;
                        const float b = cmb::convex_blend_f32(
                            cmb::bf16_to_f32(x1_bf16[row_off + d]),
                            cmb::bf16_to_f32(x2_bf16[row_off + d]),
                            g);
                        blended[d] = b;
                        sq += b * b;
                    }
                }
                lane_sq[tid] = sq;
            }
        } else {
            for (uint32_t tid = 0u; tid < 256u; ++tid) {
                float sq = 0.0f;
                for (uint32_t d = tid; d < hidden_dim; d += 256u) {
                    const float b = cmb::convex_blend_f32(
                        cmb::bf16_to_f32(x1_bf16[row_off + d]),
                        cmb::bf16_to_f32(x2_bf16[row_off + d]),
                        g);
                    blended[d] = b;
                    sq += b * b;
                }
                lane_sq[tid] = sq;
            }
        }

        const float total_sq = cpu_warp32_block_reduce_sum(lane_sq);
        const float inv_rms = cmb::inv_rms_f32(total_sq / static_cast<float>(hidden_dim), eps);

        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
            const uint16_t out_b = cmb::f32_to_bf16_rne((blended[d] * inv_rms) * w);
            out_bf16[row_off + d] = out_b;
            if (write_kv) {
                kv_cache_bf16[row_off + d] = out_b;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Mirror 3: glm_loop_fused_pass_mxfp4
// ---------------------------------------------------------------------------

void cmb_cpu_glm_loop_fused_pass_mxfp4(
    const uint8_t* x1_fp4,
    const uint8_t* x1_e8m0_scales,
    const uint8_t* x2_fp4,
    const uint8_t* x2_e8m0_scales,
    const float* gate_per_token,
    const float* norm_weight,
    const uint8_t* kv_reuse_mask,
    uint16_t* out_bf16,
    uint16_t* kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16) {
    if (hidden_dim == 0u || x1_fp4 == nullptr || x1_e8m0_scales == nullptr || x2_fp4 == nullptr ||
        x2_e8m0_scales == nullptr || out_bf16 == nullptr) {
        return;
    }

    const bool base_ptrs_aligned = is_aligned_16(x1_fp4) && is_aligned_16(x2_fp4) &&
                                   is_aligned_16(out_bf16) &&
                                   (norm_weight == nullptr || is_aligned_16(norm_weight));
    const bool vec_aligned =
        (aligned_16 != 0u) && ((hidden_dim & 31u) == 0u) && base_ptrs_aligned &&
        (kv_cache_bf16 == nullptr || is_aligned_16(kv_cache_bf16));
    const uint64_t packed_row_bytes = static_cast<uint64_t>((hidden_dim + 1u) >> 1u);
    const uint64_t scales_per_row = static_cast<uint64_t>((hidden_dim + 31u) >> 5u);
    std::vector<float> blended(hidden_dim);

    for (uint32_t token_id = 0u; token_id < num_tokens; ++token_id) {
        const float g = (gate_per_token != nullptr) ? gate_per_token[token_id] : 0.5f;
        const bool write_kv =
            (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
        const uint64_t out_row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
        const uint64_t fp4_row_off = static_cast<uint64_t>(token_id) * packed_row_bytes;
        const uint64_t scale_row_off = static_cast<uint64_t>(token_id) * scales_per_row;

        float lane_sq[256];
        for (uint32_t t = 0u; t < 256u; ++t) {
            lane_sq[t] = 0.0f;
        }

        if (vec_aligned) {
            const uint32_t n_blocks = hidden_dim >> 5u;
            for (uint32_t tid = 0u; tid < 256u; ++tid) {
                float sq = 0.0f;
                for (uint32_t blk = tid; blk < n_blocks; blk += 256u) {
                    const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + blk]);
                    const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + blk]);
                    const uint8_t* p1_base = x1_fp4 + fp4_row_off + static_cast<uint64_t>(blk) * 16ULL;
                    const uint8_t* p2_base = x2_fp4 + fp4_row_off + static_cast<uint64_t>(blk) * 16ULL;
                    for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
                        const uint32_t p1 = load_u32_le(p1_base + chunk * 4u);
                        const uint32_t p2 = load_u32_le(p2_base + chunk * 4u);
                        float tmp[8];
                        decode_blend_e2m1x8_cpu(p1, p2, s1, s2, g, tmp);
                        const uint32_t dst_base = blk * 32u + chunk * 8u;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            blended[dst_base + k] = tmp[k];
                            sq += tmp[k] * tmp[k];
                        }
                    }
                }
                lane_sq[tid] = sq;
            }
        } else {
            for (uint32_t tid = 0u; tid < 256u; ++tid) {
                float sq = 0.0f;
                for (uint32_t d = tid; d < hidden_dim; d += 256u) {
                    const uint32_t byte_idx = d >> 1u;
                    const uint32_t shift = (d & 1u) << 2u;
                    const uint32_t nib1 =
                        (static_cast<uint32_t>(x1_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
                    const uint32_t nib2 =
                        (static_cast<uint32_t>(x2_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
                    const uint32_t blk = d >> 5u;
                    const float s1 = cmb::e8m0_to_f32(x1_e8m0_scales[scale_row_off + blk]);
                    const float s2 = cmb::e8m0_to_f32(x2_e8m0_scales[scale_row_off + blk]);
                    const float b = cmb::convex_blend_f32(
                        cmb::e2m1_to_f32_alu(nib1) * s1,
                        cmb::e2m1_to_f32_alu(nib2) * s2,
                        g);
                    blended[d] = b;
                    sq += b * b;
                }
                lane_sq[tid] = sq;
            }
        }

        const float total_sq = cpu_warp32_block_reduce_sum(lane_sq);
        const float inv_rms = cmb::inv_rms_f32(total_sq / static_cast<float>(hidden_dim), eps);

        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
            const uint16_t out_b = cmb::f32_to_bf16_rne((blended[d] * inv_rms) * w);
            out_bf16[out_row_off + d] = out_b;
            if (write_kv) {
                kv_cache_bf16[out_row_off + d] = out_b;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Mirror 4: glm_loop_fused_pass_nvfp4
// ---------------------------------------------------------------------------

void cmb_cpu_glm_loop_fused_pass_nvfp4(
    const uint8_t* x1_fp4,
    const uint8_t* x1_e4m3_scales,
    float x1_global_scale,
    const uint8_t* x2_fp4,
    const uint8_t* x2_e4m3_scales,
    float x2_global_scale,
    const float* gate_per_token,
    const float* norm_weight,
    const uint8_t* kv_reuse_mask,
    uint16_t* out_bf16,
    uint16_t* kv_cache_bf16,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    float eps,
    uint32_t aligned_16) {
    if (hidden_dim == 0u || x1_fp4 == nullptr || x1_e4m3_scales == nullptr || x2_fp4 == nullptr ||
        x2_e4m3_scales == nullptr || out_bf16 == nullptr) {
        return;
    }

    const bool base_ptrs_aligned = is_aligned_16(x1_fp4) && is_aligned_16(x2_fp4) &&
                                   is_aligned_16(out_bf16) &&
                                   (norm_weight == nullptr || is_aligned_16(norm_weight));
    const bool vec_aligned =
        (aligned_16 != 0u) && ((hidden_dim & 31u) == 0u) && base_ptrs_aligned &&
        (kv_cache_bf16 == nullptr || is_aligned_16(kv_cache_bf16));
    const uint64_t packed_row_bytes = static_cast<uint64_t>((hidden_dim + 1u) >> 1u);
    const uint64_t scales_per_row = static_cast<uint64_t>((hidden_dim + 15u) >> 4u);
    std::vector<float> blended(hidden_dim);

    for (uint32_t token_id = 0u; token_id < num_tokens; ++token_id) {
        const float g = (gate_per_token != nullptr) ? gate_per_token[token_id] : 0.5f;
        const bool write_kv =
            (kv_cache_bf16 != nullptr) && (kv_reuse_mask == nullptr || kv_reuse_mask[token_id] == 0u);
        const uint64_t out_row_off =
            static_cast<uint64_t>(token_id) * static_cast<uint64_t>(hidden_dim);
        const uint64_t fp4_row_off = static_cast<uint64_t>(token_id) * packed_row_bytes;
        const uint64_t scale_row_off = static_cast<uint64_t>(token_id) * scales_per_row;

        float lane_sq[256];
        for (uint32_t t = 0u; t < 256u; ++t) {
            lane_sq[t] = 0.0f;
        }

        if (vec_aligned) {
            const uint32_t n_vec32 = hidden_dim >> 5u;
            for (uint32_t tid = 0u; tid < 256u; ++tid) {
                float sq = 0.0f;
                for (uint32_t vec = tid; vec < n_vec32; vec += 256u) {
                    const uint64_t sc_lo = scale_row_off + static_cast<uint64_t>(vec) * 2ULL;
                    const uint64_t sc_hi = sc_lo + 1ULL;
                    const float s1_lo = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_lo], x1_global_scale);
                    const float s2_lo = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_lo], x2_global_scale);
                    const float s1_hi = cmb::nvfp4_eff_scale(x1_e4m3_scales[sc_hi], x1_global_scale);
                    const float s2_hi = cmb::nvfp4_eff_scale(x2_e4m3_scales[sc_hi], x2_global_scale);
                    const uint8_t* p1_base =
                        x1_fp4 + fp4_row_off + static_cast<uint64_t>(vec) * 16ULL;
                    const uint8_t* p2_base =
                        x2_fp4 + fp4_row_off + static_cast<uint64_t>(vec) * 16ULL;

                    for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
                        const float s1 = (chunk < 2u) ? s1_lo : s1_hi;
                        const float s2 = (chunk < 2u) ? s2_lo : s2_hi;
                        const uint32_t p1 = load_u32_le(p1_base + chunk * 4u);
                        const uint32_t p2 = load_u32_le(p2_base + chunk * 4u);
                        float tmp[8];
                        decode_blend_e2m1x8_cpu(p1, p2, s1, s2, g, tmp);
                        const uint32_t dst_base = vec * 32u + chunk * 8u;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            blended[dst_base + k] = tmp[k];
                            sq += tmp[k] * tmp[k];
                        }
                    }
                }
                lane_sq[tid] = sq;
            }
        } else {
            for (uint32_t tid = 0u; tid < 256u; ++tid) {
                float sq = 0.0f;
                for (uint32_t d = tid; d < hidden_dim; d += 256u) {
                    const uint32_t byte_idx = d >> 1u;
                    const uint32_t shift = (d & 1u) << 2u;
                    const uint32_t nib1 =
                        (static_cast<uint32_t>(x1_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
                    const uint32_t nib2 =
                        (static_cast<uint32_t>(x2_fp4[fp4_row_off + byte_idx]) >> shift) & 0xFu;
                    const uint32_t blk16 = d >> 4u;
                    const float s1 =
                        cmb::nvfp4_eff_scale(x1_e4m3_scales[scale_row_off + blk16], x1_global_scale);
                    const float s2 =
                        cmb::nvfp4_eff_scale(x2_e4m3_scales[scale_row_off + blk16], x2_global_scale);
                    const float b = cmb::convex_blend_f32(
                        cmb::e2m1_to_f32_alu(nib1) * s1,
                        cmb::e2m1_to_f32_alu(nib2) * s2,
                        g);
                    blended[d] = b;
                    sq += b * b;
                }
                lane_sq[tid] = sq;
            }
        }

        const float total_sq = cpu_warp32_block_reduce_sum(lane_sq);
        const float inv_rms = cmb::inv_rms_f32(total_sq / static_cast<float>(hidden_dim), eps);

        for (uint32_t d = 0u; d < hidden_dim; ++d) {
            const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
            const uint16_t out_b = cmb::f32_to_bf16_rne((blended[d] * inv_rms) * w);
            out_bf16[out_row_off + d] = out_b;
            if (write_kv) {
                kv_cache_bf16[out_row_off + d] = out_b;
            }
        }
    }
}

}  // extern "C"
