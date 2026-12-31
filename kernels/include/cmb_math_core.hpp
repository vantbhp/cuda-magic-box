// SPDX-License-Identifier: Apache-2.0
// Single-source CUDA + ISO C++20 mathematical core for cuda-magic-box (v0.1.0-gate1).
// Compiles cleanly under pure host C++20 (g++/clang++) with ZERO CUDA headers,
// and under nvcc for Hopper (sm_90a) and Blackwell (sm_100a, sm_103a).

#ifndef CMB_MATH_CORE_HPP
#define CMB_MATH_CORE_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define CMB_HD __host__ __device__ __forceinline__
#else
#define CMB_HD inline
#endif

// Blackwell architecture-specific PTX FP4 (E2M1) hardware conversion guard.
// cvt.rn.f16x2.e2m1x2 is valid only on sm_100a/sm_103a/family-specific Blackwell targets.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define CMB_HAS_PTX_E2M1 1
#else
#define CMB_HAS_PTX_E2M1 0
#endif

namespace cmb {

enum class DtypeMode : uint32_t {
    BF16 = 0u,
    FP16 = 1u,
    FP8_OCP_E4M3 = 2u,
};

enum class GateMode : uint32_t {
    NONE = 0u,
    SILU = 1u,
    SIGMOID = 2u,
};

enum class ShardMode : uint32_t {
    COLUMN = 0u,
    ROW = 1u,
};

// ---------------------------------------------------------------------------
// IEEE 754 binary32 bit reinterpretation & exact math primitives
// ---------------------------------------------------------------------------

CMB_HD uint32_t f32_to_u32(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

CMB_HD float u32_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

CMB_HD float cmb_fmaf(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

CMB_HD float cmb_expf(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::expf(x);
#else
    return std::expf(x);
#endif
}

CMB_HD float cmb_sqrtf(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return ::sqrtf(x);
#else
    return std::sqrtf(x);
#endif
}

// ---------------------------------------------------------------------------
// BF16 <-> FP32 (0-ULP, IEEE RNE, sNaN-safe quietization)
// ---------------------------------------------------------------------------

CMB_HD float bf16_to_f32(uint16_t b) noexcept {
    return u32_to_f32(static_cast<uint32_t>(b) << 16u);
}

CMB_HD uint16_t f32_to_bf16_rne(float x) noexcept {
    const uint32_t u = f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // Preserve NaN with quiet bit 0x0040 so sNaN NEVER collapses to Inf.
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

// ---------------------------------------------------------------------------
// IEEE 754 binary16 (FP16) -> FP32 (0-ULP for +/-0, subnormals, normals, +/-Inf, qNaN)
// ---------------------------------------------------------------------------

CMB_HD float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        // +/-0.0 and subnormals: (-1)^s * mant * 2^-24 (exact in binary32)
        const float mag = static_cast<float>(mant) * 0x1p-24f;
        return u32_to_f32(sign | f32_to_u32(mag));
    }
    if (exp == 0x1Fu) {
        if (mant == 0u) {
            return u32_to_f32(sign | 0x7F800000u);
        }
        // Quiet NaN preserving sign and payload
        return u32_to_f32(sign | 0x7FC00000u | (mant << 13u));
    }
    const uint32_t f32_exp = (exp + 112u) << 23u;
    const uint32_t f32_mant = mant << 13u;
    return u32_to_f32(sign | f32_exp | f32_mant);
}

// ---------------------------------------------------------------------------
// OCP FP8 E4M3FN -> FP32 (bias=7, max=+/-448.0, 0x7F/0xFF=qNaN, +/-0, subnormals mant*2^-9)
// ---------------------------------------------------------------------------

CMB_HD float fp8_e4m3_to_f32(uint8_t x) noexcept {
    const uint32_t sign = static_cast<uint32_t>(x & 0x80u) << 24u;
    const uint32_t exp = (static_cast<uint32_t>(x) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(x) & 0x07u;

    if (exp == 0x0Fu && mant == 0x07u) {
        return u32_to_f32(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        // +/-0.0 and subnormals: (-1)^s * mant * 2^-9 (exact in binary32)
        const float mag = static_cast<float>(mant) * 0x1p-9f;
        return u32_to_f32(sign | f32_to_u32(mag));
    }
    const uint32_t f32_exp = (exp + 120u) << 23u;
    const uint32_t f32_mant = mant << 20u;
    return u32_to_f32(sign | f32_exp | f32_mant);
}

// ---------------------------------------------------------------------------
// OCP MX E8M0 Scale -> FP32
// 0x00 -> exact 0x00400000u (2^-127 F32 subnormal)
// 0xFF -> exact 0x7FC00000u (qNaN poisoning entire block)
// 1..254 -> exact 2^(scale - 127) via (scale << 23)
// ---------------------------------------------------------------------------

CMB_HD float e8m0_to_f32(uint8_t scale) noexcept {
    if (scale == 0x00u) {
        return u32_to_f32(0x00400000u);
    }
    if (scale == 0xFFu) {
        return u32_to_f32(0x7FC00000u);
    }
    return u32_to_f32(static_cast<uint32_t>(scale) << 23u);
}

// ---------------------------------------------------------------------------
// OCP FP4 E2M1 -> FP32 (zero-LUT pure ALU, exact for all 16 nibbles incl. -0.0)
// Values: +/- {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
// ---------------------------------------------------------------------------

CMB_HD float e2m1_to_f32_alu(uint32_t nib) noexcept {
    const uint32_t sign = (nib & 0x8u) << 28u;
    const uint32_t mag = nib & 0x7u;
    const uint32_t bits =
        (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : (0x3F000000u + (mag << 22u)));
    return u32_to_f32(sign | bits);
}

CMB_HD void e2m1x8_to_f32x8(
    uint32_t packed8,
    float& o0,
    float& o1,
    float& o2,
    float& o3,
    float& o4,
    float& o5,
    float& o6,
    float& o7) noexcept {
#if CMB_HAS_PTX_E2M1
    uint32_t h01 = 0u;
    uint32_t h23 = 0u;
    uint32_t h45 = 0u;
    uint32_t h67 = 0u;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n\t"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(packed8));
    __half2_raw r01;
    r01.x = static_cast<unsigned short>(h01 & 0xFFFFu);
    r01.y = static_cast<unsigned short>(h01 >> 16u);
    __half2_raw r23;
    r23.x = static_cast<unsigned short>(h23 & 0xFFFFu);
    r23.y = static_cast<unsigned short>(h23 >> 16u);
    __half2_raw r45;
    r45.x = static_cast<unsigned short>(h45 & 0xFFFFu);
    r45.y = static_cast<unsigned short>(h45 >> 16u);
    __half2_raw r67;
    r67.x = static_cast<unsigned short>(h67 & 0xFFFFu);
    r67.y = static_cast<unsigned short>(h67 >> 16u);

    const float2 f01 = __half22float2(__half2(r01));
    const float2 f23 = __half22float2(__half2(r23));
    const float2 f45 = __half22float2(__half2(r45));
    const float2 f67 = __half22float2(__half2(r67));
    o0 = f01.x;
    o1 = f01.y;
    o2 = f23.x;
    o3 = f23.y;
    o4 = f45.x;
    o5 = f45.y;
    o6 = f67.x;
    o7 = f67.y;
#else
    o0 = e2m1_to_f32_alu(packed8);
    o1 = e2m1_to_f32_alu(packed8 >> 4u);
    o2 = e2m1_to_f32_alu(packed8 >> 8u);
    o3 = e2m1_to_f32_alu(packed8 >> 12u);
    o4 = e2m1_to_f32_alu(packed8 >> 16u);
    o5 = e2m1_to_f32_alu(packed8 >> 20u);
    o6 = e2m1_to_f32_alu(packed8 >> 24u);
    o7 = e2m1_to_f32_alu(packed8 >> 28u);
#endif
}

// ---------------------------------------------------------------------------
// NVFP4 effective scale: fp8_e4m3_to_f32(e4m3_scale) * global_scale
// Preserves qNaN if e4m3_scale is 0x7F/0xFF even when global_scale == 0.0f.
// ---------------------------------------------------------------------------

CMB_HD float nvfp4_eff_scale(uint8_t e4m3_scale, float global_scale) noexcept {
    if ((e4m3_scale & 0x7Fu) == 0x7Fu) {
        const uint32_t sign = static_cast<uint32_t>(e4m3_scale & 0x80u) << 24u;
        return u32_to_f32(sign | 0x7FC00000u);
    }
    return fp8_e4m3_to_f32(e4m3_scale) * global_scale;
}

// ---------------------------------------------------------------------------
// Cancellation-safe convex blend, overflow-safe activations, exact inv_rms & SplitMix64
// ---------------------------------------------------------------------------

CMB_HD float convex_blend_f32(float x1, float x2, float g) noexcept {
    const float one_minus_g = 1.0f - g;
    return cmb_fmaf(g, x2, one_minus_g * x1);
}

CMB_HD float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = cmb_expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = cmb_expf(x);
    return z / (1.0f + z);
}

CMB_HD float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

// RT-10 exact CPU<->GPU parity under --prec-div=true --prec-sqrt=true.
CMB_HD float inv_rms_f32(float mean_sq, float eps) noexcept {
    return 1.0f / cmb_sqrtf(mean_sq + eps);
}

CMB_HD uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

}  // namespace cmb

#endif  // CMB_MATH_CORE_HPP
