// SPDX-License-Identifier: Apache-2.0
// Intentional negative-control spill trap kernel (RT-06).
// Compiled alongside production kernels across sm_90a, sm_100a, and sm_103a to
// prove that the static SASS auditor reliably fails SASS-02 whenever ptxas
// emits stack frame allocations, spill stores/loads, and STL/LDL opcodes.

#include <cstdint>

extern "C" __global__ __launch_bounds__(256, 4) void negative_spill_trap(
    const float4* __restrict__ in_vec,
    const uint32_t* __restrict__ idx_in,
    float4* __restrict__ out_vec,
    uint32_t n_vec) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_vec) {
        return;
    }

    // 128-bit global load (LDG.E.128) so SASS-05 passes and ONLY SASS-02 fails.
    const float4 v = in_vec[gid];
    const uint32_t base_idx = idx_in[gid];

    // 512 B local stack array exceeding the 64-register cap of __launch_bounds__(256, 4).
    float scratch[128];

    float acc = v.x + v.y + v.z + v.w;

#pragma nounroll
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint32_t slot = (base_idx + i * 7u) & 127u;
        acc = acc * 0.9990234375f + static_cast<float>(slot) * 0.00390625f + v.x;
        asm volatile("" : "+f"(acc) : : "memory");
        scratch[slot] = acc;
    }

    // Hold 80 live independent scalar registers across the overwrite loop below.
    // Because __launch_bounds__(256, 4) hard-caps registers at 64/thread on Hopper/Blackwell
    // and scratch[] is mutated before these values are consumed, ptxas MUST emit
    // spill_stores > 0, spill_loads > 0, stack_frame > 0, STL > 0, and LDL > 0.
#define CMB_TRAP_LOAD4(k)                                                   \
    float r_##k##_0 = scratch[(base_idx + ((k) * 4u + 0u) * 3u) & 127u];   \
    float r_##k##_1 = scratch[(base_idx + ((k) * 4u + 1u) * 3u) & 127u];   \
    float r_##k##_2 = scratch[(base_idx + ((k) * 4u + 2u) * 3u) & 127u];   \
    float r_##k##_3 = scratch[(base_idx + ((k) * 4u + 3u) * 3u) & 127u];

    CMB_TRAP_LOAD4(0)
    CMB_TRAP_LOAD4(1)
    CMB_TRAP_LOAD4(2)
    CMB_TRAP_LOAD4(3)
    CMB_TRAP_LOAD4(4)
    CMB_TRAP_LOAD4(5)
    CMB_TRAP_LOAD4(6)
    CMB_TRAP_LOAD4(7)
    CMB_TRAP_LOAD4(8)
    CMB_TRAP_LOAD4(9)
    CMB_TRAP_LOAD4(10)
    CMB_TRAP_LOAD4(11)
    CMB_TRAP_LOAD4(12)
    CMB_TRAP_LOAD4(13)
    CMB_TRAP_LOAD4(14)
    CMB_TRAP_LOAD4(15)
    CMB_TRAP_LOAD4(16)
    CMB_TRAP_LOAD4(17)
    CMB_TRAP_LOAD4(18)
    CMB_TRAP_LOAD4(19)
#undef CMB_TRAP_LOAD4

    // Overwrite scratch[] via runtime-indexed loop so r_* cannot be rematerialized.
#pragma nounroll
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint32_t slot = (base_idx + i * 11u) & 127u;
        acc += scratch[(slot + 13u) & 127u] * 0.5f;
        asm volatile("" : "+f"(acc) : : "memory");
        scratch[slot] = acc - v.y;
    }

    float s0 = acc;
    float s1 = v.y;
    float s2 = v.z;
    float s3 = v.w;

#define CMB_TRAP_CONSUME4(k) \
    s0 += r_##k##_0;         \
    s1 += r_##k##_1;         \
    s2 += r_##k##_2;         \
    s3 += r_##k##_3;

    CMB_TRAP_CONSUME4(0)
    CMB_TRAP_CONSUME4(1)
    CMB_TRAP_CONSUME4(2)
    CMB_TRAP_CONSUME4(3)
    CMB_TRAP_CONSUME4(4)
    CMB_TRAP_CONSUME4(5)
    CMB_TRAP_CONSUME4(6)
    CMB_TRAP_CONSUME4(7)
    CMB_TRAP_CONSUME4(8)
    CMB_TRAP_CONSUME4(9)
    CMB_TRAP_CONSUME4(10)
    CMB_TRAP_CONSUME4(11)
    CMB_TRAP_CONSUME4(12)
    CMB_TRAP_CONSUME4(13)
    CMB_TRAP_CONSUME4(14)
    CMB_TRAP_CONSUME4(15)
    CMB_TRAP_CONSUME4(16)
    CMB_TRAP_CONSUME4(17)
    CMB_TRAP_CONSUME4(18)
    CMB_TRAP_CONSUME4(19)
#undef CMB_TRAP_CONSUME4

    // Final runtime-indexed read from scratch[] + 128-bit store (STG.E.128).
    const float tail = scratch[(base_idx ^ 0x3Au) & 127u];
    out_vec[gid] = make_float4(s0 + tail, s1 - tail, s2 + tail * 0.5f, s3 - tail * 0.25f);
}
