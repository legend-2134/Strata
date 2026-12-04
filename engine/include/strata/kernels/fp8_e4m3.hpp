// include/strata/kernels/fp8_e4m3.hpp - IEEE FP8 (E4M3fn) software encode/decode helpers for sm_86.
//
// E4M3fn: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits. No infinities; 0x7F/0xFF are NaN.
// Max normal magnitude = 448.0, min normal = 2^-6 (0.015625), min subnormal = 2^-9 (1/512).
// Used on Ampere (sm_86) for:
//   1) QSA 1M FP8 Indexer keys (128 B codes + 2 B FP16 scale per 4-token block -> 325 MiB for 1M ctx)
//   2) QSA 4-bit KV per-16-element scales (128 B packed uint32_t INT4 + 16 B FP8 scales = 144 B/head)
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_FP8_HD __host__ __device__ __forceinline__
#else
#define STRATA_FP8_HD inline
#endif

namespace strata::kernels {

STRATA_FP8_HD float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = ((uint32_t) (b >> 7)) << 31;
    const uint32_t e = (uint32_t) ((b >> 3) & 0x0Fu);
    const uint32_t m = (uint32_t) (b & 0x07u);
    if (e == 0u) {
        if (m == 0u) {
            float z;
#if defined(__CUDA_ARCH__)
            z = __uint_as_float(s);
#else
            std::memcpy(&z, &s, 4);
#endif
            return z;
        }
        const float v = (float) m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t fbits = s | ((e + 120u) << 23) | (m << 20);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(fbits);
#else
    float out;
    std::memcpy(&out, &fbits, 4);
    return out;
#endif
}

STRATA_FP8_HD uint8_t fp8_e4m3_from_f32(float x) {
    uint32_t bits;
#if defined(__CUDA_ARCH__)
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, 4);
#endif
    const uint8_t sign = (uint8_t) ((bits >> 24) & 0x80u);
    const uint32_t abits = bits & 0x7FFFFFFFu;
    if (abits >= 0x43E00000u) return (uint8_t) (sign | 0x7Eu);   // >= 448.0 -> clamp to max normal 448.0
    if (abits < 0x3A800000u) return sign;                        // < 2^-10 -> rounds to 0
    if (abits < 0x3C800000u) {
        // subnormal: [2^-10, 2^-6)
        const float ax = fabsf(x) * 512.0f;
        const int m = (int) rintf(ax);
        if (m >= 8) return (uint8_t) (sign | 0x08u);
        return (uint8_t) (sign | (uint8_t) m);
    }
    const uint32_t exp = (abits >> 23) - 120u;
    const uint32_t mant = abits & 0x7FFFFFu;
    const uint32_t lsb = (mant >> 20) & 1u;
    const uint32_t rounded = mant + 0x0007FFFFu + lsb;
    const uint32_t e_out = exp + (rounded >> 23);
    const uint32_t m_out = (rounded >> 20) & 0x7u;
    if (e_out > 15u || (e_out == 15u && m_out == 7u)) return (uint8_t) (sign | 0x7Eu);
    return (uint8_t) (sign | (uint8_t) ((e_out << 3) | m_out));
}

#if defined(__CUDACC__)
// Phase 2 Guardrail #3: Branchless lossless IEEE FP8 (E4M3fn) -> half2 unpack on sm_86.
// For any finite E4M3fn byte x (both normals AND subnormals, plus +/-0.0):
//   u = ((x & 0x80) << 8) | ((x & 0x7F) << 7)   (places s at bit 15, e at bits 10..13, m at bits 7..9)
//   half(u) * 256.0h  (exponent bias +8) produces the EXACT FP16 value for both normals and subnormals!
__device__ __forceinline__ __half2 fp8x2_to_h2(uint32_t b2, __half2 h2_256) {
    const uint32_t u0 = ((b2 & 0x0080u) << 8) | ((b2 & 0x007Fu) << 7);
    const uint32_t u1 = ((b2 & 0x8000u) << 16) | ((b2 & 0x7F00u) << 15);
    const uint32_t packed = u0 | u1;
    return __hmul2(*reinterpret_cast<const __half2*>(&packed), h2_256);
}
#endif

// Unsigned 8-bit floating-point scale (UE5M3: 5 exponent bits, 3 mantissa bits, bias 18) for strictly non-negative
// per-16-element QSA 4-bit KV scales. Preserves exact 1-byte scale footprint (144 B/head) and 3-bit mantissa of E4M3
// while reclaiming the unused sign bit as a 5th exponent bit: covers [2^-20 (9.5e-7), 15360] with zero underflow on
// low-magnitude Hadamard-rotated V blocks and 2-instruction fast decode for normals.
STRATA_FP8_HD float kv_scale_fp8_to_f32(uint8_t b) {
    if (b < 8u) return (float) b * (1.0f / 1048576.0f);   // subnormal: m * 2^-20 (0 -> 0.0f)
    const uint32_t fbits = ((uint32_t) b << 20) + (109u << 23);   // e_fp32 = (b>>3) + 127 - 18
#if defined(__CUDA_ARCH__)
    return __uint_as_float(fbits);
#else
    float out;
    std::memcpy(&out, &fbits, 4);
    return out;
#endif
}

STRATA_FP8_HD uint8_t kv_scale_fp8_from_f32(float x) {
    if (!(x > 0.0f)) return 0u;
    uint32_t bits;
#if defined(__CUDA_ARCH__)
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, 4);
#endif
    const uint32_t abits = bits & 0x7FFFFFFFu;
    if (abits >= 0x46700000u) return 0xFFu;   // >= 15360 -> max UE5M3
    if (abits < 0x35000000u) return 0u;       // < 2^-21 -> rounds to 0
    if (abits < 0x37000000u) {
        // subnormal: [2^-21, 2^-17)
        const int m = (int) rintf(fabsf(x) * 1048576.0f);
        return (uint8_t) (m >= 8 ? 8 : m);
    }
    // Round-to-nearest-even in 3-bit mantissa for minimal quantization MSE
    const uint32_t exp = (abits >> 23) - 109u;
    const uint32_t mant = abits & 0x7FFFFFu;
    const uint32_t lsb = (mant >> 20) & 1u;
    const uint32_t rounded = mant + 0x0007FFFFu + lsb;
    const uint32_t e_out = exp + (rounded >> 23);
    const uint32_t m_out = (rounded >> 20) & 0x7u;
    if (e_out > 31u) return 0xFFu;
    return (uint8_t) ((e_out << 3) | m_out);
}

}  // namespace strata::kernels
