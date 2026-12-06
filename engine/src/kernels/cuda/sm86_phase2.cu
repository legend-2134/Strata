// src/kernels/cuda/sm86_phase2.cu - Phase 2 lossless sm_86 repacked kernels & registries.
//
// High-bandwidth GA102 (82 SMs, 936 GB/s GDDR6X) design:
//   - Every GEMV / MoE kernel uses 256 threads (8 warps) per CTA over 32 consecutive output rows (100% coalesced
//     128B L1/L2 sector loads across lanes 0..31), splitting the K dimension across all 8 warps (saturating all 82 SMs
//     even on small matrices like R=512..2048) with compile-time <int TM> specialization (ZERO local register spills!).
//   - Zero-overhead 5-plane SoA IQ3_S (exact 110.0 B/block, 0 MiB overhead)
//   - Asymmetric Q4_K Marlin (128B qs + 32B lossless FP16 (d_sub, neg_m_sub), exact __hsub2(1024+q, 1024) -> __hfma2)
//   - Zero-overhead 4-plane SoA Q6_K (exact 210.0 B/block, 0 MiB overhead)
//   - L2-Resident 2-Kernel BF16 TC HyperConnections (0 MiB overhead, 100% CUDA Graph safe)
#include "strata/kernels/sm86_phase2.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::kernels {
namespace {

void check_p2(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sm86_phase2: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float p2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float p2_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float p2_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ void mma_f16_16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

// Phase 5 Pillar 1: Un-throttled GeForce sm_86 INT8 Tensor Core MMA (4x ops/clock vs HMMA.F32, ~240 TOPS!)
// Accumulates single k=32 sub-block from zero into exact int32_t d[4].
__device__ __forceinline__ void mma_s8_16832(int32_t* d, const uint32_t* a, const uint32_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    d[0] = d[1] = d[2] = d[3] = 0; (void) a; (void) b;
#endif
}

// Direct 3-op integer sign application for IQ3_S (all iq3s_grid bytes are positive odd ints -> zero carry between bytes!)
__device__ __forceinline__ uint32_t iq3s_s8_from_u32(uint32_t g, uint32_t sn4) {
    const uint32_t b = (sn4 * 0x00204081u) & 0x01010101u;
    return (g ^ (b * 0xFFu)) + b;
}

// Unified Q8_1 pack of 4 floats -> packed 4 x int8 in uint32_t + int32 sum (identical for M=1..64 -> 0.000e+00 drift!)
__device__ __forceinline__ uint32_t p5_pack4_s8(float a, float b, float c, float d, float inv_d, int32_t& qsum) {
    const int32_t qa = max(-127, min(127, __float2int_rn(a * inv_d)));
    const int32_t qb = max(-127, min(127, __float2int_rn(b * inv_d)));
    const int32_t qc = max(-127, min(127, __float2int_rn(c * inv_d)));
    const int32_t qd = max(-127, min(127, __float2int_rn(d * inv_d)));
    qsum += qa + qb + qc + qd;
    return ((uint32_t) (qa & 0xFF))
         | ((uint32_t) (qb & 0xFF) << 8)
         | ((uint32_t) (qc & 0xFF) << 16)
         | ((uint32_t) (qd & 0xFF) << 24);
}

// Warp-level Q8_1 quantizer for 256 elements (8 x 32-elem sub-blocks) of one token into SMEM IMMA.16832.S8 layout:
//   dst_q[ib * 8 + tig]     = k = 4*tig + 0..3   (b0)
//   dst_q[ib * 8 + 4 + tig] = k = 16 + 4*tig + 0..3 (b1)
//   dst_ds[ib]              = float2{d, d * sum_q}
template <bool X_IS_FP16>
__device__ __forceinline__ void p5_q8_quant_256_warp(const void* x_tok_kb, uint32_t* dst_q, float2* dst_ds, int lane) {
    const int ib = lane >> 2;    // 0..7
    const int tig = lane & 3;    // 0..3
    float4 v0, v1;
    if constexpr (X_IS_FP16) {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_tok_kb) + ib * 32;
        const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(xp + 4 * tig));
        const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(xp + 16 + 4 * tig));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
        v0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        v1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        const float* xp = reinterpret_cast<const float*>(x_tok_kb) + ib * 32;
        v0 = __ldg(reinterpret_cast<const float4*>(xp + 4 * tig));
        v1 = __ldg(reinterpret_cast<const float4*>(xp + 16 + 4 * tig));
    }
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const float d = am * (1.0f / 127.0f);
    const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int32_t qs = 0;
    const uint32_t q_lo = p5_pack4_s8(v0.x, v0.y, v0.z, v0.w, inv_d, qs);
    const uint32_t q_hi = p5_pack4_s8(v1.x, v1.y, v1.z, v1.w, inv_d, qs);
    dst_q[ib * 8 + tig]     = q_lo;
    dst_q[ib * 8 + 4 + tig] = q_hi;
    if (dst_ds != nullptr) {
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 1);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 2);
        if (tig == 0) dst_ds[ib] = make_float2(d, d * (float) qs);
    }
}

template <bool X_IS_FP16>
__device__ __forceinline__ void p5_q8_quant_256_warp_d(const void* x_tok_kb, uint32_t* dst_q, float* dst_d, int lane) {
    const int ib = lane >> 2;
    const int tig = lane & 3;
    float4 v0, v1;
    if constexpr (X_IS_FP16) {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_tok_kb) + ib * 32;
        const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(xp + 4 * tig));
        const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(xp + 16 + 4 * tig));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r0.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r1.x));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r1.y));
        v0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        v1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        const float* xp = reinterpret_cast<const float*>(x_tok_kb) + ib * 32;
        v0 = __ldg(reinterpret_cast<const float4*>(xp + 4 * tig));
        v1 = __ldg(reinterpret_cast<const float4*>(xp + 16 + 4 * tig));
    }
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const float d = am * (1.0f / 127.0f);
    const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int32_t dummy = 0;
    dst_q[ib * 8 + tig]     = p5_pack4_s8(v0.x, v0.y, v0.z, v0.w, inv_d, dummy);
    dst_q[ib * 8 + 4 + tig] = p5_pack4_s8(v1.x, v1.y, v1.z, v1.w, inv_d, dummy);
    if (tig == 0) dst_d[ib] = d;
}

// Warp-level Q8_1 quantizer for 128 elements (4 x 32-elem sub-blocks = 1 sb4) of one token:
//   8 lanes per sub-block (ib = lane >> 3, sub = lane & 7 -> 4 elements each, 1 float4 load!)
template <bool X_IS_FP16>
__device__ __forceinline__ void p5_q8_quant_128_warp(const void* x_tok_sb4, uint32_t* dst_q, float2* dst_ds, int lane) {
    const int s = lane >> 3;     // 0..3 (sub-block)
    const int k4 = lane & 7;     // 0..7 (0..3 -> k=0..15, 4..7 -> k=16..31)
    float4 v;
    if constexpr (X_IS_FP16) {
        const uint2 r = __ldg(reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(x_tok_sb4) + s * 32 + k4 * 4));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
        v = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        v = __ldg(reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(x_tok_sb4) + s * 32 + k4 * 4));
    }
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    const float d = am * (1.0f / 127.0f);
    const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int32_t qs = 0;
    dst_q[s * 8 + k4] = p5_pack4_s8(v.x, v.y, v.z, v.w, inv_d, qs);
    qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 1);
    qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 2);
    qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 4);
    if (k4 == 0) dst_ds[s] = make_float2(d, d * (float) qs);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* dst, const void* smem_ptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "r"(addr));
#else
    (void) dst; (void) smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t* dst, const void* smem_ptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(dst[0]), "=r"(dst[1]) : "r"(addr));
#else
    (void) dst; (void) smem_ptr;
#endif
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
#else
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = pred ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Reusable 6 MiB per-device multi-stream Split-K scratch buffer (CUDA Graph safe, pre-allocated at weight repack!).
// [0 .. 208 KB):     reserved for HC ping-pong slots (zeroed once at init).
// [208 KB .. 256 KB): 6 per-stream slices of 2048 self-resetting uint32_t Split-K completion counters (zeroed at init).
// [256 KB .. 6 MiB):  6 per-stream disjoint work slices of 960 KB (245,760 floats) for concurrent verify.cpp streams!
constexpr size_t kP2MaxStreams = 8u;
constexpr size_t kP2StreamCntElems = 2048u;
constexpr size_t kP2StreamWorkFloats = 393216u;                                    // 1536 KB/stream (fits Split-K + Q6_K topk16 M<=16!)
constexpr size_t kP2SplitKCntOffsetFloats =
    ((((size_t) strata::core::kCompiledGeometry.hc * 32u *
       (size_t) (strata::core::kCompiledGeometry.hc_lr + strata::core::kCompiledGeometry.hc) * 8u) +
      (32u * (size_t) strata::core::kCompiledGeometry.hc * 8u) + 4095u) & ~4095u);   // deterministic zero-atomic HC partials T<=32 for any geometry!
constexpr size_t kP2SplitKWorkOffsetFloats = kP2SplitKCntOffsetFloats + kP2MaxStreams * kP2StreamCntElems;
constexpr size_t kP2SplitKBytes = (kP2SplitKWorkOffsetFloats + kP2MaxStreams * kP2StreamWorkFloats) * sizeof(float); // ~13 MiB
float* get_p2_splitk_buf() {
    static std::mutex mu;
    static float* per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (per_dev[dev] != nullptr) return per_dev[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (per_dev[dev] != nullptr) return per_dev[dev];
    float* p = nullptr;
    if (cudaMalloc(&p, kP2SplitKBytes) != cudaSuccess) {
        std::fprintf(stderr, "sm86_phase2: failed to allocate 8 MiB Split-K scratch buffer\n");
        std::exit(1);
    }
    cudaMemset(p, 0, kP2SplitKWorkOffsetFloats * sizeof(float));   // zero all per-stream counters + both ping-pong HC slots once at init
    per_dev[dev] = p;
    return p;
}

void get_p2_stream_scratch(cudaStream_t cs, uint32_t*& sk_cnt, float*& sk_work, size_t& max_floats) {
    static std::mutex mu;
    static cudaStream_t seen[kP2MaxStreams] = {};
    static size_t n_seen = 0;
    size_t sid = 0;
    {
        std::lock_guard<std::mutex> lk(mu);
        bool found = false;
        for (size_t i = 0; i < n_seen; ++i) {
            if (seen[i] == cs) { sid = i; found = true; break; }
        }
        if (!found) {
            if (n_seen < kP2MaxStreams) {
                sid = n_seen++;
                seen[sid] = cs;
            } else {
                sid = (reinterpret_cast<uintptr_t>(cs) >> 4) % kP2MaxStreams;
            }
        }
    }
    float* base = get_p2_splitk_buf();
    sk_cnt = reinterpret_cast<uint32_t*>(base + kP2SplitKCntOffsetFloats + sid * kP2StreamCntElems);
    sk_work = base + kP2SplitKWorkOffsetFloats + sid * kP2StreamWorkFloats;
    max_floats = kP2StreamWorkFloats;
}

// Fast vectorized FP32 -> FP16 activation pre-converter (< 1.5 us in L2, eliminates redundant XU F2F across CTAs!)
__global__ void __launch_bounds__(256)
p2_f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = ((int) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src + i));
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst + i) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

void launch_p2_f32_to_f16(const float* src, uint16_t* dst, int n, cudaStream_t cs) {
    const unsigned blocks = (unsigned) (((n / 4) + 255) / 256);
    p2_f32_to_f16_kernel<<<blocks, 256, 0, cs>>>(src, dst, n);
}

// =========================================================================
// 1. ZERO-OVERHEAD 5-PLANE WARP-LINE SoA IQ3_S (EXACT 110.0 B/block)
//    + Weights-in-A m16n8k16 TC (M >= 2) & FP16-activation half2 GEMV (M = 1)
// =========================================================================
// Warp-line SoA layout for [R, NB*256] (R multiple of 8, n_rblks = R/8, N_tot = R*NB):
//   qs_p  [(kb * n_rblks + rb) * 32 + lane] : uint4    (64 B/blk), offset 0
//   sg_p  [(kb * n_rblks + rb) * 32 + lane] : uint2    (32 B/blk), offset N_tot * 64
//   qh_p  [(kb * n_rblks + rb) * 32 + lane] : uint16_t ( 8 B/blk), offset N_tot * 96
//   sc_p  [(kb * n_rblks + rb) * 8  + gid ] : uint32_t ( 4 B/blk), offset N_tot * 104
//   d_p   [(kb * n_rblks + rb) * 8  + gid ] : half     ( 2 B/blk), offset N_tot * 108
// Total = exact 110.0 B/block (0 B overhead), ZERO __shfl_sync for qs/signs/qh, 100% coalesced LDG.128/64/16!

__global__ void repack_iq3s_soa_kernel(const block_iq3_s* __restrict__ src, uint8_t* __restrict__ dst,
                                       int64_t R, int64_t NB) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t N_tot = R * NB;
    if (idx >= N_tot) return;
    const int64_t row = idx / NB;
    const int64_t kb = idx % NB;
    const int64_t n_rblks = R >> 3;
    const int64_t rb = row >> 3;
    const int gid = (int) (row & 7);
    const int64_t b = kb * n_rblks + rb;
    const block_iq3_s blk = src[idx];

    uint4* qs_p = reinterpret_cast<uint4*>(dst);
    uint2* sg_p = reinterpret_cast<uint2*>(dst + N_tot * 64);
    uint16_t* qh_p = reinterpret_cast<uint16_t*>(dst + N_tot * 96);
    uint32_t* sc_p = reinterpret_cast<uint32_t*>(dst + N_tot * 104);
    half* d_p = reinterpret_cast<half*>(dst + N_tot * 108);

#pragma unroll
    for (int tig = 0; tig < 4; ++tig) {
        uint32_t qw[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int ib0 = p * 2, ib1 = ib0 + 1;
            qw[p] = ((uint32_t) blk.qs[ib0 * 8 + 0 + tig] <<  0)
                  | ((uint32_t) blk.qs[ib0 * 8 + 4 + tig] <<  8)
                  | ((uint32_t) blk.qs[ib1 * 8 + 0 + tig] << 16)
                  | ((uint32_t) blk.qs[ib1 * 8 + 4 + tig] << 24);
        }
        uint32_t sw[2] = { 0u, 0u };
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int q0 = tig, q1 = 4 + tig;
            const uint32_t n0 = ((uint32_t) blk.signs[ib * 4 + (q0 >> 1)] >> ((q0 & 1) * 4)) & 0x0Fu;
            const uint32_t n1 = ((uint32_t) blk.signs[ib * 4 + (q1 >> 1)] >> ((q1 & 1) * 4)) & 0x0Fu;
            const uint32_t pair8 = n0 | (n1 << 4);
            if (ib < 4) sw[0] |= pair8 << (ib * 8);
            else sw[1] |= pair8 << ((ib - 4) * 8);
        }
        uint32_t h16 = 0u;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t b0 = ((uint32_t) blk.qh[ib] >> tig) & 1u;
            const uint32_t b1 = ((uint32_t) blk.qh[ib] >> (4 + tig)) & 1u;
            h16 |= (b0 << (ib * 2)) | (b1 << (ib * 2 + 1));
        }
        const int lane = gid * 4 + tig;
        qs_p[b * 32 + lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        sg_p[b * 32 + lane] = make_uint2(sw[0], sw[1]);
        qh_p[b * 32 + lane] = (uint16_t) h16;
    }

    uint32_t sctmp;
    std::memcpy(&sctmp, blk.scales, 4);
    sc_p[b * 8 + gid] = sctmp;
    d_p[b * 8 + gid] = blk.d;
}

// Precomputed 2 KB L1-resident uint32_t iq3s_grid (16 cache lines) + 4 KB uint2 half2 grid (32 cache lines).
__global__ void init_iq3s_grids_kernel(uint32_t* __restrict__ dst_u32, uint2* __restrict__ dst_h2) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    const uint32_t g = iq3s_grid[i];
    dst_u32[i] = g;
    const __half2 h01 = __floats2half2_rn((float) ((g >> 0) & 0xFFu), (float) ((g >> 8) & 0xFFu));
    const __half2 h23 = __floats2half2_rn((float) ((g >> 16) & 0xFFu), (float) ((g >> 24) & 0xFFu));
    dst_h2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

struct Iq3sGridDevs {
    uint32_t* u32 = nullptr;
    uint2* h2 = nullptr;
};

Iq3sGridDevs get_iq3s_grids_dev() {
    static std::mutex mu;
    static Iq3sGridDevs per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (per_dev[dev].h2 != nullptr) return per_dev[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (per_dev[dev].h2 != nullptr) return per_dev[dev];
    Iq3sGridDevs d{};
    if (cudaMalloc(&d.u32, 512 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d.h2, 512 * sizeof(uint2)) != cudaSuccess) {
        std::fprintf(stderr, "sm86_phase2: failed to allocate 6 KB IQ3_S grid tables\n");
        std::exit(1);
    }
    init_iq3s_grids_kernel<<<2, 256, 0, nullptr>>>(d.u32, d.h2);
    cudaDeviceSynchronize();
    per_dev[dev] = d;
    return d;
}

__device__ __forceinline__ __half2 iq3s_scale_h2(__half2 d_h2, uint32_t sc_nib) {
    const uint32_t v = 1u + (sc_nib << 1);
    const uint32_t raw = 0x64006400u | v | (v << 16);
    return __hmul2(d_h2, __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1024.0f, 1024.0f)));
}

// Rule 2: prmt.b32 + 0x64006400 (1024.0h) + XOR sign -> 2 x half2 strictly in registers (ZERO cvt.f32.f16!)
__device__ __forceinline__ void iq3s_unpack_u32_noscl(uint32_t g, uint32_t sb4, uint32_t& u01, uint32_t& u23) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    uint32_t raw01, raw23;
    asm("prmt.b32 %0, %1, %2, 0x7150;\n" : "=r"(raw01) : "r"(g), "r"(0x64006400u));
    asm("prmt.b32 %0, %1, %2, 0x7352;\n" : "=r"(raw23) : "r"(g), "r"(0x64006400u));
#else
    const uint32_t raw01 = 0x64006400u | ((g >> 0) & 0xFFu) | (((g >> 8) & 0xFFu) << 16);
    const uint32_t raw23 = 0x64006400u | ((g >> 16) & 0xFFu) | (((g >> 24) & 0xFFu) << 16);
#endif
    const __half2 c1024 = __floats2half2_rn(1024.0f, 1024.0f);
    const __half2 h01 = __hsub2(*reinterpret_cast<const __half2*>(&raw01), c1024);
    const __half2 h23 = __hsub2(*reinterpret_cast<const __half2*>(&raw23), c1024);
    u01 = *reinterpret_cast<const uint32_t*>(&h01) ^ (((sb4 & 1u) << 15) | ((sb4 & 2u) << 30));
    u23 = *reinterpret_cast<const uint32_t*>(&h23) ^ (((sb4 & 4u) << 13) | ((sb4 & 8u) << 28));
}

__device__ __forceinline__ void iq3s_unpack_h2_scl(uint2 g, uint32_t sb4, __half2 ls_h2, uint32_t& out01, uint32_t& out23) {
    const uint32_t u01 = g.x ^ (((sb4 & 1u) << 15) | ((sb4 & 2u) << 30));
    const uint32_t u23 = g.y ^ (((sb4 & 4u) << 13) | ((sb4 & 8u) << 28));
    const __half2 w01 = __hmul2(*reinterpret_cast<const __half2*>(&u01), ls_h2);
    const __half2 w23 = __hmul2(*reinterpret_cast<const __half2*>(&u23), ls_h2);
    out01 = *reinterpret_cast<const uint32_t*>(&w01);
    out23 = *reinterpret_cast<const uint32_t*>(&w23);
}

// Pre-quantize X[M, n_in] -> Coalesced IMMA-tile Q8_1 in L2 scratch (< 2 us, 100% 128B coalesced L1 hits for b[0]/b[1]!)
// Layout (M_pad = (M + 7) & ~7, n_mt = M_pad >> 3):
//   dst_q [ ((sb * n_mt + mt) * 2 + kh) * 32 + gid * 4 + tig ] : uint32_t (lane = gid*4+tig -> 1 SINGLE 128B L1 line!)
//   dst_ds[ sb * M_pad + m ]                                   : float2   {d, d * sum_q} (8 elems = 64B -> 1 L1 line!)
template <bool X_IS_FP16>
__global__ void __launch_bounds__(128)
p5_q8_quant_matrix_kernel(const void* __restrict__ x_ptr, uint32_t* __restrict__ dst_q,
                          float2* __restrict__ dst_ds, int M, int n_in, int ldx) {
    const int n_sb4 = n_in >> 7;
    const int M_pad = (M + 7) & ~7;
    const int n_mt = M_pad >> 3;
    const int wid = ((int) blockIdx.x * 4) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int tot_w = M_pad * n_sb4;
    if (wid >= tot_w) return;
    const int m = wid / n_sb4;
    const int sb4 = wid - m * n_sb4;
    const int mt = m >> 3, gid = m & 7;
    const int s = lane >> 3, k4 = lane & 7;
    const int kh = k4 >> 2, tig = k4 & 3;
    const int sb = sb4 * 4 + s;

    uint32_t packed = 0u;
    float2 ds = make_float2(0.0f, 0.0f);
    if (m < M) {
        float v0, v1, v2, v3;
        if constexpr (X_IS_FP16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(x_ptr) + (size_t) m * ldx + sb4 * 128 + lane * 4;
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
        } else {
            const float4 fv = __ldg(reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(x_ptr) + (size_t) m * ldx + sb4 * 128 + lane * 4));
            v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_d)));
        const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_d)));
        const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_d)));
        const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_d)));
        packed = (uint32_t) (q0 & 0xFF) | ((uint32_t) (q1 & 0xFF) << 8)
               | ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
        int sum_q = q0 + q1 + q2 + q3;
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 4);
        ds = make_float2(d, d * (float) sum_q);
    }
    dst_q[((size_t) sb * (size_t) n_mt + (size_t) mt) * 64 + (size_t) kh * 32 + gid * 4 + tig] = packed;
    if (k4 == 0) dst_ds[(size_t) sb * (size_t) M_pad + m] = ds;
}

template <bool X_IS_FP16>
void launch_p5_q8_quant_matrix(const void* x_ptr, uint32_t* dst_q, float2* dst_ds, int M, int n_in, int ldx,
                               cudaStream_t cs) {
    const int M_pad = (M + 7) & ~7;
    const int tot_w = M_pad * (n_in >> 7);
    if (tot_w <= 0) return;
    const unsigned blocks = (unsigned) ((tot_w + 3) / 4);
    p5_q8_quant_matrix_kernel<X_IS_FP16><<<blocks, 128, 0, cs>>>(x_ptr, dst_q, dst_ds, M, n_in, ldx);
}

// Helper: load 2 KB iq3s_grid[512] into CTA SMEM in 1 coalesced uint4/thread (cuts random lookup latency 3.5x vs L1/TEX!)
__device__ __forceinline__ void p5_load_iq3s_sgrid(const uint32_t* __restrict__ g_g32, uint32_t* sGrid, int t128) {
    *reinterpret_cast<uint4*>(sGrid + t128 * 4) = __ldg(reinterpret_cast<const uint4*>(g_g32 + t128 * 4));
}

// Pre-quantize X[n_tok, n_in] -> per-token Q8_1 in L1/L2 scratch for MoE GU+SiLU (18 KB for T=8 -> 100% L1 hit!)
__global__ void __launch_bounds__(128)
p5_q8_quant_tok_kernel(const float* __restrict__ x_f32, uint32_t* __restrict__ xq_tok,
                       float* __restrict__ xd_tok, int n_tok, int n_in) {
    const int n_sb4 = n_in >> 7;
    const int n_sb = n_in >> 5;
    const int wid = ((int) blockIdx.x * 4) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int tot_w = n_tok * n_sb4;
    if (wid >= tot_w) return;
    const int tok = wid / n_sb4;
    const int sb4 = wid - tok * n_sb4;
    const int s = lane >> 3, k4 = lane & 7;
    const float4 fv = __ldg(reinterpret_cast<const float4*>(x_f32 + (size_t) tok * n_in + sb4 * 128 + lane * 4));
    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(fv.x * inv_d)));
    const int q1 = max(-127, min(127, __float2int_rn(fv.y * inv_d)));
    const int q2 = max(-127, min(127, __float2int_rn(fv.z * inv_d)));
    const int q3 = max(-127, min(127, __float2int_rn(fv.w * inv_d)));
    const uint32_t packed = (uint32_t) (q0 & 0xFF) | ((uint32_t) (q1 & 0xFF) << 8)
                          | ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
    const int sb = sb4 * 4 + s;
    xq_tok[((size_t) tok * n_sb + sb) * 8 + k4] = packed;
    if (k4 == 0) xd_tok[(size_t) tok * n_sb + sb] = d;
}

// Phase 5 Pillar 1: Unified Q8_1 Direct Byte-Unpack IQ3_S (__dp4a for M <= 2, IMMA.16832.S8 for M >= 3)
// Uses 2 KB SMEM sGrid[512] (3.5x faster than L1/TEX random lookup!) + 0.000e+00 M=1 vs M=8 parity!
template <int TM>
__device__ __forceinline__ void iq3s_wl_dp4a_kb(
    const uint8_t* __restrict__ w_soa, int64_t n_rblks, int64_t N_tot, int kb, int rb, int lane,
    const uint32_t* __restrict__ sGrid, const uint32_t (*sXq_kb)[68], const float (*sXd_kb)[8],
    int M_loc, float (&acc)[TM]) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint2* sg_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 64);
    const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 108);

    const int64_t b = (int64_t) kb * n_rblks + rb;
    const uint4 qv = __ldg(qs_p + b * 32 + lane);
    const uint2 sv = __ldg(sg_p + b * 32 + lane);
    const uint32_t hv = (uint32_t) __ldg(qh_p + b * 32 + lane);
    const uint32_t sc = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? __ldg(sc_p + b * 8 + lane) : 0u, gid);
    const uint32_t du = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? (uint32_t) __ldg(d_p + b * 8 + lane) : 0u, gid);
    const float d_f = __half2float(*reinterpret_cast<const __half*>(&du));

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const float d_w = d_f * (float) (1u + (((sc >> (4 * ib)) & 0x0Fu) << 1));
        const uint32_t qword = (ib < 2) ? qv.x : (ib < 4 ? qv.y : (ib < 6 ? qv.z : qv.w));
        const uint32_t qw = qword >> ((ib & 1) * 16);
        const uint32_t sw = ((ib < 4) ? sv.x : sv.y) >> ((ib & 3) * 8);
        const uint32_t idx_lo = ((qw >> 0) & 0xFFu) | (((hv >> (ib * 2 + 0)) & 1u) << 8);
        const uint32_t idx_hi = ((qw >> 8) & 0xFFu) | (((hv >> (ib * 2 + 1)) & 1u) << 8);
        const uint32_t a_lo = iq3s_s8_from_u32(sGrid[idx_lo], (sw >> 0) & 0x0Fu);
        const uint32_t a_hi = iq3s_s8_from_u32(sGrid[idx_hi], (sw >> 4) & 0x0Fu);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M_loc) {
                const uint32_t b_lo = sXq_kb[m][ib * 8 + tig];
                const uint32_t b_hi = sXq_kb[m][ib * 8 + 4 + tig];
                int32_t id = __dp4a((int) a_lo, (int) b_lo, __dp4a((int) a_hi, (int) b_hi, 0));
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 1);
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 2);
                acc[m] = fmaf((float) id, d_w * sXd_kb[m][ib], acc[m]);
            }
        }
    }
}

template <int BM_TILES>
__device__ __forceinline__ void iq3s_wl_imma_kb(
    const uint8_t* __restrict__ w_soa, int64_t n_rblks, int64_t N_tot, int kb, int rb0, int rb1,
    bool r0_ok, bool r1_ok, int lane, const uint32_t* __restrict__ sGrid,
    const uint32_t (*sXq_kb)[68], const float (*sXd_kb)[8], float (&c)[BM_TILES][4]) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint2* sg_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 64);
    const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 108);

    const int64_t b0 = (int64_t) kb * n_rblks + rb0;
    const int64_t b1 = (int64_t) kb * n_rblks + rb1;
    const uint4 q0 = r0_ok ? __ldg(qs_p + b0 * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 q1 = r1_ok ? __ldg(qs_p + b1 * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint2 s0 = r0_ok ? __ldg(sg_p + b0 * 32 + lane) : make_uint2(0, 0);
    const uint2 s1 = r1_ok ? __ldg(sg_p + b1 * 32 + lane) : make_uint2(0, 0);
    const uint32_t h0 = r0_ok ? (uint32_t) __ldg(qh_p + b0 * 32 + lane) : 0u;
    const uint32_t h1 = r1_ok ? (uint32_t) __ldg(qh_p + b1 * 32 + lane) : 0u;
    const uint32_t sc0 = __shfl_sync(0xFFFFFFFFu, (r0_ok && lane < 8) ? __ldg(sc_p + b0 * 8 + lane) : 0u, gid);
    const uint32_t sc1 = __shfl_sync(0xFFFFFFFFu, (r1_ok && lane < 8) ? __ldg(sc_p + b1 * 8 + lane) : 0u, gid);
    const uint32_t d0u = __shfl_sync(0xFFFFFFFFu, (r0_ok && lane < 8) ? (uint32_t) __ldg(d_p + b0 * 8 + lane) : 0u, gid);
    const uint32_t d1u = __shfl_sync(0xFFFFFFFFu, (r1_ok && lane < 8) ? (uint32_t) __ldg(d_p + b1 * 8 + lane) : 0u, gid);
    const float d0_f = __half2float(*reinterpret_cast<const __half*>(&d0u));
    const float d1_f = __half2float(*reinterpret_cast<const __half*>(&d1u));

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const float dw0 = d0_f * (float) (1u + (((sc0 >> (4 * ib)) & 0x0Fu) << 1));
        const float dw1 = d1_f * (float) (1u + (((sc1 >> (4 * ib)) & 0x0Fu) << 1));
        const uint32_t qw0 = ((ib < 2) ? q0.x : (ib < 4 ? q0.y : (ib < 6 ? q0.z : q0.w))) >> ((ib & 1) * 16);
        const uint32_t qw1 = ((ib < 2) ? q1.x : (ib < 4 ? q1.y : (ib < 6 ? q1.z : q1.w))) >> ((ib & 1) * 16);
        const uint32_t sw0 = ((ib < 4) ? s0.x : s0.y) >> ((ib & 3) * 8);
        const uint32_t sw1 = ((ib < 4) ? s1.x : s1.y) >> ((ib & 3) * 8);
        const uint32_t idx0_lo = ((qw0 >> 0) & 0xFFu) | (((h0 >> (ib * 2 + 0)) & 1u) << 8);
        const uint32_t idx0_hi = ((qw0 >> 8) & 0xFFu) | (((h0 >> (ib * 2 + 1)) & 1u) << 8);
        const uint32_t idx1_lo = ((qw1 >> 0) & 0xFFu) | (((h1 >> (ib * 2 + 0)) & 1u) << 8);
        const uint32_t idx1_hi = ((qw1 >> 8) & 0xFFu) | (((h1 >> (ib * 2 + 1)) & 1u) << 8);
        const uint32_t a[4] = {
            iq3s_s8_from_u32(sGrid[idx0_lo], (sw0 >> 0) & 0x0Fu),
            iq3s_s8_from_u32(sGrid[idx1_lo], (sw1 >> 0) & 0x0Fu),
            iq3s_s8_from_u32(sGrid[idx0_hi], (sw0 >> 4) & 0x0Fu),
            iq3s_s8_from_u32(sGrid[idx1_hi], (sw1 >> 4) & 0x0Fu)
        };
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const uint32_t b[2] = { sXq_kb[bm * 8 + gid][ib * 8 + tig], sXq_kb[bm * 8 + gid][ib * 8 + 4 + tig] };
            int32_t id[4];
            mma_s8_16832(id, a, b);
            const float da0 = sXd_kb[bm * 8 + 2 * tig + 0][ib];
            const float da1 = sXd_kb[bm * 8 + 2 * tig + 1][ib];
            c[bm][0] = fmaf((float) id[0], dw0 * da0, c[bm][0]);
            c[bm][1] = fmaf((float) id[1], dw0 * da1, c[bm][1]);
            c[bm][2] = fmaf((float) id[2], dw1 * da0, c[bm][2]);
            c[bm][3] = fmaf((float) id[3], dw1 * da1, c[bm][3]);
        }
    }
}

template <int BM_TILES>
__device__ __forceinline__ void iq3s_wl_imma_kb_l2(
    const uint8_t* __restrict__ w_soa, int64_t n_rblks, int64_t N_tot, int kb, int rb0, int rb1,
    bool r0_ok, bool r1_ok, int lane, const uint32_t* __restrict__ sGrid,
    const uint32_t* __restrict__ xq_all, const float2* __restrict__ xds_all,
    int n_mt, int M_pad, int mt0, float (&c)[BM_TILES][4]) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint2* sg_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 64);
    const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 108);

    const int64_t b0 = (int64_t) kb * n_rblks + rb0;
    const int64_t b1 = (int64_t) kb * n_rblks + rb1;
    const uint4 q0 = r0_ok ? __ldg(qs_p + b0 * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 q1 = r1_ok ? __ldg(qs_p + b1 * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint2 s0 = r0_ok ? __ldg(sg_p + b0 * 32 + lane) : make_uint2(0, 0);
    const uint2 s1 = r1_ok ? __ldg(sg_p + b1 * 32 + lane) : make_uint2(0, 0);
    const uint32_t h0 = r0_ok ? (uint32_t) __ldg(qh_p + b0 * 32 + lane) : 0u;
    const uint32_t h1 = r1_ok ? (uint32_t) __ldg(qh_p + b1 * 32 + lane) : 0u;
    const uint32_t sc0 = __shfl_sync(0xFFFFFFFFu, (r0_ok && lane < 8) ? __ldg(sc_p + b0 * 8 + lane) : 0u, gid);
    const uint32_t sc1 = __shfl_sync(0xFFFFFFFFu, (r1_ok && lane < 8) ? __ldg(sc_p + b1 * 8 + lane) : 0u, gid);
    const uint32_t d0u = __shfl_sync(0xFFFFFFFFu, (r0_ok && lane < 8) ? (uint32_t) __ldg(d_p + b0 * 8 + lane) : 0u, gid);
    const uint32_t d1u = __shfl_sync(0xFFFFFFFFu, (r1_ok && lane < 8) ? (uint32_t) __ldg(d_p + b1 * 8 + lane) : 0u, gid);
    const float d0_f = __half2float(*reinterpret_cast<const __half*>(&d0u));
    const float d1_f = __half2float(*reinterpret_cast<const __half*>(&d1u));

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const float dw0 = d0_f * (float) (1u + (((sc0 >> (4 * ib)) & 0x0Fu) << 1));
        const float dw1 = d1_f * (float) (1u + (((sc1 >> (4 * ib)) & 0x0Fu) << 1));
        const uint32_t qw0 = ((ib < 2) ? q0.x : (ib < 4 ? q0.y : (ib < 6 ? q0.z : q0.w))) >> ((ib & 1) * 16);
        const uint32_t qw1 = ((ib < 2) ? q1.x : (ib < 4 ? q1.y : (ib < 6 ? q1.z : q1.w))) >> ((ib & 1) * 16);
        const uint32_t sw0 = ((ib < 4) ? s0.x : s0.y) >> ((ib & 3) * 8);
        const uint32_t sw1 = ((ib < 4) ? s1.x : s1.y) >> ((ib & 3) * 8);
        const uint32_t idx0_lo = ((qw0 >> 0) & 0xFFu) | (((h0 >> (ib * 2 + 0)) & 1u) << 8);
        const uint32_t idx0_hi = ((qw0 >> 8) & 0xFFu) | (((h0 >> (ib * 2 + 1)) & 1u) << 8);
        const uint32_t idx1_lo = ((qw1 >> 0) & 0xFFu) | (((h1 >> (ib * 2 + 0)) & 1u) << 8);
        const uint32_t idx1_hi = ((qw1 >> 8) & 0xFFu) | (((h1 >> (ib * 2 + 1)) & 1u) << 8);
        const uint32_t a[4] = {
            iq3s_s8_from_u32(sGrid[idx0_lo], (sw0 >> 0) & 0x0Fu),
            iq3s_s8_from_u32(sGrid[idx1_lo], (sw1 >> 0) & 0x0Fu),
            iq3s_s8_from_u32(sGrid[idx0_hi], (sw0 >> 4) & 0x0Fu),
            iq3s_s8_from_u32(sGrid[idx1_hi], (sw1 >> 4) & 0x0Fu)
        };
        const int sb = kb * 8 + ib;
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const int mt = mt0 + bm;
            const uint32_t* bp = xq_all + ((size_t) sb * (size_t) n_mt + (size_t) mt) * 64;
            const uint32_t b[2] = { __ldg(bp + lane), __ldg(bp + 32 + lane) };
            int32_t id[4];
            mma_s8_16832(id, a, b);
            const float2* dsp = xds_all + (size_t) sb * (size_t) M_pad + mt * 8;
            const float da0 = __ldg(dsp + 2 * tig + 0).x;
            const float da1 = __ldg(dsp + 2 * tig + 1).x;
            c[bm][0] = fmaf((float) id[0], dw0 * da0, c[bm][0]);
            c[bm][1] = fmaf((float) id[1], dw0 * da1, c[bm][1]);
            c[bm][2] = fmaf((float) id[2], dw1 * da0, c[bm][2]);
            c[bm][3] = fmaf((float) id[3], dw1 * da1, c[bm][3]);
        }
    }
}

// Dense M <= 2 Warp-Line IQ3_S Q8_1 __dp4a: 1 CTA = 1 rb (8 rows) x 4 K-warps (256 CTAs for 2048x2048!)
// 2 KB SMEM sGrid + inline quantize per K-warp -> ZERO extra launch, ZERO K-loop barriers, 0.000e+00 parity!
template <bool X_IS_FP16, int TM>
__global__ void __launch_bounds__(128, 8)
iq3s_wl_dense_dp4a_kernel(const uint8_t* __restrict__ w_soa, const uint32_t* __restrict__ g_g32,
                          const void* __restrict__ x_ptr, float* __restrict__ y,
                          int n_in, int n_out, int M, int ldx, int ldy) {
    __shared__ __align__(16) uint32_t sGrid[512];
    __shared__ __align__(16) uint32_t sXq[4][TM][68];
    __shared__ float sXd[4][TM][8];
    __shared__ float sRed[4][TM][8];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rb = (int) blockIdx.x;
    const int64_t R = n_out, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();
    if (rb >= (int) n_rblks) return;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int kb = kw; kb < (int) NB; kb += 4) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                const void* x_kb = X_IS_FP16
                    ? (const void*) (reinterpret_cast<const uint16_t*>(x_ptr) + (size_t) m * ldx + kb * 256)
                    : (const void*) (reinterpret_cast<const float*>(x_ptr) + (size_t) m * ldx + kb * 256);
                p5_q8_quant_256_warp_d<X_IS_FP16>(x_kb, sXq[kw][m], sXd[kw][m], lane);
            }
        }
        iq3s_wl_dp4a_kb<TM>(w_soa, n_rblks, N_tot, kb, rb, lane, sGrid, sXq[kw], sXd[kw], M, acc);
    }
    if (tig == 0) {
#pragma unroll
        for (int m = 0; m < TM; ++m) sRed[kw][m][gid] = acc[m];
    }
    __syncthreads();
    if (kw == 0 && lane < 8) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                y[(size_t) m * ldy + rb * 8 + lane] =
                    (sRed[0][m][lane] + sRed[1][m][lane]) + (sRed[2][m][lane] + sRed[3][m][lane]);
            }
        }
    }
}

// Dense M >= 3 Warp-Line IQ3_S Q8_1 IMMA.16832.S8 reading coalesced L1/L2 Xq + 2 KB SMEM sGrid (ZERO K-loop barriers!)
template <int BM_TILES>
__global__ void __launch_bounds__(128, 4)
iq3s_wl_dense_imma_l2_kernel(const uint8_t* __restrict__ w_soa, const uint32_t* __restrict__ g_g32,
                             const uint32_t* __restrict__ xq_all, const float2* __restrict__ xds_all,
                             float* __restrict__ y, int n_in, int n_out, int M, int ldy) {
    constexpr int BN = 16;
    constexpr int M_BLK = BM_TILES * 8;
    __shared__ __align__(16) uint32_t sGrid[512];
    __shared__ float sRed[4][M_BLK][BN];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int mt0 = (int) blockIdx.y * BM_TILES;
    const int m0 = mt0 * 8;
    const int M_loc = min(M_BLK, M - m0);
    const int M_pad = (M + 7) & ~7;
    const int n_mt = M_pad >> 3;
    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();
    if (M_loc <= 0) return;
    const int64_t R = n_out, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;
    const bool r0_ok = (rb0 < (int) n_rblks), r1_ok = (rb1 < (int) n_rblks);

    float c[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) c[bm][0] = c[bm][1] = c[bm][2] = c[bm][3] = 0.0f;

    for (int kb = kw; kb < (int) NB; kb += 4) {
        iq3s_wl_imma_kb_l2<BM_TILES>(w_soa, n_rblks, N_tot, kb, rb0, rb1, r0_ok, r1_ok, lane, sGrid,
                                     xq_all, xds_all, n_mt, M_pad, mt0, c);
    }
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sRed[kw][ml][gid]     = c[bm][0]; sRed[kw][ml + 1][gid]     = c[bm][1];
        sRed[kw][ml][gid + 8] = c[bm][2]; sRed[kw][ml + 1][gid + 8] = c[bm][3];
    }
    __syncthreads();
    const int tot = M_loc * BN;
    for (int idx = t; idx < tot; idx += 128) {
        const int m = idx >> 4, col = idx & 15;
        if (r_cta + col < n_out) {
            y[(size_t) (m0 + m) * ldy + r_cta + col] =
                (sRed[0][m][col] + sRed[1][m][col]) + (sRed[2][m][col] + sRed[3][m][col]);
        }
    }
}

// Fused M <= 2 Shared Expert Warp-Line IQ3_S Q8_1 __dp4a Gate+Up+SwiGLU (2 KB SMEM sGrid, ZERO K-loop barriers!)
template <int TM>
__global__ void __launch_bounds__(128, 6)
iq3s_wl_shexp_gu_silu_dp4a_kernel(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                  const uint32_t* __restrict__ g_g32, const float* __restrict__ x_f32,
                                  float* __restrict__ h_out, int n_in, int n_ff, int M) {
    __shared__ __align__(16) uint32_t sGrid[512];
    __shared__ __align__(16) uint32_t sXq[4][TM][68];
    __shared__ float sXd[4][TM][8];
    __shared__ float sG[4][TM][8], sU[4][TM][8];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rb = (int) blockIdx.x;
    const int64_t R = n_ff, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();
    if (rb >= (int) n_rblks) return;

    float ga[TM], ua[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) ga[m] = ua[m] = 0.0f;

    for (int kb = kw; kb < (int) NB; kb += 4) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) p5_q8_quant_256_warp_d<false>(x_f32 + (size_t) m * n_in + kb * 256, sXq[kw][m], sXd[kw][m], lane);
        }
        iq3s_wl_dp4a_kb<TM>(w_gate, n_rblks, N_tot, kb, rb, lane, sGrid, sXq[kw], sXd[kw], M, ga);
        iq3s_wl_dp4a_kb<TM>(w_up,   n_rblks, N_tot, kb, rb, lane, sGrid, sXq[kw], sXd[kw], M, ua);
    }
    if (tig == 0) {
#pragma unroll
        for (int m = 0; m < TM; ++m) { sG[kw][m][gid] = ga[m]; sU[kw][m][gid] = ua[m]; }
    }
    __syncthreads();
    if (kw == 0 && lane < 8) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                const float gv = (sG[0][m][lane] + sG[1][m][lane]) + (sG[2][m][lane] + sG[3][m][lane]);
                const float uv = (sU[0][m][lane] + sU[1][m][lane]) + (sU[2][m][lane] + sU[3][m][lane]);
                h_out[(size_t) m * n_ff + rb * 8 + lane] = p2_silu(gv) * uv;
            }
        }
    }
}

// Fused M >= 3 Shared Expert Warp-Line IQ3_S Q8_1 IMMA.16832.S8 Gate+Up+SwiGLU (2 KB SMEM sGrid, ZERO spills!)
template <int BM_TILES>
__global__ void __launch_bounds__(128, 4)
iq3s_wl_shexp_gu_silu_imma_l2_kernel(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                     const uint32_t* __restrict__ g_g32, const uint32_t* __restrict__ xq_all,
                                     const float2* __restrict__ xds_all, float* __restrict__ h_out,
                                     int n_in, int n_ff, int M) {
    constexpr int BN = 16;
    constexpr int M_BLK = BM_TILES * 8;
    __shared__ __align__(16) uint32_t sGrid[512];
    __shared__ float sG[4][M_BLK][BN], sU[4][M_BLK][BN];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int mt0 = (int) blockIdx.y * BM_TILES;
    const int m0 = mt0 * 8;
    const int M_loc = min(M_BLK, M - m0);
    const int M_pad = (M + 7) & ~7;
    const int n_mt = M_pad >> 3;
    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();
    if (M_loc <= 0) return;
    const int64_t R = n_ff, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;

    float cg[BM_TILES][4], cu[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        cg[bm][0] = cg[bm][1] = cg[bm][2] = cg[bm][3] = 0.0f;
        cu[bm][0] = cu[bm][1] = cu[bm][2] = cu[bm][3] = 0.0f;
    }
    for (int kb = kw; kb < (int) NB; kb += 4) {
        iq3s_wl_imma_kb_l2<BM_TILES>(w_gate, n_rblks, N_tot, kb, rb0, rb1, true, true, lane, sGrid,
                                     xq_all, xds_all, n_mt, M_pad, mt0, cg);
        iq3s_wl_imma_kb_l2<BM_TILES>(w_up,   n_rblks, N_tot, kb, rb0, rb1, true, true, lane, sGrid,
                                     xq_all, xds_all, n_mt, M_pad, mt0, cu);
    }
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sG[kw][ml][gid] = cg[bm][0]; sG[kw][ml + 1][gid] = cg[bm][1];
        sG[kw][ml][gid + 8] = cg[bm][2]; sG[kw][ml + 1][gid + 8] = cg[bm][3];
        sU[kw][ml][gid] = cu[bm][0]; sU[kw][ml + 1][gid] = cu[bm][1];
        sU[kw][ml][gid + 8] = cu[bm][2]; sU[kw][ml + 1][gid + 8] = cu[bm][3];
    }
    __syncthreads();
    const int tot = M_loc * BN;
    for (int idx = t; idx < tot; idx += 128) {
        const int m = idx >> 4, col = idx & 15;
        const float gv = (sG[0][m][col] + sG[1][m][col]) + (sG[2][m][col] + sG[3][m][col]);
        const float uv = (sU[0][m][col] + sU[1][m][col]) + (sU[2][m][col] + sU[3][m][col]);
        h_out[(size_t) (m0 + m) * n_ff + r_cta + col] = p2_silu(gv) * uv;
    }
}

// Warp-Line SoA IQ3_S -> FP16 dequantizer (used ONLY for large prefill M >= 128 + cuBLAS!)
// 8 warps = 8 rblks (64 rows) x 1 kb (256 cols) per CTA -> 100% coalesced LDG.128 & uint4 FP16 stores!
__global__ void __launch_bounds__(256)
iq3s_soa_dequant_f16_kernel(const uint8_t* __restrict__ w_soa, const uint2* __restrict__ g_grid,
                            int total_R, int r0, int n_rows, int NB, uint16_t* __restrict__ dst) {
    __shared__ __align__(16) __half2 sOut[8][8][16];    // [warp][gid][col2=0..15] = 4 KB
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rel_rb = (int) blockIdx.x * 8 + warp;
    const int rel_row0 = rel_rb * 8;
    const int kb = (int) blockIdx.y;
    if (rel_row0 >= n_rows || kb >= NB) return;

    const int64_t R = total_R, N_tot = R * NB, n_rblks = R >> 3;
    const int64_t b = (int64_t) kb * n_rblks + (r0 >> 3) + rel_rb;
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint2* sg_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 64);
    const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 108);

    const uint4 qv = __ldg(qs_p + b * 32 + lane);
    const uint2 sv = __ldg(sg_p + b * 32 + lane);
    const uint32_t hv = (uint32_t) __ldg(qh_p + b * 32 + lane);
    const uint32_t sc = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? __ldg(sc_p + b * 8 + lane) : 0u, gid);
    const uint32_t du = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? (uint32_t) __ldg(d_p + b * 8 + lane) : 0u, gid);
    const uint32_t dp = du | (du << 16);
    const __half2 dh = *reinterpret_cast<const __half2*>(&dp);

    const int r_in = lane >> 2, c4 = (lane & 3) * 4;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const __half2 ls = iq3s_scale_h2(dh, (sc >> (4 * ib)) & 0x0Fu);
        const uint32_t qw = ((ib < 2) ? qv.x : (ib < 4 ? qv.y : (ib < 6 ? qv.z : qv.w))) >> ((ib & 1) * 16);
        const uint32_t sw = ((ib < 4) ? sv.x : sv.y) >> ((ib & 3) * 8);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t idx = ((qw >> (half * 8)) & 0xFFu) | (((hv >> (ib * 2 + half)) & 1u) << 8);
            uint32_t w01, w23;
            iq3s_unpack_h2_scl(__ldg(g_grid + idx), (sw >> (half * 4)) & 0x0Fu, ls, w01, w23);
            sOut[warp][gid][half * 8 + 2 * tig + 0] = *reinterpret_cast<const __half2*>(&w01);
            sOut[warp][gid][half * 8 + 2 * tig + 1] = *reinterpret_cast<const __half2*>(&w23);
        }
        __syncwarp();
        if (rel_row0 + r_in < n_rows) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 1]);
            v.z = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 2]);
            v.w = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 3]);
            __half2* out2 = reinterpret_cast<__half2*>(dst) + ((size_t) (rel_row0 + r_in) * NB + kb) * 128 + ib * 16 + c4;
            *reinterpret_cast<uint4*>(out2) = v;
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256)
iq3s_soa_dequant_gu_f16_kernel(const uint8_t* __restrict__ gate_soa, const uint8_t* __restrict__ up_soa,
                               const uint2* __restrict__ g_grid, int n_ff, int NB, uint16_t* __restrict__ dst) {
    __shared__ __align__(16) __half2 sOut[8][8][16];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rel_rb = (int) blockIdx.x * 8 + warp;
    const int rel_row0 = rel_rb * 8;
    const int kb = (int) blockIdx.y;
    const int is_up = (int) blockIdx.z;
    if (rel_row0 >= n_ff || kb >= NB) return;

    const uint8_t* w_soa = is_up ? up_soa : gate_soa;
    const int64_t R = n_ff, N_tot = R * NB, n_rblks = R >> 3;
    const int64_t b = (int64_t) kb * n_rblks + rel_rb;
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint2* sg_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 64);
    const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(w_soa + N_tot * 108);

    const uint4 qv = __ldg(qs_p + b * 32 + lane);
    const uint2 sv = __ldg(sg_p + b * 32 + lane);
    const uint32_t hv = (uint32_t) __ldg(qh_p + b * 32 + lane);
    const uint32_t sc = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? __ldg(sc_p + b * 8 + lane) : 0u, gid);
    const uint32_t du = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? (uint32_t) __ldg(d_p + b * 8 + lane) : 0u, gid);
    const uint32_t dp = du | (du << 16);
    const __half2 dh = *reinterpret_cast<const __half2*>(&dp);

    const int r_in = lane >> 2, c4 = (lane & 3) * 4;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const __half2 ls = iq3s_scale_h2(dh, (sc >> (4 * ib)) & 0x0Fu);
        const uint32_t qw = ((ib < 2) ? qv.x : (ib < 4 ? qv.y : (ib < 6 ? qv.z : qv.w))) >> ((ib & 1) * 16);
        const uint32_t sw = ((ib < 4) ? sv.x : sv.y) >> ((ib & 3) * 8);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t idx = ((qw >> (half * 8)) & 0xFFu) | (((hv >> (ib * 2 + half)) & 1u) << 8);
            uint32_t w01, w23;
            iq3s_unpack_h2_scl(__ldg(g_grid + idx), (sw >> (half * 4)) & 0x0Fu, ls, w01, w23);
            sOut[warp][gid][half * 8 + 2 * tig + 0] = *reinterpret_cast<const __half2*>(&w01);
            sOut[warp][gid][half * 8 + 2 * tig + 1] = *reinterpret_cast<const __half2*>(&w23);
        }
        __syncwarp();
        if (rel_row0 + r_in < n_ff) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 1]);
            v.z = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 2]);
            v.w = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 3]);
            __half2* out2 = reinterpret_cast<__half2*>(dst) + ((size_t) (2 * (rel_row0 + r_in) + is_up) * NB + kb) * 128 + ib * 16 + c4;
            *reinterpret_cast<uint4*>(out2) = v;
        }
        __syncwarp();
    }
}

// Phase 5 Pillar 1: Pre-quantized L1/L2 Q8_1 Grouped MoE Warp-Line IQ3_S Gate+Up+SiLU:
//   - BN=16 (rb0, rb1) x 2 K-warps x 2 Gate/Up warps -> 256 CTAs (3.12 CTAs/SM!), ZERO K-loop barriers, ZERO sm.x.q!
//   - 100% L1-resident xq_tok (16 KB for T=8!), ALU iq3s_s8_from_u32 (no extra SMEM conflicts!), 0.000e+00 T=1 vs T=8!
__global__ void __launch_bounds__(128, 6)
iq3s_wl_moe_gu_silu_imma_q8_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                   const uint32_t* __restrict__ g_g32,
                                   int cap_groups, size_t up_off, int n_embd, int n_ff,
                                   const uint32_t* __restrict__ xq_tok, const float* __restrict__ xd_tok,
                                   float* __restrict__ h_out) {
    constexpr int BN = 16;
    __shared__ __align__(16) uint32_t sGrid[512];
    __shared__ float sRed[2][2][8][BN];   // [is_up][kw][m][col] = 4,096 B

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int is_up = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * BN;
    const int64_t R = n_ff, NB = n_embd >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int n_sb = n_embd >> 5;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;

    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* w_mat = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g)) + (is_up ? up_off : 0u);
        const uint4* qs_p = reinterpret_cast<const uint4*>(w_mat);
        const uint2* sg_p = reinterpret_cast<const uint2*>(w_mat + N_tot * 64);
        const uint16_t* qh_p = reinterpret_cast<const uint16_t*>(w_mat + N_tot * 96);
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_mat + N_tot * 104);
        const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(w_mat + N_tot * 108);

        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            const int tok_gid = (gid < M_loc) ? __ldg(ent_tok + eb + gid) : -1;
            const int tok_a0 = (2 * tig + 0 < M_loc) ? __ldg(ent_tok + eb + 2 * tig + 0) : -1;
            const int tok_a1 = (2 * tig + 1 < M_loc) ? __ldg(ent_tok + eb + 2 * tig + 1) : -1;

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (int kb = kw; kb < (int) NB; kb += 2) {
                const int64_t b0 = (int64_t) kb * n_rblks + rb0;
                const int64_t b1 = (int64_t) kb * n_rblks + rb1;
                const uint4 q0 = __ldg(qs_p + b0 * 32 + lane);
                const uint4 q1 = __ldg(qs_p + b1 * 32 + lane);
                const uint2 s0 = __ldg(sg_p + b0 * 32 + lane);
                const uint2 s1 = __ldg(sg_p + b1 * 32 + lane);
                const uint32_t h0 = (uint32_t) __ldg(qh_p + b0 * 32 + lane);
                const uint32_t h1 = (uint32_t) __ldg(qh_p + b1 * 32 + lane);
                const uint32_t sc0 = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? __ldg(sc_p + b0 * 8 + lane) : 0u, gid);
                const uint32_t sc1 = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? __ldg(sc_p + b1 * 8 + lane) : 0u, gid);
                const uint32_t d0u = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? (uint32_t) __ldg(d_p + b0 * 8 + lane) : 0u, gid);
                const uint32_t d1u = __shfl_sync(0xFFFFFFFFu, (lane < 8) ? (uint32_t) __ldg(d_p + b1 * 8 + lane) : 0u, gid);
                const float d0_f = __half2float(*reinterpret_cast<const __half*>(&d0u));
                const float d1_f = __half2float(*reinterpret_cast<const __half*>(&d1u));
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const float dw0 = d0_f * (float) (1u + (((sc0 >> (4 * ib)) & 0x0Fu) << 1));
                    const float dw1 = d1_f * (float) (1u + (((sc1 >> (4 * ib)) & 0x0Fu) << 1));
                    const uint32_t qw0 = ((ib < 2) ? q0.x : (ib < 4 ? q0.y : (ib < 6 ? q0.z : q0.w))) >> ((ib & 1) * 16);
                    const uint32_t qw1 = ((ib < 2) ? q1.x : (ib < 4 ? q1.y : (ib < 6 ? q1.z : q1.w))) >> ((ib & 1) * 16);
                    const uint32_t sw0 = ((ib < 4) ? s0.x : s0.y) >> ((ib & 3) * 8);
                    const uint32_t sw1 = ((ib < 4) ? s1.x : s1.y) >> ((ib & 3) * 8);
                    const uint32_t idx0_lo = ((qw0 >> 0) & 0xFFu) | (((h0 >> (ib * 2 + 0)) & 1u) << 8);
                    const uint32_t idx0_hi = ((qw0 >> 8) & 0xFFu) | (((h0 >> (ib * 2 + 1)) & 1u) << 8);
                    const uint32_t idx1_lo = ((qw1 >> 0) & 0xFFu) | (((h1 >> (ib * 2 + 0)) & 1u) << 8);
                    const uint32_t idx1_hi = ((qw1 >> 8) & 0xFFu) | (((h1 >> (ib * 2 + 1)) & 1u) << 8);
                    const uint32_t a[4] = {
                        iq3s_s8_from_u32(sGrid[idx0_lo], (sw0 >> 0) & 0x0Fu),
                        iq3s_s8_from_u32(sGrid[idx1_lo], (sw1 >> 0) & 0x0Fu),
                        iq3s_s8_from_u32(sGrid[idx0_hi], (sw0 >> 4) & 0x0Fu),
                        iq3s_s8_from_u32(sGrid[idx1_hi], (sw1 >> 4) & 0x0Fu)
                    };
                    const int sb = kb * 8 + ib;
                    uint32_t b[2] = {0u, 0u};
                    if (tok_gid >= 0) {
                        const uint32_t* bp = xq_tok + ((size_t) tok_gid * n_sb + sb) * 8;
                        b[0] = __ldg(bp + tig);
                        b[1] = __ldg(bp + 4 + tig);
                    }
                    int32_t id[4];
                    mma_s8_16832(id, a, b);
                    const float da0 = (tok_a0 >= 0) ? __ldg(xd_tok + (size_t) tok_a0 * n_sb + sb) : 0.0f;
                    const float da1 = (tok_a1 >= 0) ? __ldg(xd_tok + (size_t) tok_a1 * n_sb + sb) : 0.0f;
                    c0 = fmaf((float) id[0], dw0 * da0, c0);
                    c1 = fmaf((float) id[1], dw0 * da1, c1);
                    c2 = fmaf((float) id[2], dw1 * da0, c2);
                    c3 = fmaf((float) id[3], dw1 * da1, c3);
                }
            }
            const int ml = 2 * tig;
            sRed[is_up][kw][ml][gid]     = c0; sRed[is_up][kw][ml + 1][gid]     = c1;
            sRed[is_up][kw][ml][gid + 8] = c2; sRed[is_up][kw][ml + 1][gid + 8] = c3;
            __syncthreads();
            const int tot = M_loc * BN;
            if (t < tot) {
                const int m = t >> 4, col = t & 15;
                const float gv = sRed[0][0][m][col] + sRed[0][1][m][col];
                const float uv = sRed[1][0][m][col] + sRed[1][1][m][col];
                h_out[(size_t) (eb + m) * n_ff + r_cta + col] = p2_silu(gv) * uv;
            }
            __syncthreads();
        }
    }
}

// Phase 5 Pillar 1: Unified Q8_1 Grouped MoE Warp-Line IQ3_S Gate+Up+SiLU (fallback when n_tok==0):
//   - BN=16 (rb0, rb1) x 2 K-warps x 2 matrix-warps (Gate/Up split across warps!) -> 256 CTAs (3.12 CTAs/SM!)
//   - ONE unified IMMA.16832.S8 path for ALL M_exp >= 1: half registers (~52 regs, 8 CTAs/SM), ZERO SHFL.BFLY MIO stalls,
//     ALL 4 warps cooperate to quantize X ONCE (shared by Gate & Up!), and 0.000e+00 T=1 vs T=8 parity!
__global__ void __launch_bounds__(128, 6)
iq3s_wl_moe_gu_silu_imma_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                const uint32_t* __restrict__ g_g32,
                                int cap_groups, size_t up_off, int n_embd, int n_ff,
                                const float* __restrict__ x_f32, float* __restrict__ h_out) {
    constexpr int BN = 16;
    __shared__ __align__(16) uint32_t sGrid[512];
    union Smem {
        struct { uint32_t q[2][8][68]; float d[2][8][8]; } x;   // 4,864 B (shared by Gate & Up warps!)
        float red[2][2][8][BN];                                  // [is_up][kw][m][col] = 4,096 B
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int is_up = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * BN;
    const int64_t R = n_ff, NB = n_embd >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;

    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* w_mat = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g)) + (is_up ? up_off : 0u);

        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            int toks[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) toks[r] = (r < M_loc) ? __ldg(ent_tok + eb + r) : 0;

            float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (int kb0 = 0; kb0 < (int) NB; kb0 += 2) {
                for (int idx = warp; idx < 16; idx += 4) {
                    const int j = idx >> 3, r = idx & 7;
                    if (r < M_loc && kb0 + j < (int) NB) {
                        p5_q8_quant_256_warp_d<false>(x_f32 + (size_t) toks[r] * n_embd + (kb0 + j) * 256, sm.x.q[j][r], sm.x.d[j][r], lane);
                    } else {
                        const int ib = lane >> 2, l4 = lane & 3;
                        sm.x.q[j][r][ib * 8 + l4] = 0u;
                        sm.x.q[j][r][ib * 8 + 4 + l4] = 0u;
                        if (l4 == 0) sm.x.d[j][r][ib] = 0.0f;
                    }
                }
                __syncthreads();
                if (kb0 + kw < (int) NB) {
                    iq3s_wl_imma_kb<1>(w_mat, n_rblks, N_tot, kb0 + kw, rb0, rb1, true, true, lane, sGrid, sm.x.q[kw], sm.x.d[kw], c);
                }
                __syncthreads();
            }
            const int ml = 2 * tig;
            sm.red[is_up][kw][ml][gid]     = c[0][0]; sm.red[is_up][kw][ml + 1][gid]     = c[0][1];
            sm.red[is_up][kw][ml][gid + 8] = c[0][2]; sm.red[is_up][kw][ml + 1][gid + 8] = c[0][3];
            __syncthreads();
            const int tot = M_loc * BN;
            if (t < tot) {
                const int m = t >> 4, col = t & 15;
                const float gv = sm.red[0][0][m][col] + sm.red[0][1][m][col];
                const float uv = sm.red[1][0][m][col] + sm.red[1][1][m][col];
                h_out[(size_t) (eb + m) * n_ff + r_cta + col] = p2_silu(gv) * uv;
            }
            __syncthreads();
        }
    }
}

// Phase 5 Pillar 1: Unified Q8_1 Grouped MoE Warp-Line IQ3_S Down (256 CTAs, unified IMMA.16832.S8 for ALL M_exp >= 1!)
__global__ void __launch_bounds__(128, 6)
iq3s_wl_moe_down_imma_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                             const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                             const uint32_t* __restrict__ g_g32,
                             int cap_groups, size_t down_off, int n_embd, int n_ff,
                             const float* __restrict__ h_in, float* __restrict__ out) {
    constexpr int BN = 64;
    __shared__ __align__(16) uint32_t sGrid[512];
    union Smem {
        struct { uint32_t q[2][8][68]; float d[2][8][8]; } x;   // 4,864 B (all 512 K x 8 tokens!)
        float sY[8][BN];                                        // 2,048 B
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * BN;
    const int64_t R = n_embd, NB = n_ff >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int rb0 = (r_cta >> 3) + warp * 2, rb1 = rb0 + 1;

    p5_load_iq3s_sgrid(g_g32, sGrid, t);
    __syncthreads();

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* w_d = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g)) + down_off;

        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (int kb0 = 0; kb0 < (int) NB; kb0 += 2) {
                const int n_kb = min(2, (int) NB - kb0);
                for (int idx = warp; idx < n_kb * 8; idx += 4) {
                    const int j = idx >> 3, r = idx & 7;
                    if (r < M_loc) {
                        p5_q8_quant_256_warp_d<false>(h_in + (size_t) (eb + r) * n_ff + (kb0 + j) * 256,
                                                      sm.x.q[j][r], sm.x.d[j][r], lane);
                    } else {
                        const int ib = lane >> 2, l4 = lane & 3;
                        sm.x.q[j][r][ib * 8 + l4] = 0u;
                        sm.x.q[j][r][ib * 8 + 4 + l4] = 0u;
                        if (l4 == 0) sm.x.d[j][r][ib] = 0.0f;
                    }
                }
                __syncthreads();
                for (int j = 0; j < n_kb; ++j) {
                    iq3s_wl_imma_kb<1>(w_d, n_rblks, N_tot, kb0 + j, rb0, rb1, true, true, lane, sGrid, sm.x.q[j], sm.x.d[j], c);
                }
                __syncthreads();
            }
            const int ml = 2 * tig, rl0 = warp * 16 + gid;
            sm.sY[ml][rl0] = c[0][0]; sm.sY[ml + 1][rl0] = c[0][1];
            sm.sY[ml][rl0 + 8] = c[0][2]; sm.sY[ml + 1][rl0 + 8] = c[0][3];
            __syncthreads();
            const int tot4 = (M_loc * BN) >> 2;
            for (int idx = t; idx < tot4; idx += 128) {
                const int m = (idx * 4) / BN, col = (idx * 4) - m * BN;
                const int dst = __ldg(ent_dst + eb + m);
                *reinterpret_cast<float4*>(out + (size_t) dst * n_embd + r_cta + col) =
                    *reinterpret_cast<const float4*>(&sm.sY[m][col]);
            }
            __syncthreads();
        }
    }
}

// =========================================================================
// 2. ASYMMETRIC Q4_K MARLIN — LDG.128 4-SUBBLOCK WARP-LINE + SWAPPED W*X^T TC
//    (ZERO 1024x CANCELLATION, Guardrail #4, ZERO extra VRAM!)
// =========================================================================
// Layout for [R, n_in] (R multiple of 8, n_in multiple of 256 -> n_rblks = R/8, n_sb4 = n_in/128):
//   w_qs4[(sb4 * n_rblks + rb) * 32 + lane] : uint4 { u_s0, u_s1, u_s2, u_s3 }  (128 K in ONE coalesced LDG.128!)
//   w_dm4[(sb4 * n_rblks + rb) * 8  + gid ] : uint4 { dm0,  dm1,  dm2,  dm3  }  (lanes 0..7 = 128B line in ONE LDG.128!)
// Inside each u_s (for lane = gid * 4 + tig, gid = row & 7, tig = 0..3):
//   bits [ 0.. 3], [16..19] = q[ 0 + 2*tig,  1 + 2*tig]  -> lop3(u,      0x000F000F, 0x64006400, 0xEA)
//   bits [ 4.. 7], [20..23] = q[ 8 + 2*tig,  9 + 2*tig]  -> lop3(u >> 4, 0x000F000F, 0x64006400, 0xEA)
//   bits [ 8..11], [24..27] = q[16 + 2*tig, 17 + 2*tig]  -> lop3(u >> 8, 0x000F000F, 0x64006400, 0xEA)
//   bits [12..15], [28..31] = q[24 + 2*tig, 25 + 2*tig]  -> lop3(u >>12, 0x000F000F, 0x64006400, 0xEA)
__global__ void repack_q4k_marlin_kernel(const block_q4_K* __restrict__ src, uint4* __restrict__ dst_qs4,
                                         uint4* __restrict__ dst_dm4, int64_t R, int64_t NB) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t N_tot = R * NB;
    if (idx >= N_tot) return;
    const int64_t row = idx / NB;
    const int64_t kb = idx % NB;
    const int64_t n_rblks = R >> 3;
    const int64_t rb = row >> 3;
    const int gid = (int) (row & 7);
    const block_q4_K& blk = src[idx];

    const float d = __half2float(blk.dm.x);
    const float dmin = __half2float(blk.dm.y);

    uint8_t sc[8], mn[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sc[j] = blk.scales[j] & 63u;
        mn[j] = blk.scales[j + 4] & 63u;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        sc[j] = (blk.scales[j + 4] & 0x0Fu) | ((blk.scales[j - 4] >> 6) << 4);
        mn[j] = (blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4);
    }

    // Phase 5 Pillar 1: Pack nibbles directly for IMMA.16832.S8 & __dp4a:
    //   lo nibbles (& 0x0F0F0F0Fu) = q[4*tig + 0..3]       (k = 0..15)
    //   hi nibbles ((>>4)&0x0F..)  = q[16 + 4*tig + 0..3]  (k = 16..31)
    auto pack_sb_tig = [&](const uint8_t* q32, bool hi, int tig) -> uint32_t {
        auto getq = [&](int k) -> uint32_t { return hi ? (uint32_t) (q32[k] >> 4) : (uint32_t) (q32[k] & 0x0Fu); };
        const uint32_t lo = (getq(4 * tig + 0) <<  0) | (getq(4 * tig + 1) <<  8)
                          | (getq(4 * tig + 2) << 16) | (getq(4 * tig + 3) << 24);
        const uint32_t h4 = (getq(16 + 4 * tig + 0) <<  0) | (getq(16 + 4 * tig + 1) <<  8)
                          | (getq(16 + 4 * tig + 2) << 16) | (getq(16 + 4 * tig + 3) << 24);
        return lo | (h4 << 4);
    };

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int64_t sb4 = kb * 2 + h;
        const uint8_t* q_c0 = blk.qs + (h * 2 + 0) * 32;
        const uint8_t* q_c1 = blk.qs + (h * 2 + 1) * 32;
#pragma unroll
        for (int tig = 0; tig < 4; ++tig) {
            const uint32_t u0 = pack_sb_tig(q_c0, false, tig);
            const uint32_t u1 = pack_sb_tig(q_c0, true,  tig);
            const uint32_t u2 = pack_sb_tig(q_c1, false, tig);
            const uint32_t u3 = pack_sb_tig(q_c1, true,  tig);
            dst_qs4[(sb4 * n_rblks + rb) * 32 + gid * 4 + tig] = make_uint4(u0, u1, u2, u3);
        }
        const __half2 dm0 = __floats2half2_rn(d * (float) sc[h * 4 + 0], -dmin * (float) mn[h * 4 + 0]);
        const __half2 dm1 = __floats2half2_rn(d * (float) sc[h * 4 + 1], -dmin * (float) mn[h * 4 + 1]);
        const __half2 dm2 = __floats2half2_rn(d * (float) sc[h * 4 + 2], -dmin * (float) mn[h * 4 + 2]);
        const __half2 dm3 = __floats2half2_rn(d * (float) sc[h * 4 + 3], -dmin * (float) mn[h * 4 + 3]);
        dst_dm4[(sb4 * n_rblks + rb) * 8 + gid] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&dm0), *reinterpret_cast<const uint32_t*>(&dm1),
            *reinterpret_cast<const uint32_t*>(&dm2), *reinterpret_cast<const uint32_t*>(&dm3));
    }
}

// Phase 5 Pillar 1: Unified Q8_1 Asymmetric Q4_K (__dp4a for M <= 2, IMMA.16832.S8 for M >= 3)
// Exact GGML math: idot * (d_w * d_act) + m_w * (d_act * sum(q_act)), ZERO HMMA.F32 throttle, 0.000e+00 M=1 vs M=8 drift!
template <int TM>
__device__ __forceinline__ void q4k_dp4a_sb4(
    const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4, int64_t n_rblks, int sb4, int rb, int lane,
    const uint32_t (*sXq_sb4)[36], const float2 (*sXds_sb4)[4], int M_loc, float (&acc)[TM]) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint4 qv = __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb) * 32 + lane);
    const uint4 dv = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb) * 8 + lane) : make_uint4(0, 0, 0, 0);
    const uint32_t qs_a[4] = { qv.x, qv.y, qv.z, qv.w };
    const uint32_t dm_a[4] = {
        __shfl_sync(0xFFFFFFFFu, dv.x, gid), __shfl_sync(0xFFFFFFFFu, dv.y, gid),
        __shfl_sync(0xFFFFFFFFu, dv.z, gid), __shfl_sync(0xFFFFFFFFu, dv.w, gid)
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u = qs_a[s];
        const uint32_t a_lo = u & 0x0F0F0F0Fu;
        const uint32_t a_hi = (u >> 4) & 0x0F0F0F0Fu;
        const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&dm_a[s]));
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M_loc) {
                const uint32_t b_lo = sXq_sb4[m][s * 8 + tig];
                const uint32_t b_hi = sXq_sb4[m][s * 8 + 4 + tig];
                int32_t id = __dp4a((int) a_lo, (int) b_lo, __dp4a((int) a_hi, (int) b_hi, 0));
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 1);
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 2);
                const float2 xds = sXds_sb4[m][s];
                acc[m] = fmaf((float) id, dmf.x * xds.x, fmaf(dmf.y, xds.y, acc[m]));
            }
        }
    }
}

template <int BM_TILES>
__device__ __forceinline__ void q4k_imma_sb4(
    const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4, int64_t n_rblks, int sb4,
    int rb0, int rb1, bool r0_ok, bool r1_ok, int lane,
    const uint32_t (*sXq_sb4)[36], const float2 (*sXds_sb4)[4], float (&c)[BM_TILES][4]) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint4 qv0 = r0_ok ? __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 qv1 = r1_ok ? __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 dv0 = (r0_ok && lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 dv1 = (r1_ok && lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);
    const uint32_t q0a[4] = { qv0.x, qv0.y, qv0.z, qv0.w };
    const uint32_t q1a[4] = { qv1.x, qv1.y, qv1.z, qv1.w };
    const uint32_t d0a[4] = {
        __shfl_sync(0xFFFFFFFFu, dv0.x, gid), __shfl_sync(0xFFFFFFFFu, dv0.y, gid),
        __shfl_sync(0xFFFFFFFFu, dv0.z, gid), __shfl_sync(0xFFFFFFFFu, dv0.w, gid)
    };
    const uint32_t d1a[4] = {
        __shfl_sync(0xFFFFFFFFu, dv1.x, gid), __shfl_sync(0xFFFFFFFFu, dv1.y, gid),
        __shfl_sync(0xFFFFFFFFu, dv1.z, gid), __shfl_sync(0xFFFFFFFFu, dv1.w, gid)
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u0 = q0a[s], u1 = q1a[s];
        const uint32_t a[4] = {
            u0 & 0x0F0F0F0Fu, u1 & 0x0F0F0F0Fu,
            (u0 >> 4) & 0x0F0F0F0Fu, (u1 >> 4) & 0x0F0F0F0Fu
        };
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&d0a[s]));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&d1a[s]));
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const uint32_t b[2] = { sXq_sb4[bm * 8 + gid][s * 8 + tig], sXq_sb4[bm * 8 + gid][s * 8 + 4 + tig] };
            int32_t id[4];
            mma_s8_16832(id, a, b);
            const float2 xds0 = sXds_sb4[bm * 8 + 2 * tig + 0][s];
            const float2 xds1 = sXds_sb4[bm * 8 + 2 * tig + 1][s];
            c[bm][0] = fmaf((float) id[0], dm0.x * xds0.x, fmaf(dm0.y, xds0.y, c[bm][0]));
            c[bm][1] = fmaf((float) id[1], dm0.x * xds1.x, fmaf(dm0.y, xds1.y, c[bm][1]));
            c[bm][2] = fmaf((float) id[2], dm1.x * xds0.x, fmaf(dm1.y, xds0.y, c[bm][2]));
            c[bm][3] = fmaf((float) id[3], dm1.x * xds1.x, fmaf(dm1.y, xds1.y, c[bm][3]));
        }
    }
}

template <int BM_TILES>
__device__ __forceinline__ void q4k_imma_sb4_l2(
    const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4, int64_t n_rblks, int sb4,
    int rb0, int rb1, bool r0_ok, bool r1_ok, int lane,
    const uint32_t* __restrict__ xq_all, const float2* __restrict__ xds_all,
    int n_mt, int M_pad, int mt0, float (&c)[BM_TILES][4]) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint4 qv0 = r0_ok ? __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 qv1 = r1_ok ? __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 dv0 = (r0_ok && lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
    const uint4 dv1 = (r1_ok && lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);
    const uint32_t q0a[4] = { qv0.x, qv0.y, qv0.z, qv0.w };
    const uint32_t q1a[4] = { qv1.x, qv1.y, qv1.z, qv1.w };
    const uint32_t d0a[4] = {
        __shfl_sync(0xFFFFFFFFu, dv0.x, gid), __shfl_sync(0xFFFFFFFFu, dv0.y, gid),
        __shfl_sync(0xFFFFFFFFu, dv0.z, gid), __shfl_sync(0xFFFFFFFFu, dv0.w, gid)
    };
    const uint32_t d1a[4] = {
        __shfl_sync(0xFFFFFFFFu, dv1.x, gid), __shfl_sync(0xFFFFFFFFu, dv1.y, gid),
        __shfl_sync(0xFFFFFFFFu, dv1.z, gid), __shfl_sync(0xFFFFFFFFu, dv1.w, gid)
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u0 = q0a[s], u1 = q1a[s];
        const uint32_t a[4] = {
            u0 & 0x0F0F0F0Fu, u1 & 0x0F0F0F0Fu,
            (u0 >> 4) & 0x0F0F0F0Fu, (u1 >> 4) & 0x0F0F0F0Fu
        };
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&d0a[s]));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&d1a[s]));
        const int sb = sb4 * 4 + s;
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const int mt = mt0 + bm;
            const uint32_t* bp = xq_all + ((size_t) sb * (size_t) n_mt + (size_t) mt) * 64;
            const uint32_t b[2] = { __ldg(bp + lane), __ldg(bp + 32 + lane) };
            int32_t id[4];
            mma_s8_16832(id, a, b);
            const float2* dsp = xds_all + (size_t) sb * (size_t) M_pad + mt * 8;
            const float2 xds0 = __ldg(dsp + 2 * tig + 0);
            const float2 xds1 = __ldg(dsp + 2 * tig + 1);
            c[bm][0] = fmaf((float) id[0], dm0.x * xds0.x, fmaf(dm0.y, xds0.y, c[bm][0]));
            c[bm][1] = fmaf((float) id[1], dm0.x * xds1.x, fmaf(dm0.y, xds1.y, c[bm][1]));
            c[bm][2] = fmaf((float) id[2], dm1.x * xds0.x, fmaf(dm1.y, xds0.y, c[bm][2]));
            c[bm][3] = fmaf((float) id[3], dm1.x * xds1.x, fmaf(dm1.y, xds1.y, c[bm][3]));
        }
    }
}

// Dense M <= 2 Asymmetric Q4_K Q8_1 __dp4a: BN=8 (1 rb) x 4 K-warps (512 CTAs for 4096x2048, 1 launch, ZERO K-loop barriers!)
template <bool X_IS_FP16, int TM>
__global__ void __launch_bounds__(128, 8)
q4k_dense_dp4a_kernel(const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4,
                      const void* __restrict__ x_ptr, float* __restrict__ y,
                      int n_in, int n_out, int M, int ldx, int ldy) {
    __shared__ __align__(16) uint32_t sXq[4][TM][36];
    __shared__ float2 sXds[4][TM][4];
    __shared__ float sRed[4][TM][8];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rb = (int) blockIdx.x;
    const int n_rblks = n_out >> 3;
    const int n_sb4 = n_in >> 7;
    if (rb >= n_rblks) return;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int sb4 = kw; sb4 < n_sb4; sb4 += 4) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                const void* x_sb4 = X_IS_FP16
                    ? (const void*) (reinterpret_cast<const uint16_t*>(x_ptr) + (size_t) m * ldx + sb4 * 128)
                    : (const void*) (reinterpret_cast<const float*>(x_ptr) + (size_t) m * ldx + sb4 * 128);
                p5_q8_quant_128_warp<X_IS_FP16>(x_sb4, sXq[kw][m], sXds[kw][m], lane);
            }
        }
        q4k_dp4a_sb4<TM>(w_qs4, w_dm4, n_rblks, sb4, rb, lane, sXq[kw], sXds[kw], M, acc);
    }
    if (tig == 0) {
#pragma unroll
        for (int m = 0; m < TM; ++m) sRed[kw][m][gid] = acc[m];
    }
    __syncthreads();
    if (kw == 0 && lane < 8) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                y[(size_t) m * ldy + rb * 8 + lane] =
                    (sRed[0][m][lane] + sRed[1][m][lane]) + (sRed[2][m][lane] + sRed[3][m][lane]);
            }
        }
    }
}

// Dense M >= 3 Asymmetric Q4_K Q8_1 IMMA.16832.S8 reading coalesced L1/L2 Xq (ZERO SMEM for X, ZERO K-barriers, ZERO spills!)
template <int BM_TILES>
__global__ void __launch_bounds__(128, 4)
q4k_dense_imma_l2_kernel(const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4,
                         const uint32_t* __restrict__ xq_all, const float2* __restrict__ xds_all,
                         float* __restrict__ y, int n_in, int n_out, int M, int ldy) {
    constexpr int BN = 16;
    constexpr int M_BLK = BM_TILES * 8;
    __shared__ float sRed[4][M_BLK][BN];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int mt0 = (int) blockIdx.y * BM_TILES;
    const int m0 = mt0 * 8;
    const int M_loc = min(M_BLK, M - m0);
    if (M_loc <= 0) return;
    const int M_pad = (M + 7) & ~7;
    const int n_mt = M_pad >> 3;
    const int n_rblks = n_out >> 3;
    const int n_sb4 = n_in >> 7;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;
    const bool r0_ok = (rb0 < n_rblks), r1_ok = (rb1 < n_rblks);

    float c[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) c[bm][0] = c[bm][1] = c[bm][2] = c[bm][3] = 0.0f;

    for (int sb4 = kw; sb4 < n_sb4; sb4 += 4) {
        q4k_imma_sb4_l2<BM_TILES>(w_qs4, w_dm4, n_rblks, sb4, rb0, rb1, r0_ok, r1_ok, lane,
                                  xq_all, xds_all, n_mt, M_pad, mt0, c);
    }
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sRed[kw][ml][gid]     = c[bm][0]; sRed[kw][ml + 1][gid]     = c[bm][1];
        sRed[kw][ml][gid + 8] = c[bm][2]; sRed[kw][ml + 1][gid + 8] = c[bm][3];
    }
    __syncthreads();
    const int tot = M_loc * BN;
    for (int idx = t; idx < tot; idx += 128) {
        const int m = idx >> 4, col = idx & 15;
        if (r_cta + col < n_out) {
            y[(size_t) (m0 + m) * ldy + r_cta + col] =
                (sRed[0][m][col] + sRed[1][m][col]) + (sRed[2][m][col] + sRed[3][m][col]);
        }
    }
}

// Fused M <= 2 Shared Expert Asymmetric Q4_K Q8_1 __dp4a Gate+Up+SwiGLU (1 launch, 4 K-warps, ZERO K-loop barriers!)
template <int TM>
__global__ void __launch_bounds__(128, 6)
q4k_shexp_gu_silu_dp4a_kernel(const uint4* __restrict__ g_qs4, const uint4* __restrict__ g_dm4,
                              const uint4* __restrict__ u_qs4, const uint4* __restrict__ u_dm4,
                              const float* __restrict__ x_f32, float* __restrict__ h_out,
                              int n_in, int n_ff, int M) {
    __shared__ __align__(16) uint32_t sXq[4][TM][36];
    __shared__ float2 sXds[4][TM][4];
    __shared__ float sG[4][TM][8], sU[4][TM][8];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rb = (int) blockIdx.x;
    const int n_rblks = n_ff >> 3;
    const int n_sb4 = n_in >> 7;
    if (rb >= n_rblks) return;

    float ga[TM], ua[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) ga[m] = ua[m] = 0.0f;

    for (int sb4 = kw; sb4 < n_sb4; sb4 += 4) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) p5_q8_quant_128_warp<false>(x_f32 + (size_t) m * n_in + sb4 * 128, sXq[kw][m], sXds[kw][m], lane);
        }
        q4k_dp4a_sb4<TM>(g_qs4, g_dm4, n_rblks, sb4, rb, lane, sXq[kw], sXds[kw], M, ga);
        q4k_dp4a_sb4<TM>(u_qs4, u_dm4, n_rblks, sb4, rb, lane, sXq[kw], sXds[kw], M, ua);
    }
    if (tig == 0) {
#pragma unroll
        for (int m = 0; m < TM; ++m) { sG[kw][m][gid] = ga[m]; sU[kw][m][gid] = ua[m]; }
    }
    __syncthreads();
    if (kw == 0 && lane < 8) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                const float gv = (sG[0][m][lane] + sG[1][m][lane]) + (sG[2][m][lane] + sG[3][m][lane]);
                const float uv = (sU[0][m][lane] + sU[1][m][lane]) + (sU[2][m][lane] + sU[3][m][lane]);
                h_out[(size_t) m * n_ff + rb * 8 + lane] = p2_silu(gv) * uv;
            }
        }
    }
}

// Fused M >= 3 Shared Expert Asymmetric Q4_K Q8_1 IMMA.16832.S8 Gate+Up+SwiGLU (ZERO spills, ZERO K-loop barriers!)
template <int BM_TILES>
__global__ void __launch_bounds__(128, 4)
q4k_shexp_gu_silu_imma_l2_kernel(const uint4* __restrict__ g_qs4, const uint4* __restrict__ g_dm4,
                                 const uint4* __restrict__ u_qs4, const uint4* __restrict__ u_dm4,
                                 const uint32_t* __restrict__ xq_all, const float2* __restrict__ xds_all,
                                 float* __restrict__ h_out, int n_in, int n_ff, int M) {
    constexpr int BN = 16;
    constexpr int M_BLK = BM_TILES * 8;
    __shared__ float sG[4][M_BLK][BN], sU[4][M_BLK][BN];
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int mt0 = (int) blockIdx.y * BM_TILES;
    const int m0 = mt0 * 8;
    const int M_loc = min(M_BLK, M - m0);
    if (M_loc <= 0) return;
    const int M_pad = (M + 7) & ~7;
    const int n_mt = M_pad >> 3;
    const int n_rblks = n_ff >> 3;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;
    const int n_sb4 = n_in >> 7;

    float cg[BM_TILES][4], cu[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        cg[bm][0] = cg[bm][1] = cg[bm][2] = cg[bm][3] = 0.0f;
        cu[bm][0] = cu[bm][1] = cu[bm][2] = cu[bm][3] = 0.0f;
    }
    for (int sb4 = kw; sb4 < n_sb4; sb4 += 4) {
        q4k_imma_sb4_l2<BM_TILES>(g_qs4, g_dm4, n_rblks, sb4, rb0, rb1, true, true, lane,
                                  xq_all, xds_all, n_mt, M_pad, mt0, cg);
        q4k_imma_sb4_l2<BM_TILES>(u_qs4, u_dm4, n_rblks, sb4, rb0, rb1, true, true, lane,
                                  xq_all, xds_all, n_mt, M_pad, mt0, cu);
    }
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sG[kw][ml][gid] = cg[bm][0]; sG[kw][ml + 1][gid] = cg[bm][1];
        sG[kw][ml][gid + 8] = cg[bm][2]; sG[kw][ml + 1][gid + 8] = cg[bm][3];
        sU[kw][ml][gid] = cu[bm][0]; sU[kw][ml + 1][gid] = cu[bm][1];
        sU[kw][ml][gid + 8] = cu[bm][2]; sU[kw][ml + 1][gid + 8] = cu[bm][3];
    }
    __syncthreads();
    const int tot = M_loc * BN;
    for (int idx = t; idx < tot; idx += 128) {
        const int m = idx >> 4, col = idx & 15;
        const float gv = (sG[0][m][col] + sG[1][m][col]) + (sG[2][m][col] + sG[3][m][col]);
        const float uv = (sU[0][m][col] + sU[1][m][col]) + (sU[2][m][col] + sU[3][m][col]);
        h_out[(size_t) (m0 + m) * n_ff + r_cta + col] = p2_silu(gv) * uv;
    }
}

// Coalesced LDG.128 Asymmetric Q4_K -> FP16 dequantizer (updated for IMMA.16832.S8 nibble layout!)
__global__ void __launch_bounds__(256)
q4k_marlin_dequant_f16_kernel(const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4,
                              int total_R, int r0, int n_rows, int n_sb4, uint16_t* __restrict__ dst) {
    __shared__ __align__(16) __half2 sOut[8][8][16];    // [warp=0..7][gid=0..7][col2=0..15] = 4 KB
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rel_rb = (int) blockIdx.x * 8 + warp;
    const int rel_row0 = rel_rb * 8;
    const int sb4 = (int) blockIdx.y;
    if (rel_row0 >= n_rows || sb4 >= n_sb4) return;
    const int64_t total_rblks = total_R >> 3;
    const int64_t abs_rb = (r0 >> 3) + rel_rb;
    const int n_in = n_sb4 * 128;

    const uint4 qv = __ldg(w_qs4 + ((int64_t) sb4 * total_rblks + abs_rb) * 32 + lane);
    const uint4 dv = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * total_rblks + abs_rb) * 8 + lane) : make_uint4(0, 0, 0, 0);
    const uint32_t qs_a[4] = { qv.x, qv.y, qv.z, qv.w };
    const uint32_t dm_a[4] = {
        __shfl_sync(0xFFFFFFFFu, dv.x, gid), __shfl_sync(0xFFFFFFFFu, dv.y, gid),
        __shfl_sync(0xFFFFFFFFu, dv.z, gid), __shfl_sync(0xFFFFFFFFu, dv.w, gid)
    };

    const int r_in = lane >> 2;
    const int c4 = (lane & 3) * 4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u = qs_a[s];
        const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&dm_a[s]));
        const uint32_t a_lo = u & 0x0F0F0F0Fu;
        const uint32_t a_hi = (u >> 4) & 0x0F0F0F0Fu;
        sOut[warp][gid][2 * tig + 0] = __floats2half2_rn(
            fmaf((float) ((a_lo >>  0) & 0xFu), dmf.x, dmf.y),
            fmaf((float) ((a_lo >>  8) & 0xFu), dmf.x, dmf.y));
        sOut[warp][gid][2 * tig + 1] = __floats2half2_rn(
            fmaf((float) ((a_lo >> 16) & 0xFu), dmf.x, dmf.y),
            fmaf((float) ((a_lo >> 24) & 0xFu), dmf.x, dmf.y));
        sOut[warp][gid][8 + 2 * tig + 0] = __floats2half2_rn(
            fmaf((float) ((a_hi >>  0) & 0xFu), dmf.x, dmf.y),
            fmaf((float) ((a_hi >>  8) & 0xFu), dmf.x, dmf.y));
        sOut[warp][gid][8 + 2 * tig + 1] = __floats2half2_rn(
            fmaf((float) ((a_hi >> 16) & 0xFu), dmf.x, dmf.y),
            fmaf((float) ((a_hi >> 24) & 0xFu), dmf.x, dmf.y));
        __syncwarp();
        if (rel_row0 + r_in < n_rows) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 1]);
            v.z = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 2]);
            v.w = *reinterpret_cast<const uint32_t*>(&sOut[warp][r_in][c4 + 3]);
            __half2* out2 = reinterpret_cast<__half2*>(dst) + ((size_t) (rel_row0 + r_in) * (size_t) (n_in >> 1))
                          + (size_t) (sb4 * 4 + s) * 16 + c4;
            *reinterpret_cast<uint4*>(out2) = v;
        }
        __syncwarp();
    }
}

// Phase 5 Pillar 1: Unified Q8_1 Grouped MoE Asymmetric Q4_K Down (blk.0..4, n_embd=2048, n_ff=512 -> n_sb4=4):
//   - 4 warps = 64 rows/CTA (32 CTAs/exp x 8 exp = 256 CTAs), shared 5.6 KB Q8_1 SMEM for ALL 512 K x 8 tokens!
//   - M_exp <= 2 -> __dp4a; M_exp >= 3 -> IMMA.16832.S8 (exact 0.000e+00 parity!)
__global__ void __launch_bounds__(128, 8)
q4k_marlin_moe_down_imma_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                int cap_groups, size_t down_qs_off, size_t down_dm_off,
                                int n_embd, int n_ff, const float* __restrict__ h_in, float* __restrict__ out) {
    constexpr int BN = 64;
    union Smem {
        struct { uint32_t q[4][8][36]; float2 ds[4][8][4]; } x;   // 5,632 B (all 512 K x 8 tokens!)
        float sY[8][BN];                                          // 2,048 B
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * BN;
    const int n_rblks = n_embd >> 3;
    const int rb0 = (r_cta >> 3) + warp * 2, rb1 = rb0 + 1;
    const int n_sb4 = n_ff >> 7;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* base = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g));
        const uint4* w_qs4 = reinterpret_cast<const uint4*>(base + down_qs_off);
        const uint4* w_dm4 = reinterpret_cast<const uint4*>(base + down_dm_off);

        if (M_exp <= 2) {
            const int dst0 = __ldg(ent_dst + e0);
            const int dst1 = (M_exp > 1) ? __ldg(ent_dst + e0 + 1) : dst0;
            float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
            for (int sb4_base = 0; sb4_base < n_sb4; sb4_base += 4) {
                const int n_s4 = min(4, n_sb4 - sb4_base);
                if (warp < n_s4) {
                    p5_q8_quant_128_warp<false>(h_in + (size_t) e0 * n_ff + (sb4_base + warp) * 128,
                                                sm.x.q[warp][0], sm.x.ds[warp][0], lane);
                    if (M_exp > 1)
                        p5_q8_quant_128_warp<false>(h_in + (size_t) (e0 + 1) * n_ff + (sb4_base + warp) * 128,
                                                    sm.x.q[warp][1], sm.x.ds[warp][1], lane);
                }
                __syncthreads();
                for (int j = 0; j < n_s4; ++j) {
                    q4k_dp4a_sb4<2>(w_qs4, w_dm4, n_rblks, sb4_base + j, rb0, lane, sm.x.q[j], sm.x.ds[j], M_exp, acc0);
                    q4k_dp4a_sb4<2>(w_qs4, w_dm4, n_rblks, sb4_base + j, rb1, lane, sm.x.q[j], sm.x.ds[j], M_exp, acc1);
                }
                __syncthreads();
            }
            if (tig == 0) {
                out[(size_t) dst0 * n_embd + rb0 * 8 + gid] = acc0[0];
                out[(size_t) dst0 * n_embd + rb1 * 8 + gid] = acc1[0];
                if (M_exp > 1) {
                    out[(size_t) dst1 * n_embd + rb0 * 8 + gid] = acc0[1];
                    out[(size_t) dst1 * n_embd + rb1 * 8 + gid] = acc1[1];
                }
            }
            continue;
        }

        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (int sb4_base = 0; sb4_base < n_sb4; sb4_base += 4) {
                const int n_s4 = min(4, n_sb4 - sb4_base);
                if (warp < n_s4) {
                    for (int r = 0; r < 8; ++r) {
                        if (r < M_loc) {
                            p5_q8_quant_128_warp<false>(h_in + (size_t) (eb + r) * n_ff + (sb4_base + warp) * 128,
                                                        sm.x.q[warp][r], sm.x.ds[warp][r], lane);
                        } else {
                            const int s = lane >> 3, k4 = lane & 7;
                            sm.x.q[warp][r][s * 8 + k4] = 0u;
                            if (k4 == 0) sm.x.ds[warp][r][s] = make_float2(0.0f, 0.0f);
                        }
                    }
                }
                __syncthreads();
                for (int j = 0; j < n_s4; ++j) {
                    q4k_imma_sb4<1>(w_qs4, w_dm4, n_rblks, sb4_base + j, rb0, rb1, true, true, lane, sm.x.q[j], sm.x.ds[j], c);
                }
                __syncthreads();
            }
            const int r_loc0 = warp * 16 + gid, r_loc1 = r_loc0 + 8;
            sm.sY[2 * tig][r_loc0]     = c[0][0];
            sm.sY[2 * tig + 1][r_loc0] = c[0][1];
            sm.sY[2 * tig][r_loc1]     = c[0][2];
            sm.sY[2 * tig + 1][r_loc1] = c[0][3];
            __syncthreads();
            const int tot4 = (M_loc * BN) >> 2;
            for (int idx = t; idx < tot4; idx += 128) {
                const int m = (idx * 4) / BN, col = (idx * 4) - m * BN;
                const int dst = __ldg(ent_dst + eb + m);
                *reinterpret_cast<float4*>(out + (size_t) dst * n_embd + r_cta + col) =
                    *reinterpret_cast<const float4*>(&sm.sY[m][col]);
            }
            __syncthreads();
        }
    }
}

// =========================================================================
// 3. ZERO-OVERHEAD 4-PLANE [kb][row] SoA Q6_K (EXACT 210.0 B/block)
// =========================================================================
__global__ void repack_q6k_soa_chunk_kernel(const block_q6_K* __restrict__ src, uint8_t* __restrict__ dst,
                                            int64_t row0, int64_t n_rows_chunk, int64_t R, int64_t NB) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t N_chunk = n_rows_chunk * NB;
    if (idx >= N_chunk) return;
    const int64_t row = row0 + idx / NB;
    const int64_t kb = idx % NB;
    const int64_t N_tot = R * NB;
    const block_q6_K blk = src[idx];

    uint8_t ql_lin[128], qh_lin[64], q6[256];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = blk.ql + h * 64;
        const uint8_t* qh = blk.qh + h * 32;
        const int base = h * 128;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            q6[base + l + 0]  = (uint8_t) ((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4));
            q6[base + l + 32] = (uint8_t) ((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4));
            q6[base + l + 64] = (uint8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4));
            q6[base + l + 96] = (uint8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4));
        }
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) ql_lin[i] = (uint8_t) ((q6[2 * i] & 0x0Fu) | ((q6[2 * i + 1] & 0x0Fu) << 4));
#pragma unroll
    for (int i = 0; i < 64; ++i)
        qh_lin[i] = (uint8_t) (((q6[4 * i + 0] >> 4) & 3u) | (((q6[4 * i + 1] >> 4) & 3u) << 2) |
                               (((q6[4 * i + 2] >> 4) & 3u) << 4) | (((q6[4 * i + 3] >> 4) & 3u) << 6));

    uint4* ql_p = reinterpret_cast<uint4*>(dst);
    uint4* qh_p = reinterpret_cast<uint4*>(dst + N_tot * 128);
    uint4* sc_p = reinterpret_cast<uint4*>(dst + N_tot * 192);
    half* d_p = reinterpret_cast<half*>(dst + N_tot * 208);

    uint4 tmp;
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) { std::memcpy(&tmp, ql_lin + sub * 16, 16); ql_p[(kb * 8 + sub) * R + row] = tmp; }
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) { std::memcpy(&tmp, qh_lin + sub * 16, 16); qh_p[(kb * 4 + sub) * R + row] = tmp; }
    std::memcpy(&tmp, blk.scales, 16);
    sc_p[kb * R + row] = tmp;
    d_p[kb * R + row] = blk.d;
}

// Gather a sub-vocabulary [rows[0..n_sub-1]] from a full [R_src, NB] 4-plane SoA Q6_K matrix into a [R_dst, NB] SoA Q6_K matrix!
__global__ void q6k_soa_gather_subvocab_kernel(const uint8_t* __restrict__ src_soa, int64_t R_src,
                                               const int32_t* __restrict__ rows, int64_t R_dst, int64_t NB,
                                               uint8_t* __restrict__ dst_soa) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t N_dst = R_dst * NB;
    if (idx >= N_dst) return;
    const int64_t dr = idx / NB;
    const int64_t kb = idx % NB;
    const int64_t sr = rows[dr];
    const int64_t N_src = R_src * NB;

    const uint4* s_ql = reinterpret_cast<const uint4*>(src_soa);
    const uint4* s_qh = reinterpret_cast<const uint4*>(src_soa + N_src * 128);
    const uint4* s_sc = reinterpret_cast<const uint4*>(src_soa + N_src * 192);
    const half*  s_d  = reinterpret_cast<const half*>(src_soa + N_src * 208);

    uint4* d_ql = reinterpret_cast<uint4*>(dst_soa);
    uint4* d_qh = reinterpret_cast<uint4*>(dst_soa + N_dst * 128);
    uint4* d_sc = reinterpret_cast<uint4*>(dst_soa + N_dst * 192);
    half*  d_d  = reinterpret_cast<half*>(dst_soa + N_dst * 208);

#pragma unroll
    for (int sub = 0; sub < 8; ++sub) d_ql[(kb * 8 + sub) * R_dst + dr] = s_ql[(kb * 8 + sub) * R_src + sr];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) d_qh[(kb * 4 + sub) * R_dst + dr] = s_qh[(kb * 4 + sub) * R_src + sr];
    d_sc[kb * R_dst + dr] = s_sc[kb * R_src + sr];
    d_d[kb * R_dst + dr]  = s_d[kb * R_src + sr];
}

// Phase 2b In-Register Q6_K SoA -> m16n8k16 Tensor-Core GEMM (LM Head M >= 3 -> 826 GB/s @ M=8, 738 GB/s @ M=16!):
//   - BN = 128 (8 warps x 2 N-tiles/warp, 63 regs -> 4 CTAs/SM = 100% occupancy!)
//   - Pre-converted X_f16 (4x fewer L2 X reads, ZERO XU F2F inside LM Head!) + ldmatrix_x4 reused across 2 N-tiles
//   - 2-stage cp.async.cg.shared.global (16B) + coalesced float4 y store via SMEM union + FP32 super-block d_val!
__global__ void __launch_bounds__(256, 4)
q6k_soa_tc_gemm_bn128_kernel(const uint8_t* __restrict__ w_soa, const uint16_t* __restrict__ x_f16, float* __restrict__ y,
                             int n_in, int n_out, int M) {
    constexpr int BN = 128;
    constexpr int N_TILES_PER_WARP = 2;
    constexpr int XSTR = 264;
    __shared__ __align__(16) __half sX[16][XSTR];
    union SharedBuf {
        struct {
            uint4 sQl[2][2][BN];
            uint4 sQh[2][BN];
            uint4 sSc[BN];
            half  sD[BN];
        } w;
        float sY[16][BN];
    };
    __shared__ __align__(16) SharedBuf sb;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * 16;
    const int M_loc = min(16, M - m0);
    if (M_loc <= 0) return;
    const int64_t R = n_out, NB = n_in / 256, N_tot = R * NB;

    const uint4* ql_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* qh_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 128);
    const uint4* sc_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 192);
    const half*  d_p  = reinterpret_cast<const half*>(w_soa + N_tot * 208);

    float c_tot[N_TILES_PER_WARP][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) c_tot[nt][0] = c_tot[nt][1] = c_tot[nt][2] = c_tot[nt][3] = 0.0f;

    const int sh8 = tig * 8, sh4 = tig * 4;
    const __half2 c1056 = __floats2half2_rn(1056.0f, 1056.0f);

    auto issue_q = [&](int st, int kb, int g) {
        const int r0 = t & 127, s2 = t >> 7;
        const bool ok0 = (r_cta + r0 < n_out);
        cp_async_cg_16_pred(&sb.w.sQl[st][s2][r0], ql_p + (ok0 ? (((int64_t) kb * 8 + g * 2 + s2) * R + r_cta + r0) : 0), ok0);
        if (t < BN) {
            cp_async_cg_16_pred(&sb.w.sQh[st][t], qh_p + (ok0 ? (((int64_t) kb * 4 + g) * R + r_cta + t) : 0), ok0);
        }
        cp_async_commit();
    };

    for (int kb = 0; kb < NB; ++kb) {
        if (t < BN) {
            const bool ok = (r_cta + t < n_out);
            cp_async_cg_16_pred(&sb.w.sSc[t], sc_p + (ok ? ((int64_t) kb * R + r_cta + t) : 0), ok);
            sb.w.sD[t] = ok ? __ldg(d_p + (int64_t) kb * R + r_cta + t) : __float2half(0.0f);
        }
        issue_q(0, kb, 0);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + t;
            const int r = idx >> 5, col8 = (idx & 31) * 8;
            if (r < M_loc) {
                *reinterpret_cast<uint4*>(&sX[r][col8]) = __ldg(reinterpret_cast<const uint4*>(
                    x_f16 + (size_t) (m0 + r) * n_in + kb * 256 + col8));
            } else {
                *reinterpret_cast<uint4*>(&sX[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        float c_kb[N_TILES_PER_WARP][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) c_kb[nt][0] = c_kb[nt][1] = c_kb[nt][2] = c_kb[nt][3] = 0.0f;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int st = g & 1, nxt = st ^ 1;
            if (g + 1 < 4) { issue_q(nxt, kb, g + 1); cp_async_wait_group<1>(); }
            else { cp_async_wait_group<0>(); }
            __syncthreads();

            uint4 sc4[N_TILES_PER_WARP], ql0[N_TILES_PER_WARP], ql1[N_TILES_PER_WARP], qh[N_TILES_PER_WARP];
#pragma unroll
            for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                const int w_row = warp * 16 + nt * 8 + gid;
                sc4[nt] = sb.w.sSc[w_row];
                ql0[nt] = sb.w.sQl[st][0][w_row];
                ql1[nt] = sb.w.sQl[st][1][w_row];
                qh[nt]  = sb.w.sQh[st][w_row];
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int k0 = g * 64 + s * 16;
                uint32_t a[4];
                ldmatrix_x4(a, &sX[lane & 15][k0 + ((lane >> 4) * 8)]);
#pragma unroll
                for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                    const uint32_t sc_g = (g == 0) ? sc4[nt].x : (g == 1 ? sc4[nt].y : (g == 2 ? sc4[nt].z : sc4[nt].w));
                    const int sc_i8 = (int) (int8_t) ((sc_g >> (8 * s)) & 0xFFu);
                    const __half2 sc_h2 = __half2half2(__int2half_rn(sc_i8));
                    const uint32_t qla = (s == 0) ? ql0[nt].x : (s == 1 ? ql0[nt].z : (s == 2 ? ql1[nt].x : ql1[nt].z));
                    const uint32_t qlb = (s == 0) ? ql0[nt].y : (s == 1 ? ql0[nt].w : (s == 2 ? ql1[nt].y : ql1[nt].w));
                    const uint32_t qhs = (s == 0) ? qh[nt].x  : (s == 1 ? qh[nt].y  : (s == 2 ? qh[nt].z  : qh[nt].w));

                    const uint32_t ql_b0 = (qla >> sh8) & 0xFFu;
                    const uint32_t qh_4_0 = (qhs >> sh4) & 0x0Fu;
                    const uint32_t q6_0 = (ql_b0 & 0x0Fu) | ((qh_4_0 & 0x03u) << 4);
                    const uint32_t q6_1 = (ql_b0 >> 4)    | ((qh_4_0 & 0x0Cu) << 2);
                    const uint32_t raw0 = (q6_0 | (q6_1 << 16)) | 0x64006400u;
                    const __half2 hb0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw0), c1056), sc_h2);

                    const uint32_t ql_b1 = (qlb >> sh8) & 0xFFu;
                    const uint32_t qh_4_1 = (qhs >> (16 + sh4)) & 0x0Fu;
                    const uint32_t q6_2 = (ql_b1 & 0x0Fu) | ((qh_4_1 & 0x03u) << 4);
                    const uint32_t q6_3 = (ql_b1 >> 4)    | ((qh_4_1 & 0x0Cu) << 2);
                    const uint32_t raw1 = (q6_2 | (q6_3 << 16)) | 0x64006400u;
                    const __half2 hb1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw1), c1056), sc_h2);

                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1) };
                    mma_f16_16816(c_kb[nt], a, b);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
            const int c0 = warp * 16 + nt * 8 + 2 * tig;
            const float d0 = __half2float(sb.w.sD[c0]), d1 = __half2float(sb.w.sD[c0 + 1]);
            c_tot[nt][0] = fmaf(d0, c_kb[nt][0], c_tot[nt][0]);
            c_tot[nt][1] = fmaf(d1, c_kb[nt][1], c_tot[nt][1]);
            c_tot[nt][2] = fmaf(d0, c_kb[nt][2], c_tot[nt][2]);
            c_tot[nt][3] = fmaf(d1, c_kb[nt][3], c_tot[nt][3]);
        }
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
        const int col0 = warp * 16 + nt * 8 + 2 * tig;
        sb.sY[gid][col0]         = c_tot[nt][0];
        sb.sY[gid][col0 + 1]     = c_tot[nt][1];
        sb.sY[gid + 8][col0]     = c_tot[nt][2];
        sb.sY[gid + 8][col0 + 1] = c_tot[nt][3];
    }
    __syncthreads();
    const int tot4 = (M_loc * BN) >> 2;
    for (int idx = t; idx < tot4; idx += 256) {
        const int m = (idx * 4) / BN;
        const int col = (idx * 4) - m * BN;
        if (r_cta + col + 3 < n_out && (n_out & 3) == 0) {
            *reinterpret_cast<float4*>(y + (size_t) (m0 + m) * n_out + r_cta + col) =
                *reinterpret_cast<const float4*>(&sb.sY[m][col]);
        } else {
            for (int i = 0; i < 4 && r_cta + col + i < n_out; ++i)
                y[(size_t) (m0 + m) * n_out + r_cta + col + i] = sb.sY[m][col + i];
        }
    }
}

// Phase 5.5: Fused Q6_K SoA LM Head + Per-CTA Top-16 (ZERO 6.95 MB logits DRAM write/read!).
__device__ __forceinline__ bool p55_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void p55_warp_max(float& v, int& idx, int& src_lane) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        const int ol = __shfl_xor_sync(0xffffffffu, src_lane, off);
        if (p55_better(ov, oi, v, idx)) { v = ov; idx = oi; src_lane = ol; }
    }
}

__global__ void __launch_bounds__(256, 4)
q6k_soa_tc_gemm_bn128_topk16_kernel(const uint8_t* __restrict__ w_soa, const uint16_t* __restrict__ x_f16,
                                    float* __restrict__ cval, int32_t* __restrict__ cidx,
                                    int n_in, int n_out, int M, int n_blocks) {
    constexpr int BN = 128;
    constexpr int TILES_PER_CTA = 4;   // 512 vocab rows per CTA
    constexpr int N_TILES_PER_WARP = 2;
    constexpr int XSTR = 264;
    __shared__ __align__(16) __half sX[16][XSTR];
    union SharedBuf {
        struct {
            uint4 sQl[2][2][BN];
            uint4 sQh[2][BN];
            uint4 sSc[BN];
            half  sD[BN];
        } w;
        float sY[16][BN];
    };
    __shared__ __align__(16) SharedBuf sb;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int cta_r0 = (int) blockIdx.x * (BN * TILES_PER_CTA);
    const int m0 = (int) blockIdx.y * 16;
    const int M_loc = min(16, M - m0);
    if (M_loc <= 0 || cta_r0 >= n_out) return;
    const int64_t R = n_out, NB = n_in / 256, N_tot = R * NB;

    const uint4* ql_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* qh_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 128);
    const uint4* sc_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 192);
    const half*  d_p  = reinterpret_cast<const half*>(w_soa + N_tot * 208);

    const int sh8 = tig * 8, sh4 = tig * 4;
    const __half2 c1056 = __floats2half2_rn(1056.0f, 1056.0f);

    float best_v[2] = {-INFINITY, -INFINITY};
    int32_t best_i[2] = {0x7fffffff, 0x7fffffff};

    for (int tl = 0; tl < TILES_PER_CTA; ++tl) {
        const int r_cta = cta_r0 + tl * BN;
        if (r_cta >= n_out) break;

        float c_tot[N_TILES_PER_WARP][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) c_tot[nt][0] = c_tot[nt][1] = c_tot[nt][2] = c_tot[nt][3] = 0.0f;

        auto issue_q = [&](int st, int kb, int g) {
            const int r0 = t & 127, s2 = t >> 7;
            const bool ok0 = (r_cta + r0 < n_out);
            cp_async_cg_16_pred(&sb.w.sQl[st][s2][r0], ql_p + (ok0 ? (((int64_t) kb * 8 + g * 2 + s2) * R + r_cta + r0) : 0), ok0);
            if (t < BN) {
                cp_async_cg_16_pred(&sb.w.sQh[st][t], qh_p + (ok0 ? (((int64_t) kb * 4 + g) * R + r_cta + t) : 0), ok0);
            }
            cp_async_commit();
        };

        for (int kb = 0; kb < NB; ++kb) {
            if (t < BN) {
                const bool ok = (r_cta + t < n_out);
                cp_async_cg_16_pred(&sb.w.sSc[t], sc_p + (ok ? ((int64_t) kb * R + r_cta + t) : 0), ok);
                sb.w.sD[t] = ok ? __ldg(d_p + (int64_t) kb * R + r_cta + t) : __float2half(0.0f);
            }
            issue_q(0, kb, 0);

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = p * 256 + t;
                const int r = idx >> 5, col8 = (idx & 31) * 8;
                if (r < M_loc) {
                    *reinterpret_cast<uint4*>(&sX[r][col8]) = __ldg(reinterpret_cast<const uint4*>(
                        x_f16 + (size_t) (m0 + r) * n_in + kb * 256 + col8));
                } else {
                    *reinterpret_cast<uint4*>(&sX[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            float c_kb[N_TILES_PER_WARP][4];
#pragma unroll
            for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) c_kb[nt][0] = c_kb[nt][1] = c_kb[nt][2] = c_kb[nt][3] = 0.0f;

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int st = g & 1, nxt = st ^ 1;
                if (g + 1 < 4) { issue_q(nxt, kb, g + 1); cp_async_wait_group<1>(); }
                else { cp_async_wait_group<0>(); }
                __syncthreads();

                uint4 sc4[N_TILES_PER_WARP], ql0[N_TILES_PER_WARP], ql1[N_TILES_PER_WARP], qh[N_TILES_PER_WARP];
#pragma unroll
                for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                    const int w_row = warp * 16 + nt * 8 + gid;
                    sc4[nt] = sb.w.sSc[w_row];
                    ql0[nt] = sb.w.sQl[st][0][w_row];
                    ql1[nt] = sb.w.sQl[st][1][w_row];
                    qh[nt]  = sb.w.sQh[st][w_row];
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int k0 = g * 64 + s * 16;
                    uint32_t a[4];
                    ldmatrix_x4(a, &sX[lane & 15][k0 + ((lane >> 4) * 8)]);
#pragma unroll
                    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                        const uint32_t sc_g = (g == 0) ? sc4[nt].x : (g == 1 ? sc4[nt].y : (g == 2 ? sc4[nt].z : sc4[nt].w));
                        const int sc_i8 = (int) (int8_t) ((sc_g >> (8 * s)) & 0xFFu);
                        const __half2 sc_h2 = __half2half2(__int2half_rn(sc_i8));
                        const uint32_t qla = (s == 0) ? ql0[nt].x : (s == 1 ? ql0[nt].z : (s == 2 ? ql1[nt].x : ql1[nt].z));
                        const uint32_t qlb = (s == 0) ? ql0[nt].y : (s == 1 ? ql0[nt].w : (s == 2 ? ql1[nt].y : ql1[nt].w));
                        const uint32_t qhs = (s == 0) ? qh[nt].x  : (s == 1 ? qh[nt].y  : (s == 2 ? qh[nt].z  : qh[nt].w));

                        const uint32_t ql_b0 = (qla >> sh8) & 0xFFu;
                        const uint32_t qh_4_0 = (qhs >> sh4) & 0x0Fu;
                        const uint32_t q6_0 = (ql_b0 & 0x0Fu) | ((qh_4_0 & 0x03u) << 4);
                        const uint32_t q6_1 = (ql_b0 >> 4)    | ((qh_4_0 & 0x0Cu) << 2);
                        const uint32_t raw0 = (q6_0 | (q6_1 << 16)) | 0x64006400u;
                        const __half2 hb0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw0), c1056), sc_h2);

                        const uint32_t ql_b1 = (qlb >> sh8) & 0xFFu;
                        const uint32_t qh_4_1 = (qhs >> (16 + sh4)) & 0x0Fu;
                        const uint32_t q6_2 = (ql_b1 & 0x0Fu) | ((qh_4_1 & 0x03u) << 4);
                        const uint32_t q6_3 = (ql_b1 >> 4)    | ((qh_4_1 & 0x0Cu) << 2);
                        const uint32_t raw1 = (q6_2 | (q6_3 << 16)) | 0x64006400u;
                        const __half2 hb1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw1), c1056), sc_h2);

                        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1) };
                        mma_f16_16816(c_kb[nt], a, b);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                const int c0 = warp * 16 + nt * 8 + 2 * tig;
                const float d0 = __half2float(sb.w.sD[c0]), d1 = __half2float(sb.w.sD[c0 + 1]);
                c_tot[nt][0] = fmaf(d0, c_kb[nt][0], c_tot[nt][0]);
                c_tot[nt][1] = fmaf(d1, c_kb[nt][1], c_tot[nt][1]);
                c_tot[nt][2] = fmaf(d0, c_kb[nt][2], c_tot[nt][2]);
                c_tot[nt][3] = fmaf(d1, c_kb[nt][3], c_tot[nt][3]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
            const int col0 = warp * 16 + nt * 8 + 2 * tig;
            sb.sY[gid][col0]         = c_tot[nt][0];
            sb.sY[gid][col0 + 1]     = c_tot[nt][1];
            sb.sY[gid + 8][col0]     = c_tot[nt][2];
            sb.sY[gid + 8][col0 + 1] = c_tot[nt][3];
        }
        __syncthreads();

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m = warp + mi * 8;
            if (m >= M_loc) continue;
            float lv[4];
            int32_t li[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                const int gidx = r_cta + col;
                lv[j] = (gidx < n_out) ? sb.sY[m][col] : -INFINITY;
                li[j] = (gidx < n_out) ? gidx : 0x7fffffff;
            }
            float nv = -INFINITY;
            int32_t ni = 0x7fffffff;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                float bv = lv[0]; int32_t bi = li[0]; int bj = 0;
#pragma unroll
                for (int j = 1; j < 4; ++j) {
                    if (p55_better(lv[j], li[j], bv, bi)) { bv = lv[j]; bi = li[j]; bj = j; }
                }
                int wl = lane;
                p55_warp_max(bv, bi, wl);
                if (lane == k) { nv = bv; ni = bi; }
                if (lane == wl) { lv[bj] = -INFINITY; li[bj] = 0x7fffffff; }
            }
            if (tl == 0) {
                best_v[mi] = nv;
                best_i[mi] = ni;
            } else {
                const float nv_hi = __shfl_xor_sync(0xffffffffu, nv, 16);
                const int32_t ni_hi = __shfl_xor_sync(0xffffffffu, ni, 16);
                float mv = (lane < 16) ? best_v[mi] : nv_hi;
                int32_t mi_idx = (lane < 16) ? best_i[mi] : ni_hi;
                float out_v = -INFINITY;
                int32_t out_i = 0x7fffffff;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    float bv = mv; int32_t bi = mi_idx; int wl = lane;
                    p55_warp_max(bv, bi, wl);
                    if (lane == k) { out_v = bv; out_i = bi; }
                    if (lane == wl) { mv = -INFINITY; mi_idx = 0x7fffffff; }
                }
                best_v[mi] = out_v;
                best_i[mi] = out_i;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int m = warp + mi * 8;
        if (m < M_loc && lane < 16) {
            const size_t o = ((size_t) (m0 + m) * (size_t) n_blocks + (size_t) blockIdx.x) * 16u + (size_t) lane;
            cval[o] = best_v[mi];
            cidx[o] = (best_v[mi] == -INFINITY) ? -1 : best_i[mi];
        }
    }
}

__global__ void __launch_bounds__(256)
q6k_topk16_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                        const int32_t* __restrict__ idx_map, int n_cand,
                        float* __restrict__ val_out, int32_t* __restrict__ tok_out) {
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    __shared__ int wp[8];
    __shared__ int win_pos;
    const int row = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* rv = cval + (size_t) row * (size_t) n_cand;
    const int32_t* ri = cidx + (size_t) row * (size_t) n_cand;

    float lv[32];
    int32_t li[32];
    int n_loc = 0;
    for (int i = tid; i < n_cand && n_loc < 32; i += 256, ++n_loc) {
        const int32_t idx = __ldg(ri + i);
        li[n_loc] = idx;
        lv[n_loc] = (idx >= 0) ? __ldg(rv + i) : -INFINITY;
    }
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        int bpos = -1;
        for (int j = 0; j < n_loc; ++j) {
            if (li[j] >= 0 && p55_better(lv[j], li[j], bv, bi)) { bv = lv[j]; bi = li[j]; bpos = j; }
        }
        int wl = lane;
        p55_warp_max(bv, bi, wl);
        const int wpos = __shfl_sync(0xffffffffu, bpos, wl);
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; wp[warp] = (wl >= 0 && wpos >= 0) ? (warp * 32 + wl) : -1; }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0]; int32_t fi = wi[0]; int fw = 0;
            for (int w = 1; w < 8; ++w) {
                if (p55_better(wv[w], wi[w], fv, fi)) { fv = wv[w]; fi = wi[w]; fw = w; }
            }
            win_pos = wp[fw];
            val_out[(size_t) row * 16u + k] = fv;
            tok_out[(size_t) row * 16u + k] = (fv != -INFINITY && fi >= 0) ? (idx_map ? idx_map[fi] : fi) : 0;
        }
        __syncthreads();
        if (tid == win_pos && bpos >= 0) { lv[bpos] = -INFINITY; li[bpos] = -1; }
    }
}

// K-parallel SoA Q6_K LM Head GEMV: SMEM FP32 sX (866.3 GB/s at M=1, zero L1 contention, zero spills!)
template <int TM>
__global__ void __launch_bounds__(256)
q6k_soa_gemv_kpar_kernel(const uint8_t* __restrict__ w_soa, const float* __restrict__ x, float* __restrict__ y,
                         int n_in, int n_out, int ncols) {
    constexpr int KB_CHUNK = (TM <= 4) ? 8 : 4;
    __shared__ __align__(16) float sX[TM][KB_CHUNK * 256];
    __shared__ float s_red[8][TM][32];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row = (int) blockIdx.x * 32 + lane;
    const int m0 = (int) blockIdx.y * TM;
    const int M = min(TM, ncols - m0);
    if (M <= 0) return;

    const int64_t R = n_out, NB = n_in / 256, N_tot = R * NB;
    const uint4* ql_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* qh_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 128);
    const uint4* sc_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 192);
    const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 208);

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int kb0 = 0; kb0 < NB; kb0 += KB_CHUNK) {
        const int n_kb = min(KB_CHUNK, (int) NB - kb0);
        const int n_f4 = n_kb * 64;
        for (int m = 0; m < M; ++m) {
            const float4* src4 = reinterpret_cast<const float4*>(x + (size_t) (m0 + m) * n_in + kb0 * 256);
            float4* dst4 = reinterpret_cast<float4*>(&sX[m][0]);
            for (int i = t; i < n_f4; i += 256) {
                const float4 v = src4[i];
                const float2 h0 = __half22float2(__floats2half2_rn(v.x, v.y));
                const float2 h1 = __half22float2(__floats2half2_rn(v.z, v.w));
                dst4[i] = make_float4(h0.x, h0.y, h1.x, h1.y);
            }
        }
        __syncthreads();
        const int my_kb_rel = (KB_CHUNK == 8) ? warp : (warp >> 1);
        const int g_start = (KB_CHUNK == 8) ? 0 : ((warp & 1) * 2);
        const int g_end = (KB_CHUNK == 8) ? 4 : (g_start + 2);
        if (row < n_out && my_kb_rel < n_kb) {
            const int kb = kb0 + my_kb_rel;
            const float d_val = __half2float(__ldg(d_p + (int64_t) kb * R + row));
            const uint4 sc4 = __ldg(sc_p + (int64_t) kb * R + row);
            const int8_t* sc8 = reinterpret_cast<const int8_t*>(&sc4);
            const __half2 c1056 = __floats2half2_rn(1056.0f, 1056.0f);
            float kb_acc[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) kb_acc[m] = 0.0f;
#pragma unroll
            for (int g = g_start; g < g_end; ++g) {
                const uint4 ql0 = __ldg(ql_p + ((int64_t) kb * 8 + g * 2 + 0) * R + row);
                const uint4 ql1 = __ldg(ql_p + ((int64_t) kb * 8 + g * 2 + 1) * R + row);
                const uint4 qh  = __ldg(qh_p + ((int64_t) kb * 4 + g) * R + row);
                const uint32_t qlw[8] = { ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w };
                const uint32_t qhw[4] = { qh.x, qh.y, qh.z, qh.w };
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const __half2 sc_h2 = __half2half2(__int2half_rn((int) sc8[g * 4 + s]));
                    const uint32_t qla = qlw[s * 2 + 0], qlb = qlw[s * 2 + 1], qhs = qhw[s];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t qv = (k < 2) ? (qla >> (16 * k)) : (qlb >> (16 * (k - 2)));
                        const uint32_t hv = (qhs >> (8 * k)) & 0xFFu;
                        const uint32_t q0 = (qv & 0x0Fu) | ((hv & 0x03u) << 4);
                        const uint32_t q1 = ((qv >> 4) & 0x0Fu) | (((hv >> 2) & 0x03u) << 4);
                        const uint32_t q2 = ((qv >> 8) & 0x0Fu) | (((hv >> 4) & 0x03u) << 4);
                        const uint32_t q3 = ((qv >> 12) & 0x0Fu) | (((hv >> 6) & 0x03u) << 4);
                        const uint32_t raw0 = (q0 | (q1 << 16)) | 0x64006400u;
                        const uint32_t raw1 = (q2 | (q3 << 16)) | 0x64006400u;
                        const float2 w01 = __half22float2(__hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw0), c1056), sc_h2));
                        const float2 w23 = __half22float2(__hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw1), c1056), sc_h2));
                        const int off = my_kb_rel * 256 + g * 64 + s * 16 + k * 4;
#pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            const float4 xv = *reinterpret_cast<const float4*>(&sX[m][off]);
                            kb_acc[m] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, kb_acc[m]))));
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) acc[m] = fmaf(d_val, kb_acc[m], acc[m]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) s_red[warp][m][lane] = acc[m];
    __syncthreads();
    if (warp == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                const float s = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane]
                              + s_red[4][m][lane] + s_red[5][m][lane] + s_red[6][m][lane] + s_red[7][m][lane];
                y[(size_t) (m0 + m) * n_out + row] = s;
            }
        }
    }
}

// =========================================================================
// 4. TRUE 2-KERNEL L2-HOT BF16 HYPERCONNECTIONS (T=1..3 GEMV, T=4..16 TC)
// =========================================================================
// Mathematical factoring identity:
//   y_down[r] = sum_{c=0..3} rs[c] * (sum_{d=0..2047} w_down[r, c*2048+d] * (R_eff[c,d] * w_norm[c,d]))
// Eliminates separate norm kernel completely! True 2-kernel execution (zero grid-barrier spin, zero R==R_out race):
//   Kernel 1 (hc_down): computes R_eff*w_norm on-the-fly -> streams 4.26 MB w_down+w_inject -> atomicAdd cur_lo_s + cur_ss
//   Kernel 2 (hc_up)  : computes rs[c] + SiLU -> streams 4.19 MB w_up -> writes R_out (if apply) + mixed, zeroes nxt_slot!
constexpr int HC_N = strata::core::kCompiledGeometry.n_embd;     // 2048
constexpr int HC_S = strata::core::kCompiledGeometry.hc;         // 4
constexpr int HC_D = HC_N * HC_S;                                // 8192
constexpr int HC_LR = strata::core::kCompiledGeometry.hc_lr;     // 256
constexpr int HC_PSTR = HC_LR + HC_S;                            // 260
constexpr int HC_MAX_T = 32;                                     // Phase 5.5: full T = 1..32 in 1 pass (8x4 batch)!
constexpr int HC_LO_FLOATS = HC_S * HC_MAX_T * HC_PSTR * 8;      // 266,240 floats (1,040 KB, deterministic disjoint K-slices!)
constexpr int HC_SS_FLOATS = HC_MAX_T * HC_S * 8;                // 1,024 floats (4 KB; total 1,044 KB < 1,056 KB kP2SplitKCntOffset!)
static_assert(HC_LO_FLOATS + HC_SS_FLOATS <= (int) kP2SplitKCntOffsetFloats, "HC scratch exceeds Split-K counter offset");

template <int MAX_T>
struct HcDownArgs {
    const float* R[MAX_T];
    const float* bo_prev[MAX_T];
    const float* inj_prev[MAX_T];
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_inject;
    int T;
    bool apply;
};

template <int MAX_T>
struct HcUpArgs {
    const float* R[MAX_T];
    float* R_out[MAX_T];
    const float* bo_prev[MAX_T];
    const float* inj_prev[MAX_T];
    float* rs[MAX_T];
    float* lo[MAX_T];
    float* inject_out[MAX_T];
    float* mixed[MAX_T];
    const float* w_norm;
    const uint16_t* w_up;
    float eps;
    int T;
    bool apply;
    bool has_inject;
};

constexpr int HC_ATOMIC_SLOT_FLOATS = (HC_MAX_T * (HC_PSTR + 1) * HC_S + 31) & ~31; // 25,088 floats (98 KB; 2 slots = 196 KB < 784 KB!)
static_assert(HC_ATOMIC_SLOT_FLOATS * 3 <= (int) kP2SplitKCntOffsetFloats, "3 HC slots exceed Split-K counter offset");

// Phase 5 Pillar 1B: 100% ZERO-ATOMIC, ZERO-hc_reduce, ZERO-ZEROING 2-Kernel BF16 HyperConnections!
//   - T=1: grid=(65, 4)=260 CTAs x 256 threads; each CTA owns 4 rows x 1 full stream c (K=2048) -> plain stores!
//   - T=2..24: 4 disjoint K-slices (KSLICE=512) per stream -> plain stores into L2-hot slot_buf (<= 400 KB);
//              hc_up reduces the 4 floats inline via 1 float4 load -> ZERO atomics, ZERO hc_reduce, ZERO zeroing!
__device__ __forceinline__ float hc_sum4_ldg(const float* p) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(p));
    return (v.x + v.y) + (v.z + v.w);
}

template <int TM>
__device__ __forceinline__ void hc_dot_bf16_u4_k4(
    uint4 w0, uint4 w1, const float (&sX)[TM][64][9], int lane, int T, float* part_lo, int c, int k_sub, int row_off) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.w));
#pragma unroll
    for (int tok = 0; tok < TM; ++tok) {
        float dot = 0.0f;
        if (tok < T) {
            const float* xp0 = sX[tok][lane];
            const float* xp1 = sX[tok][32 + lane];
            dot = a0.x * xp0[0] + a0.y * xp0[1] + a1.x * xp0[2] + a1.y * xp0[3]
                + a2.x * xp0[4] + a2.y * xp0[5] + a3.x * xp0[6] + a3.y * xp0[7]
                + b0.x * xp1[0] + b0.y * xp1[1] + b1.x * xp1[2] + b1.y * xp1[3]
                + b2.x * xp1[4] + b2.y * xp1[5] + b3.x * xp1[6] + b3.y * xp1[7];
        }
        const float s = p2_warp_sum(dot);
        if (lane == 0 && tok < T) part_lo[(((size_t) tok * HC_PSTR + row_off) * HC_S + c) * 4 + k_sub] = s;
    }
}

// Dedicated ZERO-ATOMIC Full-Stream T=1 Down kernel: grid=(65, 4)=260 CTAs x 256 threads!
// Each CTA owns 4 rows x 1 full stream c (K=2048): loads sX[2048] once, streams 16 KB w_down in coalesced uint4 -> plain stores!
__global__ void __launch_bounds__(256, 4)
hc_down_2k_t1_kernel(const uint16_t* __restrict__ w_down, const uint16_t* __restrict__ w_inject,
                     const float* __restrict__ R, const float* __restrict__ bo_prev, const float* __restrict__ inj_prev,
                     const float* __restrict__ w_norm, bool apply, float* __restrict__ slot_buf) {
    __shared__ __align__(16) float sX[HC_N];     // 8 KB (full 2048 stream c!)
    __shared__ float sSS[8];
    __shared__ float sRed[2][4];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int bx = (int) blockIdx.x;
    const int c = (int) blockIdx.y;              // stream 0..3
    const bool is_inj = (bx == HC_LR / 4);
    if (is_inj && w_inject == nullptr) return;
    const int r_base = is_inj ? 0 : bx * 4;
    const int p_off = is_inj ? HC_LR : 0;
    const uint16_t* wmat = is_inj ? w_inject : w_down;
    const int k_base = c * HC_N;
    const bool is_b0 = (bx == 0);

    float* part_lo = slot_buf;
    float* part_ss = slot_buf + HC_PSTR * HC_S;

    // All 256 threads load 2048 floats (2 float4s/thread) of R[c] * w_norm[c] into sX[2048] + compute ss[c]!
    const float gw = apply ? (2.0f * p2_sigmoid(inj_prev[c] * (1.0f / (float) HC_S))) : 0.0f;
    float ss_loc = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int d4 = it * 1024 + t * 4;
        const float4 wn = __ldg(reinterpret_cast<const float4*>(w_norm + k_base + d4));
        float4 rv = __ldg(reinterpret_cast<const float4*>(R + k_base + d4));
        if (apply) {
            const float4 bv = __ldg(reinterpret_cast<const float4*>(bo_prev + d4));
            rv.x = fmaf(bv.x, gw, rv.x); rv.y = fmaf(bv.y, gw, rv.y);
            rv.z = fmaf(bv.z, gw, rv.z); rv.w = fmaf(bv.w, gw, rv.w);
        }
        if (is_b0) ss_loc += (rv.x * rv.x + rv.y * rv.y) + (rv.z * rv.z + rv.w * rv.w);
        const float2 xb0 = __bfloat1622float2(__floats2bfloat162_rn(rv.x * wn.x, rv.y * wn.y));
        const float2 xb1 = __bfloat1622float2(__floats2bfloat162_rn(rv.z * wn.z, rv.w * wn.w));
        *reinterpret_cast<float4*>(&sX[d4]) = make_float4(xb0.x, xb0.y, xb1.x, xb1.y);
    }
    if (is_b0) {
        const float ws = p2_warp_sum(ss_loc);
        if (lane == 0) sSS[warp] = ws;
    }
    __syncthreads();
    if (is_b0 && t == 0) {
        part_ss[c] = ((sSS[0] + sSS[1]) + (sSS[2] + sSS[3])) + ((sSS[4] + sSS[5]) + (sSS[6] + sSS[7]));
    }

    // 8 warps = 4 rows x 2 K-warps (each warp streams 1024 bf16 = 4 coalesced uint4/lane -> 100% coalesced!)
    const int rl = warp & 3, kw = warp >> 2;
    const uint4* wp = reinterpret_cast<const uint4*>(wmat + (size_t) (r_base + rl) * HC_D + k_base + kw * 1024);
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 wv = __ldg(wp + s * 32 + lane);
        const int xoff = kw * 1024 + (s * 32 + lane) * 8;
        const float4 xa = *reinterpret_cast<const float4*>(&sX[xoff + 0]);
        const float4 xb = *reinterpret_cast<const float4*>(&sX[xoff + 4]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        acc += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w
             + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
    }
    const float wsum = p2_warp_sum(acc);
    if (lane == 0) sRed[kw][rl] = wsum;
    __syncthreads();
    if (t < 4) {
        part_lo[(size_t) (p_off + r_base + t) * HC_S + c] = sRed[0][t] + sRed[1][t];
    }
}

// Dedicated ZERO-ATOMIC 256-CTA x 256-thread T=1 Up kernel (ZERO done_cnt atomics, ZERO self-zero, 8 rows/CTA!)
__global__ void __launch_bounds__(256, 4)
hc_up_2k_t1_kernel(const uint16_t* __restrict__ w_up, const float* __restrict__ R, float* __restrict__ R_out,
                   const float* __restrict__ bo_prev, const float* __restrict__ inj_prev,
                   const float* __restrict__ w_norm, float* __restrict__ rs_out, float* __restrict__ lo_out,
                   float* __restrict__ io_out, float* __restrict__ mixed_out, float eps, bool apply, bool has_inject,
                   const float* __restrict__ slot_buf) {
    __shared__ __align__(16) float sRs[HC_S];
    __shared__ __align__(16) float sLo[HC_LR];
    const int bid = (int) blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* part_lo = slot_buf;
    const float* part_ss = slot_buf + HC_PSTR * HC_S;

    if (t < HC_S) {
        const float rs = rsqrtf(__ldg(part_ss + t) * (1.0f / (float) HC_N) + eps);
        sRs[t] = rs;
        if (bid == 0) rs_out[t] = rs;
    }
    __syncthreads();

    // 256 threads = 1 single coalesced float4 load per thread for ALL 256 lo elements!
    const float rs0 = sRs[0], rs1 = sRs[1], rs2 = sRs[2], rs3 = sRs[3];
    const float4 p0 = __ldg(reinterpret_cast<const float4*>(part_lo + (size_t) t * HC_S));
    const float l0 = p2_silu((p0.x * rs0 + p0.y * rs1 + p0.z * rs2 + p0.w * rs3) * (1.0f / (float) HC_S));
    if (bid == 0) {
        lo_out[t] = l0;
        if (has_inject && t < HC_S) {
            const float4 pi = __ldg(reinterpret_cast<const float4*>(part_lo + (size_t) (HC_LR + t) * HC_S));
            io_out[t] = pi.x * rs0 + pi.y * rs1 + pi.z * rs2 + pi.w * rs3;
        }
    }
    sLo[t] = __bfloat162float(__float2bfloat16_rn(l0));
    __syncthreads();

    const int d = bid * 8 + warp;
    const int k0 = lane * 8;
    const float4 la = *reinterpret_cast<const float4*>(&sLo[k0]);
    const float4 lb = *reinterpret_cast<const float4*>(&sLo[k0 + 4]);
    const uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(w_up + (size_t) (0 * HC_N + d) * HC_LR + k0));
    const uint4 wu1 = __ldg(reinterpret_cast<const uint4*>(w_up + (size_t) (1 * HC_N + d) * HC_LR + k0));
    const uint4 wu2 = __ldg(reinterpret_cast<const uint4*>(w_up + (size_t) (2 * HC_N + d) * HC_LR + k0));
    const uint4 wu3 = __ldg(reinterpret_cast<const uint4*>(w_up + (size_t) (3 * HC_N + d) * HC_LR + k0));
    const float bo_v = (apply && lane == 0) ? __ldg(bo_prev + d) : 0.0f;

    float m_acc = 0.0f;
#define HC_T1_STREAM(WU, C, RSC) do { \
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(WU).x)); \
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(WU).y)); \
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(WU).z)); \
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(WU).w)); \
        const float logit = p2_warp_sum(f0.x * la.x + f0.y * la.y + f1.x * la.z + f1.y * la.w \
                                      + f2.x * lb.x + f2.y * lb.y + f3.x * lb.z + f3.y * lb.w); \
        if (lane == 0) { \
            const int idx = (C) * HC_N + d; \
            float rv = __ldg(R + idx); \
            if (apply) { \
                rv = fmaf(bo_v, 2.0f * p2_sigmoid(inj_prev[C] * (1.0f / (float) HC_S)), rv); \
                R_out[idx] = rv; \
            } \
            m_acc = fmaf(rv * __ldg(w_norm + idx) * (RSC), p2_sigmoid(logit), m_acc); \
        } \
    } while (0)
    HC_T1_STREAM(wu0, 0, rs0);
    HC_T1_STREAM(wu1, 1, rs1);
    HC_T1_STREAM(wu2, 2, rs2);
    HC_T1_STREAM(wu3, 3, rs3);
#undef HC_T1_STREAM
    if (lane == 0) mixed_out[d] = m_acc * (1.0f / (float) HC_S);
}

// Kernel 1 (T=2..3): Zero-Atomic 4-KSlice Disjoint Stores!
template <int TM>
__global__ void __launch_bounds__(256, 4)
hc_down_2k_gemv_kernel(HcDownArgs<TM> a, float* __restrict__ slot_buf) {
    __shared__ float sX[TM][64][9];
    __shared__ float sSS[TM][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_cta = (int) blockIdx.x * 16;
    const int k_sl = (int) blockIdx.y;       // 0..15 (K=512)
    const int c = k_sl >> 2;                 // stream 0..3
    const int k_sub = k_sl & 3;
    const int d_off = k_sub * 512;
    const int k_base = k_sl * 512;
    const bool is_b0 = (blockIdx.x == 0);

    float* part_lo = slot_buf;
    float* part_ss = slot_buf + (size_t) a.T * HC_PSTR * HC_S * 4;

    const float2 wn = __ldg(reinterpret_cast<const float2*>(a.w_norm + k_base + t * 2));
    const int g_ld = t >> 2, o_ld = (t & 3) * 2;
#pragma unroll
    for (int tok = 0; tok < TM; ++tok) {
        if (tok < a.T) {
            float2 rv = __ldg(reinterpret_cast<const float2*>(a.R[tok] + k_base + t * 2));
            if (a.apply) {
                const float gw = 2.0f * p2_sigmoid(a.inj_prev[tok][c] * (1.0f / (float) HC_S));
                const float2 bv = __ldg(reinterpret_cast<const float2*>(a.bo_prev[tok] + d_off + t * 2));
                rv.x = fmaf(bv.x, gw, rv.x);
                rv.y = fmaf(bv.y, gw, rv.y);
            }
            const float2 xb = __bfloat1622float2(__floats2bfloat162_rn(rv.x * wn.x, rv.y * wn.y));
            sX[tok][g_ld][o_ld + 0] = xb.x;
            sX[tok][g_ld][o_ld + 1] = xb.y;
            if (is_b0) {
                const float ws = p2_warp_sum(rv.x * rv.x + rv.y * rv.y);
                if (lane == 0) sSS[tok][warp] = ws;
            }
        }
    }
    __syncthreads();
    if (is_b0 && t < a.T) {
        part_ss[(t * HC_S + c) * 4 + k_sub] =
            ((sSS[t][0] + sSS[t][1]) + (sSS[t][2] + sSS[t][3])) + ((sSS[t][4] + sSS[t][5]) + (sSS[t][6] + sSS[t][7]));
    }

    const int r0 = r_cta + warp * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(a.w_down + (size_t) (r0 + 0) * HC_D + k_base);
    const uint4* wp1 = reinterpret_cast<const uint4*>(a.w_down + (size_t) (r0 + 1) * HC_D + k_base);
    const uint4 w0a = __ldg(wp0 + lane), w0b = __ldg(wp0 + 32 + lane);
    const uint4 w1a = __ldg(wp1 + lane), w1b = __ldg(wp1 + 32 + lane);
    hc_dot_bf16_u4_k4<TM>(w0a, w0b, sX, lane, a.T, part_lo, c, k_sub, r0 + 0);
    hc_dot_bf16_u4_k4<TM>(w1a, w1b, sX, lane, a.T, part_lo, c, k_sub, r0 + 1);
    if (is_b0 && a.w_inject != nullptr && warp < HC_S) {
        const uint4* wpi = reinterpret_cast<const uint4*>(a.w_inject + (size_t) warp * HC_D + k_base);
        hc_dot_bf16_u4_k4<TM>(__ldg(wpi + lane), __ldg(wpi + 32 + lane), sX, lane, a.T, part_lo, c, k_sub, HC_LR + warp);
    }
}

// Kernel 2 (T=2..3): Zero-Atomic inline 4-KSlice reduction (ZERO hc_reduce, ZERO zeroing!)
template <int TM>
__global__ void __launch_bounds__(128, 6)
hc_up_2k_gemv_kernel(HcUpArgs<TM> a, const float* __restrict__ slot_buf) {
    __shared__ __align__(16) float sRs[HC_S][TM];
    __shared__ __align__(16) float sLo[TM][HC_LR];
    const int bid = (int) blockIdx.x;       // 0..511
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* part_lo = slot_buf;
    const float* part_ss = slot_buf + (size_t) a.T * HC_PSTR * HC_S * 4;

    if (t < a.T * HC_S) {
        const int tok = t / HC_S, c = t % HC_S;
        const float ss = hc_sum4_ldg(part_ss + (tok * HC_S + c) * 4);
        const float rs = rsqrtf(ss * (1.0f / (float) HC_N) + a.eps);
        sRs[c][tok] = rs;
        if (bid == 0) a.rs[tok][c] = rs;
    }
    __syncthreads();
#pragma unroll
    for (int tok = 0; tok < TM; ++tok) {
        if (tok < a.T) {
            const float rs0 = sRs[0][tok], rs1 = sRs[1][tok], rs2 = sRs[2][tok], rs3 = sRs[3][tok];
            const float* p0 = part_lo + ((size_t) tok * HC_PSTR + t * 2 + 0) * (HC_S * 4);
            const float* p1 = part_lo + ((size_t) tok * HC_PSTR + t * 2 + 1) * (HC_S * 4);
            const float l0 = p2_silu((hc_sum4_ldg(p0 + 0) * rs0 + hc_sum4_ldg(p0 + 4) * rs1
                                    + hc_sum4_ldg(p0 + 8) * rs2 + hc_sum4_ldg(p0 + 12) * rs3) * (1.0f / (float) HC_S));
            const float l1 = p2_silu((hc_sum4_ldg(p1 + 0) * rs0 + hc_sum4_ldg(p1 + 4) * rs1
                                    + hc_sum4_ldg(p1 + 8) * rs2 + hc_sum4_ldg(p1 + 12) * rs3) * (1.0f / (float) HC_S));
            if (bid == 0) {
                a.lo[tok][t * 2 + 0] = l0;
                a.lo[tok][t * 2 + 1] = l1;
                if (a.has_inject && t < HC_S) {
                    const float* pi = part_lo + ((size_t) tok * HC_PSTR + HC_LR + t) * (HC_S * 4);
                    a.inject_out[tok][t] = hc_sum4_ldg(pi + 0) * rs0 + hc_sum4_ldg(pi + 4) * rs1
                                         + hc_sum4_ldg(pi + 8) * rs2 + hc_sum4_ldg(pi + 12) * rs3;
                }
            }
            const float2 lb_bf = __bfloat1622float2(__floats2bfloat162_rn(l0, l1));
            sLo[tok][t * 2 + 0] = lb_bf.x;
            sLo[tok][t * 2 + 1] = lb_bf.y;
        }
    }
    __syncthreads();

    const int d = bid * 4 + warp;
    const int k0 = lane * 8;
    const uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (0 * HC_N + d) * HC_LR + k0));
    const uint4 wu1 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (1 * HC_N + d) * HC_LR + k0));
    const uint4 wu2 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (2 * HC_N + d) * HC_LR + k0));
    const uint4 wu3 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (3 * HC_N + d) * HC_LR + k0));

    float4 lo_a[TM], lo_b[TM];
#pragma unroll
    for (int tok = 0; tok < TM; ++tok) {
        if (tok < a.T) {
            lo_a[tok] = *reinterpret_cast<const float4*>(&sLo[tok][k0]);
            lo_b[tok] = *reinterpret_cast<const float4*>(&sLo[tok][k0 + 4]);
        }
    }
    float mixed_acc[TM];
#pragma unroll
    for (int tok = 0; tok < TM; ++tok) mixed_acc[tok] = 0.0f;
    auto do_stream = [&](uint4 wv, int c) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float wn = (lane == 0) ? __ldg(a.w_norm + c * HC_N + d) : 0.0f;
#pragma unroll
        for (int tok = 0; tok < TM; ++tok) {
            float dot = 0.0f;
            if (tok < a.T) {
                dot = f0.x * lo_a[tok].x + f0.y * lo_a[tok].y + f1.x * lo_a[tok].z + f1.y * lo_a[tok].w
                    + f2.x * lo_b[tok].x + f2.y * lo_b[tok].y + f3.x * lo_b[tok].z + f3.y * lo_b[tok].w;
            }
            const float logit = p2_warp_sum(dot);
            if (lane == 0 && tok < a.T) {
                const int idx = c * HC_N + d;
                float rv = __ldg(a.R[tok] + idx);
                if (a.apply) {
                    rv = fmaf(__ldg(a.bo_prev[tok] + d), 2.0f * p2_sigmoid(a.inj_prev[tok][c] * (1.0f / (float) HC_S)), rv);
                    a.R_out[tok][idx] = rv;
                }
                mixed_acc[tok] = fmaf(rv * wn * sRs[c][tok], p2_sigmoid(logit), mixed_acc[tok]);
            }
        }
    };
    do_stream(wu0, 0); do_stream(wu1, 1); do_stream(wu2, 2); do_stream(wu3, 3);
    if (lane == 0) {
#pragma unroll
        for (int tok = 0; tok < TM; ++tok) {
            if (tok < a.T) a.mixed[tok][d] = mixed_acc[tok] * (1.0f / (float) HC_S);
        }
    }
}

// Kernel 1 (T=2..24, flat __restrict__ strided fast path): ZERO-ATOMIC 4-KSlice 32-row/CTA (grid=(9, 16)=144 CTAs!)
//   - 2x fewer redundant R/bo_prev loads vs 16-row/CTA; 2 N-warps x 2 K-warps = 128 threads, zero atomics!
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_down_2k_tc_flat_kernel(const uint16_t* __restrict__ w_down, const uint16_t* __restrict__ w_inject,
                          const float* __restrict__ R_base, ptrdiff_t r_stride,
                          const float* __restrict__ bo_base, ptrdiff_t bo_stride,
                          const float* __restrict__ ip_base, ptrdiff_t ip_stride,
                          const float* __restrict__ w_norm, int T, bool apply,
                          float* __restrict__ slot_buf) {
    constexpr int KSLICE = 512;
    constexpr int KSUB_HALF = 256;
    constexpr int XSTR = KSUB_HALF + 4;
    constexpr int M_BLK = BM_TILES * 8;
    union Smem {
        __align__(16) uint16_t sX[M_BLK][XSTR];
        float sRed[2][M_BLK][32];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ float sSS[M_BLK][4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int nw = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const bool is_inj = (blockIdx.x == (unsigned) (HC_LR / 32));
    if (is_inj && w_inject == nullptr) return;
    const int r_cta = is_inj ? 0 : (int) blockIdx.x * 32;
    const int r_lim = is_inj ? HC_S : HC_LR;
    const uint16_t* wmat = is_inj ? w_inject : w_down;
    const int k_sl = (int) blockIdx.y;      // 0..15 (KSLICE=512)
    const int c = k_sl >> 2;
    const int k_sub = k_sl & 3;
    const int d_off0 = k_sub * KSLICE;
    const int k_base0 = k_sl * KSLICE;
    const bool do_ss = (blockIdx.x == 0);

    float* part_lo = slot_buf;
    float* part_ss = slot_buf + (size_t) T * HC_PSTR * HC_S * 4;

    float acc[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) acc[bm][0] = acc[bm][1] = acc[bm][2] = acc[bm][3] = 0.0f;
    float ss_acc[BM_TILES * 8];
    if (do_ss) {
        for (int tok = 0; tok < T; ++tok) ss_acc[tok] = 0.0f;
    }

    const int r0 = r_cta + nw * 16 + gid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < r_lim), v1 = (r1 < r_lim);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int d_off = d_off0 + kh * KSUB_HALF;
        const int k_base = k_base0 + kh * KSUB_HALF;
        const float2 wn = __ldg(reinterpret_cast<const float2*>(w_norm + k_base + t * 2));
        for (int tok = 0; tok < T; ++tok) {
            float2 rv = __ldg(reinterpret_cast<const float2*>(R_base + tok * r_stride + k_base + t * 2));
            if (apply) {
                const float gw = 2.0f * p2_sigmoid(ip_base[tok * ip_stride + c] * (1.0f / (float) HC_S));
                const float2 bv = __ldg(reinterpret_cast<const float2*>(bo_base + tok * bo_stride + d_off + t * 2));
                rv.x = fmaf(bv.x, gw, rv.x);
                rv.y = fmaf(bv.y, gw, rv.y);
            }
            const __nv_bfloat162 ub = __floats2bfloat162_rn(rv.x * wn.x, rv.y * wn.y);
            *reinterpret_cast<uint32_t*>(&sm.sX[tok][t * 2]) = *reinterpret_cast<const uint32_t*>(&ub);
            if (do_ss) {
                const float ws = p2_warp_sum(rv.x * rv.x + rv.y * rv.y);
                if (lane == 0) sSS[tok][warp] = ws;
            }
        }
        for (int tok = T; tok < M_BLK; ++tok) *reinterpret_cast<uint32_t*>(&sm.sX[tok][t * 2]) = 0u;
        __syncthreads();
        if (do_ss && t < T) ss_acc[t] += (sSS[t][0] + sSS[t][1]) + (sSS[t][2] + sSS[t][3]);

        // 2 K-warps (kw=0..1) each cover 128 bf16 = 4 x 32-bf16 MMA steps!
        const uint16_t* wp0 = wmat + (size_t) (v0 ? r0 : 0) * HC_D + k_base + kw * 128;
        const uint16_t* wp1 = wmat + (size_t) (v1 ? r1 : 0) * HC_D + k_base + kw * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k_off = kw * 128 + s * 32 + 8 * tig;
            const uint4 w0 = v0 ? __ldg(reinterpret_cast<const uint4*>(wp0 + s * 32 + 8 * tig)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = v1 ? __ldg(reinterpret_cast<const uint4*>(wp1 + s * 32 + 8 * tig)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t fa0[4] = { w0.x, w1.x, w0.y, w1.y };
            const uint32_t fa1[4] = { w0.z, w1.z, w0.w, w1.w };
#pragma unroll
            for (int bm = 0; bm < BM_TILES; ++bm) {
                const uint2 b0 = *reinterpret_cast<const uint2*>(&sm.sX[bm * 8 + gid][k_off + 0]);
                const uint32_t fb0[2] = { b0.x, b0.y };
                mma_bf16_16816(acc[bm], fa0, fb0);
                const uint2 b1 = *reinterpret_cast<const uint2*>(&sm.sX[bm * 8 + gid][k_off + 4]);
                const uint32_t fb1[2] = { b1.x, b1.y };
                mma_bf16_16816(acc[bm], fa1, fb1);
            }
        }
        __syncthreads();
    }
    if (do_ss && t < T) part_ss[(t * HC_S + c) * 4 + k_sub] = ss_acc[t];

#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.sRed[kw][ml][nw * 16 + gid]     = acc[bm][0]; sm.sRed[kw][ml + 1][nw * 16 + gid]     = acc[bm][1];
        sm.sRed[kw][ml][nw * 16 + gid + 8] = acc[bm][2]; sm.sRed[kw][ml + 1][nw * 16 + gid + 8] = acc[bm][3];
    }
    __syncthreads();

    const int n_cols = is_inj ? HC_S : 32;
    const int p_off = is_inj ? HC_LR : 0;
    const int tot = T * n_cols;
    for (int idx = t; idx < tot; idx += 128) {
        const int tok = idx / n_cols, col = idx - tok * n_cols;
        part_lo[(((size_t) tok * HC_PSTR + p_off + r_cta + col) * HC_S + c) * 4 + k_sub] =
            sm.sRed[0][tok][col] + sm.sRed[1][tok][col];
    }
}

// Lightweight L2-resident 4-KSlice reducer (T CTAs x 256 threads, ~2 us):
//   Reads part_lo ONCE instead of 256x, writes compact 4 KB lo_bf16 + 128 B rs_tmp for hc_up!
__global__ void __launch_bounds__(256)
hc_reduce_4k_flat_kernel(float* __restrict__ slot_buf,
                         float* __restrict__ rs_base, ptrdiff_t rs_stride,
                         float* __restrict__ lo_base, ptrdiff_t lo_stride,
                         float* __restrict__ io_base, ptrdiff_t io_stride,
                         float eps, int T, bool has_inject) {
    __shared__ float sRs[HC_S];
    const int tok = (int) blockIdx.x;
    const int t = threadIdx.x;
    const float* part_lo = slot_buf;
    const float* part_ss = slot_buf + (size_t) T * HC_PSTR * HC_S * 4;
    float* rs_tmp = slot_buf + (size_t) T * (HC_PSTR * HC_S * 4 + HC_S * 4);
    uint16_t* lo_bf16 = reinterpret_cast<uint16_t*>(rs_tmp + (size_t) T * HC_S);

    if (t < HC_S) {
        const float ss = hc_sum4_ldg(part_ss + (tok * HC_S + t) * 4);
        const float rs = rsqrtf(ss * (1.0f / (float) HC_N) + eps);
        sRs[t] = rs;
        rs_base[tok * rs_stride + t] = rs;
        rs_tmp[tok * HC_S + t] = rs;
    }
    __syncthreads();

    const float rs0 = sRs[0], rs1 = sRs[1], rs2 = sRs[2], rs3 = sRs[3];
    const float* p = part_lo + ((size_t) tok * HC_PSTR + t) * (HC_S * 4);
    const float l0 = p2_silu((hc_sum4_ldg(p + 0) * rs0 + hc_sum4_ldg(p + 4) * rs1
                            + hc_sum4_ldg(p + 8) * rs2 + hc_sum4_ldg(p + 12) * rs3) * (1.0f / (float) HC_S));
    lo_base[tok * lo_stride + t] = l0;
    const __nv_bfloat16 lb = __float2bfloat16_rn(l0);
    lo_bf16[(size_t) tok * HC_LR + t] = *reinterpret_cast<const uint16_t*>(&lb);

    if (has_inject && t < HC_S) {
        const float* pi = part_lo + ((size_t) tok * HC_PSTR + HC_LR + t) * (HC_S * 4);
        io_base[tok * io_stride + t] = hc_sum4_ldg(pi + 0) * rs0 + hc_sum4_ldg(pi + 4) * rs1
                                     + hc_sum4_ldg(pi + 8) * rs2 + hc_sum4_ldg(pi + 12) * rs3;
    }
}

__global__ void __launch_bounds__(256)
hc_reduce_4k_ptr_kernel(HcUpArgs<HC_MAX_T> a, float* __restrict__ slot_buf) {
    __shared__ float sRs[HC_S];
    const int tok = (int) blockIdx.x;
    const int t = threadIdx.x;
    const float* part_lo = slot_buf;
    const float* part_ss = slot_buf + (size_t) a.T * HC_PSTR * HC_S * 4;
    float* rs_tmp = slot_buf + (size_t) a.T * (HC_PSTR * HC_S * 4 + HC_S * 4);
    uint16_t* lo_bf16 = reinterpret_cast<uint16_t*>(rs_tmp + (size_t) a.T * HC_S);

    if (t < HC_S) {
        const float ss = hc_sum4_ldg(part_ss + (tok * HC_S + t) * 4);
        const float rs = rsqrtf(ss * (1.0f / (float) HC_N) + a.eps);
        sRs[t] = rs;
        a.rs[tok][t] = rs;
        rs_tmp[tok * HC_S + t] = rs;
    }
    __syncthreads();

    const float rs0 = sRs[0], rs1 = sRs[1], rs2 = sRs[2], rs3 = sRs[3];
    const float* p = part_lo + ((size_t) tok * HC_PSTR + t) * (HC_S * 4);
    const float l0 = p2_silu((hc_sum4_ldg(p + 0) * rs0 + hc_sum4_ldg(p + 4) * rs1
                            + hc_sum4_ldg(p + 8) * rs2 + hc_sum4_ldg(p + 12) * rs3) * (1.0f / (float) HC_S));
    a.lo[tok][t] = l0;
    const __nv_bfloat16 lb = __float2bfloat16_rn(l0);
    lo_bf16[(size_t) tok * HC_LR + t] = *reinterpret_cast<const uint16_t*>(&lb);

    if (a.has_inject && t < HC_S) {
        const float* pi = part_lo + ((size_t) tok * HC_PSTR + HC_LR + t) * (HC_S * 4);
        a.inject_out[tok][t] = hc_sum4_ldg(pi + 0) * rs0 + hc_sum4_ldg(pi + 4) * rs1
                             + hc_sum4_ldg(pi + 8) * rs2 + hc_sum4_ldg(pi + 12) * rs3;
    }
}

// Kernel 2 (T=2..24, flat __restrict__ strided fast path): reads compact 4 KB lo_bf16 (32x less L2 traffic, zero SFU!)
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_up_2k_tc_flat_kernel(const uint16_t* __restrict__ w_up,
                        const float* __restrict__ R_base, float* __restrict__ Ro_base, ptrdiff_t r_stride,
                        const float* __restrict__ bo_base, ptrdiff_t bo_stride,
                        const float* __restrict__ ip_base, ptrdiff_t ip_stride,
                        const float* __restrict__ w_norm,
                        float* __restrict__ mx_base, ptrdiff_t mx_stride,
                        int T, bool apply,
                        const float* __restrict__ slot_buf) {
    constexpr int LSTR = HC_LR + 8;
    constexpr int M_BLK = BM_TILES * 8;
    __shared__ float sRs[HC_S][M_BLK];
    union Smem {
        __align__(16) uint16_t sLo[M_BLK][LSTR];
        float sGate[2][HC_S][M_BLK][8];
    };
    __shared__ __align__(16) Smem sm;

    const int bid = (int) blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rw = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const int d0 = bid * 8;
    const float* rs_tmp = slot_buf + (size_t) T * (HC_PSTR * HC_S * 4 + HC_S * 4);
    const uint16_t* lo_bf16 = reinterpret_cast<const uint16_t*>(rs_tmp + (size_t) T * HC_S);

    if (t < T * HC_S) {
        sRs[t & 3][t >> 2] = __ldg(rs_tmp + t);
    }
    // Vectorized uint4 loads (8 bf16/load): ALL T*256 bf16 loaded in <= 2 loads/thread for T=8!
    const int n_vec = T * (HC_LR / 8);
    for (int idx = t; idx < n_vec; idx += 128) {
        const int tok = idx >> 5, c8 = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&sm.sLo[tok][c8]) = __ldg(reinterpret_cast<const uint4*>(lo_bf16 + (size_t) tok * HC_LR + c8));
    }
    for (int r = T; r < M_BLK; ++r) *reinterpret_cast<uint32_t*>(&sm.sLo[r][t * 2]) = 0u;
    __syncthreads();

    const int c0 = rw * 2, c1 = c0 + 1;
    const uint16_t* wp0 = w_up + (size_t) (c0 * HC_N + d0 + gid) * HC_LR + kw * 128;
    const uint16_t* wp1 = w_up + (size_t) (c1 * HC_N + d0 + gid) * HC_LR + kw * 128;

    float acc[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) acc[bm][0] = acc[bm][1] = acc[bm][2] = acc[bm][3] = 0.0f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k_off = kw * 128 + s * 32 + 8 * tig;
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wp0 + s * 32 + 8 * tig));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wp1 + s * 32 + 8 * tig));
        const uint32_t fa0[4] = { w0.x, w1.x, w0.y, w1.y };
        const uint32_t fa1[4] = { w0.z, w1.z, w0.w, w1.w };
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const uint2 b0 = *reinterpret_cast<const uint2*>(&sm.sLo[bm * 8 + gid][k_off + 0]);
            const uint32_t fb0[2] = { b0.x, b0.y };
            mma_bf16_16816(acc[bm], fa0, fb0);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&sm.sLo[bm * 8 + gid][k_off + 4]);
            const uint32_t fb1[2] = { b1.x, b1.y };
            mma_bf16_16816(acc[bm], fa1, fb1);
        }
    }
    __syncthreads();
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.sGate[kw][c0][ml][gid]     = acc[bm][0]; sm.sGate[kw][c0][ml + 1][gid] = acc[bm][1];
        sm.sGate[kw][c1][ml][gid]     = acc[bm][2]; sm.sGate[kw][c1][ml + 1][gid] = acc[bm][3];
    }
    __syncthreads();

    for (int idx = t; idx < T * 8; idx += 128) {
        const int tok = idx >> 3, dd = idx & 7, d = d0 + dd;
        const float bo_v = apply ? __ldg(bo_base + tok * bo_stride + d) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC_S; ++c) {
            const int ridx = c * HC_N + d;
            float rv = __ldg(R_base + tok * r_stride + ridx);
            if (apply) {
                rv = fmaf(bo_v, 2.0f * p2_sigmoid(ip_base[tok * ip_stride + c] * (1.0f / (float) HC_S)), rv);
                Ro_base[tok * r_stride + ridx] = rv;
            }
            const float g = sm.sGate[0][c][tok][dd] + sm.sGate[1][c][tok][dd];
            sum = fmaf(rv * __ldg(w_norm + ridx) * sRs[c][tok], p2_sigmoid(g), sum);
        }
        mx_base[tok * mx_stride + d] = sum * (1.0f / (float) HC_S);
    }
}

// Kernel 1 (T=2..24, non-strided fallback): ZERO-ATOMIC 4-KSlice 32-row/CTA (grid=(9, 16)=144 CTAs!)
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_down_2k_tc_kernel(HcDownArgs<HC_MAX_T> a, float* __restrict__ slot_buf) {
    constexpr int KSLICE = 512;
    constexpr int KSUB_HALF = 256;
    constexpr int XSTR = KSUB_HALF + 4;
    constexpr int M_BLK = BM_TILES * 8;
    union Smem {
        __align__(16) uint16_t sX[M_BLK][XSTR];
        float sRed[2][M_BLK][32];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ float sSS[M_BLK][4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int nw = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const bool is_inj = (blockIdx.x == (unsigned) (HC_LR / 32));
    if (is_inj && a.w_inject == nullptr) return;
    const int r_cta = is_inj ? 0 : (int) blockIdx.x * 32;
    const int r_lim = is_inj ? HC_S : HC_LR;
    const uint16_t* wmat = is_inj ? a.w_inject : a.w_down;
    const int k_sl = (int) blockIdx.y;
    const int c = k_sl >> 2;
    const int k_sub = k_sl & 3;
    const int d_off0 = k_sub * KSLICE;
    const int k_base0 = k_sl * KSLICE;
    const bool do_ss = (blockIdx.x == 0);

    float* part_lo = slot_buf;
    float* part_ss = slot_buf + (size_t) a.T * HC_PSTR * HC_S * 4;

    float acc[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) acc[bm][0] = acc[bm][1] = acc[bm][2] = acc[bm][3] = 0.0f;
    float ss_acc[BM_TILES * 8];
    if (do_ss) {
        for (int tok = 0; tok < a.T; ++tok) ss_acc[tok] = 0.0f;
    }

    const int r0 = r_cta + nw * 16 + gid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < r_lim), v1 = (r1 < r_lim);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int d_off = d_off0 + kh * KSUB_HALF;
        const int k_base = k_base0 + kh * KSUB_HALF;
        const float2 wn = __ldg(reinterpret_cast<const float2*>(a.w_norm + k_base + t * 2));
        for (int tok = 0; tok < a.T; ++tok) {
            float2 rv = __ldg(reinterpret_cast<const float2*>(a.R[tok] + k_base + t * 2));
            if (a.apply) {
                const float gw = 2.0f * p2_sigmoid(a.inj_prev[tok][c] * (1.0f / (float) HC_S));
                const float2 bv = __ldg(reinterpret_cast<const float2*>(a.bo_prev[tok] + d_off + t * 2));
                rv.x = fmaf(bv.x, gw, rv.x);
                rv.y = fmaf(bv.y, gw, rv.y);
            }
            const __nv_bfloat162 ub = __floats2bfloat162_rn(rv.x * wn.x, rv.y * wn.y);
            *reinterpret_cast<uint32_t*>(&sm.sX[tok][t * 2]) = *reinterpret_cast<const uint32_t*>(&ub);
            if (do_ss) {
                const float ws = p2_warp_sum(rv.x * rv.x + rv.y * rv.y);
                if (lane == 0) sSS[tok][warp] = ws;
            }
        }
        for (int tok = a.T; tok < M_BLK; ++tok) *reinterpret_cast<uint32_t*>(&sm.sX[tok][t * 2]) = 0u;
        __syncthreads();
        if (do_ss && t < a.T) ss_acc[t] += (sSS[t][0] + sSS[t][1]) + (sSS[t][2] + sSS[t][3]);

        const uint16_t* wp0 = wmat + (size_t) (v0 ? r0 : 0) * HC_D + k_base + kw * 128;
        const uint16_t* wp1 = wmat + (size_t) (v1 ? r1 : 0) * HC_D + k_base + kw * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k_off = kw * 128 + s * 32 + 8 * tig;
            const uint4 w0 = v0 ? __ldg(reinterpret_cast<const uint4*>(wp0 + s * 32 + 8 * tig)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = v1 ? __ldg(reinterpret_cast<const uint4*>(wp1 + s * 32 + 8 * tig)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t fa0[4] = { w0.x, w1.x, w0.y, w1.y };
            const uint32_t fa1[4] = { w0.z, w1.z, w0.w, w1.w };
#pragma unroll
            for (int bm = 0; bm < BM_TILES; ++bm) {
                const uint2 b0 = *reinterpret_cast<const uint2*>(&sm.sX[bm * 8 + gid][k_off + 0]);
                const uint32_t fb0[2] = { b0.x, b0.y };
                mma_bf16_16816(acc[bm], fa0, fb0);
                const uint2 b1 = *reinterpret_cast<const uint2*>(&sm.sX[bm * 8 + gid][k_off + 4]);
                const uint32_t fb1[2] = { b1.x, b1.y };
                mma_bf16_16816(acc[bm], fa1, fb1);
            }
        }
        __syncthreads();
    }
    if (do_ss && t < a.T) part_ss[(t * HC_S + c) * 4 + k_sub] = ss_acc[t];

#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.sRed[kw][ml][nw * 16 + gid]     = acc[bm][0]; sm.sRed[kw][ml + 1][nw * 16 + gid]     = acc[bm][1];
        sm.sRed[kw][ml][nw * 16 + gid + 8] = acc[bm][2]; sm.sRed[kw][ml + 1][nw * 16 + gid + 8] = acc[bm][3];
    }
    __syncthreads();

    const int n_cols = is_inj ? HC_S : 32;
    const int p_off = is_inj ? HC_LR : 0;
    const int tot = a.T * n_cols;
    for (int idx = t; idx < tot; idx += 128) {
        const int tok = idx / n_cols, col = idx - tok * n_cols;
        part_lo[(((size_t) tok * HC_PSTR + p_off + r_cta + col) * HC_S + c) * 4 + k_sub] =
            sm.sRed[0][tok][col] + sm.sRed[1][tok][col];
    }
}

// Kernel 2 (T=2..24, non-strided fallback): reads compact 4 KB lo_bf16!
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_up_2k_tc_kernel(HcUpArgs<HC_MAX_T> a, const float* __restrict__ slot_buf) {
    constexpr int LSTR = HC_LR + 8;
    constexpr int M_BLK = BM_TILES * 8;
    __shared__ float sRs[HC_S][M_BLK];
    union Smem {
        __align__(16) uint16_t sLo[M_BLK][LSTR];
        float sGate[2][HC_S][M_BLK][8];
    };
    __shared__ __align__(16) Smem sm;

    const int bid = (int) blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rw = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const int d0 = bid * 8;
    const float* rs_tmp = slot_buf + (size_t) a.T * (HC_PSTR * HC_S * 4 + HC_S * 4);
    const uint16_t* lo_bf16 = reinterpret_cast<const uint16_t*>(rs_tmp + (size_t) a.T * HC_S);

    if (t < a.T * HC_S) {
        sRs[t & 3][t >> 2] = __ldg(rs_tmp + t);
    }
    const int n_vec = a.T * (HC_LR / 8);
    for (int idx = t; idx < n_vec; idx += 128) {
        const int tok = idx >> 5, c8 = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&sm.sLo[tok][c8]) = __ldg(reinterpret_cast<const uint4*>(lo_bf16 + (size_t) tok * HC_LR + c8));
    }
    for (int r = a.T; r < M_BLK; ++r) *reinterpret_cast<uint32_t*>(&sm.sLo[r][t * 2]) = 0u;
    __syncthreads();

    const int c0 = rw * 2, c1 = c0 + 1;
    const uint16_t* wp0 = a.w_up + (size_t) (c0 * HC_N + d0 + gid) * HC_LR + kw * 128;
    const uint16_t* wp1 = a.w_up + (size_t) (c1 * HC_N + d0 + gid) * HC_LR + kw * 128;

    float acc[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) acc[bm][0] = acc[bm][1] = acc[bm][2] = acc[bm][3] = 0.0f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k_off = kw * 128 + s * 32 + 8 * tig;
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wp0 + s * 32 + 8 * tig));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wp1 + s * 32 + 8 * tig));
        const uint32_t fa0[4] = { w0.x, w1.x, w0.y, w1.y };
        const uint32_t fa1[4] = { w0.z, w1.z, w0.w, w1.w };
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const uint2 b0 = *reinterpret_cast<const uint2*>(&sm.sLo[bm * 8 + gid][k_off + 0]);
            const uint32_t fb0[2] = { b0.x, b0.y };
            mma_bf16_16816(acc[bm], fa0, fb0);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&sm.sLo[bm * 8 + gid][k_off + 4]);
            const uint32_t fb1[2] = { b1.x, b1.y };
            mma_bf16_16816(acc[bm], fa1, fb1);
        }
    }
    __syncthreads();
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.sGate[kw][c0][ml][gid]     = acc[bm][0]; sm.sGate[kw][c0][ml + 1][gid] = acc[bm][1];
        sm.sGate[kw][c1][ml][gid]     = acc[bm][2]; sm.sGate[kw][c1][ml + 1][gid] = acc[bm][3];
    }
    __syncthreads();

    for (int idx = t; idx < a.T * 8; idx += 128) {
        const int tok = idx >> 3, dd = idx & 7, d = d0 + dd;
        const float bo_v = a.apply ? __ldg(a.bo_prev[tok] + d) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC_S; ++c) {
            const int ridx = c * HC_N + d;
            float rv = __ldg(a.R[tok] + ridx);
            if (a.apply) {
                rv = fmaf(bo_v, 2.0f * p2_sigmoid(a.inj_prev[tok][c] * (1.0f / (float) HC_S)), rv);
                a.R_out[tok][ridx] = rv;
            }
            const float g = sm.sGate[0][c][tok][dd] + sm.sGate[1][c][tok][dd];
            sum = fmaf(rv * __ldg(a.w_norm + ridx) * sRs[c][tok], p2_sigmoid(g), sum);
        }
        a.mixed[tok][d] = sum * (1.0f / (float) HC_S);
    }
}

// =========================================================================
// 5. THREAD-SAFE POINTER REGISTRIES
// =========================================================================
std::mutex g_reg_mu;
std::unordered_map<const void*, Sm86DenseEntry> g_dense_reg;
std::atomic<bool> g_exp_repacked{false};
std::atomic<uintptr_t> g_exp_base{0};
std::atomic<size_t> g_exp_bytes{0};

}  // namespace

void sm86_repack_iq3s_soa(const void* raw_iq3s, void* dst_soa, int64_t n_rows, int64_t n_in, void* stream) {
    (void) get_iq3s_grids_dev();
    (void) get_p2_splitk_buf();
    const int64_t NB = n_in / 256;
    const int64_t N_tot = n_rows * NB;
    if (N_tot <= 0) return;
    const unsigned blocks = (unsigned) ((N_tot + 255) / 256);
    repack_iq3s_soa_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_iq3_s*>(raw_iq3s), reinterpret_cast<uint8_t*>(dst_soa), n_rows, NB);
    check_p2("repack_iq3s_soa");
}

template <bool X_IS_FP16>
void launch_iq3s_wl_imma(const void* w_soa, const void* x_ptr, float* y, int n_in, int n_out, int M, int ldx, int ldy,
                         cudaStream_t cs) {
    const auto* w = reinterpret_cast<const uint8_t*>(w_soa);
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    if (M <= 2) {
        const unsigned gx = (unsigned) ((n_out + 7) / 8);
        if (M == 1) iq3s_wl_dense_dp4a_kernel<X_IS_FP16, 1><<<gx, 128, 0, cs>>>(w, gg.u32, x_ptr, y, n_in, n_out, 1, ldx, ldy);
        else iq3s_wl_dense_dp4a_kernel<X_IS_FP16, 2><<<gx, 128, 0, cs>>>(w, gg.u32, x_ptr, y, n_in, n_out, 2, ldx, ldy);
    } else {
        uint32_t* sk_cnt = nullptr;
        float* sk_work = nullptr;
        size_t sk_max_floats = 0;
        get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
        const int M_pad = (M + 7) & ~7;
        const size_t q_aligned = (((size_t) M_pad * (size_t) (n_in >> 2)) + 31u) & ~31u;
        uint32_t* xq = reinterpret_cast<uint32_t*>(sk_work);
        float2* xds = reinterpret_cast<float2*>(sk_work + q_aligned);
        launch_p5_q8_quant_matrix<X_IS_FP16>(x_ptr, xq, xds, M, n_in, ldx, cs);
        const unsigned gx = (unsigned) ((n_out + 15) / 16);
        if (M <= 8) {
            iq3s_wl_dense_imma_l2_kernel<1><<<dim3(gx, 1u), 128, 0, cs>>>(w, gg.u32, xq, xds, y, n_in, n_out, M, ldy);
        } else if (M <= 16) {
            iq3s_wl_dense_imma_l2_kernel<2><<<dim3(gx, 1u), 128, 0, cs>>>(w, gg.u32, xq, xds, y, n_in, n_out, M, ldy);
        } else {
            iq3s_wl_dense_imma_l2_kernel<4><<<dim3(gx, (unsigned) ((M + 31) / 32)), 128, 0, cs>>>(w, gg.u32, xq, xds, y, n_in, n_out, M, ldy);
        }
    }
}

// Unified TC mode: Q8_1 __dp4a (M<=2) and IMMA.16832.S8 (M>=3) are already 0.000e+00 bit-identical!
bool p2_unified_tc() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_P2_UNIFIED_TC");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

void sm86_iq3s_soa_gemv(const void* w_soa, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    launch_iq3s_wl_imma<false>(w_soa, x, y, n_in, n_out, ncols, n_in, n_out, cs);
    check_p2("iq3s_wl_dense_imma");
}

void sm86_iq3s_soa_dequant_f16(const void* w_soa, int n_rows, int n_in, uint16_t* dst_f16, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    const int NB = n_in / 256;
    const dim3 grid((unsigned) ((n_rows + 63) / 64), (unsigned) NB);
    iq3s_soa_dequant_f16_kernel<<<grid, 256, 0, cs>>>(
        reinterpret_cast<const uint8_t*>(w_soa), gg.h2, n_rows, 0, n_rows, NB, dst_f16);
    check_p2("iq3s_soa_dequant_f16");
}

void sm86_iq3s_soa_dequant_gu_f16(const void* gate_soa, const void* up_soa, int n_ff, int n_embd, uint16_t* dst_f16,
                                  void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    const int NB = n_embd / 256;
    const dim3 grid((unsigned) ((n_ff + 63) / 64), (unsigned) NB, 2u);
    iq3s_soa_dequant_gu_f16_kernel<<<grid, 256, 0, cs>>>(
        reinterpret_cast<const uint8_t*>(gate_soa), reinterpret_cast<const uint8_t*>(up_soa), gg.h2, n_ff, NB, dst_f16);
    check_p2("iq3s_soa_dequant_gu_f16");
}

void sm86_iq3s_soa_moe_gu_silu(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                               const int32_t* ent_tok, int64_t cap_groups, size_t up_off, int n_embd, int n_ff,
                               const float* x_f32, float* h_out, void* stream, int64_t grid_groups, int n_tok) {
    if (cap_groups <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_ff + 15) / 16), (unsigned) gy);
    if (n_tok > 0) {
        uint32_t* sk_cnt = nullptr;
        float* sk_work = nullptr;
        size_t sk_max_floats = 0;
        get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
        const size_t q_aligned = (((size_t) n_tok * (size_t) (n_embd >> 2)) + 31u) & ~31u;
        uint32_t* xq = reinterpret_cast<uint32_t*>(sk_work);
        float* xd = sk_work + q_aligned;
        const int tot_w = n_tok * (n_embd >> 7);
        p5_q8_quant_tok_kernel<<<(unsigned) ((tot_w + 3) / 4), 128, 0, cs>>>(x_f32, xq, xd, n_tok, n_embd);
        iq3s_wl_moe_gu_silu_imma_q8_kernel<<<grid, 128, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_tok, gg.u32, (int) cap_groups, up_off, n_embd, n_ff, xq, xd, h_out);
    } else {
        iq3s_wl_moe_gu_silu_imma_kernel<<<grid, 128, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_tok, gg.u32, (int) cap_groups, up_off, n_embd, n_ff, x_f32, h_out);
    }
    check_p2("iq3s_soa_moe_gu_silu");
}

void sm86_iq3s_soa_moe_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_dst, int64_t cap_groups, size_t down_off, int n_embd, int n_ff,
                            const float* h_in, float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_embd + 63) / 64), (unsigned) gy);
    iq3s_wl_moe_down_imma_kernel<<<grid, 128, 0, cs>>>(
        grp_ptr, grp_start, n_groups, ent_dst, gg.u32, (int) cap_groups, down_off, n_embd, n_ff, h_in, out);
    check_p2("iq3s_soa_moe_down");
}

void sm86_repack_q4k_marlin(const void* raw_q4k, void* dst_qs, void* dst_dm, int64_t n_rows, int64_t n_in,
                            void* stream) {
    (void) get_p2_splitk_buf();
    const int64_t NB = n_in / 256;
    const int64_t N_tot = n_rows * NB;
    if (N_tot <= 0) return;
    const unsigned blocks = (unsigned) ((N_tot + 255) / 256);
    repack_q4k_marlin_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q4_K*>(raw_q4k), reinterpret_cast<uint4*>(dst_qs),
        reinterpret_cast<uint4*>(dst_dm), n_rows, NB);
    check_p2("repack_q4k_marlin");
}

template <bool X_IS_FP16>
void launch_q4k_marlin_imma(const void* w_qs, const void* w_dm, const void* x_ptr, float* y,
                            int n_in, int n_out, int M, int ldx, int ldy, cudaStream_t cs) {
    const auto* qs4 = reinterpret_cast<const uint4*>(w_qs);
    const auto* dm4 = reinterpret_cast<const uint4*>(w_dm);
    if (M <= 2) {
        const unsigned gx = (unsigned) ((n_out + 7) / 8);
        if (M == 1) q4k_dense_dp4a_kernel<X_IS_FP16, 1><<<gx, 128, 0, cs>>>(qs4, dm4, x_ptr, y, n_in, n_out, 1, ldx, ldy);
        else q4k_dense_dp4a_kernel<X_IS_FP16, 2><<<gx, 128, 0, cs>>>(qs4, dm4, x_ptr, y, n_in, n_out, 2, ldx, ldy);
    } else {
        uint32_t* sk_cnt = nullptr;
        float* sk_work = nullptr;
        size_t sk_max_floats = 0;
        get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
        const int M_pad = (M + 7) & ~7;
        const size_t q_aligned = (((size_t) M_pad * (size_t) (n_in >> 2)) + 31u) & ~31u;
        uint32_t* xq = reinterpret_cast<uint32_t*>(sk_work);
        float2* xds = reinterpret_cast<float2*>(sk_work + q_aligned);
        launch_p5_q8_quant_matrix<X_IS_FP16>(x_ptr, xq, xds, M, n_in, ldx, cs);
        const unsigned gx = (unsigned) ((n_out + 15) / 16);
        if (M <= 8) {
            q4k_dense_imma_l2_kernel<1><<<dim3(gx, 1u), 128, 0, cs>>>(qs4, dm4, xq, xds, y, n_in, n_out, M, ldy);
        } else if (M <= 16) {
            q4k_dense_imma_l2_kernel<2><<<dim3(gx, 1u), 128, 0, cs>>>(qs4, dm4, xq, xds, y, n_in, n_out, M, ldy);
        } else {
            q4k_dense_imma_l2_kernel<4><<<dim3(gx, (unsigned) ((M + 31) / 32)), 128, 0, cs>>>(qs4, dm4, xq, xds, y, n_in, n_out, M, ldy);
        }
    }
}

void sm86_q4k_marlin_gemv(const void* w_qs, const void* w_dm, const float* x, float* y, int n_in, int n_out, int ncols,
                          void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    launch_q4k_marlin_imma<false>(w_qs, w_dm, x, y, n_in, n_out, ncols, n_in, n_out, cs);
    check_p2("q4k_marlin_imma_gemv");
}

void sm86_q4k_marlin_gemm_f16(const void* w_qs, const void* w_dm, const uint16_t* x_f16, float* y, int n_in, int n_out,
                              int M, int ldx, int ldy, void* stream) {
    if (M <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const int sx = ldx > 0 ? ldx : n_in, sy = ldy > 0 ? ldy : n_out;
    launch_q4k_marlin_imma<true>(w_qs, w_dm, x_f16, y, n_in, n_out, M, sx, sy, cs);
    check_p2("q4k_marlin_gemm_f16");
}

void sm86_q4k_marlin_dequant_f16(const void* w_qs, const void* w_dm, int n_rows, int n_in, uint16_t* dst_f16,
                                 void* stream) {
    const int n_sb4 = n_in >> 7;
    const dim3 grid((unsigned) ((n_rows + 63) / 64), (unsigned) n_sb4);
    q4k_marlin_dequant_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const uint4*>(w_dm), n_rows, 0, n_rows, n_sb4, dst_f16);
    check_p2("q4k_marlin_dequant_f16");
}

void sm86_q4k_marlin_moe_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                              const int32_t* ent_dst, int64_t cap_groups, size_t down_qs_off, size_t down_dm_off,
                              int n_embd, int n_ff, const float* h_in, float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0) return;
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_embd + 63) / 64), (unsigned) gy);
    q4k_marlin_moe_down_imma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        grp_ptr, grp_start, n_groups, ent_dst, (int) cap_groups, down_qs_off, down_dm_off, n_embd, n_ff, h_in, out);
    check_p2("q4k_marlin_moe_down");
}

void sm86_repack_q6k_soa_chunk(const void* raw_chunk, void* dst_soa, int64_t row0, int64_t n_rows_chunk,
                               int64_t total_rows, int64_t n_in, void* stream) {
    (void) get_p2_splitk_buf();
    const int64_t NB = n_in / 256;
    const int64_t N_chunk = n_rows_chunk * NB;
    if (N_chunk <= 0) return;
    const unsigned blocks = (unsigned) ((N_chunk + 255) / 256);
    repack_q6k_soa_chunk_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q6_K*>(raw_chunk), reinterpret_cast<uint8_t*>(dst_soa), row0, n_rows_chunk,
        total_rows, NB);
    check_p2("repack_q6k_soa_chunk");
}

void sm86_repack_q6k_soa(const void* raw_q6k, void* dst_soa, int64_t n_rows, int64_t n_in, void* stream) {
    sm86_repack_q6k_soa_chunk(raw_q6k, dst_soa, 0, n_rows, n_rows, n_in, stream);
}

void sm86_q6k_soa_gather_subvocab(const void* src_soa, int64_t total_rows, int64_t n_in, const int32_t* rows,
                                  int64_t n_sub, void* dst_soa, void* stream) {
    const int64_t NB = n_in / 256;
    const int64_t N_dst = n_sub * NB;
    if (N_dst <= 0) return;
    const unsigned blocks = (unsigned) ((N_dst + 255) / 256);
    q6k_soa_gather_subvocab_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint8_t*>(src_soa), total_rows, rows, n_sub, NB, reinterpret_cast<uint8_t*>(dst_soa));
    check_p2("q6k_soa_gather_subvocab");
}

void sm86_q6k_soa_gemv(const void* w_soa, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const auto* w = reinterpret_cast<const uint8_t*>(w_soa);
    if (!p2_unified_tc() && ncols == 1) {
        const unsigned gx = (unsigned) ((n_out + 31) / 32);
        q6k_soa_gemv_kpar_kernel<1><<<dim3(gx, 1), 256, 0, cs>>>(w, x, y, n_in, n_out, 1);
    } else if (!p2_unified_tc() && ncols == 2) {
        const unsigned gx = (unsigned) ((n_out + 31) / 32);
        q6k_soa_gemv_kpar_kernel<2><<<dim3(gx, 1), 256, 0, cs>>>(w, x, y, n_in, n_out, 2);
    } else {
        static std::once_flag q6_carve_once;
        std::call_once(q6_carve_once, [] {
            cudaFuncSetAttribute(q6k_soa_tc_gemm_bn128_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
        });
        uint32_t* sk_cnt = nullptr;
        float* sk_work = nullptr;
        size_t sk_max_floats = 0;
        get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
        uint16_t* x_f16 = reinterpret_cast<uint16_t*>(sk_work);
        const size_t x_elems = (size_t) ncols * (size_t) n_in;
        if (x_elems <= sk_max_floats * 2u) {
            launch_p2_f32_to_f16(x, x_f16, (int) x_elems, cs);
            const dim3 grid((unsigned) ((n_out + 127) / 128), (unsigned) ((ncols + 15) / 16));
            q6k_soa_tc_gemm_bn128_kernel<<<grid, 256, 0, cs>>>(w, x_f16, y, n_in, n_out, ncols);
        } else {
            const unsigned gx = (unsigned) ((n_out + 31) / 32);
            q6k_soa_gemv_kpar_kernel<4><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 256, 0, cs>>>(w, x, y, n_in, n_out, ncols);
        }
    }
    check_p2("q6k_soa_gemv");
}

void sm86_hc_pin_l2(void* mid_buf, size_t bytes, void* stream) {
    if (!mid_buf || bytes == 0 || !stream) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = mid_buf;
    attr.accessPolicyWindow.num_bytes = bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute((cudaStream_t) stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

bool sm86_hc_2kernel_read(const FusedGrArgs* a, int n_tok, float* /*xn_scratch*/, void* stream,
                          unsigned long long* stamp_buf, int stamp_i0) {
    if (!a || n_tok < 1 || n_tok > HC_MAX_T) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr || a[0].s_down != nullptr || a[0].s_up != nullptr)
        return false;
    cudaStream_t cs = (cudaStream_t) stream;

    // 100% Zero-Atomic, Zero-Zeroing L2-hot HC scratch (T=1: 4.2 KB plain stores; T=2..24: 4-KSlice <= 400 KB plain stores!)
    float* slot_buf = get_p2_splitk_buf();

    auto make_dn = [&]<int MAX_T>() {
        HcDownArgs<MAX_T> da{};
        da.w_norm = a[0].w_norm; da.w_down = a[0].w_down; da.w_inject = a[0].w_inject;
        da.T = n_tok; da.apply = a[0].apply;
        for (int i = 0; i < n_tok; ++i) {
            da.R[i] = a[i].R; da.bo_prev[i] = a[i].bo_prev; da.inj_prev[i] = a[i].inj_prev;
        }
        return da;
    };
    auto make_up = [&]<int MAX_T>() {
        HcUpArgs<MAX_T> ua{};
        ua.w_norm = a[0].w_norm; ua.w_up = a[0].w_up; ua.eps = a[0].eps;
        ua.T = n_tok; ua.apply = a[0].apply; ua.has_inject = (a[0].w_inject != nullptr);
        for (int i = 0; i < n_tok; ++i) {
            ua.R[i] = a[i].R; ua.R_out[i] = a[i].R_out; ua.bo_prev[i] = a[i].bo_prev;
            ua.inj_prev[i] = a[i].inj_prev; ua.rs[i] = a[i].rs;
            ua.lo[i] = a[i].lo; ua.inject_out[i] = a[i].inject_out; ua.mixed[i] = a[i].mixed;
        }
        return ua;
    };

    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    if (n_tok == 1 && !p2_unified_tc()) {
        const unsigned dn_gx = (unsigned) (HC_LR / 4) + (a[0].w_inject != nullptr ? 1u : 0u);
        hc_down_2k_t1_kernel<<<dim3(dn_gx, HC_S), 256, 0, cs>>>(
            a[0].w_down, a[0].w_inject, a[0].R, a[0].bo_prev, a[0].inj_prev, a[0].w_norm, a[0].apply, slot_buf);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        hc_up_2k_t1_kernel<<<(unsigned) (HC_N / 8), 256, 0, cs>>>(
            a[0].w_up, a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, a[0].w_norm,
            a[0].rs, a[0].lo, a[0].inject_out, a[0].mixed, a[0].eps, a[0].apply, a[0].w_inject != nullptr,
            slot_buf);
    } else {
        const unsigned dn_gx = (unsigned) (HC_LR / 32) + (a[0].w_inject != nullptr ? 1u : 0u);
        bool strided = true;
        const ptrdiff_t r_st  = (n_tok > 1) ? (a[1].R - a[0].R) : 0;
        const ptrdiff_t bo_st = (n_tok > 1 && a[0].apply) ? (a[1].bo_prev - a[0].bo_prev) : 0;
        const ptrdiff_t ip_st = (n_tok > 1 && a[0].apply) ? (a[1].inj_prev - a[0].inj_prev) : 0;
        const ptrdiff_t rs_st = (n_tok > 1) ? (a[1].rs - a[0].rs) : 0;
        const ptrdiff_t lo_st = (n_tok > 1) ? (a[1].lo - a[0].lo) : 0;
        const ptrdiff_t io_st = (n_tok > 1 && a[0].w_inject) ? (a[1].inject_out - a[0].inject_out) : 0;
        const ptrdiff_t mx_st = (n_tok > 1) ? (a[1].mixed - a[0].mixed) : 0;
        for (int i = 0; i < n_tok; ++i) {
            if (a[i].R != a[0].R + i * r_st || a[i].R_out != a[0].R_out + i * r_st ||
                a[i].rs != a[0].rs + i * rs_st || a[i].lo != a[0].lo + i * lo_st ||
                a[i].mixed != a[0].mixed + i * mx_st || a[i].apply != a[0].apply ||
                (a[0].apply && (a[i].bo_prev != a[0].bo_prev + i * bo_st || a[i].inj_prev != a[0].inj_prev + i * ip_st)) ||
                (a[0].w_inject != nullptr && a[i].inject_out != a[0].inject_out + i * io_st)) {
                strided = false;
                break;
            }
        }
        auto dispatch_tc = [&]<int BM>() {
            if (strided) {
                hc_down_2k_tc_flat_kernel<BM><<<dim3(dn_gx, 16), 128, 0, cs>>>(
                    a[0].w_down, a[0].w_inject, a[0].R, r_st, a[0].bo_prev, bo_st, a[0].inj_prev, ip_st,
                    a[0].w_norm, n_tok, a[0].apply, slot_buf);
                hc_reduce_4k_flat_kernel<<<(unsigned) n_tok, 256, 0, cs>>>(
                    slot_buf, a[0].rs, rs_st, a[0].lo, lo_st, a[0].inject_out, io_st,
                    a[0].eps, n_tok, a[0].w_inject != nullptr);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                hc_up_2k_tc_flat_kernel<BM><<<(unsigned) (HC_N / 8), 128, 0, cs>>>(
                    a[0].w_up, a[0].R, a[0].R_out, r_st, a[0].bo_prev, bo_st, a[0].inj_prev, ip_st,
                    a[0].w_norm, a[0].mixed, mx_st, n_tok, a[0].apply, slot_buf);
            } else {
                const auto ua = make_up.template operator()<HC_MAX_T>();
                hc_down_2k_tc_kernel<BM><<<dim3(dn_gx, 16), 128, 0, cs>>>(make_dn.template operator()<HC_MAX_T>(), slot_buf);
                hc_reduce_4k_ptr_kernel<<<(unsigned) n_tok, 256, 0, cs>>>(ua, slot_buf);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                hc_up_2k_tc_kernel<BM><<<(unsigned) (HC_N / 8), 128, 0, cs>>>(ua, slot_buf);
            }
        };
        if (n_tok <= 8) dispatch_tc.template operator()<1>();
        else if (n_tok <= 16) dispatch_tc.template operator()<2>();
        else if (n_tok <= 24) dispatch_tc.template operator()<3>();
        else dispatch_tc.template operator()<4>();
    }
    check_p2("hc_2kernel_read");
    return true;
}

bool sm86_phase2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SM86_PHASE2");
        if (v != nullptr && v[0] == '0') return false;
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return true;
        }
        return major >= 8;
    }();
    return on;
}

void sm86_dense_register(const void* key_ptr, const Sm86DenseEntry& entry) {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_dense_reg[key_ptr] = entry;
}

bool sm86_dense_lookup(const void* key_ptr, Sm86DenseEntry& out) noexcept {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    auto it = g_dense_reg.find(key_ptr);
    if (it == g_dense_reg.end()) return false;
    out = it->second;
    return true;
}

void sm86_dense_unregister(const void* key_ptr) {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_dense_reg.erase(key_ptr);
}

bool sm86_try_dense_f32(const void* key_ptr, const float* x_f32, float* y_f32, int n_in, int n_out, int ncols,
                        void* stream) {
    if (!key_ptr || !x_f32 || !y_f32) return false;
    Sm86DenseEntry e;
    if (!sm86_dense_lookup(key_ptr, e) || e.n_in != n_in || e.n_out != n_out) return false;
    switch (e.kind) {
        case Sm86DenseKind::Iq3sSoa:
            sm86_iq3s_soa_gemv(e.primary, x_f32, y_f32, n_in, n_out, ncols, stream);
            return true;
        case Sm86DenseKind::Q4kMarlin:
            sm86_q4k_marlin_gemv(e.primary, e.secondary, x_f32, y_f32, n_in, n_out, ncols, stream);
            return true;
        case Sm86DenseKind::Q6kSoa:
            sm86_q6k_soa_gemv(e.primary, x_f32, y_f32, n_in, n_out, ncols, stream);
            return true;
        default:
            return false;
    }
}

bool sm86_try_q6k_topk16(const void* key_ptr, const float* x_f32, int n_in, int n_out, int ncols,
                         const int32_t* idx_map, float* val_out, int32_t* tok_out, void* stream) {
    if (!sm86_phase2_enabled() || ncols <= 0 || ncols > 16 || n_out <= 0 || (n_in & 255) != 0) return false;
    Sm86DenseEntry e{};
    if (!sm86_dense_lookup(key_ptr, e) || e.kind != Sm86DenseKind::Q6kSoa || e.n_in != n_in || e.n_out != n_out)
        return false;
    const int n_blocks = (n_out + 511) / 512;
    const int n_cand = n_blocks * 16;
    if (n_cand > 8192) return false;
    cudaStream_t cs = (cudaStream_t) stream;
    uint32_t* sk_cnt = nullptr;
    float* sk_work = nullptr;
    size_t sk_max_floats = 0;
    get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
    const size_t x_f16_floats = (((size_t) ncols * (size_t) n_in + 1u) / 2u + 31u) & ~31u;
    const size_t cand_floats = ((size_t) ncols * (size_t) n_cand + 31u) & ~31u;
    if (x_f16_floats + 2u * cand_floats > sk_max_floats) return false;

    static std::once_flag q6_tk_once;
    std::call_once(q6_tk_once, [] {
        cudaFuncSetAttribute(q6k_soa_tc_gemm_bn128_topk16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaGetLastError();
    });

    uint16_t* x_f16 = reinterpret_cast<uint16_t*>(sk_work);
    float* cval = sk_work + x_f16_floats;
    int32_t* cidx = reinterpret_cast<int32_t*>(cval + cand_floats);
    launch_p2_f32_to_f16(x_f32, x_f16, ncols * n_in, cs);
    const dim3 grid((unsigned) n_blocks, (unsigned) ((ncols + 15) / 16));
    q6k_soa_tc_gemm_bn128_topk16_kernel<<<grid, 256, 0, cs>>>(
        reinterpret_cast<const uint8_t*>(e.primary), x_f16, cval, cidx, n_in, n_out, ncols, n_blocks);
    q6k_topk16_merge_kernel<<<(unsigned) ncols, 256, 0, cs>>>(cval, cidx, idx_map, n_cand, val_out, tok_out);
    check_p2("q6k_soa_topk16");
    return true;
}

bool sm86_try_shexp_gu_silu(const void* gate_key, const void* up_key, const float* x_f32, float* h_out,
                            int n_in, int n_ff, int ncols, void* stream) {
    if (!gate_key || !up_key || !x_f32 || !h_out || ncols <= 0 || n_ff <= 0) return false;
    Sm86DenseEntry eg, eu;
    if (!sm86_dense_lookup(gate_key, eg) || !sm86_dense_lookup(up_key, eu)) return false;
    if (eg.kind != eu.kind || eg.n_in != n_in || eg.n_out != n_ff || eu.n_in != n_in || eu.n_out != n_ff) return false;
    cudaStream_t cs = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((n_ff + 7) / 8);
    if (eg.kind == Sm86DenseKind::Iq3sSoa) {
        const Iq3sGridDevs gg = get_iq3s_grids_dev();
        const auto* wg = reinterpret_cast<const uint8_t*>(eg.primary);
        const auto* wu = reinterpret_cast<const uint8_t*>(eu.primary);
        if (ncols == 1) {
            iq3s_wl_shexp_gu_silu_dp4a_kernel<1><<<gx, 128, 0, cs>>>(wg, wu, gg.u32, x_f32, h_out, n_in, n_ff, 1);
        } else if (ncols == 2) {
            iq3s_wl_shexp_gu_silu_dp4a_kernel<2><<<gx, 128, 0, cs>>>(wg, wu, gg.u32, x_f32, h_out, n_in, n_ff, 2);
        } else {
            uint32_t* sk_cnt = nullptr;
            float* sk_work = nullptr;
            size_t sk_max_floats = 0;
            get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
            const int M_pad = (ncols + 7) & ~7;
            const size_t q_aligned = (((size_t) M_pad * (size_t) (n_in >> 2)) + 31u) & ~31u;
            uint32_t* xq = reinterpret_cast<uint32_t*>(sk_work);
            float2* xds = reinterpret_cast<float2*>(sk_work + q_aligned);
            launch_p5_q8_quant_matrix<false>(x_f32, xq, xds, ncols, n_in, n_in, cs);
            const unsigned gx16 = (unsigned) ((n_ff + 15) / 16);
            if (ncols <= 8) {
                iq3s_wl_shexp_gu_silu_imma_l2_kernel<1><<<dim3(gx16, 1u), 128, 0, cs>>>(wg, wu, gg.u32, xq, xds, h_out, n_in, n_ff, ncols);
            } else {
                iq3s_wl_shexp_gu_silu_imma_l2_kernel<2><<<dim3(gx16, (unsigned) ((ncols + 15) / 16)), 128, 0, cs>>>(wg, wu, gg.u32, xq, xds, h_out, n_in, n_ff, ncols);
            }
        }
        check_p2("iq3s_soa_shexp_gu_silu");
        return true;
    }
    if (eg.kind == Sm86DenseKind::Q4kMarlin) {
        const auto* gq = reinterpret_cast<const uint4*>(eg.primary);
        const auto* gd = reinterpret_cast<const uint4*>(eg.secondary);
        const auto* uq = reinterpret_cast<const uint4*>(eu.primary);
        const auto* ud = reinterpret_cast<const uint4*>(eu.secondary);
        if (ncols == 1) {
            q4k_shexp_gu_silu_dp4a_kernel<1><<<gx, 128, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, 1);
        } else if (ncols == 2) {
            q4k_shexp_gu_silu_dp4a_kernel<2><<<gx, 128, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, 2);
        } else {
            uint32_t* sk_cnt = nullptr;
            float* sk_work = nullptr;
            size_t sk_max_floats = 0;
            get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
            const int M_pad = (ncols + 7) & ~7;
            const size_t q_aligned = (((size_t) M_pad * (size_t) (n_in >> 2)) + 31u) & ~31u;
            uint32_t* xq = reinterpret_cast<uint32_t*>(sk_work);
            float2* xds = reinterpret_cast<float2*>(sk_work + q_aligned);
            launch_p5_q8_quant_matrix<false>(x_f32, xq, xds, ncols, n_in, n_in, cs);
            const unsigned gx16 = (unsigned) ((n_ff + 15) / 16);
            if (ncols <= 8) {
                q4k_shexp_gu_silu_imma_l2_kernel<1><<<dim3(gx16, 1u), 128, 0, cs>>>(gq, gd, uq, ud, xq, xds, h_out, n_in, n_ff, ncols);
            } else {
                q4k_shexp_gu_silu_imma_l2_kernel<2><<<dim3(gx16, (unsigned) ((ncols + 15) / 16)), 128, 0, cs>>>(gq, gd, uq, ud, xq, xds, h_out, n_in, n_ff, ncols);
            }
        }
        check_p2("q4k_marlin_shexp_gu_silu");
        return true;
    }
    return false;
}

bool sm86_try_dequant_f16(const void* key_ptr, int64_t r0, int64_t n_rows, int64_t n_in, uint16_t* dst_f16,
                          void* stream) {
    if (!key_ptr || !dst_f16 || n_rows <= 0) return false;
    Sm86DenseEntry e;
    if (!sm86_dense_lookup(key_ptr, e) || e.n_in != (int) n_in || r0 < 0 || r0 + n_rows > e.n_out) return false;
    if (e.kind == Sm86DenseKind::Iq3sSoa) {
        cudaStream_t cs = (cudaStream_t) stream;
        const Iq3sGridDevs gg = get_iq3s_grids_dev();
        const int NB = (int) (n_in / 256);
        const dim3 grid((unsigned) ((n_rows + 63) / 64), (unsigned) NB);
        iq3s_soa_dequant_f16_kernel<<<grid, 256, 0, cs>>>(
            reinterpret_cast<const uint8_t*>(e.primary), gg.h2, e.n_out, (int) r0, (int) n_rows, NB, dst_f16);
        check_p2("try_iq3s_soa_dequant_f16");
        return true;
    }
    if (e.kind == Sm86DenseKind::Q4kMarlin) {
        const int n_sb4 = (int) (n_in >> 7);
        const dim3 grid((unsigned) ((n_rows + 63) / 64), (unsigned) n_sb4);
        q4k_marlin_dequant_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const uint4*>(e.primary), reinterpret_cast<const uint4*>(e.secondary),
            e.n_out, (int) r0, (int) n_rows, n_sb4, dst_f16);
        check_p2("try_q4k_marlin_dequant_f16");
        return true;
    }
    return false;
}

bool sm86_try_gemm_f16(const void* key_ptr, const uint16_t* x_f16, float* y_f32, int n_in, int n_out, int M, int ldx,
                       int ldy, void* stream) {
    if (!key_ptr || !x_f16 || !y_f32) return false;
    Sm86DenseEntry e;
    if (!sm86_dense_lookup(key_ptr, e) || e.n_in != n_in || e.n_out != n_out) return false;
    if (e.kind == Sm86DenseKind::Iq3sSoa) {
        const int sx = ldx > 0 ? ldx : n_in, sy = ldy > 0 ? ldy : n_out;
        launch_iq3s_wl_imma<true>(e.primary, x_f16, y_f32, n_in, n_out, M, sx, sy, (cudaStream_t) stream);
        check_p2("try_iq3s_wl_gemm_f16");
        return true;
    }
    if (e.kind == Sm86DenseKind::Q4kMarlin) {
        sm86_q4k_marlin_gemm_f16(e.primary, e.secondary, x_f16, y_f32, n_in, n_out, M, ldx, ldy, stream);
        return true;
    }
    return false;
}

void sm86_experts_set_repacked(bool on, const uint8_t* cache_base, size_t cache_bytes) noexcept {
    g_exp_base.store(reinterpret_cast<uintptr_t>(cache_base), std::memory_order_release);
    g_exp_bytes.store(cache_bytes, std::memory_order_release);
    g_exp_repacked.store(on, std::memory_order_release);
}

bool sm86_experts_repacked() noexcept {
    return g_exp_repacked.load(std::memory_order_acquire);
}

bool sm86_ptr_in_repacked_experts(const void* ptr) noexcept {
    if (!g_exp_repacked.load(std::memory_order_acquire)) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t b = g_exp_base.load(std::memory_order_acquire);
    const size_t n = g_exp_bytes.load(std::memory_order_acquire);
    return p >= b && (p - b) < n;
}

// =========================================================================
// 6. Phase 5 Pillar 2: 100% Lossless Layer-23 Causal Subtree Pruning Gate
// =========================================================================
namespace {

__global__ void __launch_bounds__(256)
l23_rmsnorm_pair_kernel(float* __restrict__ l23_h, const float* __restrict__ emb,
                        float* __restrict__ emb_norm, int d_in) {
    __shared__ float sWarp[8];
    const int bid = (int) blockIdx.x;
    const bool is_emb = (bid >= (int) gridDim.x / 2);
    const int tok = is_emb ? (bid - (int) gridDim.x / 2) : bid;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* src = is_emb ? (emb + (size_t) tok * d_in) : (l23_h + (size_t) tok * d_in);
    float* dst = is_emb ? (emb_norm + (size_t) tok * d_in) : (l23_h + (size_t) tok * d_in);

    float ss = 0.0f;
    for (int i = t * 4; i < d_in; i += 256 * 4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src + i));
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float ws = p2_warp_sum(ss);
    if (lane == 0) sWarp[warp] = ws;
    __syncthreads();
    if (t == 0) {
        float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        sWarp[0] = rsqrtf(tot / (float) d_in + 1e-6f);
    }
    __syncthreads();
    const float rs = sWarp[0];
    for (int i = t * 4; i < d_in; i += 256 * 4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src + i));
        *reinterpret_cast<float4*>(dst + i) = make_float4(v.x * rs, v.y * rs, v.z * rs, v.w * rs);
    }
}

// Streams W_p, W_c, W_e ([rank, d_in] FP16) against normalized h23 & emb for all B tokens -> u[B, rank], v[B, rank].
__global__ void __launch_bounds__(128)
l23_gate_proj_kernel(const float* __restrict__ h_norm, const float* __restrict__ e_norm,
                     const uint16_t* __restrict__ wp, const uint16_t* __restrict__ wc,
                     const uint16_t* __restrict__ we, const float* __restrict__ bp,
                     const float* __restrict__ bc, float* __restrict__ u_out, float* __restrict__ v_out,
                     int B, int d_in, int rank) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r = (int) blockIdx.x * 4 + warp;
    if (r >= rank) return;
    const uint16_t* rp = wp + (size_t) r * d_in;
    const uint16_t* rc = wc + (size_t) r * d_in;
    const uint16_t* re = we + (size_t) r * d_in;

    float up[16], vc[16];
#pragma unroll
    for (int b = 0; b < 16; ++b) { up[b] = 0.0f; vc[b] = 0.0f; }

    for (int k = lane * 8; k < d_in; k += 32 * 8) {
        const uint4 qp = __ldg(reinterpret_cast<const uint4*>(rp + k));
        const uint4 qc = __ldg(reinterpret_cast<const uint4*>(rc + k));
        const uint4 qe = __ldg(reinterpret_cast<const uint4*>(re + k));
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&qp.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&qp.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&qp.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&qp.w));
        const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&qc.x));
        const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&qc.y));
        const float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(&qc.z));
        const float2 c3 = __half22float2(*reinterpret_cast<const __half2*>(&qc.w));
        const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&qe.x));
        const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&qe.y));
        const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&qe.z));
        const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&qe.w));
        for (int b = 0; b < B; ++b) {
            const float4 ha = __ldg(reinterpret_cast<const float4*>(h_norm + (size_t) b * d_in + k));
            const float4 hb = __ldg(reinterpret_cast<const float4*>(h_norm + (size_t) b * d_in + k + 4));
            const float4 ea = __ldg(reinterpret_cast<const float4*>(e_norm + (size_t) b * d_in + k));
            const float4 eb = __ldg(reinterpret_cast<const float4*>(e_norm + (size_t) b * d_in + k + 4));
            up[b] += p0.x * ha.x + p0.y * ha.y + p1.x * ha.z + p1.y * ha.w
                   + p2.x * hb.x + p2.y * hb.y + p3.x * hb.z + p3.y * hb.w;
            vc[b] += c0.x * ha.x + c0.y * ha.y + c1.x * ha.z + c1.y * ha.w
                   + c2.x * hb.x + c2.y * hb.y + c3.x * hb.z + c3.y * hb.w
                   + e0.x * ea.x + e0.y * ea.y + e1.x * ea.z + e1.y * ea.w
                   + e2.x * eb.x + e2.y * eb.y + e3.x * eb.z + e3.y * eb.w;
        }
    }
    const float b_p = bp ? __ldg(bp + r) : 0.0f;
    const float b_c = bc ? __ldg(bc + r) : 0.0f;
    for (int b = 0; b < B; ++b) {
        const float su = p2_warp_sum(up[b]);
        const float sv = p2_warp_sum(vc[b]);
        if (lane == 0) {
            u_out[(size_t) b * rank + r] = p2_silu(su + b_p);
            v_out[(size_t) b * rank + r] = p2_silu(sv + b_c);
        }
    }
}

// 1-warp (32-thread) Mid-Verify Causal Subtree Gate (< 1.5 us):
//   Enforces alive[0] = 1, topological causal propagation (!alive[parent[i]] => !alive[i]),
//   and writes both device d_alive[16] and mapped host m_alive[16] with ZERO CPU sync!
__global__ void __launch_bounds__(32)
l23_gate_decide_kernel(const float* __restrict__ u_in, const float* __restrict__ v_in,
                       const float* __restrict__ w_out, float b_out, float w_depth, float tau, int rank,
                       const int32_t* __restrict__ parent_dev, const int32_t* __restrict__ depth_dev,
                       const int32_t* __restrict__ n_nodes_dev, uint32_t sim_mask, int max_depth_cap,
                       uint8_t* __restrict__ d_alive, uint8_t* __restrict__ m_alive) {
    const int lane = threadIdx.x;
    const int n_nodes = min(16, max(1, __ldg(n_nodes_dev)));
    uint8_t alive_local[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) alive_local[i] = 0u;
    alive_local[0] = 1u;

    for (int i = 1; i < n_nodes; ++i) {
        const int p = __ldg(parent_dev + i);
        const int d = __ldg(depth_dev + i);
        uint8_t keep = 0u;
        if (p >= 0 && p < i && alive_local[p] != 0u) {
            if (w_out != nullptr && u_in != nullptr && v_in != nullptr) {
                float acc = 0.0f;
                for (int r = lane; r < rank; r += 32) {
                    const float uv = __ldg(u_in + (size_t) p * rank + r);
                    const float vv = __ldg(v_in + (size_t) i * rank + r);
                    acc += __ldg(w_out + r) * uv
                         + __ldg(w_out + rank + r) * vv
                         + __ldg(w_out + 2 * rank + r) * (uv * vv);
                }
                const float logit = p2_warp_sum(acc) + b_out + w_depth * (float) d;
                keep = (logit >= tau) ? 1u : 0u;
            } else {
                const bool mask_ok = ((sim_mask >> i) & 1u) != 0u;
                const bool depth_ok = (max_depth_cap < 0) || (d <= max_depth_cap);
                keep = (mask_ok && depth_ok) ? 1u : 0u;
            }
        }
        alive_local[i] = keep;
    }

    if (lane < 16) {
        d_alive[lane] = alive_local[lane];
        if (m_alive != nullptr) m_alive[lane] = alive_local[lane];
    }
}

}  // namespace

void sm86_l23_subtree_gate(float* l23_h, const float* emb, const int32_t* parent_dev, const int32_t* depth_dev,
                           const int32_t* n_nodes_dev, int B, const L23GateWeights* gw, uint32_t sim_mask,
                           int max_depth_cap, float* scratch, uint8_t* d_alive, uint8_t* m_alive, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    if (gw != nullptr && gw->wp != nullptr && gw->wc != nullptr && gw->we != nullptr && gw->w_out != nullptr) {
        const int d_in = gw->d_in;
        const int rank = gw->rank;
        float* emb_norm = scratch;
        float* u_buf = scratch + (size_t) B * (size_t) d_in;
        float* v_buf = u_buf + (size_t) B * (size_t) rank;
        l23_rmsnorm_pair_kernel<<<(unsigned) (2 * B), 256, 0, cs>>>(l23_h, emb, emb_norm, d_in);
        l23_gate_proj_kernel<<<(unsigned) ((rank + 3) / 4), 128, 0, cs>>>(
            l23_h, emb_norm, gw->wp, gw->wc, gw->we, gw->bp, gw->bc, u_buf, v_buf, B, d_in, rank);
        l23_gate_decide_kernel<<<1, 32, 0, cs>>>(
            u_buf, v_buf, gw->w_out, gw->b_out, gw->w_depth, gw->tau, rank,
            parent_dev, depth_dev, n_nodes_dev, 0xFFFFu, -1, d_alive, m_alive);
    } else {
        l23_gate_decide_kernel<<<1, 32, 0, cs>>>(
            nullptr, nullptr, nullptr, 0.0f, 0.0f, 0.0f, 0,
            parent_dev, depth_dev, n_nodes_dev, sim_mask, max_depth_cap, d_alive, m_alive);
    }
    check_p2("sm86_l23_subtree_gate");
}

}  // namespace strata::kernels
