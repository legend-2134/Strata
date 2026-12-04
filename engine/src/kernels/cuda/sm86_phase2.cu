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

// =========================================================================
// 1. ZERO-OVERHEAD 5-PLANE [kb][row] SoA IQ3_S (EXACT 110.0 B/block)
// =========================================================================
// Layout for [R, NB*256] (N_tot = R * NB, R multiple of 32):
//   qs_plane     [kb * 4 + sub][row] : uint4    (16 B * 4 = 64 B/blk), offset 0
//   signs_plane  [kb * 2 + sub][row] : uint4    (16 B * 2 = 32 B/blk), offset N_tot * 64
//   qh_plane     [kb][row]           : uint2    ( 8 B     =  8 B/blk), offset N_tot * 96
//   scales_plane [kb][row]           : uint32_t ( 4 B     =  4 B/blk), offset N_tot * 104
//   d_plane      [kb][row]           : half     ( 2 B     =  2 B/blk), offset N_tot * 108

__global__ void repack_iq3s_soa_kernel(const block_iq3_s* __restrict__ src, uint8_t* __restrict__ dst,
                                       int64_t R, int64_t NB) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t N_tot = R * NB;
    if (idx >= N_tot) return;
    const int64_t row = idx / NB;
    const int64_t kb = idx % NB;
    const block_iq3_s blk = src[idx];

    uint4* qs_p = reinterpret_cast<uint4*>(dst);
    uint4* sg_p = reinterpret_cast<uint4*>(dst + N_tot * 64);
    uint2* qh_p = reinterpret_cast<uint2*>(dst + N_tot * 96);
    uint32_t* sc_p = reinterpret_cast<uint32_t*>(dst + N_tot * 104);
    half* d_p = reinterpret_cast<half*>(dst + N_tot * 108);

    uint4 qtmp[4];
    std::memcpy(qtmp, blk.qs, 64);
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) qs_p[(kb * 4 + sub) * R + row] = qtmp[sub];

    uint4 stmp[2];
    std::memcpy(stmp, blk.signs, 32);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) sg_p[(kb * 2 + sub) * R + row] = stmp[sub];

    uint2 qhtmp;
    std::memcpy(&qhtmp, blk.qh, 8);
    qh_p[kb * R + row] = qhtmp;

    uint32_t sctmp;
    std::memcpy(&sctmp, blk.scales, 4);
    sc_p[kb * R + row] = sctmp;

    d_p[kb * R + row] = blk.d;
}

// Precomputed 4 KB L1-resident IQ3_S half2 grid table (512 entries x uint2 = 4 KB = 32 L1 cache lines).
// Eliminates per-CTA SMEM fill, __syncthreads(), and 16-way SMEM bank conflicts across all IQ3_S SoA kernels!
__global__ void init_iq3s_grid_h2_kernel(uint2* __restrict__ dst) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    const uint32_t g = iq3s_grid[i];
    const __half2 h01 = __floats2half2_rn((float) ((g >> 0) & 0xFFu), (float) ((g >> 8) & 0xFFu));
    const __half2 h23 = __floats2half2_rn((float) ((g >> 16) & 0xFFu), (float) ((g >> 24) & 0xFFu));
    dst[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

const uint2* get_iq3s_grid_h2_dev() {
    static std::mutex mu;
    static uint2* per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (per_dev[dev] != nullptr) return per_dev[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (per_dev[dev] != nullptr) return per_dev[dev];
    uint2* p = nullptr;
    if (cudaMalloc(&p, 512 * sizeof(uint2)) != cudaSuccess) {
        std::fprintf(stderr, "sm86_phase2: failed to allocate 4 KB IQ3_S grid table\n");
        std::exit(1);
    }
    init_iq3s_grid_h2_kernel<<<2, 256, 0, nullptr>>>(p);
    cudaDeviceSynchronize();
    per_dev[dev] = p;
    return p;
}

// Compute dot of 1 IQ3_S super-block (256 weights) against SMEM FP32 sX (EXACT FP32, L1 grid LUT, zero L1 contention!).
template <int TM>
__device__ __forceinline__ void iq3s_soa_block_dot_smem(
    const uint8_t* __restrict__ w_soa, int64_t R, int64_t N_tot, int kb, int row,
    const uint2* __restrict__ g_grid_h2, const float* __restrict__ sX, int x_stride, int x_off,
    float (&acc)[TM]) {
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* sg_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 64);
    const uint2* qh_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 108);

    const uint2 qh2 = __ldg(qh_p + (int64_t) kb * R + row);
    const uint32_t sc32 = __ldg(sc_p + (int64_t) kb * R + row);
    const float d_val = __half2float(__ldg(d_p + (int64_t) kb * R + row));

    uint4 sg_cur = make_uint4(0, 0, 0, 0);
#pragma unroll 1
    for (int h4 = 0; h4 < 4; ++h4) {
        const uint4 qv = __ldg(qs_p + ((int64_t) kb * 4 + h4) * R + row);
        if ((h4 & 1) == 0) sg_cur = __ldg(sg_p + ((int64_t) kb * 2 + (h4 >> 1)) * R + row);
        const uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        const uint32_t sgs[2] = { (h4 & 1) ? sg_cur.z : sg_cur.x, (h4 & 1) ? sg_cur.w : sg_cur.y };

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ib = h4 * 2 + sub;
            const float ls = d_val * (float) (1 + 2 * ((sc32 >> (4 * ib)) & 0x0Fu));
            const uint32_t qh_b = (((ib < 4) ? qh2.x : qh2.y) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t s_ib = sgs[sub];
            const uint32_t qw0 = qws[sub * 2 + 0];
            const uint32_t qw1 = qws[sub * 2 + 1];

            float bsum[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) bsum[m] = 0.0f;

#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qw = (l < 2) ? qw0 : qw1;
                const int sh = 16 * (l & 1);
                const uint2 g0 = __ldg(g_grid_h2 + (((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l + 0)) & 1u) << 8)));
                const uint2 g1 = __ldg(g_grid_h2 + (((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8)));
                const uint32_t sb = (s_ib >> (8 * l)) & 0xFFu;

                const uint32_t u0 = g0.x ^ (((sb & 0x01u) << 15) | ((sb & 0x02u) << 30));
                const uint32_t u1 = g0.y ^ (((sb & 0x04u) << 13) | ((sb & 0x08u) << 28));
                const uint32_t u2 = g1.x ^ (((sb & 0x10u) << 11) | ((sb & 0x20u) << 26));
                const uint32_t u3 = g1.y ^ (((sb & 0x40u) <<  9) | ((sb & 0x80u) << 24));
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));

                const int off = x_off + ib * 32 + l * 8;
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    const float4 xa = *reinterpret_cast<const float4*>(sX + m * x_stride + off);
                    const float4 xb = *reinterpret_cast<const float4*>(sX + m * x_stride + off + 4);
                    bsum[m] = fmaf(f0.x, xa.x, bsum[m]);
                    bsum[m] = fmaf(f0.y, xa.y, bsum[m]);
                    bsum[m] = fmaf(f1.x, xa.z, bsum[m]);
                    bsum[m] = fmaf(f1.y, xa.w, bsum[m]);
                    bsum[m] = fmaf(f2.x, xb.x, bsum[m]);
                    bsum[m] = fmaf(f2.y, xb.y, bsum[m]);
                    bsum[m] = fmaf(f3.x, xb.z, bsum[m]);
                    bsum[m] = fmaf(f3.y, xb.w, bsum[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) acc[m] = fmaf(ls, bsum[m], acc[m]);
        }
    }
}

// Compute dot of 1 IQ3_S 64-weight quarter-block against SMEM FP32 sX (EXACT FP32, L1 grid LUT).
template <int TM>
__device__ __forceinline__ void iq3s_soa_qblk_dot_smem(
    const uint8_t* __restrict__ w_soa, int64_t R, int64_t N_tot, int kb, int h4, int row,
    const uint2* __restrict__ g_grid_h2, const float* __restrict__ sX, int x_stride, int kb_rel,
    float (&acc)[TM]) {
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* sg_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 64);
    const uint2* qh_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 108);

    const uint4 qv = __ldg(qs_p + ((int64_t) kb * 4 + h4) * R + row);
    const uint4 sg_cur = __ldg(sg_p + ((int64_t) kb * 2 + (h4 >> 1)) * R + row);
    const uint2 qh2 = __ldg(qh_p + (int64_t) kb * R + row);
    const uint32_t sc32 = __ldg(sc_p + (int64_t) kb * R + row);
    const float d_val = __half2float(__ldg(d_p + (int64_t) kb * R + row));

    const uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
    const uint32_t sgs[2] = { (h4 & 1) ? sg_cur.z : sg_cur.x, (h4 & 1) ? sg_cur.w : sg_cur.y };

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int ib = h4 * 2 + sub;
        const float ls = d_val * (float) (1 + 2 * ((sc32 >> (4 * ib)) & 0x0Fu));
        const uint32_t qh_b = (((ib < 4) ? qh2.x : qh2.y) >> (8 * (ib & 3))) & 0xFFu;
        const uint32_t s_ib = sgs[sub];
        const uint32_t qw0 = qws[sub * 2 + 0];
        const uint32_t qw1 = qws[sub * 2 + 1];

        float bsum[TM];
#pragma unroll
        for (int m = 0; m < TM; ++m) bsum[m] = 0.0f;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qw0 : qw1;
            const int sh = 16 * (l & 1);
            const uint2 g0 = __ldg(g_grid_h2 + (((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l + 0)) & 1u) << 8)));
            const uint2 g1 = __ldg(g_grid_h2 + (((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8)));
            const uint32_t sb = (s_ib >> (8 * l)) & 0xFFu;

            const uint32_t u0 = g0.x ^ (((sb & 0x01u) << 15) | ((sb & 0x02u) << 30));
            const uint32_t u1 = g0.y ^ (((sb & 0x04u) << 13) | ((sb & 0x08u) << 28));
            const uint32_t u2 = g1.x ^ (((sb & 0x10u) << 11) | ((sb & 0x20u) << 26));
            const uint32_t u3 = g1.y ^ (((sb & 0x40u) <<  9) | ((sb & 0x80u) << 24));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));

            const int off = kb_rel * 256 + ib * 32 + l * 8;
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                const float4 xa = *reinterpret_cast<const float4*>(sX + m * x_stride + off);
                const float4 xb = *reinterpret_cast<const float4*>(sX + m * x_stride + off + 4);
                bsum[m] = fmaf(f0.x, xa.x, bsum[m]);
                bsum[m] = fmaf(f0.y, xa.y, bsum[m]);
                bsum[m] = fmaf(f1.x, xa.z, bsum[m]);
                bsum[m] = fmaf(f1.y, xa.w, bsum[m]);
                bsum[m] = fmaf(f2.x, xb.x, bsum[m]);
                bsum[m] = fmaf(f2.y, xb.y, bsum[m]);
                bsum[m] = fmaf(f3.x, xb.z, bsum[m]);
                bsum[m] = fmaf(f3.y, xb.w, bsum[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = fmaf(ls, bsum[m], acc[m]);
    }
}

// Compute dot of 1 IQ3_S 64-weight quarter-block (h4 = 0..3 inside super-block kb) via uniform __ldg L1 broadcast.
template <int TM>
__device__ __forceinline__ void iq3s_soa_qblk_dot_ldg(
    const uint8_t* __restrict__ w_soa, int64_t R, int64_t N_tot, int kb, int h4, int row,
    const uint2* __restrict__ g_grid_h2, const float* const (&x_ptrs)[TM],
    float (&acc)[TM]) {
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* sg_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 64);
    const uint2* qh_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 108);

    const uint4 qv = __ldg(qs_p + ((int64_t) kb * 4 + h4) * R + row);
    const uint4 sg_cur = __ldg(sg_p + ((int64_t) kb * 2 + (h4 >> 1)) * R + row);
    const uint2 qh2 = __ldg(qh_p + (int64_t) kb * R + row);
    const uint32_t sc32 = __ldg(sc_p + (int64_t) kb * R + row);
    const float d_val = __half2float(__ldg(d_p + (int64_t) kb * R + row));

    const uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
    const uint32_t sgs[2] = { (h4 & 1) ? sg_cur.z : sg_cur.x, (h4 & 1) ? sg_cur.w : sg_cur.y };

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int ib = h4 * 2 + sub;
        const float ls = d_val * (float) (1 + 2 * ((sc32 >> (4 * ib)) & 0x0Fu));
        const uint32_t qh_b = (((ib < 4) ? qh2.x : qh2.y) >> (8 * (ib & 3))) & 0xFFu;
        const uint32_t s_ib = sgs[sub];
        const uint32_t qw0 = qws[sub * 2 + 0];
        const uint32_t qw1 = qws[sub * 2 + 1];

        float bsum[TM];
#pragma unroll
        for (int m = 0; m < TM; ++m) bsum[m] = 0.0f;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qw0 : qw1;
            const int sh = 16 * (l & 1);
            const uint2 g0 = __ldg(g_grid_h2 + (((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l + 0)) & 1u) << 8)));
            const uint2 g1 = __ldg(g_grid_h2 + (((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8)));
            const uint32_t sb = (s_ib >> (8 * l)) & 0xFFu;

            const uint32_t u0 = g0.x ^ (((sb & 0x01u) << 15) | ((sb & 0x02u) << 30));
            const uint32_t u1 = g0.y ^ (((sb & 0x04u) << 13) | ((sb & 0x08u) << 28));
            const uint32_t u2 = g1.x ^ (((sb & 0x10u) << 11) | ((sb & 0x20u) << 26));
            const uint32_t u3 = g1.y ^ (((sb & 0x40u) <<  9) | ((sb & 0x80u) << 24));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));

            const int off = kb * 256 + ib * 32 + l * 8;
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                const float4 xa = __ldg(reinterpret_cast<const float4*>(x_ptrs[m] + off));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(x_ptrs[m] + off + 4));
                bsum[m] = fmaf(f0.x, xa.x, bsum[m]);
                bsum[m] = fmaf(f0.y, xa.y, bsum[m]);
                bsum[m] = fmaf(f1.x, xa.z, bsum[m]);
                bsum[m] = fmaf(f1.y, xa.w, bsum[m]);
                bsum[m] = fmaf(f2.x, xb.x, bsum[m]);
                bsum[m] = fmaf(f2.y, xb.y, bsum[m]);
                bsum[m] = fmaf(f3.x, xb.z, bsum[m]);
                bsum[m] = fmaf(f3.y, xb.w, bsum[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = fmaf(ls, bsum[m], acc[m]);
    }
}

// Compute dot of 1 full IQ3_S super-block (256 weights) via uniform __ldg L1 broadcast (ZERO sX SMEM!).
template <int TM>
__device__ __forceinline__ void iq3s_soa_block_dot_ldg(
    const uint8_t* __restrict__ w_soa, int64_t R, int64_t N_tot, int kb, int row,
    const uint2* __restrict__ g_grid_h2, const float* const (&x_ptrs)[TM],
    float (&acc)[TM]) {
    const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
    const uint4* sg_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 64);
    const uint2* qh_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 96);
    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
    const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 108);

    const uint2 qh2 = __ldg(qh_p + (int64_t) kb * R + row);
    const uint32_t sc32 = __ldg(sc_p + (int64_t) kb * R + row);
    const float d_val = __half2float(__ldg(d_p + (int64_t) kb * R + row));

    uint4 sg_cur = make_uint4(0, 0, 0, 0);
#pragma unroll 1
    for (int h4 = 0; h4 < 4; ++h4) {
        const uint4 qv = __ldg(qs_p + ((int64_t) kb * 4 + h4) * R + row);
        if ((h4 & 1) == 0) sg_cur = __ldg(sg_p + ((int64_t) kb * 2 + (h4 >> 1)) * R + row);
        const uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        const uint32_t sgs[2] = { (h4 & 1) ? sg_cur.z : sg_cur.x, (h4 & 1) ? sg_cur.w : sg_cur.y };

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ib = h4 * 2 + sub;
            const float ls = d_val * (float) (1 + 2 * ((sc32 >> (4 * ib)) & 0x0Fu));
            const uint32_t qh_b = (((ib < 4) ? qh2.x : qh2.y) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t s_ib = sgs[sub];
            const uint32_t qw0 = qws[sub * 2 + 0];
            const uint32_t qw1 = qws[sub * 2 + 1];

            float bsum[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) bsum[m] = 0.0f;

#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qw = (l < 2) ? qw0 : qw1;
                const int sh = 16 * (l & 1);
                const uint2 g0 = __ldg(g_grid_h2 + (((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l + 0)) & 1u) << 8)));
                const uint2 g1 = __ldg(g_grid_h2 + (((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8)));
                const uint32_t sb = (s_ib >> (8 * l)) & 0xFFu;

                const uint32_t u0 = g0.x ^ (((sb & 0x01u) << 15) | ((sb & 0x02u) << 30));
                const uint32_t u1 = g0.y ^ (((sb & 0x04u) << 13) | ((sb & 0x08u) << 28));
                const uint32_t u2 = g1.x ^ (((sb & 0x10u) << 11) | ((sb & 0x20u) << 26));
                const uint32_t u3 = g1.y ^ (((sb & 0x40u) <<  9) | ((sb & 0x80u) << 24));
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));

                const int off = kb * 256 + ib * 32 + l * 8;
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    const float4 xa = __ldg(reinterpret_cast<const float4*>(x_ptrs[m] + off));
                    const float4 xb = __ldg(reinterpret_cast<const float4*>(x_ptrs[m] + off + 4));
                    bsum[m] = fmaf(f0.x, xa.x, bsum[m]);
                    bsum[m] = fmaf(f0.y, xa.y, bsum[m]);
                    bsum[m] = fmaf(f1.x, xa.z, bsum[m]);
                    bsum[m] = fmaf(f1.y, xa.w, bsum[m]);
                    bsum[m] = fmaf(f2.x, xb.x, bsum[m]);
                    bsum[m] = fmaf(f2.y, xb.y, bsum[m]);
                    bsum[m] = fmaf(f3.x, xb.z, bsum[m]);
                    bsum[m] = fmaf(f3.y, xb.w, bsum[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) acc[m] = fmaf(ls, bsum[m], acc[m]);
        }
    }
}

// 8-row x (4*N_WARPS)-K Coalesced Dense SoA IQ3_S GEMV: 128B exact cache-line coalescing on qs & signs,
// ZERO sX SMEM (uniform L1 broadcast), 4x MORE CTAs to saturate all 82 SMs on 512/2048/4096 shapes!
template <int TM, int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32)
iq3s_soa_gemv_8r_kernel(const uint8_t* __restrict__ w_soa, const uint2* __restrict__ g_grid,
                        const float* __restrict__ x, float* __restrict__ y,
                        int n_in, int n_out, int ncols) {
    __shared__ float s_red[N_WARPS][TM][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_loc = t & 7;
    const int k_id = t >> 3;
    const int row = (int) blockIdx.x * 8 + r_loc;
    const int m0 = (int) blockIdx.y * TM;
    const int M = min(TM, ncols - m0);
    if (M <= 0) return;

    const int64_t R = n_out;
    const int64_t NB = n_in / 256;
    const int64_t N_tot = R * NB;
    const int n_qblk = (int) NB * 4;

    const float* x_ptrs[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) x_ptrs[m] = x + (size_t) (m0 + min(m, M - 1)) * n_in;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        for (int qb = k_id; qb < n_qblk; qb += N_WARPS * 4) {
            iq3s_soa_qblk_dot_ldg<TM>(w_soa, R, N_tot, qb >> 2, qb & 3, row, g_grid, x_ptrs, acc);
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        if (lane < 8) s_red[warp][m][lane] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < 8 && (int) blockIdx.x * 8 + lane < n_out) {
        const int out_row = (int) blockIdx.x * 8 + lane;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < N_WARPS; ++w) s += s_red[w][m][lane];
                y[(size_t) (m0 + m) * n_out + out_row] = s;
            }
        }
    }
}

// Fused 8-row x 32-K Shared Expert SoA IQ3_S Gate+Up+SwiGLU: 64 CTAs on n_ff=512 (4x GPU sat), ZERO gate/up roundtrip!
template <int TM>
__global__ void __launch_bounds__(256)
iq3s_soa_shexp_gu_silu_8r_kernel(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                 const uint2* __restrict__ g_grid, const float* __restrict__ x,
                                 float* __restrict__ h_out, int n_in, int n_ff, int ncols) {
    __shared__ float s_g[8][TM][8];
    __shared__ float s_u[8][TM][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_loc = t & 7, k_id = t >> 3;
    const int row = (int) blockIdx.x * 8 + r_loc;
    const int m0 = (int) blockIdx.y * TM;
    const int M = min(TM, ncols - m0);
    if (M <= 0) return;

    const int64_t R = n_ff, NB = n_in / 256, N_tot = R * NB;
    const int n_qblk = (int) NB * 4;
    const float* x_ptrs[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) x_ptrs[m] = x + (size_t) (m0 + min(m, M - 1)) * n_in;

    float ga[TM], ua[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    if (row < n_ff) {
        for (int qb = k_id; qb < n_qblk; qb += 32) {
            iq3s_soa_qblk_dot_ldg<TM>(w_gate, R, N_tot, qb >> 2, qb & 3, row, g_grid, x_ptrs, ga);
            iq3s_soa_qblk_dot_ldg<TM>(w_up, R, N_tot, qb >> 2, qb & 3, row, g_grid, x_ptrs, ua);
        }
    }
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = ga[m], u = ua[m];
        g += __shfl_xor_sync(0xFFFFFFFFu, g, 8); g += __shfl_xor_sync(0xFFFFFFFFu, g, 16);
        u += __shfl_xor_sync(0xFFFFFFFFu, u, 8); u += __shfl_xor_sync(0xFFFFFFFFu, u, 16);
        if (lane < 8) { s_g[warp][m][lane] = g; s_u[warp][m][lane] = u; }
    }
    __syncthreads();
    if (warp == 0 && lane < 8 && (int) blockIdx.x * 8 + lane < n_ff) {
        const int out_row = (int) blockIdx.x * 8 + lane;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) { gv += s_g[w][m][lane]; uv += s_u[w][m][lane]; }
                h_out[(size_t) (m0 + m) * n_ff + out_row] = p2_silu(gv) * uv;
            }
        }
    }
}



// K-parallel SoA IQ3_S -> FP16 dequantizer: L1 grid LUT + coalesced SMEM transpose!
__global__ void __launch_bounds__(256)
iq3s_soa_dequant_f16_kernel(const uint8_t* __restrict__ w_soa, const uint2* __restrict__ g_grid,
                            int total_R, int r0, int n_rows, int NB, uint16_t* __restrict__ dst) {
    __shared__ __align__(16) __half2 sOut[8][32][18];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row_base = (int) blockIdx.x * 32;
    const int rel_row = row_base + lane;
    const int kb = (int) blockIdx.y;
    const int ib = warp;
    if (kb >= NB) return;
    const int64_t R = total_R, N_tot = R * NB;

    if (rel_row < n_rows) {
        const int row = r0 + rel_row;
        const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
        const uint4* sg_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 64);
        const uint2* qh_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 96);
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
        const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 108);

        const uint4 qv = __ldg(qs_p + ((int64_t) kb * 4 + (ib >> 1)) * R + row);
        const uint4 sgv = __ldg(sg_p + ((int64_t) kb * 2 + (ib >> 2)) * R + row);
        const uint2 qh2 = __ldg(qh_p + (int64_t) kb * R + row);
        const uint32_t sc32 = __ldg(sc_p + (int64_t) kb * R + row);
        const __half2 ls2 = __float2half2_rn(__half2float(__ldg(d_p + (int64_t) kb * R + row))
                                             * (float) (1 + 2 * ((sc32 >> (4 * ib)) & 0x0Fu)));

        const uint32_t qw0 = (ib & 1) ? qv.z : qv.x;
        const uint32_t qw1 = (ib & 1) ? qv.w : qv.y;
        const uint32_t s_ib = ((ib & 3) == 0) ? sgv.x : ((ib & 3) == 1) ? sgv.y : ((ib & 3) == 2) ? sgv.z : sgv.w;
        const uint32_t qh_b = (((ib < 4) ? qh2.x : qh2.y) >> (8 * (ib & 3))) & 0xFFu;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qw0 : qw1;
            const int sh = 16 * (l & 1);
            const uint2 g0 = __ldg(g_grid + (((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l + 0)) & 1u) << 8)));
            const uint2 g1 = __ldg(g_grid + (((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8)));
            const uint32_t sb = (s_ib >> (8 * l)) & 0xFFu;
            const uint32_t u0 = g0.x ^ (((sb & 0x01u) << 15) | ((sb & 0x02u) << 30));
            const uint32_t u1 = g0.y ^ (((sb & 0x04u) << 13) | ((sb & 0x08u) << 28));
            const uint32_t u2 = g1.x ^ (((sb & 0x10u) << 11) | ((sb & 0x20u) << 26));
            const uint32_t u3 = g1.y ^ (((sb & 0x40u) <<  9) | ((sb & 0x80u) << 24));
            sOut[ib][lane][l * 4 + 0] = __hmul2(*reinterpret_cast<const __half2*>(&u0), ls2);
            sOut[ib][lane][l * 4 + 1] = __hmul2(*reinterpret_cast<const __half2*>(&u1), ls2);
            sOut[ib][lane][l * 4 + 2] = __hmul2(*reinterpret_cast<const __half2*>(&u2), ls2);
            sOut[ib][lane][l * 4 + 3] = __hmul2(*reinterpret_cast<const __half2*>(&u3), ls2);
        }
    }
    __syncthreads();
    const int col4 = (lane & 3) * 4;
    const int r_in = lane >> 2;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int rr = pass * 8 + r_in;
        if (row_base + rr < n_rows) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 1]);
            v.z = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 2]);
            v.w = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 3]);
            __half2* out2 = reinterpret_cast<__half2*>(dst) + ((size_t) (row_base + rr) * NB + kb) * 128 + ib * 16 + col4;
            *reinterpret_cast<uint4*>(out2) = v;
        }
    }
}

__global__ void __launch_bounds__(256)
iq3s_soa_dequant_gu_f16_kernel(const uint8_t* __restrict__ gate_soa, const uint8_t* __restrict__ up_soa,
                               const uint2* __restrict__ g_grid, int n_ff, int NB, uint16_t* __restrict__ dst) {
    __shared__ __align__(16) __half2 sOut[8][32][18];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row_base = (int) blockIdx.x * 32;
    const int row = row_base + lane;
    const int kb = (int) blockIdx.y;
    const int is_up = (int) blockIdx.z;
    const int ib = warp;
    if (kb >= NB) return;

    if (row < n_ff) {
        const uint8_t* w_soa = is_up ? up_soa : gate_soa;
        const int64_t R = n_ff, N_tot = R * NB;
        const uint4* qs_p = reinterpret_cast<const uint4*>(w_soa);
        const uint4* sg_p = reinterpret_cast<const uint4*>(w_soa + N_tot * 64);
        const uint2* qh_p = reinterpret_cast<const uint2*>(w_soa + N_tot * 96);
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(w_soa + N_tot * 104);
        const half* d_p = reinterpret_cast<const half*>(w_soa + N_tot * 108);

        const uint4 qv = __ldg(qs_p + ((int64_t) kb * 4 + (ib >> 1)) * R + row);
        const uint4 sgv = __ldg(sg_p + ((int64_t) kb * 2 + (ib >> 2)) * R + row);
        const uint2 qh2 = __ldg(qh_p + (int64_t) kb * R + row);
        const uint32_t sc32 = __ldg(sc_p + (int64_t) kb * R + row);
        const __half2 ls2 = __float2half2_rn(__half2float(__ldg(d_p + (int64_t) kb * R + row))
                                             * (float) (1 + 2 * ((sc32 >> (4 * ib)) & 0x0Fu)));

        const uint32_t qw0 = (ib & 1) ? qv.z : qv.x;
        const uint32_t qw1 = (ib & 1) ? qv.w : qv.y;
        const uint32_t s_ib = ((ib & 3) == 0) ? sgv.x : ((ib & 3) == 1) ? sgv.y : ((ib & 3) == 2) ? sgv.z : sgv.w;
        const uint32_t qh_b = (((ib < 4) ? qh2.x : qh2.y) >> (8 * (ib & 3))) & 0xFFu;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qw0 : qw1;
            const int sh = 16 * (l & 1);
            const uint2 g0 = __ldg(g_grid + (((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l + 0)) & 1u) << 8)));
            const uint2 g1 = __ldg(g_grid + (((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8)));
            const uint32_t sb = (s_ib >> (8 * l)) & 0xFFu;
            const uint32_t u0 = g0.x ^ (((sb & 0x01u) << 15) | ((sb & 0x02u) << 30));
            const uint32_t u1 = g0.y ^ (((sb & 0x04u) << 13) | ((sb & 0x08u) << 28));
            const uint32_t u2 = g1.x ^ (((sb & 0x10u) << 11) | ((sb & 0x20u) << 26));
            const uint32_t u3 = g1.y ^ (((sb & 0x40u) <<  9) | ((sb & 0x80u) << 24));
            sOut[ib][lane][l * 4 + 0] = __hmul2(*reinterpret_cast<const __half2*>(&u0), ls2);
            sOut[ib][lane][l * 4 + 1] = __hmul2(*reinterpret_cast<const __half2*>(&u1), ls2);
            sOut[ib][lane][l * 4 + 2] = __hmul2(*reinterpret_cast<const __half2*>(&u2), ls2);
            sOut[ib][lane][l * 4 + 3] = __hmul2(*reinterpret_cast<const __half2*>(&u3), ls2);
        }
    }
    __syncthreads();
    const int col4 = (lane & 3) * 4;
    const int r_in = lane >> 2;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int rr = pass * 8 + r_in;
        if (row_base + rr < n_ff) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 1]);
            v.z = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 2]);
            v.w = *reinterpret_cast<const uint32_t*>(&sOut[ib][rr][col4 + 3]);
            __half2* out2 = reinterpret_cast<__half2*>(dst) + ((size_t) (2 * (row_base + rr) + is_up) * NB + kb) * 128 + ib * 16 + col4;
            *reinterpret_cast<uint4*>(out2) = v;
        }
    }
}

// K-parallel Grouped MoE SoA IQ3_S Fused Gate + Up + SiLU (L1 grid LUT, ZERO spills!)
template <int TM>
__global__ void __launch_bounds__(256)
iq3s_soa_moe_gu_silu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                            const uint2* __restrict__ g_grid, int cap_groups, size_t up_off, int n_embd, int n_ff,
                            const float* __restrict__ x_f32, float* __restrict__ h_out) {
    __shared__ __align__(16) float sX[TM][2048];
    __shared__ float s_g[8][TM][32];
    __shared__ float s_u[8][TM][32];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int row = (int) blockIdx.x * 32 + lane;
    const int64_t R = n_ff, NB = n_embd / 256, N_tot = R * NB;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g));
        const uint8_t* w_gate = base;
        const uint8_t* w_up = base + up_off;

        for (int eb = e0; eb < e1; eb += TM) {
            const int M = min(TM, e1 - eb);
            float ga[TM], ua[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

            for (int kb0 = 0; kb0 < NB; kb0 += 8) {
                const int n_kb = min(8, (int) NB - kb0);
                const int n_f4 = n_kb * 64;
                for (int m = 0; m < M; ++m) {
                    const int tok = __ldg(ent_tok + eb + m);
                    const float4* src4 = reinterpret_cast<const float4*>(x_f32 + (size_t) tok * n_embd + kb0 * 256);
                    float4* dst4 = reinterpret_cast<float4*>(&sX[m][0]);
                    for (int i = t; i < n_f4; i += 256) dst4[i] = src4[i];
                }
                __syncthreads();
                if (row < n_ff && warp < n_kb) {
                    if constexpr (TM == 4) {
                        if (M == 1) {
                            float g1[1] = { ga[0] }, u1[1] = { ua[0] };
                            iq3s_soa_block_dot_smem<1>(w_gate, R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, g1);
                            iq3s_soa_block_dot_smem<1>(w_up, R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, u1);
                            ga[0] = g1[0]; ua[0] = u1[0];
                        } else if (M == 2) {
                            float g2[2] = { ga[0], ga[1] }, u2[2] = { ua[0], ua[1] };
                            iq3s_soa_block_dot_smem<2>(w_gate, R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, g2);
                            iq3s_soa_block_dot_smem<2>(w_up, R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, u2);
                            ga[0] = g2[0]; ga[1] = g2[1]; ua[0] = u2[0]; ua[1] = u2[1];
                        } else {
                            const uint8_t* ws[2] = { w_gate, w_up };
#pragma unroll 1
                            for (int gu = 0; gu < 2; ++gu) {
                                if (gu == 0) iq3s_soa_block_dot_smem<4>(ws[0], R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, ga);
                                else iq3s_soa_block_dot_smem<4>(ws[1], R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, ua);
                            }
                        }
                    } else {
                        const uint8_t* ws[2] = { w_gate, w_up };
#pragma unroll 1
                        for (int gu = 0; gu < 2; ++gu) {
                            if (gu == 0) iq3s_soa_block_dot_smem<TM>(ws[0], R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, ga);
                            else iq3s_soa_block_dot_smem<TM>(ws[1], R, N_tot, kb0 + warp, row, g_grid, &sX[0][0], 2048, warp * 256, ua);
                        }
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) { s_g[warp][m][lane] = ga[m]; s_u[warp][m][lane] = ua[m]; }
            __syncthreads();
            if (warp == 0 && row < n_ff) {
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (m < M) {
                        const float gv = s_g[0][m][lane] + s_g[1][m][lane] + s_g[2][m][lane] + s_g[3][m][lane]
                                       + s_g[4][m][lane] + s_g[5][m][lane] + s_g[6][m][lane] + s_g[7][m][lane];
                        const float uv = s_u[0][m][lane] + s_u[1][m][lane] + s_u[2][m][lane] + s_u[3][m][lane]
                                       + s_u[4][m][lane] + s_u[5][m][lane] + s_u[6][m][lane] + s_u[7][m][lane];
                        h_out[(size_t) (eb + m) * n_ff + row] = p2_silu(gv) * uv;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// K-parallel Grouped MoE SoA IQ3_S Down: SMEM FP32 sX + dynamic M=1,2,4 dispatch!
template <int TM>
__global__ void __launch_bounds__(256)
iq3s_soa_moe_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                         const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                         const uint2* __restrict__ g_grid, int cap_groups, size_t down_off, int n_embd, int n_ff,
                         const float* __restrict__ h_in, float* __restrict__ out) {
    __shared__ __align__(16) float sX[TM][512];
    __shared__ float s_red[8][TM][32];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int row = (int) blockIdx.x * 32 + lane;
    const int64_t R = n_embd, NB = n_ff / 256, N_tot = R * NB;
    const int n_qblk = (int) NB * 4;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const uint8_t* w_down = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g)) + down_off;

        for (int eb = e0; eb < e1; eb += TM) {
            const int M = min(TM, e1 - eb);
            float acc[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

            for (int kb0 = 0; kb0 < NB; kb0 += 2) {
                const int n_f4 = min(512, n_ff - kb0 * 256) / 4;
                for (int m = 0; m < M; ++m) {
                    const float4* src4 = reinterpret_cast<const float4*>(h_in + (size_t) (eb + m) * n_ff + kb0 * 256);
                    float4* dst4 = reinterpret_cast<float4*>(&sX[m][0]);
                    for (int i = t; i < n_f4; i += 256) dst4[i] = src4[i];
                }
                __syncthreads();
                const int qb = kb0 * 4 + warp;
                if (row < n_embd && qb < n_qblk) {
                    if constexpr (TM == 4) {
                        if (M == 1) {
                            float a1[1] = { acc[0] };
                            iq3s_soa_qblk_dot_smem<1>(w_down, R, N_tot, qb >> 2, qb & 3, row, g_grid, &sX[0][0], 512, warp >> 2, a1);
                            acc[0] = a1[0];
                        } else if (M == 2) {
                            float a2[2] = { acc[0], acc[1] };
                            iq3s_soa_qblk_dot_smem<2>(w_down, R, N_tot, qb >> 2, qb & 3, row, g_grid, &sX[0][0], 512, warp >> 2, a2);
                            acc[0] = a2[0]; acc[1] = a2[1];
                        } else {
                            iq3s_soa_qblk_dot_smem<4>(w_down, R, N_tot, qb >> 2, qb & 3, row, g_grid, &sX[0][0], 512, warp >> 2, acc);
                        }
                    } else {
                        iq3s_soa_qblk_dot_smem<TM>(w_down, R, N_tot, qb >> 2, qb & 3, row, g_grid, &sX[0][0], 512, warp >> 2, acc);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) s_red[warp][m][lane] = acc[m];
            __syncthreads();
            if (warp == 0 && row < n_embd) {
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (m < M) {
                        const int dst = __ldg(ent_dst + eb + m);
                        const float s = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane]
                                      + s_red[4][m][lane] + s_red[5][m][lane] + s_red[6][m][lane] + s_red[7][m][lane];
                        out[(size_t) dst * n_embd + row] = s;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// =========================================================================
// 2. ASYMMETRIC Q4_K MARLIN (ZERO 1024x CANCELLATION, Guardrail #4)
// =========================================================================
__global__ void repack_q4k_marlin_kernel(const block_q4_K* __restrict__ src, uint4* __restrict__ dst_qs,
                                         __half2* __restrict__ dst_dm, int64_t R, int64_t NB) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t N_tot = R * NB;
    if (idx >= N_tot) return;
    const int64_t row = idx / NB;
    const int64_t kb = idx % NB;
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

#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        const uint8_t* q = blk.qs + chunk * 32;
        uint8_t lo_bytes[16], hi_bytes[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            lo_bytes[i] = (uint8_t) ((q[2 * i] & 0x0Fu) | ((q[2 * i + 1] & 0x0Fu) << 4));
            hi_bytes[i] = (uint8_t) ((q[2 * i] >> 4) | (q[2 * i + 1] & 0xF0u));
        }
        uint4 u_lo, u_hi;
        std::memcpy(&u_lo, lo_bytes, 16);
        std::memcpy(&u_hi, hi_bytes, 16);
        const int64_t sb0 = kb * 8 + chunk * 2;
        const int64_t sb1 = sb0 + 1;
        dst_qs[sb0 * R + row] = u_lo;
        dst_qs[sb1 * R + row] = u_hi;
        dst_dm[sb0 * R + row] = __floats2half2_rn(d * (float) sc[chunk * 2], -dmin * (float) mn[chunk * 2]);
        dst_dm[sb1 * R + row] = __floats2half2_rn(d * (float) sc[chunk * 2 + 1], -dmin * (float) mn[chunk * 2 + 1]);
    }
}

// Guardrail #4: Exact Marlin LOP3 unpack with ZERO 1024x mantissa cancellation!
__device__ __forceinline__ __half2 q4x2_q_h2(uint32_t pair8) {
    const uint32_t raw = ((pair8 & 0x0Fu) | ((pair8 & 0xF0u) << 12)) | 0x64006400u;
    return __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1024.0f, 1024.0f));
}

__device__ __forceinline__ __half2 q4x2_marlin_h2(uint32_t pair8, __half2 d_h2, __half2 neg_m_h2) {
    return __hfma2(q4x2_q_h2(pair8), d_h2, neg_m_h2);
}

// Sub-block helper for Asymmetric Q4_K Marlin via uniform __ldg L1 broadcast (ZERO sX SMEM, exact FP32 d*(q·x) + neg_m*sum(x)!).
template <int TM>
__device__ __forceinline__ void q4k_marlin_sb_dot_ldg(
    const uint4* __restrict__ w_qs, const __half2* __restrict__ w_dm, int64_t R, int64_t sb, int row,
    const float* const (&x_ptrs)[TM], float (&acc)[TM]) {
    const uint4 qs = __ldg(w_qs + sb * R + row);
    const float2 dm_f = __half22float2(__ldg(w_dm + sb * R + row));
    const uint32_t ws[4] = { qs.x, qs.y, qs.z, qs.w };
    float qsum[TM], xsum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) { qsum[m] = 0.0f; xsum[m] = 0.0f; }
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t u = ws[wi];
        const float2 f0 = __half22float2(q4x2_q_h2((u >> 0) & 0xFFu));
        const float2 f1 = __half22float2(q4x2_q_h2((u >> 8) & 0xFFu));
        const float2 f2 = __half22float2(q4x2_q_h2((u >> 16) & 0xFFu));
        const float2 f3 = __half22float2(q4x2_q_h2((u >> 24) & 0xFFu));
        const int off = (int) sb * 32 + wi * 8;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x_ptrs[m] + off));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x_ptrs[m] + off + 4));
            qsum[m] = fmaf(f0.x, xa.x, qsum[m]);
            qsum[m] = fmaf(f0.y, xa.y, qsum[m]);
            qsum[m] = fmaf(f1.x, xa.z, qsum[m]);
            qsum[m] = fmaf(f1.y, xa.w, qsum[m]);
            qsum[m] = fmaf(f2.x, xb.x, qsum[m]);
            qsum[m] = fmaf(f2.y, xb.y, qsum[m]);
            qsum[m] = fmaf(f3.x, xb.z, qsum[m]);
            qsum[m] = fmaf(f3.y, xb.w, qsum[m]);
            xsum[m] += (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
        }
    }
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = fmaf(dm_f.x, qsum[m], fmaf(dm_f.y, xsum[m], acc[m]));
}

// 8-row x (4*N_WARPS)-K Coalesced Asymmetric Q4_K Marlin GEMV: 128B cache-line w_qs + 32B sector w_dm,
// ZERO sX SMEM (<= 2 KB SMEM even at TM=8!), 1 single weight pass for T=1..8, 4x MORE CTAs!
template <int TM, int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32)
q4k_marlin_gemv_8r_kernel(const uint4* __restrict__ w_qs, const __half2* __restrict__ w_dm,
                          const float* __restrict__ x, float* __restrict__ y,
                          int n_in, int n_out, int ncols) {
    __shared__ float s_red[N_WARPS][TM][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_loc = t & 7, k_id = t >> 3;
    const int row = (int) blockIdx.x * 8 + r_loc;
    const int m0 = (int) blockIdx.y * TM;
    const int M = min(TM, ncols - m0);
    if (M <= 0) return;

    const int64_t R = n_out;
    const int n_sb = n_in / 32;
    const float* x_ptrs[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) x_ptrs[m] = x + (size_t) (m0 + min(m, M - 1)) * n_in;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        for (int sb = k_id; sb < n_sb; sb += N_WARPS * 4) {
            q4k_marlin_sb_dot_ldg<TM>(w_qs, w_dm, R, sb, row, x_ptrs, acc);
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        if (lane < 8) s_red[warp][m][lane] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < 8 && (int) blockIdx.x * 8 + lane < n_out) {
        const int out_row = (int) blockIdx.x * 8 + lane;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < N_WARPS; ++w) s += s_red[w][m][lane];
                y[(size_t) (m0 + m) * n_out + out_row] = s;
            }
        }
    }
}

// Fused 8-row x 32-K Shared Expert Q4_K Marlin Gate+Up+SwiGLU!
template <int TM>
__global__ void __launch_bounds__(256)
q4k_marlin_shexp_gu_silu_8r_kernel(const uint4* __restrict__ g_qs, const __half2* __restrict__ g_dm,
                                   const uint4* __restrict__ u_qs, const __half2* __restrict__ u_dm,
                                   const float* __restrict__ x, float* __restrict__ h_out,
                                   int n_in, int n_ff, int ncols) {
    __shared__ float s_g[8][TM][8];
    __shared__ float s_u[8][TM][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_loc = t & 7, k_id = t >> 3;
    const int row = (int) blockIdx.x * 8 + r_loc;
    const int m0 = (int) blockIdx.y * TM;
    const int M = min(TM, ncols - m0);
    if (M <= 0) return;

    const int64_t R = n_ff;
    const int n_sb = n_in / 32;
    const float* x_ptrs[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) x_ptrs[m] = x + (size_t) (m0 + min(m, M - 1)) * n_in;

    float ga[TM], ua[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    if (row < n_ff) {
        for (int sb = k_id; sb < n_sb; sb += 32) {
            q4k_marlin_sb_dot_ldg<TM>(g_qs, g_dm, R, sb, row, x_ptrs, ga);
            q4k_marlin_sb_dot_ldg<TM>(u_qs, u_dm, R, sb, row, x_ptrs, ua);
        }
    }
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        float g = ga[m], u = ua[m];
        g += __shfl_xor_sync(0xFFFFFFFFu, g, 8); g += __shfl_xor_sync(0xFFFFFFFFu, g, 16);
        u += __shfl_xor_sync(0xFFFFFFFFu, u, 8); u += __shfl_xor_sync(0xFFFFFFFFu, u, 16);
        if (lane < 8) { s_g[warp][m][lane] = g; s_u[warp][m][lane] = u; }
    }
    __syncthreads();
    if (warp == 0 && lane < 8 && (int) blockIdx.x * 8 + lane < n_ff) {
        const int out_row = (int) blockIdx.x * 8 + lane;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < M) {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) { gv += s_g[w][m][lane]; uv += s_u[w][m][lane]; }
                h_out[(size_t) (m0 + m) * n_ff + out_row] = p2_silu(gv) * uv;
            }
        }
    }
}

// Asymmetric Q4_K Marlin Tensor-Core GEMM (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32).
// Reuses every unpacked FP16 weight tile across TM_TILES (1..4 -> 16..64 tokens!) so weights are read ONCE!
template <bool X_IS_FP16, int TM_TILES>
__global__ void __launch_bounds__(128)
q4k_marlin_tc_gemm_kernel(const uint4* __restrict__ w_qs, const __half2* __restrict__ w_dm,
                          const void* __restrict__ x_ptr, float* __restrict__ y,
                          int n_in, int n_out, int M, int ldx, int ldy) {
    constexpr int M_BLK = TM_TILES * 16;
    constexpr int XSTR = 72;   // 64 halves + 8 pad (bank-conflict-free)
    __shared__ __align__(16) __half sX[M_BLK][XSTR];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int m0 = (int) blockIdx.y * M_BLK;
    const int r_cta = (int) blockIdx.x * 32;
    const int row_b = r_cta + warp * 8 + gid;
    const int64_t R = n_out;
    const int n_sb = n_in / 32;

    float c[TM_TILES][4];
#pragma unroll
    for (int mt = 0; mt < TM_TILES; ++mt) { c[mt][0] = 0.f; c[mt][1] = 0.f; c[mt][2] = 0.f; c[mt][3] = 0.f; }

    for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
        // Stage M_BLK x 64 FP16 activations using 100% coalesced uint4 loads (8 halves/thread per 16 rows)
#pragma unroll
        for (int mt = 0; mt < TM_TILES; ++mt) {
            const int r = mt * 16 + (t >> 3), col8 = (t & 7) * 8;
            if (m0 + r < M) {
                if constexpr (X_IS_FP16) {
                    *reinterpret_cast<uint4*>(&sX[r][col8]) = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(x_ptr) + (size_t) (m0 + r) * ldx + sb0 * 32 + col8);
                } else {
                    const float4 v0 = *reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(x_ptr) + (size_t) (m0 + r) * ldx + sb0 * 32 + col8);
                    const float4 v1 = *reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(x_ptr) + (size_t) (m0 + r) * ldx + sb0 * 32 + col8 + 4);
                    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
                    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
                    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
                    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
                    *reinterpret_cast<uint4*>(&sX[r][col8]) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                }
            } else {
                *reinterpret_cast<uint4*>(&sX[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int sb = sb0 + s;
            if (sb >= n_sb) break;
            uint4 qs = make_uint4(0, 0, 0, 0);
            __half2 d_h2 = __floats2half2_rn(0.f, 0.f), m_h2 = __floats2half2_rn(0.f, 0.f);
            if (row_b < n_out) {
                qs = __ldg(w_qs + (int64_t) sb * R + row_b);
                const __half2 dm = __ldg(w_dm + (int64_t) sb * R + row_b);
                d_h2 = __low2half2(dm);
                m_h2 = __high2half2(dm);
            }
            const int sh8 = tig * 8;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k0 = s * 32 + kk * 16;
                const uint32_t w_lo = (kk == 0) ? qs.x : qs.z;
                const uint32_t w_hi = (kk == 0) ? qs.y : qs.w;
                const __half2 hb0 = q4x2_marlin_h2((w_lo >> sh8) & 0xFFu, d_h2, m_h2);
                const __half2 hb1 = q4x2_marlin_h2((w_hi >> sh8) & 0xFFu, d_h2, m_h2);
                uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&hb0), *reinterpret_cast<const uint32_t*>(&hb1) };
#pragma unroll
                for (int mt = 0; mt < TM_TILES; ++mt) {
                    const int mr = mt * 16 + gid;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(&sX[mr][k0 + 2 * tig]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&sX[mr + 8][k0 + 2 * tig]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&sX[mr][k0 + 2 * tig + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&sX[mr + 8][k0 + 2 * tig + 8]);
                    mma_f16_16816(c[mt], a, b);
                }
            }
        }
        __syncthreads();
    }

    const int col0 = r_cta + warp * 8 + 2 * tig;
    auto write_c = [&](int r, int col, float val) {
        if (r < M && col < n_out) y[(size_t) r * ldy + col] = val;
    };
#pragma unroll
    for (int mt = 0; mt < TM_TILES; ++mt) {
        write_c(m0 + mt * 16 + gid, col0, c[mt][0]);
        write_c(m0 + mt * 16 + gid, col0 + 1, c[mt][1]);
        write_c(m0 + mt * 16 + gid + 8, col0, c[mt][2]);
        write_c(m0 + mt * 16 + gid + 8, col0 + 1, c[mt][3]);
    }
}

// Coalesced Asymmetric Q4_K Marlin -> FP16 dequantizer: stages 32 rows x 32 weights in SMEM so BOTH
// weight reads (across 32 consecutive rows) AND FP16 output writes (across 32 consecutive cols) are 100% coalesced!
__global__ void __launch_bounds__(256)
q4k_marlin_dequant_f16_kernel(const uint4* __restrict__ w_qs, const __half2* __restrict__ w_dm,
                              int total_R, int r0, int n_rows, int n_sb, uint16_t* __restrict__ dst) {
    // 8 warps = 8 sub-blocks (1 super-block = 256 cols) x 32 rows/CTA
    __shared__ __align__(16) __half2 sOut[8][32][18];   // [warp=s][row=0..31][col2=0..15] (+2 pad = bank-conflict-free)
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row_base = (int) blockIdx.x * 32;
    const int sb_base = (int) blockIdx.y * 8;
    const int rel_row = row_base + lane;
    const int sb = sb_base + warp;
    if (rel_row < n_rows && sb < n_sb) {
        const int row = r0 + rel_row;
        const uint4 qs = __ldg(w_qs + (int64_t) sb * total_R + row);
        const __half2 dm = __ldg(w_dm + (int64_t) sb * total_R + row);
        const __half2 d_h2 = __low2half2(dm);
        const __half2 m_h2 = __high2half2(dm);
        const uint32_t ws[4] = { qs.x, qs.y, qs.z, qs.w };
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t u = ws[wi];
            sOut[warp][lane][wi * 4 + 0] = q4x2_marlin_h2((u >> 0) & 0xFFu, d_h2, m_h2);
            sOut[warp][lane][wi * 4 + 1] = q4x2_marlin_h2((u >> 8) & 0xFFu, d_h2, m_h2);
            sOut[warp][lane][wi * 4 + 2] = q4x2_marlin_h2((u >> 16) & 0xFFu, d_h2, m_h2);
            sOut[warp][lane][wi * 4 + 3] = q4x2_marlin_h2((u >> 24) & 0xFFu, d_h2, m_h2);
        }
    }
    __syncthreads();
    // Coalesced uint4 stores: 1 warp writes 32 rows of 1 sub-block (4 rows/step x 8 lanes = 16B/lane = 64B/row coalesced!)
    if (sb < n_sb) {
        const int col4 = (lane & 3) * 4;     // 0, 4, 8, 12 in half2 (0, 8, 16, 24 in half)
        const int r_in = lane >> 2;          // 0..7
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int rr = pass * 8 + r_in;
            if (row_base + rr < n_rows) {
                uint4 v;
                v.x = *reinterpret_cast<const uint32_t*>(&sOut[warp][rr][col4 + 0]);
                v.y = *reinterpret_cast<const uint32_t*>(&sOut[warp][rr][col4 + 1]);
                v.z = *reinterpret_cast<const uint32_t*>(&sOut[warp][rr][col4 + 2]);
                v.w = *reinterpret_cast<const uint32_t*>(&sOut[warp][rr][col4 + 3]);
                __half2* out2 = reinterpret_cast<__half2*>(dst) + ((size_t) (row_base + rr) * n_sb + sb) * 16 + col4;
                *reinterpret_cast<uint4*>(out2) = v;
            }
        }
    }
}

// K-parallel Grouped MoE Asymmetric Q4_K Marlin down projection (blk.0..4.ffn_down_exps):
// 256 threads (8 warps) over 32 consecutive output rows -> 64 CTAs/expert x 8 = 512 CTAs!
template <int TM>
__device__ __forceinline__ void q4k_marlin_sb_dot_smem(
    const uint4* __restrict__ w_qs, const __half2* __restrict__ w_dm, int64_t R, int64_t sb, int row,
    const float* __restrict__ sX, int x_stride, int s_rel, float (&acc)[TM]) {
    const uint4 qs = __ldg(w_qs + sb * R + row);
    const float2 dm_f = __half22float2(__ldg(w_dm + sb * R + row));
    const uint32_t ws[4] = { qs.x, qs.y, qs.z, qs.w };
    float qsum[TM], xsum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) { qsum[m] = 0.0f; xsum[m] = 0.0f; }
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t u = ws[wi];
        const float2 f0 = __half22float2(q4x2_q_h2((u >> 0) & 0xFFu));
        const float2 f1 = __half22float2(q4x2_q_h2((u >> 8) & 0xFFu));
        const float2 f2 = __half22float2(q4x2_q_h2((u >> 16) & 0xFFu));
        const float2 f3 = __half22float2(q4x2_q_h2((u >> 24) & 0xFFu));
        const int off = s_rel * 32 + wi * 8;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const float4 xa = *reinterpret_cast<const float4*>(sX + m * x_stride + off);
            const float4 xb = *reinterpret_cast<const float4*>(sX + m * x_stride + off + 4);
            qsum[m] = fmaf(f0.x, xa.x, qsum[m]);
            qsum[m] = fmaf(f0.y, xa.y, qsum[m]);
            qsum[m] = fmaf(f1.x, xa.z, qsum[m]);
            qsum[m] = fmaf(f1.y, xa.w, qsum[m]);
            qsum[m] = fmaf(f2.x, xb.x, qsum[m]);
            qsum[m] = fmaf(f2.y, xb.y, qsum[m]);
            qsum[m] = fmaf(f3.x, xb.z, qsum[m]);
            qsum[m] = fmaf(f3.y, xb.w, qsum[m]);
            xsum[m] += (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
        }
    }
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = fmaf(dm_f.x, qsum[m], fmaf(dm_f.y, xsum[m], acc[m]));
}

template <int TM>
__global__ void __launch_bounds__(256)
q4k_marlin_moe_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                           int cap_groups, size_t down_qs_off, size_t down_dm_off,
                           int n_embd, int n_ff, const float* __restrict__ h_in, float* __restrict__ out) {
    __shared__ __align__(16) float sX[TM][512];
    __shared__ float s_red[8][TM][32];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int row = (int) blockIdx.x * 32 + lane;
    const int64_t R = n_embd;
    const int n_sb = n_ff / 32;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g));
        const uint4* w_qs = reinterpret_cast<const uint4*>(base + down_qs_off);
        const __half2* w_dm = reinterpret_cast<const __half2*>(base + down_dm_off);

        for (int eb = e0; eb < e1; eb += TM) {
            const int M = min(TM, e1 - eb);
            float acc[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

            for (int sb0 = 0; sb0 < n_sb; sb0 += 16) {
                const int n_here = min(16, n_sb - sb0);
                const int n_f4 = n_here * 8;
                for (int m = 0; m < M; ++m) {
                    const float4* src4 = reinterpret_cast<const float4*>(h_in + (size_t) (eb + m) * n_ff + sb0 * 32);
                    float4* dst4 = reinterpret_cast<float4*>(&sX[m][0]);
                    for (int i = t; i < n_f4; i += 256) dst4[i] = src4[i];
                }
                __syncthreads();
                if (row < n_embd) {
                    if constexpr (TM == 4) {
                        if (M == 1) {
                            float a1[1] = { acc[0] };
                            for (int s = warp; s < n_here; s += 8) q4k_marlin_sb_dot_smem<1>(w_qs, w_dm, R, sb0 + s, row, &sX[0][0], 512, s, a1);
                            acc[0] = a1[0];
                        } else if (M == 2) {
                            float a2[2] = { acc[0], acc[1] };
                            for (int s = warp; s < n_here; s += 8) q4k_marlin_sb_dot_smem<2>(w_qs, w_dm, R, sb0 + s, row, &sX[0][0], 512, s, a2);
                            acc[0] = a2[0]; acc[1] = a2[1];
                        } else {
                            for (int s = warp; s < n_here; s += 8) q4k_marlin_sb_dot_smem<4>(w_qs, w_dm, R, sb0 + s, row, &sX[0][0], 512, s, acc);
                        }
                    } else {
                        for (int s = warp; s < n_here; s += 8) q4k_marlin_sb_dot_smem<TM>(w_qs, w_dm, R, sb0 + s, row, &sX[0][0], 512, s, acc);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) s_red[warp][m][lane] = acc[m];
            __syncthreads();
            if (warp == 0 && row < n_embd) {
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (m < M) {
                        const int dst = __ldg(ent_dst + eb + m);
                        const float s = s_red[0][m][lane] + s_red[1][m][lane] + s_red[2][m][lane] + s_red[3][m][lane]
                                      + s_red[4][m][lane] + s_red[5][m][lane] + s_red[6][m][lane] + s_red[7][m][lane];
                        out[(size_t) dst * n_embd + row] = s;
                    }
                }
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
            for (int i = t; i < n_f4; i += 256) dst4[i] = src4[i];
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
#pragma unroll
            for (int g = g_start; g < g_end; ++g) {
                const uint4 ql0 = __ldg(ql_p + ((int64_t) kb * 8 + g * 2 + 0) * R + row);
                const uint4 ql1 = __ldg(ql_p + ((int64_t) kb * 8 + g * 2 + 1) * R + row);
                const uint4 qh  = __ldg(qh_p + ((int64_t) kb * 4 + g) * R + row);
                const uint32_t qlw[8] = { ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w };
                const uint32_t qhw[4] = { qh.x, qh.y, qh.z, qh.w };
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float ds = d_val * (float) sc8[g * 4 + s];
                    const uint32_t qla = qlw[s * 2 + 0], qlb = qlw[s * 2 + 1], qhs = qhw[s];
                    float sub[TM];
#pragma unroll
                    for (int m = 0; m < TM; ++m) sub[m] = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t qv = (k < 2) ? (qla >> (16 * k)) : (qlb >> (16 * (k - 2)));
                        const uint32_t hv = (qhs >> (8 * k)) & 0xFFu;
                        const float w0 = (float) ((int) ((qv & 0x0Fu) | ((hv & 0x03u) << 4)) - 32);
                        const float w1 = (float) ((int) (((qv >> 4) & 0x0Fu) | (((hv >> 2) & 0x03u) << 4)) - 32);
                        const float w2 = (float) ((int) (((qv >> 8) & 0x0Fu) | (((hv >> 4) & 0x03u) << 4)) - 32);
                        const float w3 = (float) ((int) (((qv >> 12) & 0x0Fu) | (((hv >> 6) & 0x03u) << 4)) - 32);
                        const int off = my_kb_rel * 256 + g * 64 + s * 16 + k * 4;
#pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            const float4 xv = *reinterpret_cast<const float4*>(&sX[m][off]);
                            sub[m] = fmaf(w0, xv.x, sub[m]);
                            sub[m] = fmaf(w1, xv.y, sub[m]);
                            sub[m] = fmaf(w2, xv.z, sub[m]);
                            sub[m] = fmaf(w3, xv.w, sub[m]);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < TM; ++m) acc[m] = fmaf(ds, sub[m], acc[m]);
                }
            }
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
// 4. L2-RESIDENT 2-KERNEL BF16 HYPERCONNECTIONS (0 MiB OVERHEAD, GRAPH SAFE)
// =========================================================================
constexpr int HC_N = strata::core::kCompiledGeometry.n_embd;     // 2048
constexpr int HC_S = strata::core::kCompiledGeometry.hc;         // 4
constexpr int HC_D = HC_N * HC_S;                                // 8192
constexpr int HC_LR = strata::core::kCompiledGeometry.hc_lr;     // 256

struct HcBatchArgs {
    FusedGrArgs a[16];
    int T;
};

// Single-pass per-(tok, stream_c) RMSNorm -> BF16 (grid = T * 4 CTAs = 32..64 CTAs, zero second read of R!)
__global__ void __launch_bounds__(256)
hc_norm_bf16_kernel(HcBatchArgs m, uint16_t* __restrict__ xn_bf16) {
    __shared__ float part[8];
    __shared__ float s_rs;
    const int tok = (int) blockIdx.x;
    const int c = (int) blockIdx.y;
    const FusedGrArgs& a = m.a[tok];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * p2_sigmoid(a.inj_prev[c] / (float) HC_S) : 0.0f;

    // Each thread holds its 8 floats (2 float4s) of the 2048-dim stream right in registers!
    const int d0 = t * 4;
    const int d1 = d0 + 1024;
    float4 r0 = *reinterpret_cast<const float4*>(a.R + c * HC_N + d0);
    float4 r1 = *reinterpret_cast<const float4*>(a.R + c * HC_N + d1);
    if (a.apply) {
        const float4 b0 = *reinterpret_cast<const float4*>(a.bo_prev + d0);
        const float4 b1 = *reinterpret_cast<const float4*>(a.bo_prev + d1);
        r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
        r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
        r1.x = fmaf(b1.x, gw, r1.x); r1.y = fmaf(b1.y, gw, r1.y);
        r1.z = fmaf(b1.z, gw, r1.z); r1.w = fmaf(b1.w, gw, r1.w);
    }
    const float sq = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
                   + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
    const float ws = p2_warp_sum(sq);
    if (lane == 0) part[warp] = ws;
    __syncthreads();
    if (t == 0) {
        const float s = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
        s_rs = rsqrtf(s / (float) HC_N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float sc = s_rs;
    const float4 g0 = *reinterpret_cast<const float4*>(a.w_norm + c * HC_N + d0);
    const float4 g1 = *reinterpret_cast<const float4*>(a.w_norm + c * HC_N + d1);
    uint16_t* dst = xn_bf16 + (size_t) tok * HC_D + c * HC_N;
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(r0.x * g0.x * sc, r0.y * g0.y * sc);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(r0.z * g0.z * sc, r0.w * g0.w * sc);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(r1.x * g1.x * sc, r1.y * g1.y * sc);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(r1.z * g1.z * sc, r1.w * g1.w * sc);
    *reinterpret_cast<uint2*>(dst + d0) = make_uint2(*reinterpret_cast<const uint32_t*>(&o0),
                                                     *reinterpret_cast<const uint32_t*>(&o1));
    *reinterpret_cast<uint2*>(dst + d1) = make_uint2(*reinterpret_cast<const uint32_t*>(&o2),
                                                     *reinterpret_cast<const uint32_t*>(&o3));
}

// Split-K BF16 Tensor-Core gr_down + inject with 100% coalesced 128B/warp SMEM weight staging!
__global__ void __launch_bounds__(128)
hc_down_tc_splitk_kernel(HcBatchArgs m, const uint16_t* __restrict__ xn_bf16, float* __restrict__ partials) {
    constexpr int KSTEP = 64;
    constexpr int XSTR = KSTEP + 8;
    __shared__ __align__(16) uint16_t sX[16][XSTR];
    __shared__ __align__(16) uint16_t sW[32][XSTR];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const bool is_inj = (blockIdx.x == (unsigned) (HC_LR / 32));
    if (is_inj && m.a[0].w_inject == nullptr) return;
    const int r_cta = is_inj ? 0 : (int) blockIdx.x * 32;
    const int r_lim = is_inj ? HC_S : HC_LR;
    const uint16_t* wmat = is_inj ? m.a[0].w_inject : m.a[0].w_down;

    const int n_sk = (int) gridDim.y;
    const int sk = (int) blockIdx.y;
    const int k_per = HC_D / n_sk;
    const int k_start = sk * k_per;
    const int k_end = k_start + k_per;

    float c[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = k_start; k0 < k_end; k0 += KSTEP) {
        // Coalesced uint4 (16B) load of sX[16][64]
        const int xr = t >> 3, xc = (t & 7) * 8;
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (xr < m.T) xv = __ldg(reinterpret_cast<const uint4*>(xn_bf16 + (size_t) xr * HC_D + k0 + xc));
        *reinterpret_cast<uint4*>(&sX[xr][xc]) = xv;

        // 100% coalesced uint4 (16B) load of sW[32][64] (8 consecutive threads load 128B of 1 row -> 100% L2 sector efficiency!)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int wr_local = pass * 16 + (t >> 3);
            const int wr_glob = r_cta + wr_local;
            uint4 wv = make_uint4(0, 0, 0, 0);
            if (wr_glob < r_lim) wv = __ldg(reinterpret_cast<const uint4*>(wmat + (size_t) wr_glob * HC_D + k0 + xc));
            *reinterpret_cast<uint4*>(&sW[wr_local][xc]) = wv;
        }
        __syncthreads();

        if (!is_inj || warp == 0) {
            const int w_row = warp * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < KSTEP; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&sX[gid][kk + 2 * tig]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sX[gid + 8][kk + 2 * tig]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sX[gid][kk + 2 * tig + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sX[gid + 8][kk + 2 * tig + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + 2 * tig + 8]);
                mma_bf16_16816(c, a, b);
            }
        }
        __syncthreads();
    }

    if (is_inj && warp > 0) return;
    const int col0 = r_cta + warp * 8 + 2 * tig;
    const int p_off = is_inj ? HC_LR : 0;
    const int stride = HC_LR + HC_S;
    auto store_p = [&](int tok, int col, float val) {
        if (tok >= m.T || col >= r_lim) return;
        partials[((size_t) sk * m.T + tok) * stride + p_off + col] = val;
    };
    store_p(gid, col0, c[0]);
    store_p(gid, col0 + 1, c[1]);
    store_p(gid + 8, col0, c[2]);
    store_p(gid + 8, col0 + 1, c[3]);
}

// Reduce split-K partials -> L2-hot lo[T][256] + inject_out[T][4], fused directly into up_mix_tc!
// Processes 16 cols per CTA (128 CTAs across 82 SMs, 4 warps = 2 streams x 2 col-halves -> 100% coalesced uint4 loads!)
__global__ void __launch_bounds__(128)
hc_up_mix_tc_kernel(HcBatchArgs m, const float* __restrict__ partials, int n_sk) {
    constexpr int LSTR = HC_LR + 8;
    constexpr int PSTR = HC_LR + HC_S;
    constexpr int KSTEP = 64;
    constexpr int WSTR = KSTEP + 8;
    __shared__ __align__(16) uint16_t sLo[16][LSTR];
    __shared__ __align__(16) uint16_t sW[16][WSTR];
    __shared__ float sG[HC_S][16][16];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int d0 = (int) blockIdx.x * 16;

    for (int i = t; i < m.T * HC_LR; i += 128) {
        const int tok = i / HC_LR, col = i % HC_LR;
        float sum = 0.0f;
#pragma unroll
        for (int sk = 0; sk < 16; ++sk) if (sk < n_sk) sum += __ldg(partials + ((size_t) sk * m.T + tok) * PSTR + col);
        const float v = p2_silu(sum / (float) HC_S);
        const __nv_bfloat16 bv = __float2bfloat16(v);
        std::memcpy(&sLo[tok][col], &bv, 2);
        if (blockIdx.x == 0) m.a[tok].lo[col] = v;
    }
    if (blockIdx.x == 0 && m.a[0].w_inject != nullptr && t < m.T * HC_S) {
        const int tok = t / HC_S, col = t % HC_S;
        float sum = 0.0f;
#pragma unroll
        for (int sk = 0; sk < 16; ++sk) if (sk < n_sk) sum += __ldg(partials + ((size_t) sk * m.T + tok) * PSTR + HC_LR + col);
        m.a[tok].inject_out[col] = sum;
    }
    for (int r = m.T; r < 16; ++r) {
        for (int c2 = t * 2; c2 < HC_LR; c2 += 256) *reinterpret_cast<uint32_t*>(&sLo[r][c2]) = 0u;
    }
    __syncthreads();

    // 4 warps = 2 output-col halves (0..7, 8..15) x 2 K-splits (0..127, 128..255) -> OR simpler: 2 streams x 2 halves!
    // Load 16 rows x 64 BF16 in ONE pass (128 threads = 16 rows * 8 uint4s -> 100% coalesced 128B cache lines!)
    const int wr_local = t >> 3, wc = (t & 7) * 8;
    const int col_half = (warp & 1) * 8;
    const int k_half = (warp >> 1) * 128;
    __shared__ float sAcc[2][16][16];  // reduce k_half=0 and k_half=1 for each stream
    for (int stream_c = 0; stream_c < HC_S; ++stream_c) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < HC_LR; k0 += KSTEP) {
            const uint16_t* src = m.a[0].w_up + (size_t) (stream_c * HC_N + d0 + wr_local) * HC_LR + k0 + wc;
            *reinterpret_cast<uint4*>(&sW[wr_local][wc]) = __ldg(reinterpret_cast<const uint4*>(src));
            __syncthreads();
            if (k0 >= k_half && k0 < k_half + 128) {
                const int w_row = col_half + gid;
#pragma unroll
                for (int kk = 0; kk < KSTEP; kk += 16) {
                    uint32_t a[4], b[2];
                    a[0] = *reinterpret_cast<const uint32_t*>(&sLo[gid][k0 + kk + 2 * tig]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&sLo[gid + 8][k0 + kk + 2 * tig]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&sLo[gid][k0 + kk + 2 * tig + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&sLo[gid + 8][k0 + kk + 2 * tig + 8]);
                    b[0] = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + 2 * tig]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + 2 * tig + 8]);
                    mma_bf16_16816(acc, a, b);
                }
            }
            __syncthreads();
        }
        const int kh = warp >> 1;
        const int dd0 = col_half + 2 * tig;
        sAcc[kh][gid][dd0] = acc[0];
        sAcc[kh][gid][dd0 + 1] = acc[1];
        sAcc[kh][gid + 8][dd0] = acc[2];
        sAcc[kh][gid + 8][dd0 + 1] = acc[3];
        __syncthreads();
        for (int i = t; i < m.T * 16; i += 128) {
            const int tok = i >> 4, dd = i & 15;
            const float gate_logit = sAcc[0][tok][dd] + sAcc[1][tok][dd];
            const FusedGrArgs& a = m.a[tok];
            const int idx = stream_c * HC_N + d0 + dd;
            float rv = a.R[idx];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * p2_sigmoid(a.inj_prev[stream_c] / (float) HC_S), rv);
                a.R_out[idx] = rv;
            }
            const float x = rv * a.w_norm[idx] * a.rs[stream_c];
            sG[stream_c][tok][dd] = x * p2_sigmoid(gate_logit);
        }
        __syncthreads();
    }

    for (int i = t; i < m.T * 16; i += 128) {
        const int tok = i >> 4, dd = i & 15;
        const float sum = sG[0][tok][dd] + sG[1][tok][dd] + sG[2][tok][dd] + sG[3][tok][dd];
        m.a[tok].mixed[d0 + dd] = sum * (1.0f / (float) HC_S);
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
    (void) get_iq3s_grid_h2_dev();
    const int64_t NB = n_in / 256;
    const int64_t N_tot = n_rows * NB;
    if (N_tot <= 0) return;
    const unsigned blocks = (unsigned) ((N_tot + 255) / 256);
    repack_iq3s_soa_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_iq3_s*>(raw_iq3s), reinterpret_cast<uint8_t*>(dst_soa), n_rows, NB);
    check_p2("repack_iq3s_soa");
}

void sm86_iq3s_soa_gemv(const void* w_soa, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const uint2* gg = get_iq3s_grid_h2_dev();
    const unsigned gx = (unsigned) ((n_out + 7) / 8);
    const auto* w = reinterpret_cast<const uint8_t*>(w_soa);
    if (n_in <= 512) {
        if (ncols == 1) iq3s_soa_gemv_8r_kernel<1, 2><<<dim3(gx, 1), 64, 0, cs>>>(w, gg, x, y, n_in, n_out, 1);
        else if (ncols == 2) iq3s_soa_gemv_8r_kernel<2, 2><<<dim3(gx, 1), 64, 0, cs>>>(w, gg, x, y, n_in, n_out, 2);
        else iq3s_soa_gemv_8r_kernel<4, 2><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 64, 0, cs>>>(w, gg, x, y, n_in, n_out, ncols);
    } else {
        if (ncols == 1) iq3s_soa_gemv_8r_kernel<1, 8><<<dim3(gx, 1), 256, 0, cs>>>(w, gg, x, y, n_in, n_out, 1);
        else if (ncols == 2) iq3s_soa_gemv_8r_kernel<2, 8><<<dim3(gx, 1), 256, 0, cs>>>(w, gg, x, y, n_in, n_out, 2);
        else iq3s_soa_gemv_8r_kernel<4, 8><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 256, 0, cs>>>(w, gg, x, y, n_in, n_out, ncols);
    }
    check_p2("iq3s_soa_gemv");
}

void sm86_iq3s_soa_dequant_f16(const void* w_soa, int n_rows, int n_in, uint16_t* dst_f16, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const uint2* gg = get_iq3s_grid_h2_dev();
    const int NB = n_in / 256;
    const dim3 grid((unsigned) ((n_rows + 31) / 32), (unsigned) NB);
    iq3s_soa_dequant_f16_kernel<<<grid, 256, 0, cs>>>(
        reinterpret_cast<const uint8_t*>(w_soa), gg, n_rows, 0, n_rows, NB, dst_f16);
    check_p2("iq3s_soa_dequant_f16");
}

void sm86_iq3s_soa_dequant_gu_f16(const void* gate_soa, const void* up_soa, int n_ff, int n_embd, uint16_t* dst_f16,
                                  void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const uint2* gg = get_iq3s_grid_h2_dev();
    const int NB = n_embd / 256;
    const dim3 grid((unsigned) ((n_ff + 31) / 32), (unsigned) NB, 2u);
    iq3s_soa_dequant_gu_f16_kernel<<<grid, 256, 0, cs>>>(
        reinterpret_cast<const uint8_t*>(gate_soa), reinterpret_cast<const uint8_t*>(up_soa), gg, n_ff, NB, dst_f16);
    check_p2("iq3s_soa_dequant_gu_f16");
}

void sm86_iq3s_soa_moe_gu_silu(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                               const int32_t* ent_tok, int64_t cap_groups, size_t up_off, int n_embd, int n_ff,
                               const float* x_f32, float* h_out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const uint2* gg = get_iq3s_grid_h2_dev();
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_ff + 31) / 32), (unsigned) gy);
    if (cap_groups <= 8) {
        iq3s_soa_moe_gu_silu_kernel<1><<<grid, 256, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_tok, gg, (int) cap_groups, up_off, n_embd, n_ff, x_f32, h_out);
    } else {
        iq3s_soa_moe_gu_silu_kernel<4><<<grid, 256, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_tok, gg, (int) cap_groups, up_off, n_embd, n_ff, x_f32, h_out);
    }
    check_p2("iq3s_soa_moe_gu_silu");
}

void sm86_iq3s_soa_moe_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_dst, int64_t cap_groups, size_t down_off, int n_embd, int n_ff,
                            const float* h_in, float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const uint2* gg = get_iq3s_grid_h2_dev();
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_embd + 31) / 32), (unsigned) gy);
    if (cap_groups <= 8) {
        iq3s_soa_moe_down_kernel<1><<<grid, 256, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_dst, gg, (int) cap_groups, down_off, n_embd, n_ff, h_in, out);
    } else {
        iq3s_soa_moe_down_kernel<4><<<grid, 256, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_dst, gg, (int) cap_groups, down_off, n_embd, n_ff, h_in, out);
    }
    check_p2("iq3s_soa_moe_down");
}

void sm86_repack_q4k_marlin(const void* raw_q4k, void* dst_qs, void* dst_dm, int64_t n_rows, int64_t n_in,
                            void* stream) {
    const int64_t NB = n_in / 256;
    const int64_t N_tot = n_rows * NB;
    if (N_tot <= 0) return;
    const unsigned blocks = (unsigned) ((N_tot + 255) / 256);
    repack_q4k_marlin_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q4_K*>(raw_q4k), reinterpret_cast<uint4*>(dst_qs),
        reinterpret_cast<__half2*>(dst_dm), n_rows, NB);
    check_p2("repack_q4k_marlin");
}

void sm86_q4k_marlin_gemv(const void* w_qs, const void* w_dm, const float* x, float* y, int n_in, int n_out, int ncols,
                          void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (ncols > 8) {
        const unsigned gx = (unsigned) ((n_out + 31) / 32);
        if (ncols >= 48) {
            q4k_marlin_tc_gemm_kernel<false, 4><<<dim3(gx, (unsigned) ((ncols + 63) / 64)), 128, 0, cs>>>(
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), x, y, n_in, n_out, ncols,
                n_in, n_out);
        } else if (ncols >= 24) {
            q4k_marlin_tc_gemm_kernel<false, 2><<<dim3(gx, (unsigned) ((ncols + 31) / 32)), 128, 0, cs>>>(
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), x, y, n_in, n_out, ncols,
                n_in, n_out);
        } else {
            q4k_marlin_tc_gemm_kernel<false, 1><<<dim3(gx, (unsigned) ((ncols + 15) / 16)), 128, 0, cs>>>(
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), x, y, n_in, n_out, ncols,
                n_in, n_out);
        }
        check_p2("q4k_marlin_tc_gemv");
    } else {
        const unsigned gx = (unsigned) ((n_out + 7) / 8);
        const auto* qs = reinterpret_cast<const uint4*>(w_qs);
        const auto* dm = reinterpret_cast<const __half2*>(w_dm);
        if (n_in <= 512) {
            if (ncols == 1) q4k_marlin_gemv_8r_kernel<1, 4><<<dim3(gx, 1), 128, 0, cs>>>(qs, dm, x, y, n_in, n_out, 1);
            else if (ncols == 2) q4k_marlin_gemv_8r_kernel<2, 4><<<dim3(gx, 1), 128, 0, cs>>>(qs, dm, x, y, n_in, n_out, 2);
            else q4k_marlin_gemv_8r_kernel<4, 4><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 128, 0, cs>>>(qs, dm, x, y, n_in, n_out, ncols);
        } else {
            if (ncols == 1) q4k_marlin_gemv_8r_kernel<1, 8><<<dim3(gx, 1), 256, 0, cs>>>(qs, dm, x, y, n_in, n_out, 1);
            else if (ncols == 2) q4k_marlin_gemv_8r_kernel<2, 8><<<dim3(gx, 1), 256, 0, cs>>>(qs, dm, x, y, n_in, n_out, 2);
            else q4k_marlin_gemv_8r_kernel<4, 8><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 256, 0, cs>>>(qs, dm, x, y, n_in, n_out, ncols);
        }
        check_p2("q4k_marlin_gemv");
    }
}

void sm86_q4k_marlin_gemm_f16(const void* w_qs, const void* w_dm, const uint16_t* x_f16, float* y, int n_in, int n_out,
                              int M, int ldx, int ldy, void* stream) {
    if (M <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((n_out + 31) / 32);
    const int sx = ldx > 0 ? ldx : n_in, sy = ldy > 0 ? ldy : n_out;
    if (M >= 48) {
        q4k_marlin_tc_gemm_kernel<true, 4><<<dim3(gx, (unsigned) ((M + 63) / 64)), 128, 0, cs>>>(
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), x_f16, y, n_in, n_out, M, sx, sy);
    } else if (M >= 24) {
        q4k_marlin_tc_gemm_kernel<true, 2><<<dim3(gx, (unsigned) ((M + 31) / 32)), 128, 0, cs>>>(
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), x_f16, y, n_in, n_out, M, sx, sy);
    } else {
        q4k_marlin_tc_gemm_kernel<true, 1><<<dim3(gx, (unsigned) ((M + 15) / 16)), 128, 0, cs>>>(
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), x_f16, y, n_in, n_out, M, sx, sy);
    }
    check_p2("q4k_marlin_gemm_f16");
}

void sm86_q4k_marlin_dequant_f16(const void* w_qs, const void* w_dm, int n_rows, int n_in, uint16_t* dst_f16,
                                 void* stream) {
    const int n_sb = n_in / 32;
    const dim3 grid((unsigned) ((n_rows + 31) / 32), (unsigned) ((n_sb + 7) / 8));
    q4k_marlin_dequant_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half2*>(w_dm), n_rows, 0, n_rows, n_sb, dst_f16);
    check_p2("q4k_marlin_dequant_f16");
}

void sm86_q4k_marlin_moe_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                              const int32_t* ent_dst, int64_t cap_groups, size_t down_qs_off, size_t down_dm_off,
                              int n_embd, int n_ff, const float* h_in, float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0) return;
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_embd + 31) / 32), (unsigned) gy);
    if (cap_groups <= 8) {
        q4k_marlin_moe_down_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            grp_ptr, grp_start, n_groups, ent_dst, (int) cap_groups, down_qs_off, down_dm_off, n_embd, n_ff, h_in, out);
    } else {
        q4k_marlin_moe_down_kernel<4><<<grid, 256, 0, (cudaStream_t) stream>>>(
            grp_ptr, grp_start, n_groups, ent_dst, (int) cap_groups, down_qs_off, down_dm_off, n_embd, n_ff, h_in, out);
    }
    check_p2("q4k_marlin_moe_down");
}

void sm86_repack_q6k_soa_chunk(const void* raw_chunk, void* dst_soa, int64_t row0, int64_t n_rows_chunk,
                               int64_t total_rows, int64_t n_in, void* stream) {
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
    const unsigned gx = (unsigned) ((n_out + 31) / 32);
    if (ncols == 1)
        q6k_soa_gemv_kpar_kernel<1><<<dim3(gx, 1), 256, 0, cs>>>(reinterpret_cast<const uint8_t*>(w_soa), x, y, n_in, n_out, 1);
    else if (ncols == 2)
        q6k_soa_gemv_kpar_kernel<2><<<dim3(gx, 1), 256, 0, cs>>>(reinterpret_cast<const uint8_t*>(w_soa), x, y, n_in, n_out, 2);
    else if (ncols <= 4)
        q6k_soa_gemv_kpar_kernel<4><<<dim3(gx, 1), 256, 0, cs>>>(reinterpret_cast<const uint8_t*>(w_soa), x, y, n_in, n_out, ncols);
    else
        q6k_soa_gemv_kpar_kernel<8><<<dim3(gx, (unsigned) ((ncols + 7) / 8)), 256, 0, cs>>>(
            reinterpret_cast<const uint8_t*>(w_soa), x, y, n_in, n_out, ncols);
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

bool sm86_hc_2kernel_read(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream) {
    if (!a || n_tok < 2 || n_tok > 16 || !xn_scratch) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr || a[0].s_down != nullptr || a[0].s_up != nullptr)
        return false;
    HcBatchArgs m{};
    m.T = n_tok;
    for (int i = 0; i < n_tok; ++i) m.a[i] = a[i];
    cudaStream_t cs = (cudaStream_t) stream;
    // Reuse xn_scratch (n_tok * HC_D * 4 B = 512 KB for T=16):
    //   first half  (0 .. n_tok*HC_D*2 B): xn_bf16
    //   second half (n_tok*HC_D*2 B ..):   L2-hot split-K partials (8 * n_tok * 260 * 4 B <= 133 KB!)
    uint16_t* xn_bf16 = reinterpret_cast<uint16_t*>(xn_scratch);
    float* partials = xn_scratch + ((size_t) n_tok * HC_D) / 2;
    constexpr int kSk = 8;
    hc_norm_bf16_kernel<<<dim3((unsigned) n_tok, (unsigned) HC_S), 256, 0, cs>>>(m, xn_bf16);
    const unsigned down_grid = (unsigned) (HC_LR / 32) + (a[0].w_inject != nullptr ? 1u : 0u);
    hc_down_tc_splitk_kernel<<<dim3(down_grid, kSk), 128, 0, cs>>>(m, xn_bf16, partials);
    hc_up_mix_tc_kernel<<<(unsigned) (HC_N / 16), 128, 0, cs>>>(m, partials, kSk);
    check_p2("hc_2kernel_read");
    return true;
}

bool sm86_phase2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SM86_PHASE2");
        return !(v != nullptr && v[0] == '0');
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

bool sm86_try_shexp_gu_silu(const void* gate_key, const void* up_key, const float* x_f32, float* h_out,
                            int n_in, int n_ff, int ncols, void* stream) {
    if (!gate_key || !up_key || !x_f32 || !h_out || ncols <= 0 || n_ff <= 0) return false;
    Sm86DenseEntry eg, eu;
    if (!sm86_dense_lookup(gate_key, eg) || !sm86_dense_lookup(up_key, eu)) return false;
    if (eg.kind != eu.kind || eg.n_in != n_in || eg.n_out != n_ff || eu.n_in != n_in || eu.n_out != n_ff) return false;
    cudaStream_t cs = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((n_ff + 7) / 8);
    if (eg.kind == Sm86DenseKind::Iq3sSoa) {
        const uint2* gg = get_iq3s_grid_h2_dev();
        const auto* wg = reinterpret_cast<const uint8_t*>(eg.primary);
        const auto* wu = reinterpret_cast<const uint8_t*>(eu.primary);
        if (ncols == 1) iq3s_soa_shexp_gu_silu_8r_kernel<1><<<dim3(gx, 1), 256, 0, cs>>>(wg, wu, gg, x_f32, h_out, n_in, n_ff, 1);
        else if (ncols == 2) iq3s_soa_shexp_gu_silu_8r_kernel<2><<<dim3(gx, 1), 256, 0, cs>>>(wg, wu, gg, x_f32, h_out, n_in, n_ff, 2);
        else iq3s_soa_shexp_gu_silu_8r_kernel<4><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 256, 0, cs>>>(wg, wu, gg, x_f32, h_out, n_in, n_ff, ncols);
        check_p2("iq3s_soa_shexp_gu_silu");
        return true;
    }
    if (eg.kind == Sm86DenseKind::Q4kMarlin) {
        const auto* gq = reinterpret_cast<const uint4*>(eg.primary);
        const auto* gd = reinterpret_cast<const __half2*>(eg.secondary);
        const auto* uq = reinterpret_cast<const uint4*>(eu.primary);
        const auto* ud = reinterpret_cast<const __half2*>(eu.secondary);
        if (ncols == 1) q4k_marlin_shexp_gu_silu_8r_kernel<1><<<dim3(gx, 1), 256, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, 1);
        else if (ncols == 2) q4k_marlin_shexp_gu_silu_8r_kernel<2><<<dim3(gx, 1), 256, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, 2);
        else q4k_marlin_shexp_gu_silu_8r_kernel<4><<<dim3(gx, (unsigned) ((ncols + 3) / 4)), 256, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, ncols);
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
        const uint2* gg = get_iq3s_grid_h2_dev();
        const int NB = (int) (n_in / 256);
        const dim3 grid((unsigned) ((n_rows + 31) / 32), (unsigned) NB);
        iq3s_soa_dequant_f16_kernel<<<grid, 256, 0, cs>>>(
            reinterpret_cast<const uint8_t*>(e.primary), gg, e.n_out, (int) r0, (int) n_rows, NB, dst_f16);
        check_p2("try_iq3s_soa_dequant_f16");
        return true;
    }
    if (e.kind == Sm86DenseKind::Q4kMarlin) {
        const int n_sb = (int) (n_in / 32);
        const dim3 grid((unsigned) ((n_rows + 31) / 32), (unsigned) ((n_sb + 7) / 8));
        q4k_marlin_dequant_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const uint4*>(e.primary), reinterpret_cast<const __half2*>(e.secondary),
            e.n_out, (int) r0, (int) n_rows, n_sb, dst_f16);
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

}  // namespace strata::kernels
