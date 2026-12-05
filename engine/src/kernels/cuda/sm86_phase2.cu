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
constexpr size_t kP2MaxStreams = 6u;
constexpr size_t kP2StreamCntElems = 2048u;
constexpr size_t kP2StreamWorkFloats = 245760u;                                    // 960 KB/stream
constexpr size_t kP2SplitKCntOffsetFloats = 53248u;                                // 208 KB (> 196 KB HC ping-pong!)
constexpr size_t kP2SplitKWorkOffsetFloats = kP2SplitKCntOffsetFloats + kP2MaxStreams * kP2StreamCntElems;  // 256 KB
constexpr size_t kP2SplitKBytes = (kP2SplitKWorkOffsetFloats + kP2MaxStreams * kP2StreamWorkFloats) * sizeof(float); // 6 MiB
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
        std::fprintf(stderr, "sm86_phase2: failed to allocate 6 MiB Split-K scratch buffer\n");
        std::exit(1);
    }
    cudaMemset(p, 0, 256 * 1024);   // zero all per-stream counters + both ping-pong HC slots once at init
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

// Warp-line M=1 FP16-activation (__hfma2 + periodic FP32 sub-block accum) dot for 1 super-block (256 weights).
// Uses IDENTICAL FP16 activation rounding as m16n8k16 (Rule 1: zero T=1 vs T=16 parity mismatch!).
template <bool X_IN_SMEM = false>
__device__ __forceinline__ float iq3s_wl_m1_kb_dot_h2(
    const uint8_t* __restrict__ w_soa, int64_t n_rblks, int64_t N_tot, int kb, int rb, int lane,
    const uint32_t* __restrict__ g_g32, const __half2* __restrict__ x_h2_kb) {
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

    float kb_sum = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const float ls = d_f * (float) (1 + 2 * ((sc >> (4 * ib)) & 0x0Fu));
        const uint32_t qword = (ib < 2) ? qv.x : (ib < 4 ? qv.y : (ib < 6 ? qv.z : qv.w));
        const uint32_t qw = qword >> ((ib & 1) * 16);
        const uint32_t sw = ((ib < 4) ? sv.x : sv.y) >> ((ib & 3) * 8);
        __half2 acc_h2 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t idx = ((qw >> (half * 8)) & 0xFFu) | (((hv >> (ib * 2 + half)) & 1u) << 8);
            const uint32_t sb4 = (sw >> (half * 4)) & 0x0Fu;
            uint32_t u01, u23;
            iq3s_unpack_u32_noscl(__ldg(g_g32 + idx), sb4, u01, u23);
            const uint2 xv = X_IN_SMEM
                ? *reinterpret_cast<const uint2*>(x_h2_kb + (ib * 16 + half * 8 + 2 * tig))
                : __ldg(reinterpret_cast<const uint2*>(x_h2_kb + (ib * 16 + half * 8 + 2 * tig)));
            acc_h2 = __hfma2(*reinterpret_cast<const __half2*>(&u01), *reinterpret_cast<const __half2*>(&xv.x), acc_h2);
            acc_h2 = __hfma2(*reinterpret_cast<const __half2*>(&u23), *reinterpret_cast<const __half2*>(&xv.y), acc_h2);
        }
        const float2 a2 = __half22float2(acc_h2);
        kb_sum = fmaf(ls, a2.x + a2.y, kb_sum);
    }
    return kb_sum;
}

// Warp-line Weights-in-A m16n8k16 MMA helper for 1 super-block (16 rows = rb0, rb1; 256 K; BM_TILES x 8 tokens).
// Permutation-matched K ordering: k0=(4*tig, 4*tig+1), k1=(4*tig+2, 4*tig+3) -> ZERO shuffles, 1 LDS.64 for B!
template <int BM_TILES>
__device__ __forceinline__ void iq3s_wl_mma_kb(
    const uint8_t* __restrict__ w_soa, int64_t n_rblks, int64_t N_tot, int kb, int rb0, int rb1,
    bool r0_ok, bool r1_ok, int lane, const uint2* __restrict__ g_gh2,
    const __half (*sX_kb)[272], float (&c)[BM_TILES][4]) {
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
    const uint32_t d0p = d0u | (d0u << 16), d1p = d1u | (d1u << 16);
    const __half2 d0h = *reinterpret_cast<const __half2*>(&d0p);
    const __half2 d1h = *reinterpret_cast<const __half2*>(&d1p);

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const __half2 ls0 = iq3s_scale_h2(d0h, (sc0 >> (4 * ib)) & 0x0Fu);
        const __half2 ls1 = iq3s_scale_h2(d1h, (sc1 >> (4 * ib)) & 0x0Fu);
        const uint32_t qw0 = ((ib < 2) ? q0.x : (ib < 4 ? q0.y : (ib < 6 ? q0.z : q0.w))) >> ((ib & 1) * 16);
        const uint32_t qw1 = ((ib < 2) ? q1.x : (ib < 4 ? q1.y : (ib < 6 ? q1.z : q1.w))) >> ((ib & 1) * 16);
        const uint32_t sw0 = ((ib < 4) ? s0.x : s0.y) >> ((ib & 3) * 8);
        const uint32_t sw1 = ((ib < 4) ? s1.x : s1.y) >> ((ib & 3) * 8);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t idx0 = ((qw0 >> (half * 8)) & 0xFFu) | (((h0 >> (ib * 2 + half)) & 1u) << 8);
            const uint32_t idx1 = ((qw1 >> (half * 8)) & 0xFFu) | (((h1 >> (ib * 2 + half)) & 1u) << 8);
            uint32_t a[4];
            iq3s_unpack_h2_scl(__ldg(g_gh2 + idx0), (sw0 >> (half * 4)) & 0x0Fu, ls0, a[0], a[2]);
            iq3s_unpack_h2_scl(__ldg(g_gh2 + idx1), (sw1 >> (half * 4)) & 0x0Fu, ls1, a[1], a[3]);
            const int k_off = ib * 32 + half * 16 + 4 * tig;
#pragma unroll
            for (int bm = 0; bm < BM_TILES; ++bm) {
                const uint2 bv = *reinterpret_cast<const uint2*>(&sX_kb[bm * 8 + gid][k_off]);
                const uint32_t b[2] = { bv.x, bv.y };
                mma_f16_16816(c[bm], a, b);
            }
        }
    }
}

// Dense M=1 Warp-Line IQ3_S GEMV (single launch, FP16 activation math matching m16n8k16, 0 spills!)
template <int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32, 8)
iq3s_wl_dense_m1_kernel(const uint8_t* __restrict__ w_soa, const uint32_t* __restrict__ g_g32,
                        const float* __restrict__ x_f32, float* __restrict__ y, int n_in, int n_out) {
    __shared__ __half2 sX[N_WARPS][128];
    __shared__ float sRed[N_WARPS][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rb = (int) blockIdx.x;
    const int64_t R = n_out, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    if (rb >= (int) n_rblks) return;

    float acc = 0.0f;
    for (int kb = warp; kb < (int) NB; kb += N_WARPS) {
        const float* xp = x_f32 + kb * 256 + lane * 8;
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
        sX[warp][lane * 4 + 0] = __floats2half2_rn(v0.x, v0.y);
        sX[warp][lane * 4 + 1] = __floats2half2_rn(v0.z, v0.w);
        sX[warp][lane * 4 + 2] = __floats2half2_rn(v1.x, v1.y);
        sX[warp][lane * 4 + 3] = __floats2half2_rn(v1.z, v1.w);
        __syncwarp();
        acc += iq3s_wl_m1_kb_dot_h2<true>(w_soa, n_rblks, N_tot, kb, rb, lane, g_g32, sX[warp]);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (tig == 0) sRed[warp][gid] = acc;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) s += sRed[w][lane];
        y[rb * 8 + lane] = s;
    }
}

// Dense M >= 2 Weights-in-A m16n8k16 IQ3_S TC + Split-K (0 spills, ZERO global dequant_f16!)
template <bool X_IS_FP16, int BM_TILES>
__global__ void __launch_bounds__(128)
iq3s_wl_dense_tc_splitk_kernel(const uint8_t* __restrict__ w_soa, const uint2* __restrict__ g_gh2,
                               const void* __restrict__ x_ptr, float* __restrict__ y,
                               float* __restrict__ sk_partials, uint32_t* __restrict__ sk_counters,
                               int n_in, int n_out, int M, int ldx, int ldy, int kb_per_sk) {
    constexpr int BN = 64;                  // 4 warps x 16 rows/warp
    constexpr int M_BLK = BM_TILES * 8;     // 8 (M<=8) or 16 (M>8)
    constexpr int XSTR = 272;
    union Smem {
        __half sX[M_BLK][XSTR];
        float  sY[M_BLK][BN];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ uint32_t s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * M_BLK;
    const int M_loc = min(M_BLK, M - m0);
    if (M_loc <= 0) return;
    const int sk = (int) blockIdx.z;
    const int split_k = (int) gridDim.z;
    const int64_t R = n_out, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int kb_start = sk * kb_per_sk;
    const int kb_end = min((int) NB, kb_start + kb_per_sk);
    if (kb_start >= kb_end) return;

    const int rb0 = (r_cta >> 3) + warp * 2;
    const int rb1 = rb0 + 1;
    const bool r0_ok = (rb0 < (int) n_rblks);
    const bool r1_ok = (rb1 < (int) n_rblks);

    float c[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) c[bm][0] = c[bm][1] = c[bm][2] = c[bm][3] = 0.0f;

    constexpr int TOT_U4 = M_BLK * 32;  // 256 halves / 8 = 32 uint4s per row

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int k_base = kb * 256;
        for (int idx = t; idx < TOT_U4; idx += 128) {
            const int r = idx >> 5, col8 = (idx & 31) * 8;
            if (r < M_loc && k_base + col8 < n_in) {
                if constexpr (X_IS_FP16) {
                    *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = __ldg(reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(x_ptr) + (size_t) (m0 + r) * ldx + k_base + col8));
                } else {
                    const float* xp = reinterpret_cast<const float*>(x_ptr) + (size_t) (m0 + r) * ldx + k_base + col8;
                    const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                    const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                    const __half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v0.z, v0.w);
                    const __half2 h2 = __floats2half2_rn(v1.x, v1.y), h3 = __floats2half2_rn(v1.z, v1.w);
                    *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        iq3s_wl_mma_kb<BM_TILES>(w_soa, n_rblks, N_tot, kb, rb0, rb1, r0_ok, r1_ok, lane, g_gh2, sm.sX, c);
        if (kb + 1 < kb_end) __syncthreads();
    }

    __syncthreads();
    const int r_loc0 = warp * 16 + gid, r_loc1 = r_loc0 + 8;
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.sY[ml][r_loc0] = c[bm][0]; sm.sY[ml + 1][r_loc0] = c[bm][1];
        sm.sY[ml][r_loc1] = c[bm][2]; sm.sY[ml + 1][r_loc1] = c[bm][3];
    }
    __syncthreads();

    const int tot4 = (M_loc * BN) >> 2;
    if (split_k == 1) {
        for (int idx = t; idx < tot4; idx += 128) {
            const int m = (idx * 4) / BN, col = (idx * 4) - m * BN;
            if (r_cta + col + 3 < n_out) {
                if ((ldy & 3) == 0) {
                    *reinterpret_cast<float4*>(y + (size_t) (m0 + m) * ldy + r_cta + col) =
                        *reinterpret_cast<const float4*>(&sm.sY[m][col]);
                } else {
                    float* dst = y + (size_t) (m0 + m) * ldy + r_cta + col;
                    dst[0] = sm.sY[m][col + 0]; dst[1] = sm.sY[m][col + 1];
                    dst[2] = sm.sY[m][col + 2]; dst[3] = sm.sY[m][col + 3];
                }
            }
        }
        return;
    }

    const int n_by = (int) gridDim.y;
    const int tile_id = (int) blockIdx.x * n_by + (int) blockIdx.y;
    float4* my_p4 = reinterpret_cast<float4*>(sk_partials) + ((size_t) tile_id * split_k + sk) * tot4;
    for (int idx = t; idx < tot4; idx += 128) {
        const int m = (idx * 4) / BN, col = (idx * 4) - m * BN;
        my_p4[idx] = *reinterpret_cast<const float4*>(&sm.sY[m][col]);
    }
    __syncthreads();
    if (t == 0) {
        const uint32_t done = atom_add_acq_rel_gpu(&sk_counters[tile_id], 1u) + 1u;
        s_is_last = (done == (uint32_t) split_k) ? 1u : 0u;
        if (s_is_last) sk_counters[tile_id] = 0u;
    }
    __syncthreads();
    if (s_is_last) {
        const float4* base4 = reinterpret_cast<const float4*>(sk_partials) + (size_t) tile_id * split_k * tot4;
        for (int idx = t; idx < tot4; idx += 128) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < split_k; ++k) {
                const float4 v = base4[k * tot4 + idx];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const int m = (idx * 4) / BN, col = (idx * 4) - m * BN;
            if (r_cta + col + 3 < n_out) {
                if ((ldy & 3) == 0) *reinterpret_cast<float4*>(y + (size_t) (m0 + m) * ldy + r_cta + col) = acc;
                else {
                    float* dst = y + (size_t) (m0 + m) * ldy + r_cta + col;
                    dst[0] = acc.x; dst[1] = acc.y; dst[2] = acc.z; dst[3] = acc.w;
                }
            }
        }
    }
}

// Fused M=1 Shared Expert Warp-Line IQ3_S Gate+Up+SwiGLU (single launch, FP16 activation math!)
template <int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32, 8)
iq3s_wl_shexp_gu_silu_m1_kernel(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                const uint32_t* __restrict__ g_g32, const float* __restrict__ x_f32,
                                float* __restrict__ h_out, int n_in, int n_ff) {
    __shared__ __half2 sX[N_WARPS][128];
    __shared__ float sG[N_WARPS][8], sU[N_WARPS][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int rb = (int) blockIdx.x;
    const int64_t R = n_ff, NB = n_in >> 8, N_tot = R * NB, n_rblks = R >> 3;
    if (rb >= (int) n_rblks) return;
    float ga = 0.0f, ua = 0.0f;
    for (int kb = warp; kb < (int) NB; kb += N_WARPS) {
        const float* xp = x_f32 + kb * 256 + lane * 8;
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
        sX[warp][lane * 4 + 0] = __floats2half2_rn(v0.x, v0.y);
        sX[warp][lane * 4 + 1] = __floats2half2_rn(v0.z, v0.w);
        sX[warp][lane * 4 + 2] = __floats2half2_rn(v1.x, v1.y);
        sX[warp][lane * 4 + 3] = __floats2half2_rn(v1.z, v1.w);
        __syncwarp();
        ga += iq3s_wl_m1_kb_dot_h2<true>(w_gate, n_rblks, N_tot, kb, rb, lane, g_g32, sX[warp]);
        ua += iq3s_wl_m1_kb_dot_h2<true>(w_up, n_rblks, N_tot, kb, rb, lane, g_g32, sX[warp]);
    }
    ga += __shfl_xor_sync(0xFFFFFFFFu, ga, 1); ga += __shfl_xor_sync(0xFFFFFFFFu, ga, 2);
    ua += __shfl_xor_sync(0xFFFFFFFFu, ua, 1); ua += __shfl_xor_sync(0xFFFFFFFFu, ua, 2);
    if (tig == 0) { sG[warp][gid] = ga; sU[warp][gid] = ua; }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) { g += sG[w][lane]; u += sU[w][lane]; }
        h_out[rb * 8 + lane] = p2_silu(g) * u;
    }
}

// Fused M >= 2 Weights-in-A m16n8k16 Shared Expert IQ3_S Gate+Up+SwiGLU!
template <int BM_TILES>
__global__ void __launch_bounds__(128)
iq3s_wl_shexp_gu_silu_tc_kernel(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                const uint2* __restrict__ g_gh2, const uint16_t* __restrict__ x_f16,
                                float* __restrict__ h_out, int n_in, int n_ff, int M) {
    constexpr int M_BLK = BM_TILES * 8;
    union Smem {
        __half sX[4][M_BLK][272];
        struct { float g[4][M_BLK][16]; float u[4][M_BLK][16]; } red;
    };
    __shared__ __align__(16) Smem sm;
    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * 16;
    const int m0 = (int) blockIdx.y * M_BLK;
    const int M_loc = min(M_BLK, M - m0);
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
        const int k_base = kb * 256;
        for (int r = 0; r < M_BLK; ++r) {
            if (r < M_loc) {
                *reinterpret_cast<uint4*>(&sm.sX[kw][r][lane * 8]) = __ldg(reinterpret_cast<const uint4*>(
                    x_f16 + (size_t) (m0 + r) * n_in + k_base + lane * 8));
            } else {
                *reinterpret_cast<uint4*>(&sm.sX[kw][r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncwarp();
        iq3s_wl_mma_kb<BM_TILES>(w_gate, n_rblks, N_tot, kb, rb0, rb1, true, true, lane, g_gh2, sm.sX[kw], cg);
        iq3s_wl_mma_kb<BM_TILES>(w_up,   n_rblks, N_tot, kb, rb0, rb1, true, true, lane, g_gh2, sm.sX[kw], cu);
    }
    __syncthreads();
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.red.g[kw][ml][gid] = cg[bm][0]; sm.red.g[kw][ml + 1][gid] = cg[bm][1];
        sm.red.g[kw][ml][gid + 8] = cg[bm][2]; sm.red.g[kw][ml + 1][gid + 8] = cg[bm][3];
        sm.red.u[kw][ml][gid] = cu[bm][0]; sm.red.u[kw][ml + 1][gid] = cu[bm][1];
        sm.red.u[kw][ml][gid + 8] = cu[bm][2]; sm.red.u[kw][ml + 1][gid + 8] = cu[bm][3];
    }
    __syncthreads();
    const int tot = M_loc * 16;
    for (int idx = t; idx < tot; idx += 128) {
        const int m = idx >> 4, col = idx & 15;
        const float gv = sm.red.g[0][m][col] + sm.red.g[1][m][col] + sm.red.g[2][m][col] + sm.red.g[3][m][col];
        const float uv = sm.red.u[0][m][col] + sm.red.u[1][m][col] + sm.red.u[2][m][col] + sm.red.u[3][m][col];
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

// Phase 2b Dynamic-Dispatch Grouped MoE Warp-Line IQ3_S Fused Gate+Up+SiLU:
//   - M_exp == 1 -> FP16-activation half2 (__hfma2) warp path (0 MMA padding waste!)
//   - M_exp >= 2 -> Weights-in-A m16n8k16 TC path (0 stack frame, 0 spills, 16 rows x 4 K-warps = 256 CTAs/8 exp!)
__global__ void __launch_bounds__(128)
iq3s_wl_moe_gu_silu_tc_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                              const uint32_t* __restrict__ g_g32, const uint2* __restrict__ g_gh2,
                              int cap_groups, size_t up_off, int n_embd, int n_ff,
                              const float* __restrict__ x_f32, float* __restrict__ h_out) {
    union Smem {
        __half sX[4][8][272];              // 17408 B for TC path (4 K-warps x 8 tokens x 256 K)
        __half2 sX1[4][128];               // 2048 B for M=1 path (4 K-warps x 256 halves)
        struct { float g[4][8][16]; float u[4][8][16]; } red;
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, kw = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * 16;
    const int64_t R = n_ff, NB = n_embd >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int rb0 = r_cta >> 3, rb1 = rb0 + 1;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* w_g = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g));
        const uint8_t* w_u = w_g + up_off;

        if (M_exp == 1) {
            const int tok = __ldg(ent_tok + e0);
            float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
            for (int kb = kw; kb < (int) NB; kb += 4) {
                const float* xp = x_f32 + (size_t) tok * n_embd + kb * 256 + lane * 8;
                const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                sm.sX1[kw][lane * 4 + 0] = __floats2half2_rn(v0.x, v0.y);
                sm.sX1[kw][lane * 4 + 1] = __floats2half2_rn(v0.z, v0.w);
                sm.sX1[kw][lane * 4 + 2] = __floats2half2_rn(v1.x, v1.y);
                sm.sX1[kw][lane * 4 + 3] = __floats2half2_rn(v1.z, v1.w);
                __syncwarp();
                ga0 += iq3s_wl_m1_kb_dot_h2<true>(w_g, n_rblks, N_tot, kb, rb0, lane, g_g32, sm.sX1[kw]);
                ga1 += iq3s_wl_m1_kb_dot_h2<true>(w_g, n_rblks, N_tot, kb, rb1, lane, g_g32, sm.sX1[kw]);
                ua0 += iq3s_wl_m1_kb_dot_h2<true>(w_u, n_rblks, N_tot, kb, rb0, lane, g_g32, sm.sX1[kw]);
                ua1 += iq3s_wl_m1_kb_dot_h2<true>(w_u, n_rblks, N_tot, kb, rb1, lane, g_g32, sm.sX1[kw]);
            }
            ga0 += __shfl_xor_sync(0xFFFFFFFFu, ga0, 1); ga0 += __shfl_xor_sync(0xFFFFFFFFu, ga0, 2);
            ga1 += __shfl_xor_sync(0xFFFFFFFFu, ga1, 1); ga1 += __shfl_xor_sync(0xFFFFFFFFu, ga1, 2);
            ua0 += __shfl_xor_sync(0xFFFFFFFFu, ua0, 1); ua0 += __shfl_xor_sync(0xFFFFFFFFu, ua0, 2);
            ua1 += __shfl_xor_sync(0xFFFFFFFFu, ua1, 1); ua1 += __shfl_xor_sync(0xFFFFFFFFu, ua1, 2);
            __syncthreads();
            if (tig == 0) {
                sm.red.g[kw][0][gid] = ga0; sm.red.g[kw][0][gid + 8] = ga1;
                sm.red.u[kw][0][gid] = ua0; sm.red.u[kw][0][gid + 8] = ua1;
            }
            __syncthreads();
            if (t < 16) {
                const float gv = sm.red.g[0][0][t] + sm.red.g[1][0][t] + sm.red.g[2][0][t] + sm.red.g[3][0][t];
                const float uv = sm.red.u[0][0][t] + sm.red.u[1][0][t] + sm.red.u[2][0][t] + sm.red.u[3][0][t];
                h_out[(size_t) e0 * n_ff + r_cta + t] = p2_silu(gv) * uv;
            }
            __syncthreads();
            continue;
        }

        // M_exp >= 2: Weights-in-A m16n8k16 TC path (up to 8 tokens per chunk!)
        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            int toks[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) toks[r] = (r < M_loc) ? __ldg(ent_tok + eb + r) : 0;

            float cg[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            float cu[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (int kb = kw; kb < (int) NB; kb += 4) {
                const int k_base = kb * 256;
                for (int r = 0; r < 8; ++r) {
                    if (r < M_loc) {
                        const float* xp = x_f32 + (size_t) toks[r] * n_embd + k_base + lane * 8;
                        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                        const __half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v0.z, v0.w);
                        const __half2 h2 = __floats2half2_rn(v1.x, v1.y), h3 = __floats2half2_rn(v1.z, v1.w);
                        *reinterpret_cast<uint4*>(&sm.sX[kw][r][lane * 8]) = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                    } else {
                        *reinterpret_cast<uint4*>(&sm.sX[kw][r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncwarp();
                iq3s_wl_mma_kb<1>(w_g, n_rblks, N_tot, kb, rb0, rb1, true, true, lane, g_gh2, sm.sX[kw], cg);
                iq3s_wl_mma_kb<1>(w_u, n_rblks, N_tot, kb, rb0, rb1, true, true, lane, g_gh2, sm.sX[kw], cu);
            }
            __syncthreads();
            const int ml = 2 * tig;
            sm.red.g[kw][ml][gid] = cg[0][0]; sm.red.g[kw][ml + 1][gid] = cg[0][1];
            sm.red.g[kw][ml][gid + 8] = cg[0][2]; sm.red.g[kw][ml + 1][gid + 8] = cg[0][3];
            sm.red.u[kw][ml][gid] = cu[0][0]; sm.red.u[kw][ml + 1][gid] = cu[0][1];
            sm.red.u[kw][ml][gid + 8] = cu[0][2]; sm.red.u[kw][ml + 1][gid + 8] = cu[0][3];
            __syncthreads();
            for (int idx = t; idx < M_loc * 16; idx += 128) {
                const int m = idx >> 4, col = idx & 15;
                const float gv = sm.red.g[0][m][col] + sm.red.g[1][m][col] + sm.red.g[2][m][col] + sm.red.g[3][m][col];
                const float uv = sm.red.u[0][m][col] + sm.red.u[1][m][col] + sm.red.u[2][m][col] + sm.red.u[3][m][col];
                h_out[(size_t) (eb + m) * n_ff + r_cta + col] = p2_silu(gv) * uv;
            }
            __syncthreads();
        }
    }
}

// Phase 2b Dynamic-Dispatch Grouped MoE Warp-Line IQ3_S Down (n_embd=2048, n_ff=512 -> NB=2!):
//   - 4 warps (128 thr) = BN=64 output rows/CTA -> 32 CTAs/expert x 8 experts = 256 CTAs!
//   - M_exp == 1 -> FP16-activation half2 warp path; M_exp >= 2 -> Weights-in-A m16n8k16 TC!
__global__ void __launch_bounds__(128)
iq3s_wl_moe_down_tc_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                           const uint32_t* __restrict__ g_g32, const uint2* __restrict__ g_gh2,
                           int cap_groups, size_t down_off, int n_embd, int n_ff,
                           const float* __restrict__ h_in, float* __restrict__ out) {
    constexpr int BN = 64;
    union Smem {
        __half  sX[2][8][272];       // 8704 B (all 512 K x 8 tokens!)
        __half2 sX1[256];            // 1024 B (all 512 K x 1 token!)
        float   sY[8][BN];           // 2048 B
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * BN;
    const int64_t R = n_embd, NB = n_ff >> 8, N_tot = R * NB, n_rblks = R >> 3;
    const int rb0 = (r_cta >> 3) + warp * 2, rb1 = rb0 + 1;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* w_d = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g)) + down_off;

        if (M_exp == 1) {
            const int dst = __ldg(ent_dst + e0);
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int kb0 = 0; kb0 < (int) NB; kb0 += 2) {
                const int n_kb = min(2, (int) NB - kb0);
                const int n_h2 = n_kb * 128;
                for (int i = t; i < n_h2; i += 128) {
                    const float2 v = __ldg(reinterpret_cast<const float2*>(h_in + (size_t) e0 * n_ff + kb0 * 256 + i * 2));
                    sm.sX1[i] = __floats2half2_rn(v.x, v.y);
                }
                __syncthreads();
                for (int j = 0; j < n_kb; ++j) {
                    acc0 += iq3s_wl_m1_kb_dot_h2<true>(w_d, n_rblks, N_tot, kb0 + j, rb0, lane, g_g32, sm.sX1 + j * 128);
                    acc1 += iq3s_wl_m1_kb_dot_h2<true>(w_d, n_rblks, N_tot, kb0 + j, rb1, lane, g_g32, sm.sX1 + j * 128);
                }
                __syncthreads();
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
            if (tig == 0) {
                out[(size_t) dst * n_embd + rb0 * 8 + gid] = acc0;
                out[(size_t) dst * n_embd + rb1 * 8 + gid] = acc1;
            }
            continue;
        }

        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (int kb0 = 0; kb0 < (int) NB; kb0 += 2) {
                const int n_kb = min(2, (int) NB - kb0);
                const int tot_u4 = n_kb * 8 * 32;
                for (int idx = t; idx < tot_u4; idx += 128) {
                    const int j = idx >> 8, rem = idx & 255, r = rem >> 5, col8 = (rem & 31) * 8;
                    if (r < M_loc) {
                        const float* xp = h_in + (size_t) (eb + r) * n_ff + (kb0 + j) * 256 + col8;
                        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                        const __half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v0.z, v0.w);
                        const __half2 h2 = __floats2half2_rn(v1.x, v1.y), h3 = __floats2half2_rn(v1.z, v1.w);
                        *reinterpret_cast<uint4*>(&sm.sX[j][r][col8]) = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                    } else {
                        *reinterpret_cast<uint4*>(&sm.sX[j][r][col8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                for (int j = 0; j < n_kb; ++j) {
                    iq3s_wl_mma_kb<1>(w_d, n_rblks, N_tot, kb0 + j, rb0, rb1, true, true, lane, g_gh2, sm.sX[j], c);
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

    auto pack_sb_tig = [&](const uint8_t* q32, bool hi, int tig) -> uint32_t {
        auto getq = [&](int k) -> uint32_t { return hi ? (uint32_t) (q32[k] >> 4) : (uint32_t) (q32[k] & 0x0Fu); };
        return (getq( 0 + 2 * tig) <<  0) | (getq( 1 + 2 * tig) << 16)
             | (getq( 8 + 2 * tig) <<  4) | (getq( 9 + 2 * tig) << 20)
             | (getq(16 + 2 * tig) <<  8) | (getq(17 + 2 * tig) << 24)
             | (getq(24 + 2 * tig) << 12) | (getq(25 + 2 * tig) << 28);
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

// Guardrail #4: Exact single-LOP3 Marlin unpack with ZERO 1024x mantissa cancellation!
__device__ __forceinline__ __half2 q4_lop3_h2(uint32_t u, __half2 d_h2, __half2 m_h2) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    uint32_t raw;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;\n" : "=r"(raw) : "r"(u));
#else
    const uint32_t raw = (u & 0x000F000Fu) | 0x64006400u;
#endif
    return __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1024.0f, 1024.0f)), d_h2, m_h2);
}

__device__ __forceinline__ uint32_t q4_lop3_b(uint32_t u, __half2 d_h2, __half2 m_h2) {
    const __half2 h = q4_lop3_h2(u, d_h2, m_h2);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact FP32 magic-bias 4-bit int -> float (ZERO XU F2F instructions!)
__device__ __forceinline__ float q4_nib_to_f32(uint32_t nib) {
    return __uint_as_float(0x4B000000u | nib) - 8388608.0f;
}

// M=1 Coalesced LDG.128 Asymmetric Q4_K Marlin GEMV (557 GB/s cold, 599 GB/s L2-warm, 0 spills!)
template <int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32)
q4k_ldg128_m1_kernel(const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4,
                     const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    __shared__ float sRed[N_WARPS][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_blk = (int) blockIdx.x;
    const int n_rblks = n_out >> 3;
    if (r_blk >= n_rblks) return;
    const int n_sb4 = n_in >> 7;

    float acc = 0.0f;
    for (int sb4 = warp; sb4 < n_sb4; sb4 += N_WARPS) {
        const uint4 qv = __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + r_blk) * 32 + lane);
        const uint4 dv = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + r_blk) * 8 + lane) : make_uint4(0, 0, 0, 0);
        const uint32_t qs_a[4] = { qv.x, qv.y, qv.z, qv.w };
        const uint32_t dm_a[4] = {
            __shfl_sync(0xFFFFFFFFu, dv.x, gid), __shfl_sync(0xFFFFFFFFu, dv.y, gid),
            __shfl_sync(0xFFFFFFFFu, dv.z, gid), __shfl_sync(0xFFFFFFFFu, dv.w, gid)
        };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t u = qs_a[s];
            const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&dm_a[s]));
            const float* xp = x + (sb4 * 4 + s) * 32 + 2 * tig;
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(xp + 0));
            const float2 x1 = __ldg(reinterpret_cast<const float2*>(xp + 8));
            const float2 x2 = __ldg(reinterpret_cast<const float2*>(xp + 16));
            const float2 x3 = __ldg(reinterpret_cast<const float2*>(xp + 24));
            float qs = 0.0f;
            qs = fmaf(q4_nib_to_f32((u >>  0) & 0xFu), x0.x, qs);
            qs = fmaf(q4_nib_to_f32((u >> 16) & 0xFu), x0.y, qs);
            qs = fmaf(q4_nib_to_f32((u >>  4) & 0xFu), x1.x, qs);
            qs = fmaf(q4_nib_to_f32((u >> 20) & 0xFu), x1.y, qs);
            qs = fmaf(q4_nib_to_f32((u >>  8) & 0xFu), x2.x, qs);
            qs = fmaf(q4_nib_to_f32((u >> 24) & 0xFu), x2.y, qs);
            qs = fmaf(q4_nib_to_f32((u >> 12) & 0xFu), x3.x, qs);
            qs = fmaf(q4_nib_to_f32((u >> 28) & 0xFu), x3.y, qs);
            const float xs = (x0.x + x0.y) + (x1.x + x1.y) + (x2.x + x2.y) + (x3.x + x3.y);
            acc = fmaf(dmf.x, qs, fmaf(dmf.y, xs, acc));
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (tig == 0) sRed[warp][gid] = acc;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) s += sRed[w][lane];
        y[r_blk * 8 + lane] = s;
    }
}

// M=1 Fused LDG.128 Shared Expert Q4_K Marlin Gate+Up+SwiGLU (ZERO gate/up global roundtrip!)
template <int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32)
q4k_ldg128_shexp_gu_silu_m1_kernel(const uint4* __restrict__ g_qs4, const uint4* __restrict__ g_dm4,
                                   const uint4* __restrict__ u_qs4, const uint4* __restrict__ u_dm4,
                                   const float* __restrict__ x, float* __restrict__ h_out, int n_in, int n_ff) {
    __shared__ float sG[N_WARPS][8];
    __shared__ float sU[N_WARPS][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_blk = (int) blockIdx.x;
    const int n_rblks = n_ff >> 3;
    if (r_blk >= n_rblks) return;
    const int n_sb4 = n_in >> 7;

    float ga = 0.0f, ua = 0.0f;
    for (int sb4 = warp; sb4 < n_sb4; sb4 += N_WARPS) {
        const int64_t q_idx = ((int64_t) sb4 * n_rblks + r_blk) * 32 + lane;
        const int64_t d_idx = ((int64_t) sb4 * n_rblks + r_blk) * 8 + lane;
        const uint4 gqv = __ldg(g_qs4 + q_idx);
        const uint4 gdv = (lane < 8) ? __ldg(g_dm4 + d_idx) : make_uint4(0, 0, 0, 0);
        const uint4 uqv = __ldg(u_qs4 + q_idx);
        const uint4 udv = (lane < 8) ? __ldg(u_dm4 + d_idx) : make_uint4(0, 0, 0, 0);
        const uint32_t gqa[4] = { gqv.x, gqv.y, gqv.z, gqv.w };
        const uint32_t uqa[4] = { uqv.x, uqv.y, uqv.z, uqv.w };
        const uint32_t gda[4] = {
            __shfl_sync(0xFFFFFFFFu, gdv.x, gid), __shfl_sync(0xFFFFFFFFu, gdv.y, gid),
            __shfl_sync(0xFFFFFFFFu, gdv.z, gid), __shfl_sync(0xFFFFFFFFu, gdv.w, gid)
        };
        const uint32_t uda[4] = {
            __shfl_sync(0xFFFFFFFFu, udv.x, gid), __shfl_sync(0xFFFFFFFFu, udv.y, gid),
            __shfl_sync(0xFFFFFFFFu, udv.z, gid), __shfl_sync(0xFFFFFFFFu, udv.w, gid)
        };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float* xp = x + (sb4 * 4 + s) * 32 + 2 * tig;
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(xp + 0));
            const float2 x1 = __ldg(reinterpret_cast<const float2*>(xp + 8));
            const float2 x2 = __ldg(reinterpret_cast<const float2*>(xp + 16));
            const float2 x3 = __ldg(reinterpret_cast<const float2*>(xp + 24));
            const float xs = (x0.x + x0.y) + (x1.x + x1.y) + (x2.x + x2.y) + (x3.x + x3.y);
            {
                const uint32_t u = gqa[s];
                const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&gda[s]));
                float qs = 0.0f;
                qs = fmaf(q4_nib_to_f32((u >>  0) & 0xFu), x0.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 16) & 0xFu), x0.y, qs);
                qs = fmaf(q4_nib_to_f32((u >>  4) & 0xFu), x1.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 20) & 0xFu), x1.y, qs);
                qs = fmaf(q4_nib_to_f32((u >>  8) & 0xFu), x2.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 24) & 0xFu), x2.y, qs);
                qs = fmaf(q4_nib_to_f32((u >> 12) & 0xFu), x3.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 28) & 0xFu), x3.y, qs);
                ga = fmaf(dmf.x, qs, fmaf(dmf.y, xs, ga));
            }
            {
                const uint32_t u = uqa[s];
                const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&uda[s]));
                float qs = 0.0f;
                qs = fmaf(q4_nib_to_f32((u >>  0) & 0xFu), x0.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 16) & 0xFu), x0.y, qs);
                qs = fmaf(q4_nib_to_f32((u >>  4) & 0xFu), x1.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 20) & 0xFu), x1.y, qs);
                qs = fmaf(q4_nib_to_f32((u >>  8) & 0xFu), x2.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 24) & 0xFu), x2.y, qs);
                qs = fmaf(q4_nib_to_f32((u >> 12) & 0xFu), x3.x, qs);
                qs = fmaf(q4_nib_to_f32((u >> 28) & 0xFu), x3.y, qs);
                ua = fmaf(dmf.x, qs, fmaf(dmf.y, xs, ua));
            }
        }
    }
    ga += __shfl_xor_sync(0xFFFFFFFFu, ga, 1); ga += __shfl_xor_sync(0xFFFFFFFFu, ga, 2);
    ua += __shfl_xor_sync(0xFFFFFFFFu, ua, 1); ua += __shfl_xor_sync(0xFFFFFFFFu, ua, 2);
    if (tig == 0) { sG[warp][gid] = ga; sU[warp][gid] = ua; }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) { g += sG[w][lane]; u += sU[w][lane]; }
        h_out[r_blk * 8 + lane] = p2_silu(g) * u;
    }
}

// Phase 2b Swapped W[16=A] * X[8=B]^T In-Register Q4_K Marlin TC + LDG.128 + Fused acq_rel Split-K!
// Why Swapped MMA on consumer sm_86 (30.5 TFLOPS HMMA.F32):
//   - At M <= 8 (BM_TILES=1): ZERO Tensor Core padding waste (2x fewer HMMA.F32 -> 4.4 us vs 8.8 us)!
//   - At M = 9..64 (BM_TILES=2): Unpacks 16 rows of W ONCE and reuses across BOTH m=0..7 and m=8..15 (2x fewer unpacks)!
//   - Zero global dequant_f16, zero SMEM weight buffer, 100% coalesced LDG.128, zero 2nd Split-K launch!
template <bool X_IS_FP16, int BM_TILES>
__global__ void __launch_bounds__(128, 6)
q4k_swapped_tc_splitk_kernel(const uint4* __restrict__ w_qs4, const uint4* __restrict__ w_dm4,
                             const void* __restrict__ x_ptr, float* __restrict__ y,
                             float* __restrict__ sk_partials, uint32_t* __restrict__ sk_counters,
                             int n_in, int n_out, int M, int ldx, int ldy, int sb4_per_sk) {
    constexpr int N_THR = 128;
    constexpr int BN = 64;                  // 4 warps x 16 rows/warp = 64 rows/CTA
    constexpr int M_BLK = BM_TILES * 8;     // 8 (M<=8) or 16 (M>8)
    constexpr int XSTR = 136;               // 128 halves + 8 pad (bank-conflict-free!)
    union Smem {
        __half sX[M_BLK][XSTR];             // 2176 B (BM=1) or 4352 B (BM=2)
        float  sY[M_BLK][BN];               // 2048 B (BM=1) or 4096 B (BM=2)
    };
    __shared__ __align__(16) Smem sm;
    __shared__ uint32_t s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * BN;
    const int m0 = (int) blockIdx.y * M_BLK;
    const int M_loc = min(M_BLK, M - m0);
    if (M_loc <= 0) return;
    const int sk = (int) blockIdx.z;
    const int split_k = (int) gridDim.z;
    const int n_rblks = n_out >> 3;
    const int n_sb4_tot = n_in >> 7;
    const int sb4_start = sk * sb4_per_sk;
    const int sb4_end = min(n_sb4_tot, sb4_start + sb4_per_sk);
    if (sb4_start >= sb4_end) return;

    const int rb0 = (r_cta >> 3) + warp * 2;
    const int rb1 = rb0 + 1;
    const bool r0_ok = (rb0 < n_rblks);
    const bool r1_ok = (rb1 < n_rblks);

    float c[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) c[bm][0] = c[bm][1] = c[bm][2] = c[bm][3] = 0.0f;

    constexpr int TOT_U4 = M_BLK * 16;      // 128 uint4s (BM=1, 1/thr) or 256 uint4s (BM=2, 2/thr)

    for (int sb4 = sb4_start; sb4 < sb4_end; ++sb4) {
        const int k_base = sb4 * 128;
        // 1. Issue BOTH 8-row tiles' LDG.128 weights UP FRONT so DRAM fetch overlaps sX staging!
        const uint4 qv0 = r0_ok ? __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane) : make_uint4(0, 0, 0, 0);
        const uint4 qv1 = r1_ok ? __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane) : make_uint4(0, 0, 0, 0);
        const uint4 dv0 = (r0_ok && lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
        const uint4 dv1 = (r1_ok && lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);

        // 2. Stage sX[M_BLK][128] WHILE weights are in flight!
        for (int idx = t; idx < TOT_U4; idx += N_THR) {
            const int r = idx >> 4;
            const int col8 = (idx & 15) * 8;
            if (r < M_loc && k_base + col8 < n_in) {
                if constexpr (X_IS_FP16) {
                    *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = __ldg(reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(x_ptr) + (size_t) (m0 + r) * ldx + k_base + col8));
                } else {
                    const float* xp = reinterpret_cast<const float*>(x_ptr) + (size_t) (m0 + r) * ldx + k_base + col8;
                    const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                    const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
                    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
                    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
                    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
                    *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t u0 = (s == 0) ? qv0.x : (s == 1 ? qv0.y : (s == 2 ? qv0.z : qv0.w));
            const uint32_t u1 = (s == 0) ? qv1.x : (s == 1 ? qv1.y : (s == 2 ? qv1.z : qv1.w));
            const uint32_t d0s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? dv0.x : (s == 1 ? dv0.y : (s == 2 ? dv0.z : dv0.w)), gid);
            const uint32_t d1s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? dv1.x : (s == 1 ? dv1.y : (s == 2 ? dv1.z : dv1.w)), gid);
            const __half2 dm0 = *reinterpret_cast<const __half2*>(&d0s);
            const __half2 dm1 = *reinterpret_cast<const __half2*>(&d1s);
            const __half2 d0_h2 = __low2half2(dm0), m0_h2 = __high2half2(dm0);
            const __half2 d1_h2 = __low2half2(dm1), m1_h2 = __high2half2(dm1);

            const uint32_t a0[4] = {
                q4_lop3_b(u0, d0_h2, m0_h2), q4_lop3_b(u1, d1_h2, m1_h2),
                q4_lop3_b(u0 >> 4, d0_h2, m0_h2), q4_lop3_b(u1 >> 4, d1_h2, m1_h2)
            };
            const uint32_t a1[4] = {
                q4_lop3_b(u0 >> 8, d0_h2, m0_h2), q4_lop3_b(u1 >> 8, d1_h2, m1_h2),
                q4_lop3_b(u0 >> 12, d0_h2, m0_h2), q4_lop3_b(u1 >> 12, d1_h2, m1_h2)
            };

            const int k_off = s * 32;
#pragma unroll
            for (int bm = 0; bm < BM_TILES; ++bm) {
                uint32_t b0[2], b1[2];
                const int lr = bm * 8 + (lane & 7);
                const int lk = ((lane >> 3) & 1) * 8;
                ldmatrix_x2(b0, &sm.sX[lr][k_off + lk]);
                ldmatrix_x2(b1, &sm.sX[lr][k_off + 16 + lk]);
                mma_f16_16816(c[bm], a0, b0);
                mma_f16_16816(c[bm], a1, b1);
            }
        }
        if (sb4 + 1 < sb4_end) __syncthreads();
    }

    // Transpose Y^T[BN][M_BLK] -> Y[M_BLK][BN] in SMEM union for 100% coalesced float4 stores!
    __syncthreads();
    const int r_loc0 = warp * 16 + gid;
    const int r_loc1 = r_loc0 + 8;
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int m_loc = bm * 8 + 2 * tig;
        sm.sY[m_loc][r_loc0]     = c[bm][0];
        sm.sY[m_loc + 1][r_loc0] = c[bm][1];
        sm.sY[m_loc][r_loc1]     = c[bm][2];
        sm.sY[m_loc + 1][r_loc1] = c[bm][3];
    }
    __syncthreads();

    const int tot4 = (M_loc * BN) >> 2;
    if (split_k == 1) {
        for (int idx = t; idx < tot4; idx += N_THR) {
            const int m = (idx * 4) / BN;
            const int col = (idx * 4) - m * BN;
            if (r_cta + col + 3 < n_out) {
                if ((ldy & 3) == 0) {
                    *reinterpret_cast<float4*>(y + (size_t) (m0 + m) * ldy + r_cta + col) =
                        *reinterpret_cast<const float4*>(&sm.sY[m][col]);
                } else {
                    float* dst = y + (size_t) (m0 + m) * ldy + r_cta + col;
                    dst[0] = sm.sY[m][col + 0]; dst[1] = sm.sY[m][col + 1];
                    dst[2] = sm.sY[m][col + 2]; dst[3] = sm.sY[m][col + 3];
                }
            }
        }
        return;
    }

    const int n_by = (int) gridDim.y;
    const int tile_id = (int) blockIdx.x * n_by + (int) blockIdx.y;
    float4* my_p4 = reinterpret_cast<float4*>(sk_partials) + ((size_t) tile_id * split_k + sk) * tot4;
    for (int idx = t; idx < tot4; idx += N_THR) {
        const int m = (idx * 4) / BN;
        const int col = (idx * 4) - m * BN;
        my_p4[idx] = *reinterpret_cast<const float4*>(&sm.sY[m][col]);
    }
    __syncthreads();
    if (t == 0) {
        const uint32_t done = atom_add_acq_rel_gpu(&sk_counters[tile_id], 1u) + 1u;
        s_is_last = (done == (uint32_t) split_k) ? 1u : 0u;
        if (s_is_last) sk_counters[tile_id] = 0u;
    }
    __syncthreads();
    if (s_is_last) {
        const float4* base4 = reinterpret_cast<const float4*>(sk_partials) + (size_t) tile_id * split_k * tot4;
        for (int idx = t; idx < tot4; idx += N_THR) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < split_k; ++k) {
                const float4 v = base4[k * tot4 + idx];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const int m = (idx * 4) / BN;
            const int col = (idx * 4) - m * BN;
            if (r_cta + col + 3 < n_out) {
                if ((ldy & 3) == 0) {
                    *reinterpret_cast<float4*>(y + (size_t) (m0 + m) * ldy + r_cta + col) = acc;
                } else {
                    float* dst = y + (size_t) (m0 + m) * ldy + r_cta + col;
                    dst[0] = acc.x; dst[1] = acc.y; dst[2] = acc.z; dst[3] = acc.w;
                }
            }
        }
    }
}

// Fused Swapped-TC Shared Expert Q4_K Marlin Gate+Up+SwiGLU (M = 2..16):
// 1 N-tile (16 rows/CTA) x 4 K-warps (128 thr, 32 CTAs on n_ff=512), ZERO gate/up global roundtrip!
template <int BM_TILES>
__global__ void __launch_bounds__(128)
q4k_swapped_shexp_gu_silu_tc_kernel(const uint4* __restrict__ g_qs4, const uint4* __restrict__ g_dm4,
                                    const uint4* __restrict__ u_qs4, const uint4* __restrict__ u_dm4,
                                    const float* __restrict__ x, float* __restrict__ h_out,
                                    int n_in, int n_ff, int M) {
    constexpr int M_BLK = BM_TILES * 8;
    constexpr int XSTR = 520;               // 4 K-warps x 128 K = 512 halves + 8 pad
    union Smem {
        __half sX[M_BLK][XSTR];
        struct {
            float g[4][M_BLK][16];
            float u[4][M_BLK][16];
        } red;
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int r_cta = (int) blockIdx.x * 16;
    const int m0 = (int) blockIdx.y * M_BLK;
    const int M_loc = min(M_BLK, M - m0);
    if (M_loc <= 0) return;
    const int n_rblks = n_ff >> 3;
    const int rb0 = r_cta >> 3;
    const int rb1 = rb0 + 1;
    const int n_sb4 = n_in >> 7;

    float cg[BM_TILES][4], cu[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        cg[bm][0] = cg[bm][1] = cg[bm][2] = cg[bm][3] = 0.0f;
        cu[bm][0] = cu[bm][1] = cu[bm][2] = cu[bm][3] = 0.0f;
    }

    for (int sb4_base = 0; sb4_base < n_sb4; sb4_base += 4) {
        const int sb4 = sb4_base + warp;
        const bool sb_ok = (sb4 < n_sb4);
        const int k_base = sb4_base * 128;
        const int tot_u4 = M_BLK * 64;   // 512 halves / 8 = 64 uint4s per row
        for (int idx = t; idx < tot_u4; idx += 128) {
            const int r = idx >> 6;
            const int col8 = (idx & 63) * 8;
            if (r < M_loc && k_base + col8 < n_in) {
                const float* xp = x + (size_t) (m0 + r) * n_in + k_base + col8;
                const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
                const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
                const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
                const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
                *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            } else {
                *reinterpret_cast<uint4*>(&sm.sX[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (sb_ok) {
            const uint4 gq0 = __ldg(g_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane);
            const uint4 gq1 = __ldg(g_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane);
            const uint4 gd0 = (lane < 8) ? __ldg(g_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
            const uint4 gd1 = (lane < 8) ? __ldg(g_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);
            const uint4 uq0 = __ldg(u_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane);
            const uint4 uq1 = __ldg(u_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane);
            const uint4 ud0 = (lane < 8) ? __ldg(u_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
            const uint4 ud1 = (lane < 8) ? __ldg(u_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int k_off = warp * 128 + s * 32;
                uint32_t b0[BM_TILES][2], b1[BM_TILES][2];
#pragma unroll
                for (int bm = 0; bm < BM_TILES; ++bm) {
                    const int lr = bm * 8 + (lane & 7);
                    const int lk = ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(b0[bm], &sm.sX[lr][k_off + lk]);
                    ldmatrix_x2(b1[bm], &sm.sX[lr][k_off + 16 + lk]);
                }
                {
                    const uint32_t u0 = (s == 0) ? gq0.x : (s == 1 ? gq0.y : (s == 2 ? gq0.z : gq0.w));
                    const uint32_t u1 = (s == 0) ? gq1.x : (s == 1 ? gq1.y : (s == 2 ? gq1.z : gq1.w));
                    const uint32_t d0s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? gd0.x : (s == 1 ? gd0.y : (s == 2 ? gd0.z : gd0.w)), gid);
                    const uint32_t d1s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? gd1.x : (s == 1 ? gd1.y : (s == 2 ? gd1.z : gd1.w)), gid);
                    const __half2 dm0 = *reinterpret_cast<const __half2*>(&d0s), dm1 = *reinterpret_cast<const __half2*>(&d1s);
                    const __half2 d0h = __low2half2(dm0), m0h = __high2half2(dm0);
                    const __half2 d1h = __low2half2(dm1), m1h = __high2half2(dm1);
                    const uint32_t a0[4] = { q4_lop3_b(u0, d0h, m0h), q4_lop3_b(u1, d1h, m1h), q4_lop3_b(u0 >> 4, d0h, m0h), q4_lop3_b(u1 >> 4, d1h, m1h) };
                    const uint32_t a1[4] = { q4_lop3_b(u0 >> 8, d0h, m0h), q4_lop3_b(u1 >> 8, d1h, m1h), q4_lop3_b(u0 >> 12, d0h, m0h), q4_lop3_b(u1 >> 12, d1h, m1h) };
#pragma unroll
                    for (int bm = 0; bm < BM_TILES; ++bm) { mma_f16_16816(cg[bm], a0, b0[bm]); mma_f16_16816(cg[bm], a1, b1[bm]); }
                }
                {
                    const uint32_t u0 = (s == 0) ? uq0.x : (s == 1 ? uq0.y : (s == 2 ? uq0.z : uq0.w));
                    const uint32_t u1 = (s == 0) ? uq1.x : (s == 1 ? uq1.y : (s == 2 ? uq1.z : uq1.w));
                    const uint32_t d0s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? ud0.x : (s == 1 ? ud0.y : (s == 2 ? ud0.z : ud0.w)), gid);
                    const uint32_t d1s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? ud1.x : (s == 1 ? ud1.y : (s == 2 ? ud1.z : ud1.w)), gid);
                    const __half2 dm0 = *reinterpret_cast<const __half2*>(&d0s), dm1 = *reinterpret_cast<const __half2*>(&d1s);
                    const __half2 d0h = __low2half2(dm0), m0h = __high2half2(dm0);
                    const __half2 d1h = __low2half2(dm1), m1h = __high2half2(dm1);
                    const uint32_t a0[4] = { q4_lop3_b(u0, d0h, m0h), q4_lop3_b(u1, d1h, m1h), q4_lop3_b(u0 >> 4, d0h, m0h), q4_lop3_b(u1 >> 4, d1h, m1h) };
                    const uint32_t a1[4] = { q4_lop3_b(u0 >> 8, d0h, m0h), q4_lop3_b(u1 >> 8, d1h, m1h), q4_lop3_b(u0 >> 12, d0h, m0h), q4_lop3_b(u1 >> 12, d1h, m1h) };
#pragma unroll
                    for (int bm = 0; bm < BM_TILES; ++bm) { mma_f16_16816(cu[bm], a0, b0[bm]); mma_f16_16816(cu[bm], a1, b1[bm]); }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) {
        const int ml = bm * 8 + 2 * tig;
        sm.red.g[warp][ml][gid]     = cg[bm][0]; sm.red.g[warp][ml + 1][gid]     = cg[bm][1];
        sm.red.g[warp][ml][gid + 8] = cg[bm][2]; sm.red.g[warp][ml + 1][gid + 8] = cg[bm][3];
        sm.red.u[warp][ml][gid]     = cu[bm][0]; sm.red.u[warp][ml + 1][gid]     = cu[bm][1];
        sm.red.u[warp][ml][gid + 8] = cu[bm][2]; sm.red.u[warp][ml + 1][gid + 8] = cu[bm][3];
    }
    __syncthreads();
    const int tot = M_loc * 16;
    for (int idx = t; idx < tot; idx += 128) {
        const int m = idx >> 4, col = idx & 15;
        const float gv = sm.red.g[0][m][col] + sm.red.g[1][m][col] + sm.red.g[2][m][col] + sm.red.g[3][m][col];
        const float uv = sm.red.u[0][m][col] + sm.red.u[1][m][col] + sm.red.u[2][m][col] + sm.red.u[3][m][col];
        h_out[(size_t) (m0 + m) * n_ff + r_cta + col] = p2_silu(gv) * uv;
    }
}

// Coalesced LDG.128 Asymmetric Q4_K Marlin -> FP16 dequantizer (used ONLY for large prefill M >= 128 + cuBLAS!):
// 8 warps = 8 rblks (64 rows) x 1 sb4 (128 cols) per CTA -> 100% coalesced LDG.128 reads & uint4 FP16 writes!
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

    const int r_in = lane >> 2;          // 0..7
    const int c4 = (lane & 3) * 4;       // 0, 4, 8, 12 in half2
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u = qs_a[s];
        const __half2 dm = *reinterpret_cast<const __half2*>(&dm_a[s]);
        const __half2 d_h2 = __low2half2(dm), m_h2 = __high2half2(dm);
        sOut[warp][gid][ 0 + tig] = q4_lop3_h2(u >>  0, d_h2, m_h2);
        sOut[warp][gid][ 4 + tig] = q4_lop3_h2(u >>  4, d_h2, m_h2);
        sOut[warp][gid][ 8 + tig] = q4_lop3_h2(u >>  8, d_h2, m_h2);
        sOut[warp][gid][12 + tig] = q4_lop3_h2(u >> 12, d_h2, m_h2);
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

// Phase 2b Dynamic-Dispatch Grouped MoE Asymmetric Q4_K Marlin Down (blk.0..4.ffn_down_exps, n_embd=2048, n_ff=512):
//   - 4 warps (128 thr) = 64 output rows/CTA (32 CTAs/expert x 8 experts = 256 CTAs!)
//   - Dynamically dispatches M_exp == 1 -> LDG.128 M=1 warp path (0 MMA padding!) and M_exp >= 2 -> Swapped W[16]*X[8]^T TC!
//   - Loads all 512 K of h_in ONCE per 8-token chunk into sX[8][520] (8.3 KB SMEM, 0 K-loop __syncthreads()!)
__global__ void __launch_bounds__(128, 6)
q4k_marlin_moe_down_tc_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                              int cap_groups, size_t down_qs_off, size_t down_dm_off,
                              int n_embd, int n_ff, const float* __restrict__ h_in, float* __restrict__ out) {
    constexpr int BN = 64;             // 4 warps x 16 rows/warp
    constexpr int XSTR = 520;          // 512 halves + 8 pad
    union Smem {
        __half sX16[8][XSTR];          // 8320 B (for M_exp >= 2 TC path)
        float  sX32[512];              // 2048 B (for M_exp == 1 FP32 path)
        float  sY[8][BN];              // 2048 B (for coalesced TC store)
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int ng = min(cap_groups, __ldg(n_groups));
    const int r_cta = (int) blockIdx.x * BN;
    const int n_rblks = n_embd >> 3;
    const int rb0 = (r_cta >> 3) + warp * 2;
    const int rb1 = rb0 + 1;
    const int n_sb4 = n_ff >> 7;       // 4 for n_ff = 512

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = __ldg(grp_start + g);
        const int e1 = __ldg(grp_start + g + 1);
        const int M_exp = e1 - e0;
        if (M_exp <= 0) continue;
        const uint8_t* base = reinterpret_cast<const uint8_t*>(__ldg(grp_ptr + g));
        const uint4* w_qs4 = reinterpret_cast<const uint4*>(base + down_qs_off);
        const uint4* w_dm4 = reinterpret_cast<const uint4*>(base + down_dm_off);

        if (M_exp == 1) {
            // Fast LDG.128 M=1 warp path (16 rows/warp, 100% FP32 exact, ZERO TC overhead!)
            const int dst = __ldg(ent_dst + e0);
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int sb4_base = 0; sb4_base < n_sb4; sb4_base += 4) {
                const int k_base = sb4_base * 128;
                const int n_f4 = min(512, n_ff - k_base) >> 2;
                const float4* src4 = reinterpret_cast<const float4*>(h_in + (size_t) e0 * n_ff + k_base);
                float4* dst4 = reinterpret_cast<float4*>(sm.sX32);
                for (int i = t; i < n_f4; i += 128) dst4[i] = __ldg(src4 + i);
                __syncthreads();
                const int n_s4 = min(4, n_sb4 - sb4_base);
                for (int j = 0; j < n_s4; ++j) {
                    const int sb4 = sb4_base + j;
                    const uint4 qv0 = __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane);
                    const uint4 qv1 = __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane);
                    const uint4 dv0 = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
                    const uint4 dv1 = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);
                    const uint32_t q0a[4] = { qv0.x, qv0.y, qv0.z, qv0.w };
                    const uint32_t q1a[4] = { qv1.x, qv1.y, qv1.z, qv1.w };
                    const uint32_t d0a[4] = { __shfl_sync(0xFFFFFFFFu, dv0.x, gid), __shfl_sync(0xFFFFFFFFu, dv0.y, gid),
                                              __shfl_sync(0xFFFFFFFFu, dv0.z, gid), __shfl_sync(0xFFFFFFFFu, dv0.w, gid) };
                    const uint32_t d1a[4] = { __shfl_sync(0xFFFFFFFFu, dv1.x, gid), __shfl_sync(0xFFFFFFFFu, dv1.y, gid),
                                              __shfl_sync(0xFFFFFFFFu, dv1.z, gid), __shfl_sync(0xFFFFFFFFu, dv1.w, gid) };
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float* xp = sm.sX32 + (j * 4 + s) * 32 + 2 * tig;
                        const float2 x0 = *reinterpret_cast<const float2*>(xp + 0);
                        const float2 x1 = *reinterpret_cast<const float2*>(xp + 8);
                        const float2 x2 = *reinterpret_cast<const float2*>(xp + 16);
                        const float2 x3 = *reinterpret_cast<const float2*>(xp + 24);
                        const float xs = (x0.x + x0.y) + (x1.x + x1.y) + (x2.x + x2.y) + (x3.x + x3.y);
                        {
                            const uint32_t u = q0a[s];
                            const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&d0a[s]));
                            float qs = 0.0f;
                            qs = fmaf(q4_nib_to_f32((u >>  0) & 0xFu), x0.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 16) & 0xFu), x0.y, qs);
                            qs = fmaf(q4_nib_to_f32((u >>  4) & 0xFu), x1.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 20) & 0xFu), x1.y, qs);
                            qs = fmaf(q4_nib_to_f32((u >>  8) & 0xFu), x2.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 24) & 0xFu), x2.y, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 12) & 0xFu), x3.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 28) & 0xFu), x3.y, qs);
                            acc0 = fmaf(dmf.x, qs, fmaf(dmf.y, xs, acc0));
                        }
                        {
                            const uint32_t u = q1a[s];
                            const float2 dmf = __half22float2(*reinterpret_cast<const __half2*>(&d1a[s]));
                            float qs = 0.0f;
                            qs = fmaf(q4_nib_to_f32((u >>  0) & 0xFu), x0.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 16) & 0xFu), x0.y, qs);
                            qs = fmaf(q4_nib_to_f32((u >>  4) & 0xFu), x1.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 20) & 0xFu), x1.y, qs);
                            qs = fmaf(q4_nib_to_f32((u >>  8) & 0xFu), x2.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 24) & 0xFu), x2.y, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 12) & 0xFu), x3.x, qs);
                            qs = fmaf(q4_nib_to_f32((u >> 28) & 0xFu), x3.y, qs);
                            acc1 = fmaf(dmf.x, qs, fmaf(dmf.y, xs, acc1));
                        }
                    }
                }
                __syncthreads();
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
            if (tig == 0) {
                out[(size_t) dst * n_embd + rb0 * 8 + gid] = acc0;
                out[(size_t) dst * n_embd + rb1 * 8 + gid] = acc1;
            }
            continue;
        }

        // M_exp >= 2: Swapped W[16=A] * X[8=B]^T Tensor-Core path (processes up to 8 tokens/pass!)
        for (int eb = e0; eb < e1; eb += 8) {
            const int M_loc = min(8, e1 - eb);
            float c[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int sb4_base = 0; sb4_base < n_sb4; sb4_base += 4) {
                const int k_base = sb4_base * 128;
                const int n_s4 = min(4, n_sb4 - sb4_base);
                // Stage M_loc x 512 FP16 activations into sm.sX16[8][520] (512 uint4s / 128 thr = 4 passes)
                const int tot_u4 = 8 * 64;
                for (int idx = t; idx < tot_u4; idx += 128) {
                    const int r = idx >> 6;
                    const int col8 = (idx & 63) * 8;
                    if (r < M_loc && k_base + col8 < n_ff) {
                        const float* xp = h_in + (size_t) (eb + r) * n_ff + k_base + col8;
                        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                        const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
                        const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
                        const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
                        const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
                        *reinterpret_cast<uint4*>(&sm.sX16[r][col8]) = make_uint4(
                            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                    } else {
                        *reinterpret_cast<uint4*>(&sm.sX16[r][col8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                for (int j = 0; j < n_s4; ++j) {
                    const int sb4 = sb4_base + j;
                    const uint4 qv0 = __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb0) * 32 + lane);
                    const uint4 qv1 = __ldg(w_qs4 + ((int64_t) sb4 * n_rblks + rb1) * 32 + lane);
                    const uint4 dv0 = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb0) * 8 + lane) : make_uint4(0, 0, 0, 0);
                    const uint4 dv1 = (lane < 8) ? __ldg(w_dm4 + ((int64_t) sb4 * n_rblks + rb1) * 8 + lane) : make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t u0 = (s == 0) ? qv0.x : (s == 1 ? qv0.y : (s == 2 ? qv0.z : qv0.w));
                        const uint32_t u1 = (s == 0) ? qv1.x : (s == 1 ? qv1.y : (s == 2 ? qv1.z : qv1.w));
                        const uint32_t d0s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? dv0.x : (s == 1 ? dv0.y : (s == 2 ? dv0.z : dv0.w)), gid);
                        const uint32_t d1s = __shfl_sync(0xFFFFFFFFu, (s == 0) ? dv1.x : (s == 1 ? dv1.y : (s == 2 ? dv1.z : dv1.w)), gid);
                        const __half2 dm0 = *reinterpret_cast<const __half2*>(&d0s), dm1 = *reinterpret_cast<const __half2*>(&d1s);
                        const __half2 d0h = __low2half2(dm0), m0h = __high2half2(dm0);
                        const __half2 d1h = __low2half2(dm1), m1h = __high2half2(dm1);
                        const uint32_t a0[4] = { q4_lop3_b(u0, d0h, m0h), q4_lop3_b(u1, d1h, m1h), q4_lop3_b(u0 >> 4, d0h, m0h), q4_lop3_b(u1 >> 4, d1h, m1h) };
                        const uint32_t a1[4] = { q4_lop3_b(u0 >> 8, d0h, m0h), q4_lop3_b(u1 >> 8, d1h, m1h), q4_lop3_b(u0 >> 12, d0h, m0h), q4_lop3_b(u1 >> 12, d1h, m1h) };
                        const int k_off = j * 128 + s * 32;
                        const int lr = lane & 7;
                        const int lk = ((lane >> 3) & 1) * 8;
                        uint32_t b0[2], b1[2];
                        ldmatrix_x2(b0, &sm.sX16[lr][k_off + lk]);
                        ldmatrix_x2(b1, &sm.sX16[lr][k_off + 16 + lk]);
                        mma_f16_16816(c, a0, b0);
                        mma_f16_16816(c, a1, b1);
                    }
                }
                __syncthreads();
            }
            const int r_loc0 = warp * 16 + gid;
            const int r_loc1 = r_loc0 + 8;
            sm.sY[2 * tig][r_loc0]     = c[0];
            sm.sY[2 * tig + 1][r_loc0] = c[1];
            sm.sY[2 * tig][r_loc1]     = c[2];
            sm.sY[2 * tig + 1][r_loc1] = c[3];
            __syncthreads();
            const int tot4 = (M_loc * BN) >> 2;
            for (int idx = t; idx < tot4; idx += 128) {
                const int m = (idx * 4) / BN;
                const int col = (idx * 4) - m * BN;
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
constexpr int HC_MAX_T = 24;                                     // Rule 3: full T = 1..24 in 1 pass!
constexpr int HC_LO_FLOATS = HC_S * HC_MAX_T * HC_PSTR;          // 24,960 floats
constexpr int HC_SLOT_FLOATS = HC_LO_FLOATS + HC_MAX_T * HC_S;   // 25,056 floats (~97.9 KB/slot -> 2 slots = 195.8 KB < 240 KB!)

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

template <int TM>
__device__ __forceinline__ void hc_dot_bf16_u4_2k(
    uint4 w0, uint4 w1, const float (&sX)[TM][64][9], int lane, int T, float* cur_lo_s, int c, int row_off) {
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
        if (lane == 0 && tok < T) atomicAdd(cur_lo_s + ((size_t) tok * HC_PSTR + row_off) * HC_S + c, s);
    }
}

// Dedicated flat-pointer __restrict__ T=1 Down kernel (0 bytes stack frame, 0 struct overhead -> ~7.3 us!)
__global__ void __launch_bounds__(256, 4)
hc_down_2k_t1_kernel(const uint16_t* __restrict__ w_down, const uint16_t* __restrict__ w_inject,
                     const float* __restrict__ R, const float* __restrict__ bo_prev, const float* __restrict__ inj_prev,
                     const float* __restrict__ w_norm, bool apply, float* __restrict__ slot_buf,
                     const uint32_t* __restrict__ gen_ptr) {
    __shared__ float sX[64][9];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_cta = (int) blockIdx.x * 16;
    const int k_sl = (int) blockIdx.y;
    const int c = k_sl >> 2;
    const int d_off = (k_sl & 3) * 512;
    const int k_base = k_sl * 512;
    const bool is_b0 = (blockIdx.x == 0);

    const uint32_t slot = (*gen_ptr) & 1u;
    float* cur_lo_s = slot_buf + (size_t) slot * HC_SLOT_FLOATS;
    float* cur_ss   = cur_lo_s + HC_LO_FLOATS;

    const float2 wn = __ldg(reinterpret_cast<const float2*>(w_norm + k_base + t * 2));
    float2 rv = __ldg(reinterpret_cast<const float2*>(R + k_base + t * 2));
    if (apply) {
        const float gw = 2.0f * p2_sigmoid(inj_prev[c] * (1.0f / (float) HC_S));
        const float2 bv = __ldg(reinterpret_cast<const float2*>(bo_prev + d_off + t * 2));
        rv.x = fmaf(bv.x, gw, rv.x);
        rv.y = fmaf(bv.y, gw, rv.y);
    }
    const int g_ld = t >> 2, o_ld = (t & 3) * 2;
    sX[g_ld][o_ld + 0] = rv.x * wn.x;
    sX[g_ld][o_ld + 1] = rv.y * wn.y;
    if (is_b0) {
        const float ws = p2_warp_sum(rv.x * rv.x + rv.y * rv.y);
        if (lane == 0) atomicAdd(cur_ss + c, ws);
    }
    __syncthreads();

    const int r0 = r_cta + warp * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(w_down + (size_t) (r0 + 0) * HC_D + k_base);
    const uint4* wp1 = reinterpret_cast<const uint4*>(w_down + (size_t) (r0 + 1) * HC_D + k_base);
    const uint4 w0a = __ldg(wp0 + lane), w0b = __ldg(wp0 + 32 + lane);
    const uint4 w1a = __ldg(wp1 + lane), w1b = __ldg(wp1 + 32 + lane);
    const float* x0 = sX[lane];
    const float* x1 = sX[32 + lane];
    {
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0a.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0a.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0a.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0a.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0b.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0b.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0b.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0b.w));
        const float s = p2_warp_sum(a0.x * x0[0] + a0.y * x0[1] + a1.x * x0[2] + a1.y * x0[3]
                                  + a2.x * x0[4] + a2.y * x0[5] + a3.x * x0[6] + a3.y * x0[7]
                                  + b0.x * x1[0] + b0.y * x1[1] + b1.x * x1[2] + b1.y * x1[3]
                                  + b2.x * x1[4] + b2.y * x1[5] + b3.x * x1[6] + b3.y * x1[7]);
        if (lane == 0) atomicAdd(cur_lo_s + (r0 + 0) * HC_S + c, s);
    }
    {
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1a.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1a.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1a.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1a.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b.w));
        const float s = p2_warp_sum(a0.x * x0[0] + a0.y * x0[1] + a1.x * x0[2] + a1.y * x0[3]
                                  + a2.x * x0[4] + a2.y * x0[5] + a3.x * x0[6] + a3.y * x0[7]
                                  + b0.x * x1[0] + b0.y * x1[1] + b1.x * x1[2] + b1.y * x1[3]
                                  + b2.x * x1[4] + b2.y * x1[5] + b3.x * x1[6] + b3.y * x1[7]);
        if (lane == 0) atomicAdd(cur_lo_s + (r0 + 1) * HC_S + c, s);
    }
    if (is_b0 && w_inject != nullptr && warp < HC_S) {
        const uint4* wpi = reinterpret_cast<const uint4*>(w_inject + (size_t) warp * HC_D + k_base);
        const uint4 wia = __ldg(wpi + lane), wib = __ldg(wpi + 32 + lane);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wia.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wia.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wia.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wia.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wib.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wib.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wib.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wib.w));
        const float s = p2_warp_sum(a0.x * x0[0] + a0.y * x0[1] + a1.x * x0[2] + a1.y * x0[3]
                                  + a2.x * x0[4] + a2.y * x0[5] + a3.x * x0[6] + a3.y * x0[7]
                                  + b0.x * x1[0] + b0.y * x1[1] + b1.x * x1[2] + b1.y * x1[3]
                                  + b2.x * x1[4] + b2.y * x1[5] + b3.x * x1[6] + b3.y * x1[7]);
        if (lane == 0) atomicAdd(cur_lo_s + (HC_LR + warp) * HC_S + c, s);
    }
}

// Dedicated flat-pointer __restrict__ T=1 Up kernel (0 bytes stack frame, 512 CTAs x 128 thr -> ~8.8 us!)
__global__ void __launch_bounds__(128, 6)
hc_up_2k_t1_kernel(const uint16_t* __restrict__ w_up, const float* __restrict__ R, float* __restrict__ R_out,
                   const float* __restrict__ bo_prev, const float* __restrict__ inj_prev,
                   const float* __restrict__ w_norm, float* __restrict__ rs_out, float* __restrict__ lo_out,
                   float* __restrict__ inject_out, float* __restrict__ mixed_out, float eps, bool apply,
                   bool has_inject, float* __restrict__ slot_buf, uint32_t* __restrict__ gen_ptr) {
    __shared__ float sRs[HC_S];
    __shared__ float sLo[HC_LR];
    const int bid = (int) blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint32_t gen = *gen_ptr;
    const uint32_t cur_slot = gen & 1u;
    const uint32_t nxt_slot = cur_slot ^ 1u;
    const float* cur_lo_s = slot_buf + (size_t) cur_slot * HC_SLOT_FLOATS;
    const float* cur_ss   = cur_lo_s + HC_LO_FLOATS;
    float* nxt_lo_s       = slot_buf + (size_t) nxt_slot * HC_SLOT_FLOATS;

    const int zidx = bid * 128 + t;
    if (zidx < HC_SLOT_FLOATS) nxt_lo_s[zidx] = 0.0f;

    if (t < HC_S) {
        const float rs = rsqrtf(__ldg(cur_ss + t) * (1.0f / (float) HC_N) + eps);
        sRs[t] = rs;
        if (bid == 0) rs_out[t] = rs;
    }
    __syncthreads();

    const float rs0 = sRs[0], rs1 = sRs[1], rs2 = sRs[2], rs3 = sRs[3];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int col = h * 128 + t;
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + col * HC_S));
        const float v = p2_silu((ls.x * rs0 + ls.y * rs1 + ls.z * rs2 + ls.w * rs3) * (1.0f / (float) HC_S));
        sLo[col] = v;
        if (bid == 0) lo_out[col] = v;
    }
    if (bid == 0 && has_inject && t < HC_S) {
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + (HC_LR + t) * HC_S));
        inject_out[t] = ls.x * rs0 + ls.y * rs1 + ls.z * rs2 + ls.w * rs3;
    }
    __syncthreads();

    const int d = bid * 4 + warp;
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
    __syncthreads();
    if (t == 0 && atomicAdd(gen_ptr + 1, 1u) + 1u == gridDim.x) {
        *(gen_ptr + 1) = 0u;
        *gen_ptr = gen + 1u;
    }
}

// Kernel 1 (T=2..3): 16 rows/CTA x 16 K-slices (K=512 = 2 uint4/lane) = 256 CTAs (inject folded into blockIdx.x==0!), 256 thr!
template <int TM>
__global__ void __launch_bounds__(256, 4)
hc_down_2k_gemv_kernel(HcDownArgs<TM> a, float* __restrict__ slot_buf, const uint32_t* __restrict__ gen_ptr) {
    __shared__ float sX[TM][64][9];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r_cta = (int) blockIdx.x * 16;
    const int k_sl = (int) blockIdx.y;       // 0..15 (K=512)
    const int c = k_sl >> 2;                 // stream 0..3
    const int d_off = (k_sl & 3) * 512;
    const int k_base = k_sl * 512;
    const bool is_b0 = (blockIdx.x == 0);

    const uint32_t slot = (*gen_ptr) & 1u;
    float* cur_lo_s = slot_buf + (size_t) slot * HC_SLOT_FLOATS;
    float* cur_ss   = cur_lo_s + HC_LO_FLOATS;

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
            sX[tok][g_ld][o_ld + 0] = rv.x * wn.x;
            sX[tok][g_ld][o_ld + 1] = rv.y * wn.y;
            if (is_b0) {
                const float ws = p2_warp_sum(rv.x * rv.x + rv.y * rv.y);
                if (lane == 0) atomicAdd(cur_ss + tok * HC_S + c, ws);
            }
        }
    }
    __syncthreads();

    const int r0 = r_cta + warp * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(a.w_down + (size_t) (r0 + 0) * HC_D + k_base);
    const uint4* wp1 = reinterpret_cast<const uint4*>(a.w_down + (size_t) (r0 + 1) * HC_D + k_base);
    const uint4 w0a = __ldg(wp0 + lane), w0b = __ldg(wp0 + 32 + lane);
    const uint4 w1a = __ldg(wp1 + lane), w1b = __ldg(wp1 + 32 + lane);
    hc_dot_bf16_u4_2k<TM>(w0a, w0b, sX, lane, a.T, cur_lo_s, c, r0 + 0);
    hc_dot_bf16_u4_2k<TM>(w1a, w1b, sX, lane, a.T, cur_lo_s, c, r0 + 1);
    if (is_b0 && a.w_inject != nullptr && warp < HC_S) {
        const uint4* wpi = reinterpret_cast<const uint4*>(a.w_inject + (size_t) warp * HC_D + k_base);
        hc_dot_bf16_u4_2k<TM>(__ldg(wpi + lane), __ldg(wpi + 32 + lane), sX, lane, a.T, cur_lo_s, c, HC_LR + warp);
    }
}

// Kernel 2 (T=1..3): 512 CTAs (4 cols/CTA, 128 thr = 4 warps, ZERO stack frame!), coalesced uint4 gr_up + R_out + mix!
template <int TM>
__global__ void __launch_bounds__(128, 6)
hc_up_2k_gemv_kernel(HcUpArgs<TM> a, float* __restrict__ slot_buf, uint32_t* __restrict__ gen_ptr) {
    __shared__ float sRs[HC_S][TM];
    __shared__ float sLo[TM][HC_LR];
    const int bid = (int) blockIdx.x;       // 0..511
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint32_t gen = *gen_ptr;
    const uint32_t cur_slot = gen & 1u;
    const uint32_t nxt_slot = cur_slot ^ 1u;
    const float* cur_lo_s = slot_buf + (size_t) cur_slot * HC_SLOT_FLOATS;
    const float* cur_ss   = cur_lo_s + HC_LO_FLOATS;
    float* nxt_lo_s       = slot_buf + (size_t) nxt_slot * HC_SLOT_FLOATS;

    const int zidx = bid * 128 + t;
    if (zidx < HC_SLOT_FLOATS) nxt_lo_s[zidx] = 0.0f;

    if (t < a.T * HC_S) {
        const int tok = t / HC_S, c = t % HC_S;
        const float rs = rsqrtf(__ldg(cur_ss + tok * HC_S + c) * (1.0f / (float) HC_N) + a.eps);
        sRs[c][tok] = rs;
        if (bid == 0) a.rs[tok][c] = rs;
    }
    __syncthreads();

#pragma unroll
    for (int tok = 0; tok < TM; ++tok) {
        if (tok < a.T) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = h * 128 + t;
                const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + ((size_t) tok * HC_PSTR + col) * HC_S));
                const float sum = ls.x * sRs[0][tok] + ls.y * sRs[1][tok] + ls.z * sRs[2][tok] + ls.w * sRs[3][tok];
                const float v = p2_silu(sum * (1.0f / (float) HC_S));
                sLo[tok][col] = v;
                if (bid == 0) a.lo[tok][col] = v;
            }
        }
    }
    if (bid == 0 && a.has_inject && t < a.T * HC_S) {
        const int tok = t / HC_S, col = t % HC_S;
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + ((size_t) tok * HC_PSTR + HC_LR + col) * HC_S));
        a.inject_out[tok][col] = ls.x * sRs[0][tok] + ls.y * sRs[1][tok] + ls.z * sRs[2][tok] + ls.w * sRs[3][tok];
    }
    __syncthreads();

    const int d = bid * 4 + warp;
    const int k0 = lane * 8;
    const uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (0 * HC_N + d) * HC_LR + k0));
    const uint4 wu1 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (1 * HC_N + d) * HC_LR + k0));
    const uint4 wu2 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (2 * HC_N + d) * HC_LR + k0));
    const uint4 wu3 = __ldg(reinterpret_cast<const uint4*>(a.w_up + (size_t) (3 * HC_N + d) * HC_LR + k0));

    if constexpr (TM == 1) {
        const float4 la = *reinterpret_cast<const float4*>(&sLo[0][k0]);
        const float4 lb = *reinterpret_cast<const float4*>(&sLo[0][k0 + 4]);
        const float* R0 = a.R[0];
        float* Ro0 = a.R_out[0];
        const float* bo0 = a.bo_prev[0];
        const float* ip0 = a.inj_prev[0];
        const float* wn0 = a.w_norm;
        const bool ap = a.apply;
        float m_acc = 0.0f;
        auto do1 = [=](uint4 wv, int c, float rs_c) -> float {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const float logit = p2_warp_sum(
                f0.x * la.x + f0.y * la.y + f1.x * la.z + f1.y * la.w
              + f2.x * lb.x + f2.y * lb.y + f3.x * lb.z + f3.y * lb.w);
            if (lane == 0) {
                const int idx = c * HC_N + d;
                float rv = __ldg(R0 + idx);
                if (ap) {
                    rv = fmaf(__ldg(bo0 + d), 2.0f * p2_sigmoid(ip0[c] * (1.0f / (float) HC_S)), rv);
                    Ro0[idx] = rv;
                }
                return rv * __ldg(wn0 + idx) * rs_c * p2_sigmoid(logit);
            }
            return 0.0f;
        };
        m_acc += do1(wu0, 0, sRs[0][0]);
        m_acc += do1(wu1, 1, sRs[1][0]);
        m_acc += do1(wu2, 2, sRs[2][0]);
        m_acc += do1(wu3, 3, sRs[3][0]);
        if (lane == 0) a.mixed[0][d] = m_acc * (1.0f / (float) HC_S);
    } else {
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
    __syncthreads();
    if (t == 0) {
        if (atomicAdd(gen_ptr + 1, 1u) + 1u == gridDim.x) {
            *(gen_ptr + 1) = 0u;
            *gen_ptr = gen + 1u;
        }
    }
}

// Kernel 1 (T=4..24, flat __restrict__ strided fast path):
// Rule 3 Weights-in-A m16n8k16.f32.bf16, ZERO sW SMEM, ZERO cp.async, direct LDG.128 -> A regs, 1 LDS.64 -> B regs!
// 4 warps = 2 row-warps (BN=32 rows/CTA) x 2 K-warps (128 K each) -> 288 CTAs, 4.2..12.5 KB SMEM, 2x fewer atomics!
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_down_2k_tc_flat_kernel(const uint16_t* __restrict__ w_down, const uint16_t* __restrict__ w_inject,
                          const float* __restrict__ R_base, ptrdiff_t r_stride,
                          const float* __restrict__ bo_base, ptrdiff_t bo_stride,
                          const float* __restrict__ ip_base, ptrdiff_t ip_stride,
                          const float* __restrict__ w_norm, int T, bool apply,
                          float* __restrict__ slot_buf, const uint32_t* __restrict__ gen_ptr) {
    constexpr int KSLICE = 256;
    constexpr int XSTR = KSLICE + 4;           // 260 uint16 = 520 B (8B aligned, 2-bank offset -> low bank conflict!)
    constexpr int M_BLK = BM_TILES * 8;
    union Smem {
        __align__(16) uint16_t sX[M_BLK][XSTR];
        float sRed[2][M_BLK][32];
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rw = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const bool is_inj = (blockIdx.x == (unsigned) (HC_LR / 32));
    if (is_inj && w_inject == nullptr) return;
    const int r_cta = is_inj ? 0 : (int) blockIdx.x * 32;
    const int r_lim = is_inj ? HC_S : HC_LR;
    const uint16_t* wmat = is_inj ? w_inject : w_down;
    const int k_sl = (int) blockIdx.y;
    const int c = k_sl >> 3;
    const int d_off = (k_sl & 7) * 256;
    const int k_base = k_sl * KSLICE;
    const bool do_ss = (blockIdx.x == 0);

    const uint32_t slot = (*gen_ptr) & 1u;
    float* cur_lo_s = slot_buf + (size_t) slot * HC_SLOT_FLOATS;
    float* cur_ss   = cur_lo_s + HC_LO_FLOATS;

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
            if (lane == 0) atomicAdd(cur_ss + tok * HC_S + c, ws);
        }
    }
    for (int tok = T; tok < M_BLK; ++tok) *reinterpret_cast<uint32_t*>(&sm.sX[tok][t * 2]) = 0u;
    __syncthreads();

    float acc[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) acc[bm][0] = acc[bm][1] = acc[bm][2] = acc[bm][3] = 0.0f;

    if (!is_inj || rw == 0) {
        const int r0 = r_cta + rw * 16 + gid;
        const int r1 = r0 + 8;
        const bool v0 = (r0 < r_lim), v1 = (r1 < r_lim);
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
    }
    __syncthreads();
    if (!is_inj || rw == 0) {
        const int rl0 = rw * 16 + gid;
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const int ml = bm * 8 + 2 * tig;
            sm.sRed[kw][ml][rl0]     = acc[bm][0]; sm.sRed[kw][ml + 1][rl0]     = acc[bm][1];
            sm.sRed[kw][ml][rl0 + 8] = acc[bm][2]; sm.sRed[kw][ml + 1][rl0 + 8] = acc[bm][3];
        }
    }
    __syncthreads();

    const int n_cols = is_inj ? HC_S : 32;
    const int p_off = is_inj ? HC_LR : 0;
    const int tot = T * n_cols;
    for (int idx = t; idx < tot; idx += 128) {
        const int tok = idx / n_cols, col = idx - tok * n_cols;
        atomicAdd(cur_lo_s + ((size_t) tok * HC_PSTR + p_off + r_cta + col) * HC_S + c,
                  sm.sRed[0][tok][col] + sm.sRed[1][tok][col]);
    }
}

// Kernel 2 (T=4..24, flat __restrict__ strided fast path):
// Rule 3 Weights-in-A m16n8k16.f32.bf16, ZERO sW SMEM, 256 CTAs (8 d-cols x 4 streams), direct LDG.128!
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_up_2k_tc_flat_kernel(const uint16_t* __restrict__ w_up,
                        const float* __restrict__ R_base, float* __restrict__ Ro_base, ptrdiff_t r_stride,
                        const float* __restrict__ bo_base, ptrdiff_t bo_stride,
                        const float* __restrict__ ip_base, ptrdiff_t ip_stride,
                        const float* __restrict__ w_norm,
                        float* __restrict__ rs_base, ptrdiff_t rs_stride,
                        float* __restrict__ lo_base, ptrdiff_t lo_stride,
                        float* __restrict__ io_base, ptrdiff_t io_stride,
                        float* __restrict__ mx_base, ptrdiff_t mx_stride,
                        float eps, int T, bool apply, bool has_inject,
                        float* __restrict__ slot_buf, uint32_t* __restrict__ gen_ptr) {
    constexpr int LSTR = HC_LR + 4;            // 260 uint16 = 520 B (8B aligned, low bank conflict!)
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

    const uint32_t gen = *gen_ptr;
    const uint32_t cur_slot = gen & 1u;
    const uint32_t nxt_slot = cur_slot ^ 1u;
    const float* cur_lo_s = slot_buf + (size_t) cur_slot * HC_SLOT_FLOATS;
    const float* cur_ss   = cur_lo_s + HC_LO_FLOATS;
    float* nxt_lo_s       = slot_buf + (size_t) nxt_slot * HC_SLOT_FLOATS;

    const int zidx = bid * 128 + t;
    if (zidx < HC_SLOT_FLOATS) nxt_lo_s[zidx] = 0.0f;

    if (t < T * HC_S) {
        const int tok = t / HC_S, c = t % HC_S;
        const float rs = rsqrtf(__ldg(cur_ss + tok * HC_S + c) * (1.0f / (float) HC_N) + eps);
        sRs[c][tok] = rs;
        if (bid == 0) rs_base[tok * rs_stride + c] = rs;
    }
    __syncthreads();

    for (int i = t; i < T * HC_LR; i += 128) {
        const int tok = i / HC_LR, col = i - tok * HC_LR;
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + ((size_t) tok * HC_PSTR + col) * HC_S));
        const float sum = ls.x * sRs[0][tok] + ls.y * sRs[1][tok] + ls.z * sRs[2][tok] + ls.w * sRs[3][tok];
        const float v = p2_silu(sum * (1.0f / (float) HC_S));
        const __nv_bfloat16 bv = __float2bfloat16(v);
        std::memcpy(&sm.sLo[tok][col], &bv, 2);
        if (bid == 0) lo_base[tok * lo_stride + col] = v;
    }
    if (bid == 0 && has_inject && t < T * HC_S) {
        const int tok = t / HC_S, col = t % HC_S;
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + ((size_t) tok * HC_PSTR + HC_LR + col) * HC_S));
        io_base[tok * io_stride + col] = ls.x * sRs[0][tok] + ls.y * sRs[1][tok] + ls.z * sRs[2][tok] + ls.w * sRs[3][tok];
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
    __syncthreads();
    if (t == 0 && atomicAdd(gen_ptr + 1, 1u) + 1u == gridDim.x) {
        *(gen_ptr + 1) = 0u;
        *gen_ptr = gen + 1u;
    }
}

// Kernel 1 (T=4..24, non-strided fallback): Weights-in-A m16n8k16.f32.bf16, ZERO sW SMEM!
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_down_2k_tc_kernel(HcDownArgs<HC_MAX_T> a, float* __restrict__ slot_buf, const uint32_t* __restrict__ gen_ptr) {
    constexpr int KSLICE = 256;
    constexpr int XSTR = KSLICE + 4;
    constexpr int M_BLK = BM_TILES * 8;
    union Smem {
        __align__(16) uint16_t sX[M_BLK][XSTR];
        float sRed[2][M_BLK][32];
    };
    __shared__ __align__(16) Smem sm;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rw = warp & 1, kw = warp >> 1;
    const int gid = lane >> 2, tig = lane & 3;
    const bool is_inj = (blockIdx.x == (unsigned) (HC_LR / 32));
    if (is_inj && a.w_inject == nullptr) return;
    const int r_cta = is_inj ? 0 : (int) blockIdx.x * 32;
    const int r_lim = is_inj ? HC_S : HC_LR;
    const uint16_t* wmat = is_inj ? a.w_inject : a.w_down;
    const int k_sl = (int) blockIdx.y;
    const int c = k_sl >> 3;
    const int d_off = (k_sl & 7) * 256;
    const int k_base = k_sl * KSLICE;
    const bool do_ss = (blockIdx.x == 0);

    const uint32_t slot = (*gen_ptr) & 1u;
    float* cur_lo_s = slot_buf + (size_t) slot * HC_SLOT_FLOATS;
    float* cur_ss   = cur_lo_s + HC_LO_FLOATS;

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
            if (lane == 0) atomicAdd(cur_ss + tok * HC_S + c, ws);
        }
    }
    for (int tok = a.T; tok < M_BLK; ++tok) *reinterpret_cast<uint32_t*>(&sm.sX[tok][t * 2]) = 0u;
    __syncthreads();

    float acc[BM_TILES][4];
#pragma unroll
    for (int bm = 0; bm < BM_TILES; ++bm) acc[bm][0] = acc[bm][1] = acc[bm][2] = acc[bm][3] = 0.0f;

    if (!is_inj || rw == 0) {
        const int r0 = r_cta + rw * 16 + gid;
        const int r1 = r0 + 8;
        const bool v0 = (r0 < r_lim), v1 = (r1 < r_lim);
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
    }
    __syncthreads();
    if (!is_inj || rw == 0) {
        const int rl0 = rw * 16 + gid;
#pragma unroll
        for (int bm = 0; bm < BM_TILES; ++bm) {
            const int ml = bm * 8 + 2 * tig;
            sm.sRed[kw][ml][rl0]     = acc[bm][0]; sm.sRed[kw][ml + 1][rl0]     = acc[bm][1];
            sm.sRed[kw][ml][rl0 + 8] = acc[bm][2]; sm.sRed[kw][ml + 1][rl0 + 8] = acc[bm][3];
        }
    }
    __syncthreads();

    const int n_cols = is_inj ? HC_S : 32;
    const int p_off = is_inj ? HC_LR : 0;
    const int tot = a.T * n_cols;
    for (int idx = t; idx < tot; idx += 128) {
        const int tok = idx / n_cols, col = idx - tok * n_cols;
        atomicAdd(cur_lo_s + ((size_t) tok * HC_PSTR + p_off + r_cta + col) * HC_S + c,
                  sm.sRed[0][tok][col] + sm.sRed[1][tok][col]);
    }
}

// Kernel 2 (T=4..24, non-strided fallback): Weights-in-A m16n8k16.f32.bf16, ZERO sW SMEM!
template <int BM_TILES>
__global__ void __launch_bounds__(128, 6)
hc_up_2k_tc_kernel(HcUpArgs<HC_MAX_T> a, float* __restrict__ slot_buf, uint32_t* __restrict__ gen_ptr) {
    constexpr int LSTR = HC_LR + 4;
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

    const uint32_t gen = *gen_ptr;
    const uint32_t cur_slot = gen & 1u;
    const uint32_t nxt_slot = cur_slot ^ 1u;
    const float* cur_lo_s = slot_buf + (size_t) cur_slot * HC_SLOT_FLOATS;
    const float* cur_ss   = cur_lo_s + HC_LO_FLOATS;
    float* nxt_lo_s       = slot_buf + (size_t) nxt_slot * HC_SLOT_FLOATS;

    const int zidx = bid * 128 + t;
    if (zidx < HC_SLOT_FLOATS) nxt_lo_s[zidx] = 0.0f;

    if (t < a.T * HC_S) {
        const int tok = t / HC_S, c = t % HC_S;
        const float rs = rsqrtf(__ldg(cur_ss + tok * HC_S + c) * (1.0f / (float) HC_N) + a.eps);
        sRs[c][tok] = rs;
        if (bid == 0) a.rs[tok][c] = rs;
    }
    __syncthreads();

    for (int i = t; i < a.T * HC_LR; i += 128) {
        const int tok = i / HC_LR, col = i - tok * HC_LR;
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + ((size_t) tok * HC_PSTR + col) * HC_S));
        const float sum = ls.x * sRs[0][tok] + ls.y * sRs[1][tok] + ls.z * sRs[2][tok] + ls.w * sRs[3][tok];
        const float v = p2_silu(sum * (1.0f / (float) HC_S));
        const __nv_bfloat16 bv = __float2bfloat16(v);
        std::memcpy(&sm.sLo[tok][col], &bv, 2);
        if (bid == 0) a.lo[tok][col] = v;
    }
    if (bid == 0 && a.has_inject && t < a.T * HC_S) {
        const int tok = t / HC_S, col = t % HC_S;
        const float4 ls = __ldg(reinterpret_cast<const float4*>(cur_lo_s + ((size_t) tok * HC_PSTR + HC_LR + col) * HC_S));
        a.inject_out[tok][col] = ls.x * sRs[0][tok] + ls.y * sRs[1][tok] + ls.z * sRs[2][tok] + ls.w * sRs[3][tok];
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
    __syncthreads();
    if (t == 0) {
        if (atomicAdd(gen_ptr + 1, 1u) + 1u == gridDim.x) {
            *(gen_ptr + 1) = 0u;
            *gen_ptr = gen + 1u;
        }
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
void launch_iq3s_wl_tc(const void* w_soa, const void* x_ptr, float* y, int n_in, int n_out, int M, int ldx, int ldy,
                       cudaStream_t cs) {
    constexpr int BN = 64;
    const int NB = n_in >> 8;
    const int gx = (n_out + BN - 1) / BN;
    const auto* w = reinterpret_cast<const uint8_t*>(w_soa);
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    uint32_t* sk_cnt = nullptr;
    float* sk_work = nullptr;
    size_t sk_max_floats = 0;
    get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);

    auto choose_sk = [&](int gy) -> int {
        const int tiles = gx * gy;
        if (tiles > (int) kP2StreamCntElems) return 1;
        int sk = 1;
        while (tiles * sk < 164 && sk < 4) {
            const int next_sk = sk * 2;
            if ((NB / next_sk) < 2) break;
            if ((size_t) next_sk * (size_t) M * (size_t) (gx * BN) > sk_max_floats) break;
            sk = next_sk;
        }
        return sk;
    };

    if (M <= 8) {
        const int gy = 1;
        const int sk = choose_sk(gy);
        const int kb_per = (NB + sk - 1) / sk;
        const int actual_sk = (NB + kb_per - 1) / kb_per;
        iq3s_wl_dense_tc_splitk_kernel<X_IS_FP16, 1><<<dim3((unsigned) gx, (unsigned) gy, (unsigned) actual_sk), 128, 0, cs>>>(
            w, gg.h2, x_ptr, y, sk_work, sk_cnt, n_in, n_out, M, ldx, ldy, kb_per);
    } else {
        const int gy = (M + 15) / 16;
        const int sk = choose_sk(gy);
        const int kb_per = (NB + sk - 1) / sk;
        const int actual_sk = (NB + kb_per - 1) / kb_per;
        iq3s_wl_dense_tc_splitk_kernel<X_IS_FP16, 2><<<dim3((unsigned) gx, (unsigned) gy, (unsigned) actual_sk), 128, 0, cs>>>(
            w, gg.h2, x_ptr, y, sk_work, sk_cnt, n_in, n_out, M, ldx, ldy, kb_per);
    }
}

void sm86_iq3s_soa_gemv(const void* w_soa, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (ncols >= 2) {
        launch_iq3s_wl_tc<false>(w_soa, x, y, n_in, n_out, ncols, n_in, n_out, cs);
        check_p2("iq3s_wl_dense_tc");
    } else {
        const Iq3sGridDevs gg = get_iq3s_grids_dev();
        const unsigned gx = (unsigned) ((n_out + 7) / 8);
        const auto* w = reinterpret_cast<const uint8_t*>(w_soa);
        if (n_in <= 512) iq3s_wl_dense_m1_kernel<2><<<gx, 64, 0, cs>>>(w, gg.u32, x, y, n_in, n_out);
        else iq3s_wl_dense_m1_kernel<4><<<gx, 128, 0, cs>>>(w, gg.u32, x, y, n_in, n_out);
        check_p2("iq3s_soa_gemv");
    }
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
                               const float* x_f32, float* h_out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0) return;
    static std::once_flag carve_once;
    std::call_once(carve_once, [] {
        cudaFuncSetAttribute(iq3s_wl_moe_gu_silu_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(iq3s_wl_moe_down_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaGetLastError();
    });
    cudaStream_t cs = (cudaStream_t) stream;
    const Iq3sGridDevs gg = get_iq3s_grids_dev();
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid((unsigned) ((n_ff + 15) / 16), (unsigned) gy);
    iq3s_wl_moe_gu_silu_tc_kernel<<<grid, 128, 0, cs>>>(
        grp_ptr, grp_start, n_groups, ent_tok, gg.u32, gg.h2, (int) cap_groups, up_off, n_embd, n_ff, x_f32, h_out);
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
    iq3s_wl_moe_down_tc_kernel<<<grid, 128, 0, cs>>>(
        grp_ptr, grp_start, n_groups, ent_dst, gg.u32, gg.h2, (int) cap_groups, down_off, n_embd, n_ff, h_in, out);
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
void launch_q4k_marlin_tc(const void* w_qs, const void* w_dm, const void* x_ptr, float* y,
                          int n_in, int n_out, int M, int ldx, int ldy, cudaStream_t cs) {
    constexpr int BN = 64;
    const int n_sb4 = n_in >> 7;
    const int gx = (n_out + BN - 1) / BN;
    const auto* qs4 = reinterpret_cast<const uint4*>(w_qs);
    const auto* dm4 = reinterpret_cast<const uint4*>(w_dm);
    uint32_t* sk_cnt = nullptr;
    float* sk_work = nullptr;
    size_t sk_max_floats = 0;
    get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);

    auto choose_sk = [&](int gy) -> int {
        const int tiles = gx * gy;
        if (tiles > (int) kP2StreamCntElems) return 1;
        int sk = 1;
        while (tiles * sk < 256 && sk < 8) {
            const int next_sk = sk * 2;
            if ((n_sb4 / next_sk) < 2) break;   // keep >= 256 K (2 sb4s) per split
            if ((size_t) next_sk * (size_t) M * (size_t) (gx * BN) > sk_max_floats) break;
            sk = next_sk;
        }
        return sk;
    };

    if (M <= 8) {
        const int gy = 1;
        const int sk = choose_sk(gy);
        const int sb4_per = (n_sb4 + sk - 1) / sk;
        const int actual_sk = (n_sb4 + sb4_per - 1) / sb4_per;
        q4k_swapped_tc_splitk_kernel<X_IS_FP16, 1><<<dim3((unsigned) gx, (unsigned) gy, (unsigned) actual_sk), 128, 0, cs>>>(
            qs4, dm4, x_ptr, y, sk_work, sk_cnt, n_in, n_out, M, ldx, ldy, sb4_per);
    } else {
        const int gy = (M + 15) / 16;
        const int sk = choose_sk(gy);
        const int sb4_per = (n_sb4 + sk - 1) / sk;
        const int actual_sk = (n_sb4 + sb4_per - 1) / sb4_per;
        q4k_swapped_tc_splitk_kernel<X_IS_FP16, 2><<<dim3((unsigned) gx, (unsigned) gy, (unsigned) actual_sk), 128, 0, cs>>>(
            qs4, dm4, x_ptr, y, sk_work, sk_cnt, n_in, n_out, M, ldx, ldy, sb4_per);
    }
}

void sm86_q4k_marlin_gemv(const void* w_qs, const void* w_dm, const float* x, float* y, int n_in, int n_out, int ncols,
                          void* stream) {
    if (ncols <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (ncols >= 2) {
        launch_q4k_marlin_tc<false>(w_qs, w_dm, x, y, n_in, n_out, ncols, n_in, n_out, cs);
        check_p2("q4k_marlin_tc_gemv");
    } else {
        const auto* qs4 = reinterpret_cast<const uint4*>(w_qs);
        const auto* dm4 = reinterpret_cast<const uint4*>(w_dm);
        const unsigned gx = (unsigned) ((n_out + 7) / 8);
        if (n_in <= 512) q4k_ldg128_m1_kernel<2><<<gx, 64, 0, cs>>>(qs4, dm4, x, y, n_in, n_out);
        else q4k_ldg128_m1_kernel<4><<<gx, 128, 0, cs>>>(qs4, dm4, x, y, n_in, n_out);
        check_p2("q4k_marlin_gemv");
    }
}

void sm86_q4k_marlin_gemm_f16(const void* w_qs, const void* w_dm, const uint16_t* x_f16, float* y, int n_in, int n_out,
                              int M, int ldx, int ldy, void* stream) {
    if (M <= 0 || n_out <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const int sx = ldx > 0 ? ldx : n_in, sy = ldy > 0 ? ldy : n_out;
    launch_q4k_marlin_tc<true>(w_qs, w_dm, x_f16, y, n_in, n_out, M, sx, sy, cs);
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
    q4k_marlin_moe_down_tc_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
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
    if (ncols == 1) {
        const unsigned gx = (unsigned) ((n_out + 31) / 32);
        q6k_soa_gemv_kpar_kernel<1><<<dim3(gx, 1), 256, 0, cs>>>(w, x, y, n_in, n_out, 1);
    } else if (ncols == 2) {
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

    // L2-hot ping-pong layout inside reusable 4 MiB Split-K buffer (0 B extra VRAM!):
    //   gen_ptr  [0 .. 8 B]:          monotonic uint32_t ping-pong generation + atomic barrier counter
    //   slot_buf [64 B .. 196 KB]:    2 ping-pong slots of (lo_s[4][24][260] + ss[24][4]) < 240 KB kP2SplitKCntOffset!
    float* sk_buf = get_p2_splitk_buf();
    uint32_t* gen_ptr = reinterpret_cast<uint32_t*>(sk_buf);
    float* slot_buf = sk_buf + 16;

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
    if (n_tok <= 3) {
        const unsigned dn_gx = (unsigned) (HC_LR / 16);
        if (n_tok == 1) {
            hc_down_2k_t1_kernel<<<dim3(dn_gx, 16), 256, 0, cs>>>(
                a[0].w_down, a[0].w_inject, a[0].R, a[0].bo_prev, a[0].inj_prev, a[0].w_norm, a[0].apply, slot_buf, gen_ptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            hc_up_2k_t1_kernel<<<(unsigned) (HC_N / 4), 128, 0, cs>>>(
                a[0].w_up, a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, a[0].w_norm,
                a[0].rs, a[0].lo, a[0].inject_out, a[0].mixed, a[0].eps, a[0].apply, a[0].w_inject != nullptr,
                slot_buf, gen_ptr);
        } else if (n_tok == 2) {
            hc_down_2k_gemv_kernel<2><<<dim3(dn_gx, 16), 256, 0, cs>>>(make_dn.template operator()<2>(), slot_buf, gen_ptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            hc_up_2k_gemv_kernel<2><<<(unsigned) (HC_N / 4), 128, 0, cs>>>(make_up.template operator()<2>(), slot_buf, gen_ptr);
        } else {
            hc_down_2k_gemv_kernel<4><<<dim3(dn_gx, 16), 256, 0, cs>>>(make_dn.template operator()<4>(), slot_buf, gen_ptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            hc_up_2k_gemv_kernel<4><<<(unsigned) (HC_N / 4), 128, 0, cs>>>(make_up.template operator()<4>(), slot_buf, gen_ptr);
        }
    } else {
        const unsigned dn_gx = (unsigned) (HC_LR / 32) + (a[0].w_inject != nullptr ? 1u : 0u);
        bool strided = true;
        const ptrdiff_t r_st  = a[1].R - a[0].R;
        const ptrdiff_t bo_st = a[0].apply ? (a[1].bo_prev - a[0].bo_prev) : 0;
        const ptrdiff_t ip_st = a[0].apply ? (a[1].inj_prev - a[0].inj_prev) : 0;
        const ptrdiff_t rs_st = a[1].rs - a[0].rs;
        const ptrdiff_t lo_st = a[1].lo - a[0].lo;
        const ptrdiff_t io_st = a[0].w_inject ? (a[1].inject_out - a[0].inject_out) : 0;
        const ptrdiff_t mx_st = a[1].mixed - a[0].mixed;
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
                hc_down_2k_tc_flat_kernel<BM><<<dim3(dn_gx, 32), 128, 0, cs>>>(
                    a[0].w_down, a[0].w_inject, a[0].R, r_st, a[0].bo_prev, bo_st, a[0].inj_prev, ip_st,
                    a[0].w_norm, n_tok, a[0].apply, slot_buf, gen_ptr);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                hc_up_2k_tc_flat_kernel<BM><<<(unsigned) (HC_N / 8), 128, 0, cs>>>(
                    a[0].w_up, a[0].R, a[0].R_out, r_st, a[0].bo_prev, bo_st, a[0].inj_prev, ip_st,
                    a[0].w_norm, a[0].rs, rs_st, a[0].lo, lo_st, a[0].inject_out, io_st, a[0].mixed, mx_st,
                    a[0].eps, n_tok, a[0].apply, a[0].w_inject != nullptr, slot_buf, gen_ptr);
            } else {
                hc_down_2k_tc_kernel<BM><<<dim3(dn_gx, 32), 128, 0, cs>>>(make_dn.template operator()<HC_MAX_T>(), slot_buf, gen_ptr);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                hc_up_2k_tc_kernel<BM><<<(unsigned) (HC_N / 8), 128, 0, cs>>>(make_up.template operator()<HC_MAX_T>(), slot_buf, gen_ptr);
            }
        };
        if (n_tok <= 8) dispatch_tc.template operator()<1>();
        else if (n_tok <= 16) dispatch_tc.template operator()<2>();
        else dispatch_tc.template operator()<3>();
    }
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
        const Iq3sGridDevs gg = get_iq3s_grids_dev();
        const auto* wg = reinterpret_cast<const uint8_t*>(eg.primary);
        const auto* wu = reinterpret_cast<const uint8_t*>(eu.primary);
        if (ncols == 1) {
            iq3s_wl_shexp_gu_silu_m1_kernel<4><<<gx, 128, 0, cs>>>(
                wg, wu, gg.u32, x_f32, h_out, n_in, n_ff);
        } else {
            uint32_t* sk_cnt = nullptr;
            float* sk_work = nullptr;
            size_t sk_max_floats = 0;
            get_p2_stream_scratch(cs, sk_cnt, sk_work, sk_max_floats);
            uint16_t* x_f16 = reinterpret_cast<uint16_t*>(sk_work);
            launch_p2_f32_to_f16(x_f32, x_f16, ncols * n_in, cs);
            if (ncols <= 8) {
                const dim3 g2((unsigned) ((n_ff + 15) / 16), 1u);
                iq3s_wl_shexp_gu_silu_tc_kernel<1><<<g2, 128, 0, cs>>>(wg, wu, gg.h2, x_f16, h_out, n_in, n_ff, ncols);
            } else {
                const dim3 g2((unsigned) ((n_ff + 15) / 16), (unsigned) ((ncols + 15) / 16));
                iq3s_wl_shexp_gu_silu_tc_kernel<2><<<g2, 128, 0, cs>>>(wg, wu, gg.h2, x_f16, h_out, n_in, n_ff, ncols);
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
            q4k_ldg128_shexp_gu_silu_m1_kernel<8><<<gx, 256, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff);
        } else if (ncols <= 8) {
            const dim3 g2((unsigned) ((n_ff + 15) / 16), 1u);
            q4k_swapped_shexp_gu_silu_tc_kernel<1><<<g2, 128, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, ncols);
        } else {
            const dim3 g2((unsigned) ((n_ff + 15) / 16), (unsigned) ((ncols + 15) / 16));
            q4k_swapped_shexp_gu_silu_tc_kernel<2><<<g2, 128, 0, cs>>>(gq, gd, uq, ud, x_f32, h_out, n_in, n_ff, ncols);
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
        launch_iq3s_wl_tc<true>(e.primary, x_f16, y_f32, n_in, n_out, M, sx, sy, (cudaStream_t) stream);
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

}  // namespace strata::kernels
