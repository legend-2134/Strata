// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fp8_e4m3.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__global__ void fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// Phase 1 Bug 4: Software bit-packed INT4 (uint32_t = 8 values) + per-16-element FP8 (E4M3) scale.
// Exact 144-byte, 16-byte-aligned row layout for head_dim = 256 (0.5625 B/elem = 5,760 B/token across 10 layers):
//   [0..127]  : 32 x uint32_t packed INT4 (nibble k in bits 4k..4k+3 holds q in [0..15] representing q - 8)
//   [128..143]: 16 x uint8_t  positive FP8 (E4M3fn) scale, one per 16 elements (2 uint32_t words).
// One warp (32 lanes) quantizes 2 consecutive 16-element groups (group 2*b and 2*b+1).
__device__ __forceinline__ void q4_fp8_group16(float x, int lane, uint32_t& packed8, uint8_t& scale_fp8) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    scale_fp8 = kv_scale_fp8_from_f32(amax * (1.0f / 7.5f));
    const float d = kv_scale_fp8_to_f32(scale_fp8);
    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(x * id) + 8;
    const uint32_t nib = (uint32_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    // Pack each contiguous 8-lane sub-group (lanes 0..7, 8..15, 16..23, 24..31) into one uint32_t
    const int sub8 = lane & 7;
    uint32_t w = nib << (4 * sub8);
    w |= __shfl_xor_sync(0xffffffffu, w, 1);
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    w |= __shfl_xor_sync(0xffffffffu, w, 4);
    packed8 = w;
}

__device__ __forceinline__ void q4_fp8_store(uint8_t* pool, long long row, int b, int lane, uint32_t packed8,
                                             uint8_t scale_fp8) {
    uint8_t* dst = pool + row * 144ll;
    // 4 uint32_t words per 32-element block b (lanes 0, 8, 16, 24 write words b*4 + 0..3)
    if ((lane & 7) == 0) reinterpret_cast<uint32_t*>(dst)[b * 4 + (lane >> 3)] = packed8;
    // 2 FP8 scales per 32-element block b (lanes 0 and 16 write scales b*2 + 0, b*2 + 1)
    if ((lane & 15) == 0) dst[128 + b * 2 + (lane >> 4)] = scale_fp8;
}

// One block = one 32-value pair of 16-element groups of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint32_t packed8;
    uint8_t s8;
    q4_fp8_group16(x, t, packed8, s8);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_fp8_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, packed8, s8);
    if (host.k_q4 != nullptr)
        q4_fp8_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                     packed8, s8);
}

// Batch windows: up to 16 rows across distinct slots in ONE launch (exclusive VRAM hot pool; no host mirror needed).
__global__ void kv_append_q4_rows_kernel(QsaKvAppendRows rows, const int32_t* __restrict__ step, int step_stride,
                                         const float* __restrict__ kcur, const float* __restrict__ vcur,
                                         int kv_heads, int head_dim, int page_size) {
    const int step_idx = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint32_t packed8;
    uint8_t s8;
    q4_fp8_group16(x, t, packed8, s8);
    const int32_t* table = rows.page_table[step_idx];
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        uint8_t* pool = is_v ? rows.v_q4[step_idx] : rows.k_q4[step_idx];
        q4_fp8_store(pool, (page * kv_heads + h) * page_size + (pos % page_size), b, t, packed8, s8);
    }
}

// Phase 3: Quantize tree candidate K/V directly into contiguous [node][kv_head][144 B] Q4 scratch.
__global__ void kv_quant_q4_tree_scratch_kernel(uint8_t* __restrict__ tree_k_q4, uint8_t* __restrict__ tree_v_q4,
                                                const float* __restrict__ kcur, const float* __restrict__ vcur,
                                                int kv_heads, int head_dim) {
    const int node = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const float x = (is_v ? vcur : kcur)[((long long) node * kv_heads + h) * head_dim + b * QK4_0 + t];
    uint32_t packed8;
    uint8_t s8;
    q4_fp8_group16(x, t, packed8, s8);
    q4_fp8_store(is_v ? tree_v_q4 : tree_k_q4, (long long) node * kv_heads + h, b, t, packed8, s8);
}

// Phase 3: Single-launch copy of accepted tree K/V rows [0..n_keep-1] into committed paged Q4 pools across all QSA layers.
// Grid: (n_layers, kTreeMaxNodes, n_head_kv * 2), Block: 36 threads (144 bytes = 36 x uint32_t).
__global__ void kv_commit_q4_tree_layers_kernel(QsaKvCommitLayers L, const uint8_t* __restrict__ tree_k_q4_L,
                                                const uint8_t* __restrict__ tree_v_q4_L, long long layer_stride_bytes,
                                                const TreeCommitMeta* __restrict__ commit, int kv_heads, int page_size) {
    const int j = blockIdx.y;
    const int n_keep = commit->n_keep;
    if (j >= n_keep) return;
    const int qi = blockIdx.x;
    const int h = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const int w = threadIdx.x;   // 0..35 (36 * 4 = 144 bytes)
    if (w >= 36) return;
    const int node = commit->nodes[j];
    const long long pos = (long long) commit->pos[j];
    if (pos < 0) return;
    const uint8_t* src_base = (is_v ? tree_v_q4_L : tree_k_q4_L) + (long long) qi * layer_stride_bytes;
    const uint32_t val = reinterpret_cast<const uint32_t*>(src_base + ((long long) node * kv_heads + h) * 144ll)[w];
    const long long page = (long long) L.page_table[qi][pos / page_size];
    if (page >= 0) {
        uint8_t* dst_pool = is_v ? L.v_q4[qi] : L.k_q4[qi];
        const long long dst_row = (page * kv_heads + h) * page_size + (pos % page_size);
        reinterpret_cast<uint32_t*>(dst_pool + dst_row * 144ll)[w] = val;
    }
    uint8_t* hpool = is_v ? L.host_v_q4[qi] : L.host_k_q4[qi];
    if (hpool != nullptr) {
        const long long hrow = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        reinterpret_cast<uint32_t*>(hpool + hrow * 144ll)[w] = val;
    }
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint32_t packed8;
    uint8_t s8;
    q4_fp8_group16(x, th, packed8, s8);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_fp8_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, packed8, s8);
    if (host.k_q4 != nullptr) q4_fp8_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, packed8, s8);
    if (stage.k_q4 != nullptr) q4_fp8_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, packed8, s8);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)
__global__ void kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const uint8_t* kr = k_q4 + row * 144ll;
    const uint8_t* vr = v_q4 + row * 144ll;
    const int d0 = b * QK4_0 + t;
    const uint32_t kw = reinterpret_cast<const uint32_t*>(kr)[d0 >> 3];
    const uint32_t vw = reinterpret_cast<const uint32_t*>(vr)[d0 >> 3];
    const float kd = kv_scale_fp8_to_f32(kr[128 + (d0 >> 4)]);
    const float vd = kv_scale_fp8_to_f32(vr[128 + (d0 >> 4)]);
    const int kq = (int) ((kw >> (4 * (d0 & 7))) & 0x0Fu) - 8;
    const int vq = (int) ((vw >> (4 * (d0 & 7))) & 0x0Fu) - 8;
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + d0;
    k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
    v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4_rows(const QsaKvAppendRows& rows, const int32_t* step, int step_stride,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (rows.n <= 0) return;
    need_256(s, "kv_append_q4_rows");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (rows.n * 2));
    kv_append_q4_rows_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        rows, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_q4_rows launch");
}

void kv_quant_q4_tree_scratch(uint8_t* tree_k_q4, uint8_t* tree_v_q4, const float* kcur, const float* vcur,
                              int n_nodes, const QsaShapes& s, void* stream) {
    if (n_nodes <= 0) return;
    need_256(s, "kv_quant_q4_tree_scratch");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_nodes * 2));
    kv_quant_q4_tree_scratch_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        tree_k_q4, tree_v_q4, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim);
    check("kv_quant_q4_tree_scratch launch");
}

void kv_commit_q4_tree_layers(const QsaKvCommitLayers& layers, const uint8_t* tree_k_q4_L, const uint8_t* tree_v_q4_L,
                              int64_t layer_stride_bytes, const TreeCommitMeta* commit_dev, const QsaShapes& s,
                              void* stream) {
    if (layers.n <= 0) return;
    need_256(s, "kv_commit_q4_tree_layers");
    const dim3 grid((unsigned) layers.n, (unsigned) kTreeMaxNodes, (unsigned) (s.n_head_kv * 2));
    kv_commit_q4_tree_layers_kernel<<<grid, 64, 0, (cudaStream_t) stream>>>(
        layers, tree_k_q4_L, tree_v_q4_L, (long long) layer_stride_bytes, commit_dev,
        (int) s.n_head_kv, (int) s.page_size);
    check("kv_commit_q4_tree_layers launch");
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_q4 launch");
}

}  // namespace strata::kernels
