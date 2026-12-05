// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp) for Qwen3.8-Flash-Next.
//
// The drafter's matrices run through the engine's multi-column MMVQ (native_q8_0_mmvq); what is here is everything between
// them: the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed non-causal attention over a
// K/V ring, the top-16 selection over the head's logits and the selector's left-to-right walk.  All launches are asynchronous on
// the given stream, allocate nothing and are graph-capturable.  Layouts are row-major f32 unless noted.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
constexpr int kDf2Kv = 8;              ///< K/V heads
constexpr int kDf2Gqa = 4;             ///< query heads per K/V head
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2PartChunks = 33;     ///< SYCL: the attention partials hold up to 33 chunks of 64 keys (part: kDf2PartChunks x 8 x 32 x 130 floats)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]  (+ resid[b][c] when
/// resid != null; out may equal resid).  x is [rows][H]; base is [2][H]; `dyn` points at this convolution's [2][groups] slice of row 0.
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H,
              int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in double first, so a large
/// position keeps its precision under fast math).  table: [rows][2][64].
void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head): out = rope(rmsnorm(in) * gamma).  `in` rows are `in_stride` floats apart (heads * 128 contiguous per row).  The
/// rotation is the neox/rotate_half one over the whole head dim with row r's entry of `rope_table` (null: the norm only).  The result of row r goes to
/// out + slot(r) * heads * 128 with slot(r) = (slot_mod > 0 ? pos[r] % slot_mod : r).  `rope` false: the norm only.
void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream);

/// out[slot(r)][c] = in[r][c], slot as above (the value half of the ring write).
void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream);

/// Attention of the block's 8 query rows (q: [8][32][128], already normed and rotated) over the context ring (kring, vring:
/// head-major BF16 uint16_t [8][ring_slots][128]) and the block's own keys (kblk, vblk: [8][8][128]).  Row i at position s + i sees context position j when
/// s + i - j < window (j in [max(0, s - window + 1), s - 1], slot j % ring_slots) and every block key.  `s` is read from *anchor_pos
/// on the device.  Partials in `part` ([kDf2MaxChunks][8][32][130] floats) are combined and the 8 output rows (4096 wide) written planar-quantized to xq / xd.
void df2_attention(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr,
                   int nh = 32, int nkv = 8, const float* rel_rope = nullptr);

/// The Q8 GEMM the drafter's matrices run on.  A weight matrix is TILED (see the layout note in dflash2.cu; df2_q8_tile makes it from GGUF Q8_0 blocks):
/// the int8 plane at `w` (n_out * n_in bytes) then the fp16 scale plane.  Activations are planar (df2_quant_rows and the fused quantizers below):
/// xq is int8 [col][n_in] (8 columns of n_in bytes), xd float [col][n_in / 32].  Up to 3 matrices that share the input run in one launch; y (matrix i)
/// is [ncols][n_out].  n_in a multiple of 512, n_out of 16, ncols 1..8 (the other columns of xq are read and dropped).
/// Bench only: pick a GEMM kernel variant (0 = the default).
/// df2_rope_table with the inverse frequencies computed once (df2_rope_inv: the same double-precision pow per i), so a round pays no pow: the same table, bitwise.
void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
/// Phase 5.5: Precompute static [max_pos][2][64] window-relative RoPE cos/sin table once in double precision.
void df2_rope_rel_table(float theta, int max_pos, float* rel_table, void* stream);
/// Fill pos[i] = pos0 + i for i in 0..rows-1 on the device (async batched context updates without host sync).
void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream);
/// The same table computed on the host (double precision, bitwise the CUDA kernel up to sincosf): table [rows][2][64].  The SYCL port uses this one: a kernel with FP64 operations on an Arc Alchemist (IGC DP emulation) slows every later kernel of the process by 2x or more, so the drafter has no device FP64.
void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table);
void df2_gemm_variant(int v);
/// Bench only: attention variants (bit 0 skips Q K^T, bit 1 skips P V).
void df2_attention_variant(int v);
/// Bench only (SYCL): keys per attention work-group, 64 or 128 (0 = the default).
void df2_attention_chunk(int ck);
/// q4: the weights are the Q4_0 nibble plane (n_out * n_in / 2 bytes, see gemm4_kernel in dflash2.cu) then the fp16 scale plane (df2_q4_tile); all matrices of a launch share the format.
struct Df2Mat { const void* w; float* y; int n_out; bool q4 = false; };
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream);
/// Planar quantization of rows x[ncols][K].
void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream);
/// RMS norm (weights gamma) of `rows` rows of N, written to xn (optional) and quantized.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream);
/// df2_conv without residual, then quantized.
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream);
/// silu(gate) * up of `rows` rows of I, quantized.
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream);
/// GGUF Q8_0 blocks (34 bytes) of a matrix with rows of n_in -> the tiled qs plane and the tiled d plane (count = rows * n_in / 32 blocks).
void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
/// ggml Q4_0 blocks (18 bytes) of a matrix with rows of n_in -> the tiled nibble plane (n_out * n_in / 2 bytes) and the tiled d plane (Df2Mat::q4).
void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn (optional) and the planar quantization.
/// rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream);
/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream);
/// Phase 5.5: Window-relative block Q/K RMSNorm + RoPE (uses static rel_rope table at nctx + local_row; zero df2_rope_table_inv launch!).
void df2_norm_rope_qk_rel(const float* q, const float* k, const float* gq, const float* gk, const float* rel_rope,
                          const int32_t* anchor_pos, int window, float* qo, float* ko, int rows, int q_heads, int k_heads,
                          float eps, void* stream);
/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major BF16 rings at slot pos[r] % slots.  With `tag` (int64 per slot) the slot is
/// stamped (*epoch << 32 | pos) and the attention (same tag / epoch) ignores a slot whose stamp is not the position it expects.
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// Phase 3 Step 5: Batched multi-slot DFlash2 ring write (routes each context row `r` to slot `row_slot[r]`'s private K/V ring in ONE launch).
struct Df2RingBatch {
    static constexpr int kMaxSlots = 8;
    uint16_t* kring[kMaxSlots] = {};
    uint16_t* vring[kMaxSlots] = {};
    int64_t* tag[kMaxSlots] = {};
    int32_t epoch[kMaxSlots] = {};
};
void df2_kv_ring_batch(const float* kin, const float* vin, const float* gk, const int32_t* pos, const int32_t* row_slot,
                       const float* table, const Df2RingBatch& rb, int slots, int rows, int heads, float eps, void* stream);
void df2_kv_ring_batch_dev(const float* kin, const float* vin, const float* gk, const int32_t* pos, const int32_t* row_slot,
                           const float* table, const Df2RingBatch* rb_dev, int slots, int rows, int heads, float eps, void* stream);

/// Phase 3.5: Batched multi-slot DFlash2 Tensor-Core attention (all `n_slots` slots in 2 launches per layer, graph-capturable!).
void df2_attention_batch(const float* q, const Df2RingBatch* rb_dev, const float* kblk, const float* vblk,
                         const int32_t* anchor_pos, const int32_t* epochs, int n_slots, int ring_slots, int window,
                         float* part_batch, void* xq, float* xd, void* stream, int nh, int nkv, const float* rel_rope = nullptr);

/// Phase 3 Step 5: Gather `ndraft_per_slot` draft rows (local rows 1..ndraft_per_slot) per active slot out of [n_slots][8][H] into contiguous [n_slots * ndraft_per_slot][H].
void df2_gather_draft_rows(const float* fn, float* dst, int n_slots, int ndraft_per_slot, int H, void* stream);

/// Phase 3 Step 5: Batched candidate selector walk across `n_slots` active slots in ONE launch (`<<<n_slots, 256>>>`).
/// Each slot s owns rows [s * ndraft_per_slot .. (s+1) * ndraft_per_slot - 1], writes out_tok[s * 8 + i] and out_prob[s * 8 + i].
/// `cb_fmt`: 0 = bf16, 1 = q4_0 (18 B/32), 2 = q8_0 (34 B/32).
void df2_select_batch(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb,
                      const uint16_t* succ_cb, int rank, int n_slots, int ndraft_per_slot,
                      const int32_t* anchor_toks, int32_t* out_tok, float* out_prob, void* stream, int cb_fmt = 0);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a column to a token id.
/// scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].  n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream);

/// The candidate selector's walk (`cb_fmt`: 0 = bf16, 1 = q4_0, 2 = q8_0).
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, int cb_fmt = 0);

/// Phase 5 Pillar 4: 1-CTA (< 15 us) exact 16x16 Bilinear K-Best Viterbi W<=8 Tree Builder (CUDA Graph safe!).
/// Precomputes the full 16x16 bilinear transition log-prob tables S_t(a,b) = U_t(b) + <A[a]*H(h_t), B[b]> across
/// all `rows <= 7` steps in parallel across 8 warps, then runs a 1-warp exact global-optimum expected-acceptance
/// rooted subtree extractor for up to `max_nodes <= 8` nodes (reading `*max_nodes_dev` if non-null).
void df2_select_tree(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb,
                     const uint16_t* succ_cb, int rank, int rows, const int32_t* anchor_tok, int max_nodes,
                     float min_child_p, int32_t* out_tok, int32_t* out_parent, float* out_prob,
                     int32_t* out_n_nodes, void* stream, int cb_fmt = 0, const int32_t* max_nodes_dev = nullptr);

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) - the layer output with
/// its pending FFN write (gr_write) applied, averaged over the streams.  R rows are `R_stride` floats apart, bo rows `bo_stride`, inject rows
/// `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride (a tap slot).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);

}  // namespace strata::kernels
