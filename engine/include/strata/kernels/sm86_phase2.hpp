// include/strata/kernels/sm86_phase2.hpp - Phase 2 lossless sm_86 repacked kernels & registries.
//
// Covers all hot weight formats of Qwen4-35B-A3B-Heretic-IQ3_M on Ampere (sm_86):
//   1. Zero-overhead 5-plane SoA IQ3_S (exact 110.0 B/block, 0 MiB overhead):
//      - Dense (ssm_out, QSA attn_q/k, blk.1.ple_key/value) + Grouped MoE (115x gate/up/down, fused gate+up+SiLU)
//   2. Asymmetric Q4_K Marlin (128 B qs + 32 B lossless FP16 (d_sub, neg_m_sub) group-32 planes, zero 1024x cancellation):
//      - Dense (attn_qkv, attn_gate, QSA attn_o/v, shexp) + Grouped MoE (blk.0..4.ffn_down_exps) + Prefill TC GEMM
//   3. Zero-overhead 4-plane SoA Q6_K (exact 210.0 B/block, 0 MiB overhead):
//      - Untied LM head (output.weight, 248320 x 2048)
//   4. L2-Resident 2-Kernel BF16 HyperConnections (0 MiB overhead, CUDA Graph safe, m16n8k16 BF16 Tensor Cores):
//      - (fused_norm_gr_down_tc) -> L2-persisting 260xT buffer -> (fused_gr_up_mix_tc)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct FusedGrArgs;

// =========================================================================
// 1. Zero-Overhead 5-Plane [kb][row] SoA IQ3_S (exact 110.0 B/block)
// =========================================================================
inline constexpr size_t sm86_iq3s_soa_bytes(int64_t n_rows, int64_t n_in) noexcept {
    return (size_t) n_rows * (size_t) (n_in / 256) * 110u;
}

/// Repack raw GGUF block_iq3_s [n_rows, n_in/256] into coalesced 5-plane [kb][row] SoA (out-of-place).
void sm86_repack_iq3s_soa(const void* raw_iq3s, void* dst_soa, int64_t n_rows, int64_t n_in, void* stream);

/// Dense SoA IQ3_S GEMV/GEMM with direct FP32 activations (rounded to FP16 internally; zero Q8_1 quantization loss).
/// x: [ncols, n_in] FP32, y: [ncols, n_out] FP32.
void sm86_iq3s_soa_gemv(const void* w_soa, const float* x, float* y, int n_in, int n_out, int ncols, void* stream);

/// Coalesced SoA IQ3_S -> FP16 dequantizer (n_rows x n_in) for prefill GEMM integration.
void sm86_iq3s_soa_dequant_f16(const void* w_soa, int n_rows, int n_in, uint16_t* dst_f16, void* stream);

/// Interleaved gate/up SoA IQ3_S -> FP16 dequantizer (row 2r = gate r, row 2r+1 = up r).
void sm86_iq3s_soa_dequant_gu_f16(const void* gate_soa, const void* up_soa, int n_ff, int n_embd, uint16_t* dst_f16,
                                  void* stream);

/// Grouped MoE SoA IQ3_S fused gate + up + SiLU:
/// Reads X[ent_tok[e]] (FP32 [n_embd]) once into SMEM, computes gate & up with coalesced [kb][row] SoA loads +
/// shared-memory iq3s_grid LUT, fuses silu(gate) * up in registers -> H[e][n_ff] FP32.
void sm86_iq3s_soa_moe_gu_silu(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                               const int32_t* ent_tok, int64_t cap_groups, size_t up_off, int n_embd, int n_ff,
                               const float* x_f32, float* h_out, void* stream, int64_t grid_groups = 0, int n_tok = 0);

/// Grouped MoE SoA IQ3_S down projection: reads H[e][n_ff] FP32 -> writes out[ent_dst[e]][n_embd] FP32.
void sm86_iq3s_soa_moe_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_dst, int64_t cap_groups, size_t down_off, int n_embd, int n_ff,
                            const float* h_in, float* out, void* stream, int64_t grid_groups = 0);

// =========================================================================
// 2. Asymmetric Q4_K Marlin (128 B qs + 32 B FP16 (d_sub, neg_m_sub))
// =========================================================================
inline constexpr size_t sm86_q4k_marlin_qs_bytes(int64_t n_rows, int64_t n_in) noexcept {
    return (size_t) n_rows * (size_t) (n_in / 256) * 128u;
}
inline constexpr size_t sm86_q4k_marlin_dm_bytes(int64_t n_rows, int64_t n_in) noexcept {
    return (size_t) n_rows * (size_t) (n_in / 256) * 32u;   // 8 x half2(d_sub, neg_m_sub)
}

/// Repack raw GGUF block_q4_K [n_rows, n_in/256] into [kb*8+sb][row] coalesced qs_plane (128B/blk) +
/// lossless FP16 (d_sub, neg_m_sub) dm_plane (32B/blk). Zero 1024x bias cancellation.
void sm86_repack_q4k_marlin(const void* raw_q4k, void* dst_qs, void* dst_dm, int64_t n_rows, int64_t n_in,
                            void* stream);

/// Asymmetric Q4_K Marlin GEMV/GEMM for M = 1..24 (FP32 activations -> FP32 output; uses exact __hsub2(1024+q, 1024)
/// followed by __hfma2(q, d_sub, neg_m_sub) and mma.sync.m16n8k16 for M >= 4).
void sm86_q4k_marlin_gemv(const void* w_qs, const void* w_dm, const float* x, float* y, int n_in, int n_out, int ncols,
                          void* stream);

/// Asymmetric Q4_K Marlin prefill GEMM (FP16 activations [M, ldx] -> FP32 output [M, ldy], m16n8k16 Tensor Cores).
void sm86_q4k_marlin_gemm_f16(const void* w_qs, const void* w_dm, const uint16_t* x_f16, float* y, int n_in, int n_out,
                              int M, int ldx, int ldy, void* stream);

/// Coalesced Asymmetric Q4_K Marlin -> FP16 dequantizer (n_rows x n_in).
void sm86_q4k_marlin_dequant_f16(const void* w_qs, const void* w_dm, int n_rows, int n_in, uint16_t* dst_f16,
                                 void* stream);

/// Grouped MoE Asymmetric Q4_K Marlin down projection for blk.0..4.ffn_down_exps:
/// grp_ptr[g] + down_off holds qs_plane (128B/blk) followed immediately by dm_plane (32B/blk) (or separate dm_stride).
void sm86_q4k_marlin_moe_down(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                              const int32_t* ent_dst, int64_t cap_groups, size_t down_qs_off, size_t down_dm_off,
                              int n_embd, int n_ff, const float* h_in, float* out, void* stream,
                              int64_t grid_groups = 0);

// =========================================================================
// 3. Zero-Overhead 4-Plane [kb][row] SoA Q6_K (exact 210.0 B/block)
// =========================================================================
inline constexpr size_t sm86_q6k_soa_bytes(int64_t n_rows, int64_t n_in) noexcept {
    return (size_t) n_rows * (size_t) (n_in / 256) * 210u;
}

/// Repack raw GGUF block_q6_K [n_rows, n_in/256] into coalesced 4-plane [kb][row] SoA (exact 210 B/block).
void sm86_repack_q6k_soa(const void* raw_q6k, void* dst_soa, int64_t n_rows, int64_t n_in, void* stream);

/// Stream-repack a contiguous row chunk [row0, row0 + n_rows_chunk) of raw block_q6_K into a full [total_rows, n_in/256]
/// 4-plane SoA buffer (keeps peak load-time scratch <= 64 MiB with 0 MiB steady-state overhead).
void sm86_repack_q6k_soa_chunk(const void* raw_chunk, void* dst_soa, int64_t row0, int64_t n_rows_chunk,
                               int64_t total_rows, int64_t n_in, void* stream);

/// Gather a subset of rows [rows[0..n_sub-1]] from a full [total_rows, n_in/256] 4-plane SoA Q6_K matrix
/// directly into a compact [n_sub, n_in/256] 4-plane SoA Q6_K matrix (for DFlash2 draft sub-vocabulary head).
void sm86_q6k_soa_gather_subvocab(const void* src_soa, int64_t total_rows, int64_t n_in, const int32_t* rows,
                                  int64_t n_sub, void* dst_soa, void* stream);

/// Coalesced SoA Q6_K GEMV/GEMM (LM head output.weight, FP32 activations -> FP32 logits).
void sm86_q6k_soa_gemv(const void* w_soa, const float* x, float* y, int n_in, int n_out, int ncols, void* stream);

// =========================================================================
// 4. L2-Resident 2-Kernel BF16 HyperConnections (0 MiB overhead, Graph Safe)
// =========================================================================
/// Pin the tiny 260 x max_T HC intermediate buffer in GA102 L2 cache via cudaStreamSetAttribute(Persisting).
void sm86_hc_pin_l2(void* mid_buf, size_t bytes, void* stream);

/// 2-kernel CUDA-Graph-safe BF16 HyperConnections read:
///   Kernel 1: fused RMSNorm + gr_down (8192->256) + inject (8192->4) -> L2-resident 260 x T buffer
///   Kernel 2: fused SiLU + gr_up (256->8192) + sigmoid gate + 4-stream mix + pending R_out update
/// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for T >= 2 and vectorized uint4 BF16 for T == 1.
bool sm86_hc_2kernel_read(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                          unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

// =========================================================================
// 5. Runtime Registries (Dense Repacked Weights + ExpertCache SoA/Marlin)
// =========================================================================
enum class Sm86DenseKind : int { None = 0, Iq3sSoa = 1, Q4kMarlin = 2, Q6kSoa = 3 };

struct Sm86DenseEntry {
    Sm86DenseKind kind = Sm86DenseKind::None;
    const void* primary = nullptr;   // SoA base or Q4_K qs_plane
    const void* secondary = nullptr; // Q4_K dm_plane (null for IQ3_S / Q6_K)
    int n_in = 0;
    int n_out = 0;
};

bool sm86_phase2_enabled() noexcept;
void sm86_dense_register(const void* key_ptr, const Sm86DenseEntry& entry);
bool sm86_dense_lookup(const void* key_ptr, Sm86DenseEntry& out) noexcept;
void sm86_dense_unregister(const void* key_ptr);

/// High-level dispatch helpers for registered Phase 2 dense/LM-head tensors:
bool sm86_try_dense_f32(const void* key_ptr, const float* x_f32, float* y_f32, int n_in, int n_out, int ncols,
                        void* stream);
/// Phase 5.5: Fused Q6_K SoA LM Head + Per-CTA Top-16 extraction (zero full-vocab DRAM write/read!).
bool sm86_try_q6k_topk16(const void* key_ptr, const float* x_f32, int n_in, int n_out, int ncols,
                         const int32_t* idx_map, float* val_out, int32_t* tok_out, void* stream);
bool sm86_try_shexp_gu_silu(const void* gate_key, const void* up_key, const float* x_f32, float* h_out,
                            int n_in, int n_ff, int ncols, void* stream);
bool sm86_try_dequant_f16(const void* key_ptr, int64_t r0, int64_t n_rows, int64_t n_in, uint16_t* dst_f16,
                          void* stream);
bool sm86_try_gemm_f16(const void* key_ptr, const uint16_t* x_f16, float* y_f32, int n_in, int n_out, int M, int ldx,
                       int ldy, void* stream);

/// Mark whether ExpertCache VRAM slots hold Phase 2 SoA IQ3_S (+ Q4_K Marlin down for blk.0..4).
void sm86_experts_set_repacked(bool on, const uint8_t* cache_base = nullptr, size_t cache_bytes = 0) noexcept;
bool sm86_experts_repacked() noexcept;
bool sm86_ptr_in_repacked_experts(const void* ptr) noexcept;

// =========================================================================
// 6. Phase 5 Pillar 2: 100% Lossless Layer-23 Causal Subtree Pruning Gate
// =========================================================================
struct L23GateWeights {
    const uint16_t* wp = nullptr;     // [rank, d_in] FP16 (parent h23 -> u)
    const uint16_t* wc = nullptr;     // [rank, d_in] FP16 (child h23 -> v)
    const uint16_t* we = nullptr;     // [rank, d_in] FP16 (child emb -> v)
    const float* bp = nullptr;        // [rank] FP32
    const float* bc = nullptr;        // [rank] FP32
    const float* w_out = nullptr;     // [3 * rank] FP32 ([w_u, w_v, w_uv])
    float b_out = 0.0f;
    float w_depth = 0.0f;
    float tau = 0.0f;
    int d_in = 2048;
    int rank = 128;
};

/// Runs right after Layer 23 inside the static tree CUDA Graph (ZERO CPU sync!).
///   - `l23_h`: [B, d_in] FP32 post-Layer-23 hidden states (may be normalized in-place).
///   - `emb`:   [B, d_in] FP32 Layer-0 token embeddings (read-only).
///   - `parent_dev`, `depth_dev`, `n_nodes_dev`: device pointers inside `d_tree_meta_->gdn`.
///   - `gw`: trained Layer-23 gate weights (or nullptr for simulation mask/depth mode).
///   - `sim_mask`: bitmask of nodes to keep when `gw == nullptr` (bit 0 always forced 1).
///   - `max_depth_cap`: if >= 0 and `gw == nullptr`, prunes nodes with `depth[i] > max_depth_cap`.
///   - `scratch`: device scratch (`B * d_in` for normalized emb + `2 * B * rank` for u/v floats).
///   - `d_alive`, `m_alive`: 16-byte device & mapped host alive flags (guaranteed `alive[0] = 1` + causal closure).
void sm86_l23_subtree_gate(float* l23_h, const float* emb, const int32_t* parent_dev, const int32_t* depth_dev,
                           const int32_t* n_nodes_dev, int B, const L23GateWeights* gw, uint32_t sim_mask,
                           int max_depth_cap, float* scratch, uint8_t* d_alive, uint8_t* m_alive, void* stream);

}  // namespace strata::kernels
