// include/strata/core/nvme_prefix_cache.hpp - Phase 1 Step 4 + Refinement #3:
// Content-addressed 16K-token NVMe prefix + exact FP32 GDN recurrent state checkpointing.
//
// Safety invariants:
//   - Defaults to $STRATA_NVME_PREFIX_DIR (or $XDG_CACHE_HOME/strata-nvme/prefix16k,
//     $HOME/.cache/strata-nvme/prefix16k on POSIX, %LOCALAPPDATA%/strata-nvme/prefix16k on Windows).
//   - Hard LRU cache cap: <= 16 GiB across all checkpoint files.
//   - Runtime free-space guard (std::filesystem::space): evicts oldest LRU files before write
//     and refuses writes whenever free space on the target filesystem is < 25 GiB.
#pragma once

#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace strata::core {

struct NvmePrefixCacheConfig {
    static constexpr int64_t kBlockTokens = 16384;
    static constexpr uint64_t kMaxCacheBytes = 16ull << 30;     // <= 16 GiB hard LRU cap
    static constexpr uint64_t kMinRootFreeBytes = 25ull << 30;  // >= 25 GiB free space guard on /
    static constexpr uint32_t kMagic = 0x5354504Bu;             // "STPK"
    static constexpr uint32_t kVersion = 1u;
};

struct NvmePrefixHeader {
    uint32_t magic = NvmePrefixCacheConfig::kMagic;
    uint32_t version = NvmePrefixCacheConfig::kVersion;
    int64_t pos_end = 0;         // exact token count covered [0, pos_end), multiple of 16384
    int32_t kv_fmt = 0;
    int32_t idx_fp8 = 0;
    int32_t page_size = 0;
    int32_t n_qsa = 0;
    int32_t n_gdn = 0;
    int32_t ple_prev[2] = {-1, -1};
    uint64_t gdn_bytes = 0;
    uint64_t ple_hist_bytes = 0;
    uint64_t kv_block_bytes = 0;
    uint64_t delta_pages = 0;
    uint64_t delta_idx_blocks = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
};

namespace nvme_prefix_detail {

inline bool is_banned_hdd_path(const std::string& p) {
    return p.rfind("/mnt/archive", 0) == 0;
}

inline std::string default_cache_dir() {
#if defined(_WIN32)
    if (const char* la = std::getenv("LOCALAPPDATA"); la != nullptr && la[0] != '\0')
        return std::string(la) + "\\strata-nvme\\prefix16k";
    return ".strata-nvme-prefix16k";
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0')
        return std::string(xdg) + "/strata-nvme/prefix16k";
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0')
        return std::string(home) + "/.cache/strata-nvme/prefix16k";
    return "/tmp/strata-nvme-prefix16k";
#endif
}

inline std::string cache_dir() {
    const char* env = std::getenv("STRATA_NVME_PREFIX_DIR");
    std::string dir = (env != nullptr && env[0] != '\0') ? std::string(env) : default_cache_dir();
    if (is_banned_hdd_path(dir)) {
        std::fprintf(stderr, "strata nvme-prefix: REFUSING banned HDD path %s\n", dir.c_str());
        return {};
    }
    return dir;
}

inline bool enabled() {
    const char* env = std::getenv("STRATA_NVME_PREFIX");
    return env == nullptr || env[0] != '0';
}

inline uint64_t fs_free_bytes(const std::string& dir) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (!ec) return (uint64_t) sp.available;
    return 0;
}

inline void hash_mix(uint64_t& h0, uint64_t& h1, uint64_t v) {
    h0 ^= v + 0x9E3779B97F4A7C15ull + (h0 << 6) + (h0 >> 2);
    h0 *= 0xBF58476D1CE4E5B9ull;
    h1 ^= (v ^ h0) + 0x94D049BB133111EBull + (h1 << 7) + (h1 >> 3);
    h1 *= 0x94D049BB133111EBull;
}

inline std::pair<uint64_t, uint64_t> prefix_hash(const ModelGeometry& g, int kv_fmt, bool idx_fp8,
                                                 const int64_t* tokens, int64_t n_tok) {
    uint64_t h0 = 0xCBF29CE484222325ull;
    uint64_t h1 = 0x84222325CBF29CE4ull;
    hash_mix(h0, h1, (uint64_t) g.n_layers);
    hash_mix(h0, h1, (uint64_t) g.n_embd);
    hash_mix(h0, h1, (uint64_t) g.n_expert);
    hash_mix(h0, h1, (uint64_t) kv_fmt);
    hash_mix(h0, h1, (uint64_t) (idx_fp8 ? 1 : 0));
    hash_mix(h0, h1, (uint64_t) n_tok);
    for (int64_t i = 0; i < n_tok; ++i) hash_mix(h0, h1, (uint64_t) tokens[i]);
    return {h0, h1};
}

inline std::string ckpt_path(const std::string& dir, uint64_t h0, uint64_t h1, int64_t pos_end) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "p%07lld_%016llx%016llx.ckpt",
                  (long long) pos_end, (unsigned long long) h0, (unsigned long long) h1);
    return dir + "/" + buf;
}

inline bool enforce_budget(const std::string& dir, uint64_t incoming_bytes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;

    struct Entry { fs::path p; uint64_t sz; fs::file_time_type mt; };
    std::vector<Entry> files;
    uint64_t total = 0;
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        if (!de.is_regular_file(ec)) continue;
        if (de.path().extension() != ".ckpt") continue;
        const uint64_t sz = de.file_size(ec);
        const auto mt = de.last_write_time(ec);
        files.push_back({de.path(), sz, mt});
        total += sz;
    }
    std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) { return a.mt < b.mt; });

    size_t idx = 0;
    while (idx < files.size()) {
        const uint64_t free_b = fs_free_bytes(dir);
        const bool free_ok = free_b >= NvmePrefixCacheConfig::kMinRootFreeBytes + incoming_bytes;
        const bool cap_ok = (total + incoming_bytes) <= NvmePrefixCacheConfig::kMaxCacheBytes;
        if (free_ok && cap_ok) break;
        fs::remove(files[idx].p, ec);
        if (!ec) total = total >= files[idx].sz ? total - files[idx].sz : 0;
        ++idx;
    }
    const uint64_t free_after = fs_free_bytes(dir);
    if (free_after < NvmePrefixCacheConfig::kMinRootFreeBytes + incoming_bytes) {
        std::fprintf(stderr, "strata nvme-prefix: skipping write (%.2f GiB free on / < 25 GiB guard)\n",
                     (double) free_after / 1073741824.0);
        return false;
    }
    if (total + incoming_bytes > NvmePrefixCacheConfig::kMaxCacheBytes) {
        std::fprintf(stderr, "strata nvme-prefix: skipping write (exceeds 16 GiB LRU cap)\n");
        return false;
    }
    return true;
}

// Gather/scatter a single logical KV page `b` of QSA layer `st` between GPU/pinned-host and `host_buf` (len = kv_block_bytes).
inline bool copy_qsa_page(const QsaState& st, const strata::kernels::QsaShapes& s, int fmt,
                          const std::vector<int32_t>& h_pt, const std::vector<int32_t>& h_ct,
                          int64_t b, uint8_t* host_buf, bool to_host) {
    const int64_t rows = s.n_head_kv * s.page_size;
    const int32_t vslot = h_pt[(size_t) b];
    const int32_t cslot = (st.map.n_cold > 0) ? h_ct[(size_t) b] : -1;
    const bool in_vram = vslot >= 0;
    const bool in_cold = !in_vram && cslot >= 0;
    const bool in_mirror = !in_vram && !in_cold && st.kv_mode == 1 && st.map.n_cold == 0 && st.host.present();
    if (!in_vram && !in_cold && !in_mirror) return false;
    const int64_t slot = in_vram ? vslot : (in_cold ? cslot : b);

    auto xfer = [&](void* dev_base, size_t elem_bytes) -> bool {
        uint8_t* p = (uint8_t*) dev_base + (size_t) slot * elem_bytes;
        const cudaError_t ce = to_host
            ? cudaMemcpy(host_buf, p, elem_bytes, cudaMemcpyDefault)
            : cudaMemcpy(p, host_buf, elem_bytes, cudaMemcpyDefault);
        host_buf += elem_bytes;
        return ce == cudaSuccess;
    };

    if (fmt == strata::kernels::kKvQ4) {
        const size_t nb = (size_t) rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
        return xfer(in_vram ? st.k_q4 : st.host.k_q4, nb) &&
               xfer(in_vram ? st.v_q4 : st.host.v_q4, nb);
    } else if (fmt == strata::kernels::kKvInt8) {
        const size_t nc = (size_t) rows * (size_t) s.head_dim;
        const size_t ns = (size_t) rows * (size_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
        return xfer(in_vram ? st.k_q : st.host.k_q, nc) &&
               xfer(in_vram ? st.v_q : st.host.v_q, nc) &&
               xfer(in_vram ? st.k_scale : st.host.k_scale, ns) &&
               xfer(in_vram ? st.v_scale : st.host.v_scale, ns);
    }
    return false;
}

}  // namespace nvme_prefix_detail

/// Save a content-addressed 16K-token checkpoint covering delta pages [pos_end - 16384, pos_end)
/// + full FP32 GDN recurrent state + PLE history at `pos_end`.
inline bool nvme_prefix_save_16k(const SessionState& ss, const ModelGeometry& g,
                                 const int64_t* tokens, int64_t pos_end) {
    if (!nvme_prefix_detail::enabled()) return false;
    if (pos_end <= 0 || (pos_end % NvmePrefixCacheConfig::kBlockTokens) != 0) return false;
    if (ss.layer_lo != 0 || ss.layer_hi != g.n_layers) return false;   // single-GPU full model
    const std::string dir = nvme_prefix_detail::cache_dir();
    if (dir.empty()) return false;

    const auto s = strata::kernels::qsa_real_shapes();
    const QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    const int fmt = qsa_kv_format(q0);
    if (fmt != strata::kernels::kKvQ4 && fmt != strata::kernels::kKvInt8) return false;

    const auto [h0, h1] = nvme_prefix_detail::prefix_hash(g, fmt, q0.idx_fp8, tokens, pos_end);
    const std::string path = nvme_prefix_detail::ckpt_path(dir, h0, h1, pos_end);
    if (std::filesystem::exists(path)) return true;   // already cached

    const int64_t n_qsa = g.n_qsa_layers();
    const int64_t n_gdn = g.n_gdn_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const uint64_t gdn_bytes = (uint64_t) n_gdn * gdn_floats * sizeof(float);
    const uint64_t ple_bytes = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
    const uint64_t blk_bytes = strata::kernels::kv_block_bytes(s, fmt);
    const int64_t p_lo = (pos_end - NvmePrefixCacheConfig::kBlockTokens) / s.page_size;
    const int64_t p_hi = pos_end / s.page_size;
    const uint64_t delta_pages = (uint64_t) (p_hi - p_lo);
    const int64_t ib_lo = (pos_end - NvmePrefixCacheConfig::kBlockTokens) / s.idx_block;
    const int64_t ib_hi = pos_end / s.idx_block;
    const uint64_t delta_ib = (uint64_t) (ib_hi - ib_lo);
    const uint64_t idx_row_bytes = q0.idx_fp8 ? ((uint64_t) s.idx_dim + 2) : ((uint64_t) s.idx_dim * 4);
    const uint64_t tail_bytes = (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;
    const uint64_t dead_bytes = (uint64_t) s.idx_dim * 4;
    const uint64_t est_size = sizeof(NvmePrefixHeader) + gdn_bytes + ple_bytes +
                              (uint64_t) n_qsa * (delta_pages * blk_bytes + delta_ib * idx_row_bytes + tail_bytes + dead_bytes);

    if (!nvme_prefix_detail::enforce_budget(dir, est_size)) return false;

    cudaDeviceSynchronize();
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;

    NvmePrefixHeader hdr;
    hdr.pos_end = pos_end;
    hdr.kv_fmt = fmt;
    hdr.idx_fp8 = q0.idx_fp8 ? 1 : 0;
    hdr.page_size = (int32_t) s.page_size;
    hdr.n_qsa = (int32_t) n_qsa;
    hdr.n_gdn = (int32_t) n_gdn;
    hdr.ple_prev[0] = ss.ple_prev[0];
    hdr.ple_prev[1] = ss.ple_prev[1];
    hdr.gdn_bytes = gdn_bytes;
    hdr.ple_hist_bytes = ple_bytes;
    hdr.kv_block_bytes = blk_bytes;
    hdr.delta_pages = delta_pages;
    hdr.delta_idx_blocks = delta_ib;
    hdr.hash_lo = h0;
    hdr.hash_hi = h1;

    bool ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1;
    std::vector<uint8_t> buf(std::max<uint64_t>(gdn_bytes, std::max<uint64_t>(ple_bytes, blk_bytes)));
    if (ok) {
        ok = cudaMemcpy(buf.data(), ss.gdn_state, gdn_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             std::fwrite(buf.data(), 1, gdn_bytes, f) == gdn_bytes;
    }
    if (ok && ss.ple_hist != nullptr) {
        ok = cudaMemcpy(buf.data(), ss.ple_hist, ple_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             std::fwrite(buf.data(), 1, ple_bytes, f) == ple_bytes;
    }

    std::vector<int32_t> h_pt, h_ct;
    std::vector<uint8_t> idx_buf((size_t) (delta_ib * (uint64_t) s.idx_dim * 4));
    for (int64_t qi = 0; ok && qi < n_qsa; ++qi) {
        const QsaState& st = ss.qsa_states[qi];
        h_pt.resize((size_t) st.n_pages);
        ok = cudaMemcpy(h_pt.data(), st.page_table, (size_t) st.n_pages * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok && st.map.n_cold > 0) {
            h_ct.resize((size_t) st.n_pages);
            ok = cudaMemcpy(h_ct.data(), st.map.cold_table, (size_t) st.n_pages * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        for (int64_t b = p_lo; ok && b < p_hi; ++b) {
            ok = nvme_prefix_detail::copy_qsa_page(st, s, fmt, h_pt, h_ct, b, buf.data(), true) &&
                 std::fwrite(buf.data(), 1, blk_bytes, f) == blk_bytes;
        }
        if (ok) {
            if (st.idx_fp8) {
                const size_t cb = (size_t) delta_ib * (size_t) s.idx_dim;
                const size_t sb = (size_t) delta_ib * 2;
                ok = cudaMemcpy(idx_buf.data(), st.idx_pooled_fp8 + (size_t) ib_lo * s.idx_dim, cb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     std::fwrite(idx_buf.data(), 1, cb, f) == cb &&
                     cudaMemcpy(idx_buf.data(), st.idx_pooled_scale + ib_lo, sb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     std::fwrite(idx_buf.data(), 1, sb, f) == sb;
            } else {
                const size_t fb = (size_t) delta_ib * (size_t) s.idx_dim * 4;
                ok = cudaMemcpy(idx_buf.data(), st.idx_pooled + (size_t) ib_lo * s.idx_dim, fb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     std::fwrite(idx_buf.data(), 1, fb, f) == fb;
            }
        }
        if (ok) {
            ok = cudaMemcpy(buf.data(), st.idx_tail, tail_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::fwrite(buf.data(), 1, tail_bytes, f) == tail_bytes &&
                 cudaMemcpy(buf.data(), st.idx_dead, dead_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::fwrite(buf.data(), 1, dead_bytes, f) == dead_bytes;
        }
    }
    std::fclose(f);
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    std::rename(tmp.c_str(), path.c_str());
    std::fprintf(stderr, "strata nvme-prefix: saved 16K checkpoint @ %lld tokens (%.1f MiB -> %s)\n",
                 (long long) pos_end, (double) est_size / 1048576.0, path.c_str());
    return true;
}

/// Restore the longest chain of 16K checkpoints [0, *out_pos) matching `tokens[0..n_prompt)`.
inline bool nvme_prefix_restore(SessionState& ss, const ModelGeometry& g,
                                const int64_t* tokens, int64_t n_prompt, int64_t* out_pos) {
    *out_pos = 0;
    if (!nvme_prefix_detail::enabled() || n_prompt < NvmePrefixCacheConfig::kBlockTokens) return true;
    if (ss.layer_lo != 0 || ss.layer_hi != g.n_layers) return true;
    const std::string dir = nvme_prefix_detail::cache_dir();
    if (dir.empty()) return true;

    const auto s = strata::kernels::qsa_real_shapes();
    const QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    const int fmt = qsa_kv_format(q0);
    if (fmt != strata::kernels::kKvQ4 && fmt != strata::kernels::kKvInt8) return true;

    // Walk contiguous 16K checkpoints starting at 16384
    std::vector<std::string> chain;
    for (int64_t end = NvmePrefixCacheConfig::kBlockTokens; end <= n_prompt; end += NvmePrefixCacheConfig::kBlockTokens) {
        const auto [h0, h1] = nvme_prefix_detail::prefix_hash(g, fmt, q0.idx_fp8, tokens, end);
        const std::string p = nvme_prefix_detail::ckpt_path(dir, h0, h1, end);
        if (!std::filesystem::exists(p)) break;
        chain.push_back(p);
    }
    if (chain.empty()) return true;

    const int64_t n_qsa = g.n_qsa_layers();
    const uint64_t tail_bytes = (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;
    const uint64_t dead_bytes = (uint64_t) s.idx_dim * 4;
    std::vector<uint8_t> buf, idx_buf;
    std::vector<int32_t> h_pt, h_ct;

    for (size_t ci = 0; ci < chain.size(); ++ci) {
        std::FILE* f = std::fopen(chain[ci].c_str(), "rb");
        if (!f) return false;
        NvmePrefixHeader hdr;
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != NvmePrefixCacheConfig::kMagic ||
            hdr.version != NvmePrefixCacheConfig::kVersion || hdr.kv_fmt != fmt ||
            hdr.idx_fp8 != (q0.idx_fp8 ? 1 : 0) || hdr.page_size != s.page_size || hdr.n_qsa != n_qsa) {
            std::fclose(f);
            return false;
        }
        const bool is_last = (ci + 1 == chain.size());
        if (is_last) {
            buf.resize((size_t) std::max<uint64_t>(hdr.gdn_bytes, std::max<uint64_t>(hdr.ple_hist_bytes, hdr.kv_block_bytes)));
            if (std::fread(buf.data(), 1, hdr.gdn_bytes, f) != hdr.gdn_bytes ||
                cudaMemcpy(ss.gdn_state, buf.data(), hdr.gdn_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fclose(f); return false;
            }
            if (ss.ple_hist != nullptr &&
                (std::fread(buf.data(), 1, hdr.ple_hist_bytes, f) != hdr.ple_hist_bytes ||
                 cudaMemcpy(ss.ple_hist, buf.data(), hdr.ple_hist_bytes, cudaMemcpyHostToDevice) != cudaSuccess)) {
                std::fclose(f); return false;
            }
            ss.ple_prev[0] = hdr.ple_prev[0];
            ss.ple_prev[1] = hdr.ple_prev[1];
        } else {
            buf.resize((size_t) std::max<uint64_t>(hdr.kv_block_bytes, 4096));
            std::fseek(f, (long) (hdr.gdn_bytes + hdr.ple_hist_bytes), SEEK_CUR);
        }

        const int64_t p_lo = (hdr.pos_end - NvmePrefixCacheConfig::kBlockTokens) / s.page_size;
        const int64_t p_hi = hdr.pos_end / s.page_size;
        const int64_t ib_lo = (hdr.pos_end - NvmePrefixCacheConfig::kBlockTokens) / s.idx_block;
        idx_buf.resize((size_t) (hdr.delta_idx_blocks * (uint64_t) s.idx_dim * 4));

        for (int64_t qi = 0; qi < n_qsa; ++qi) {
            const QsaState& st = ss.qsa_states[qi];
            if (st.map.n_cold > 0) {
                strata::kernels::kv_stream_ensure_append_range(st.map, qsa_attn_pools(st), st.host, fmt,
                                                               hdr.pos_end - NvmePrefixCacheConfig::kBlockTokens,
                                                               NvmePrefixCacheConfig::kBlockTokens, s, nullptr);
                cudaDeviceSynchronize();
            }
            h_pt.resize((size_t) st.n_pages);
            cudaMemcpy(h_pt.data(), st.page_table, (size_t) st.n_pages * 4, cudaMemcpyDeviceToHost);
            if (st.map.n_cold > 0) {
                h_ct.resize((size_t) st.n_pages);
                cudaMemcpy(h_ct.data(), st.map.cold_table, (size_t) st.n_pages * 4, cudaMemcpyDeviceToHost);
            }
            for (int64_t b = p_lo; b < p_hi; ++b) {
                if (std::fread(buf.data(), 1, hdr.kv_block_bytes, f) != hdr.kv_block_bytes ||
                    !nvme_prefix_detail::copy_qsa_page(st, s, fmt, h_pt, h_ct, b, buf.data(), false)) {
                    std::fclose(f); return false;
                }
            }
            if (st.idx_fp8) {
                const size_t cb = (size_t) hdr.delta_idx_blocks * (size_t) s.idx_dim;
                const size_t sb = (size_t) hdr.delta_idx_blocks * 2;
                if (std::fread(idx_buf.data(), 1, cb, f) != cb ||
                    cudaMemcpy(st.idx_pooled_fp8 + (size_t) ib_lo * s.idx_dim, idx_buf.data(), cb, cudaMemcpyHostToDevice) != cudaSuccess ||
                    std::fread(idx_buf.data(), 1, sb, f) != sb ||
                    cudaMemcpy(st.idx_pooled_scale + ib_lo, idx_buf.data(), sb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fclose(f); return false;
                }
            } else {
                const size_t fb = (size_t) hdr.delta_idx_blocks * (size_t) s.idx_dim * 4;
                if (std::fread(idx_buf.data(), 1, fb, f) != fb ||
                    cudaMemcpy(st.idx_pooled + (size_t) ib_lo * s.idx_dim, idx_buf.data(), fb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fclose(f); return false;
                }
            }
            if (is_last) {
                if (std::fread(buf.data(), 1, tail_bytes, f) != tail_bytes ||
                    cudaMemcpy(st.idx_tail, buf.data(), tail_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                    std::fread(buf.data(), 1, dead_bytes, f) != dead_bytes ||
                    cudaMemcpy(st.idx_dead, buf.data(), dead_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fclose(f); return false;
                }
            } else {
                std::fseek(f, (long) (tail_bytes + dead_bytes), SEEK_CUR);
            }
        }
        std::fclose(f);
        *out_pos = hdr.pos_end;
    }
    cudaDeviceSynchronize();
    std::fprintf(stderr, "strata nvme-prefix: restored %lld tokens (%zu x 16K NVMe checkpoints)\n",
                 (long long) *out_pos, chain.size());
    return true;
}

}  // namespace strata::core
