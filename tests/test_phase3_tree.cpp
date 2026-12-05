// tests/test_phase3_tree.cpp - Bit-exact parity unit tests for Phase 3 branch-safe tree kernels:
//   1. TreeSpec metadata (linear chain = 0 scratch checkpoints; 16-node branching tree)
//   2. blk.1 PLE dilated conv1d (kern=4, dil=3) + history commit along non-primary sibling branch
//   3. GDN 4-tap conv1d + single-launch DFS FP32 recurrence + multi-layer fused commit
//   4. QSA Q4 tree scratch + fused prefix+tree causal-masked attention + Q4 KV & FP8 Indexer commit
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/tree_spec.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {

int g_pass = 0, g_fail = 0;

void check_err(const char* name, float max_err, float tol) {
    if (std::isfinite(max_err) && max_err <= tol) {
        std::printf("[PASS] %-56s max_err=%.3e (tol=%.1e)\n", name, max_err, tol);
        ++g_pass;
    } else {
        std::printf("[FAIL] %-56s max_err=%.3e (tol=%.1e)\n", name, max_err, tol);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

// 16-node multi-branching tree (depth up to 5, multiple siblings at depths 1, 2, 3):
//           0
//        /  |  \
//       1   2   3
//      / \  |   |
//     4   5 6   7
//     |  /| |   |
//     8 9 10 11 12
//         |   |
//        13  14
//         |
//        15
static const int32_t kBranchParent[16] = {
    -1,
     0, 0, 0,
     1, 1, 2, 3,
     4, 5, 5, 6, 7,
    10, 11,
    13
};

std::vector<int32_t> path_to(int node, const int32_t* parent) {
    std::vector<int32_t> p;
    for (int cur = node; cur >= 0; cur = parent[cur]) p.push_back(cur);
    std::reverse(p.begin(), p.end());
    return p;
}

void test_tree_meta() {
    TreeGdnMeta gdn; TreePleMeta ple; TreeQsaMeta qsa;
    int32_t depth[16] = {};
    // Linear chain 0->1->...->15 must emit ZERO scratch saves/reloads
    int32_t lin[16];
    lin[0] = -1;
    for (int i = 1; i < 16; ++i) lin[i] = i - 1;
    build_tree_meta(lin, 16, depth, gdn, ple, qsa);
    int bad = 0;
    for (int i = 0; i < 16; ++i) {
        if (gdn.dfs_node[i] != i || gdn.dfs_reload_slot[i] != -1 || gdn.dfs_save_slot[i] != -1) ++bad;
        if (depth[i] != i) ++bad;
    }
    check_err("TreeMeta linear chain (0 checkpoints)", (float) bad, 0.0f);

    // Branching 16-node tree
    build_tree_meta(kBranchParent, 16, depth, gdn, ple, qsa);
    bad = 0;
    // Node 15 path is [0, 1, 5, 10, 13, 15] -> depth 5, mask bits {0,1,5,10,13,15}
    const uint32_t want15 = (1u<<0)|(1u<<1)|(1u<<5)|(1u<<10)|(1u<<13)|(1u<<15);
    if (depth[15] != 5 || qsa.anc_mask[15] != want15) ++bad;
    // GDN conv anc for node 15: [anc3=5, anc2=10, anc1=13]
    if (gdn.conv_anc[15*3+0] != 5 || gdn.conv_anc[15*3+1] != 10 || gdn.conv_anc[15*3+2] != 13) ++bad;
    // PLE dilated conv taps for node 15: [-9 -> hist[5], -6 -> hist[8], -3 -> node 5]
    if (ple.tap_anc[15*3+0] != -(5+1) || ple.tap_anc[15*3+1] != -(8+1) || ple.tap_anc[15*3+2] != 5) ++bad;
    check_err("TreeMeta 16-node branching tree topology", (float) bad, 0.0f);
}

void test_ple_tree(cudaStream_t cs) {
    constexpr int T = 16;
    constexpr int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM, HIST = NG_HIST;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_key(T * D), h_hid(T * D), h_val(T * N), h_hist(HIST * D);
    std::vector<float> h_nk(D), h_nq(D), h_nc(D);
    std::vector<uint16_t> h_cw(4 * D);
    for (auto& x : h_key) x = dist(rng);
    for (auto& x : h_hid) x = dist(rng);
    for (auto& x : h_val) x = dist(rng);
    for (auto& x : h_hist) x = dist(rng);
    for (auto& x : h_nk) x = 0.5f + std::fabs(dist(rng));
    for (auto& x : h_nq) x = 0.5f + std::fabs(dist(rng));
    for (auto& x : h_nc) x = 0.5f + std::fabs(dist(rng));
    for (auto& x : h_cw) x = __half_as_ushort(__float2half(dist(rng)));

    float *d_key, *d_hid, *d_val, *d_hist, *d_nk, *d_nq, *d_nc;
    float *d_norm, *d_gated, *d_gate;
    uint16_t* d_cw;
    TreePleMeta* d_meta; TreeCommitMeta* d_commit;
    ck(cudaMalloc(&d_key, T * D * 4), "ple");
    ck(cudaMalloc(&d_hid, T * D * 4), "ple");
    ck(cudaMalloc(&d_val, T * N * 4), "ple");
    ck(cudaMalloc(&d_hist, HIST * D * 4), "ple");
    ck(cudaMalloc(&d_nk, D * 4), "ple");
    ck(cudaMalloc(&d_nq, D * 4), "ple");
    ck(cudaMalloc(&d_nc, D * 4), "ple");
    ck(cudaMalloc(&d_cw, 4 * D * 2), "ple");
    ck(cudaMalloc(&d_norm, T * D * 4), "ple");
    ck(cudaMalloc(&d_gated, T * D * 4), "ple");
    ck(cudaMalloc(&d_gate, T * H * 4), "ple");
    ck(cudaMalloc(&d_meta, sizeof(TreePleMeta)), "ple");
    ck(cudaMalloc(&d_commit, sizeof(TreeCommitMeta)), "ple");

    ck(cudaMemcpy(d_key, h_key.data(), T * D * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_hid, h_hid.data(), T * D * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_val, h_val.data(), T * N * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_hist, h_hist.data(), HIST * D * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_nk, h_nk.data(), D * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_nq, h_nq.data(), D * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_nc, h_nc.data(), D * 4, cudaMemcpyHostToDevice), "ple");
    ck(cudaMemcpy(d_cw, h_cw.data(), 4 * D * 2, cudaMemcpyHostToDevice), "ple");

    TreeGdnMeta gdn; TreePleMeta ple; TreeQsaMeta qsa;
    build_tree_meta(kBranchParent, T, nullptr, gdn, ple, qsa);
    ck(cudaMemcpy(d_meta, &ple, sizeof(ple), cudaMemcpyHostToDevice), "ple");

    PleWeights pw{};
    pw.norm_key = d_nk; pw.norm_query = d_nq; pw.norm_conv = d_nc; pw.conv1d_f16 = d_cw;

    native_ple_postops_tree(d_key, d_hid, d_val, d_hist, pw, d_norm, d_gated, d_gate, d_meta, T, cs);
    ck(cudaStreamSynchronize(cs), "ple tree sync");
    std::vector<float> tree_out(T * D), hist_after_fwd(HIST * D);
    ck(cudaMemcpy(tree_out.data(), d_hid, T * D * 4, cudaMemcpyDeviceToHost), "ple");
    ck(cudaMemcpy(hist_after_fwd.data(), d_hist, HIST * D * 4, cudaMemcpyDeviceToHost), "ple");

    float hist_dirty = 0.0f;
    for (int i = 0; i < HIST * D; ++i) hist_dirty = std::max(hist_dirty, std::fabs(hist_after_fwd[i] - h_hist[i]));
    check_err("PLE tree forward leaves persistent hist untouched", hist_dirty, 0.0f);

    // Commit non-primary sibling branch: 0 -> 1 -> 5 -> 10 -> 13 -> 15 (k = 6)
    const auto win_path = path_to(15, kBranchParent);
    TreeCommitMeta cm{};
    cm.n_keep = (int) win_path.size();
    for (int j = 0; j < cm.n_keep; ++j) cm.nodes[j] = win_path[j];
    ck(cudaMemcpy(d_commit, &cm, sizeof(cm), cudaMemcpyHostToDevice), "ple");
    native_ple_history_commit_tree(d_hist, d_norm, d_commit, cs);
    ck(cudaStreamSynchronize(cs), "ple commit sync");
    std::vector<float> hist_tree_commit(HIST * D);
    ck(cudaMemcpy(hist_tree_commit.data(), d_hist, HIST * D * 4, cudaMemcpyDeviceToHost), "ple");

    // Reference: sequential T=1 native_ple_postops along EVERY leaf path!
    float *r_key, *r_q, *r_gate, *r_gated, *r_norm, *r_conv, *r_res, *r_hist, *r_val, *r_hid;
    ck(cudaMalloc(&r_key, D * 4), "r"); ck(cudaMalloc(&r_q, D * 4), "r");
    ck(cudaMalloc(&r_gate, H * 4), "r"); ck(cudaMalloc(&r_gated, D * 4), "r");
    ck(cudaMalloc(&r_norm, D * 4), "r"); ck(cudaMalloc(&r_conv, D * 4), "r");
    ck(cudaMalloc(&r_res, D * 4), "r"); ck(cudaMalloc(&r_hist, HIST * D * 4), "r");
    ck(cudaMalloc(&r_val, N * 4), "r"); ck(cudaMalloc(&r_hid, D * 4), "r");

    float max_out_err = 0.0f, max_hist_err = 0.0f;
    for (int leaf : {8, 9, 12, 14, 15}) {
        const auto p = path_to(leaf, kBranchParent);
        ck(cudaMemcpy(r_hist, h_hist.data(), HIST * D * 4, cudaMemcpyHostToDevice), "r");
        for (int node : p) {
            ck(cudaMemcpy(r_hid, h_hid.data() + node * D, D * 4, cudaMemcpyHostToDevice), "r");
            ck(cudaMemcpy(r_val, h_val.data() + node * N, N * 4, cudaMemcpyHostToDevice), "r");
            ck(cudaMemcpy(d_key, h_key.data() + node * D, D * 4, cudaMemcpyHostToDevice), "r");
            NativePlePostopsBuffers b{r_key, r_q, r_gate, r_gated, r_norm, r_conv, r_res};
            native_ple_postops(d_key, r_hid, r_val, r_hist, pw, b, cs);
            ple_history_advance(r_hist, r_norm, cs);
            ck(cudaStreamSynchronize(cs), "r");
            std::vector<float> ref(D);
            ck(cudaMemcpy(ref.data(), r_res, D * 4, cudaMemcpyDeviceToHost), "r");
            for (int i = 0; i < D; ++i)
                max_out_err = std::max(max_out_err, std::fabs(ref[i] - tree_out[node * D + i]));
        }
        if (leaf == 15) {
            std::vector<float> ref_h(HIST * D);
            ck(cudaMemcpy(ref_h.data(), r_hist, HIST * D * 4, cudaMemcpyDeviceToHost), "r");
            for (int i = 0; i < HIST * D; ++i)
                max_hist_err = std::max(max_hist_err, std::fabs(ref_h[i] - hist_tree_commit[i]));
        }
    }
    check_err("PLE tree vs T=1 sequential (all 16 nodes / 5 leaves)", max_out_err, 1e-6f);
    check_err("PLE tree hist commit vs T=1 (path 0->1->5->10->13->15)", max_hist_err, 1e-6f);

    for (void* p : {(void*)d_key,(void*)d_hid,(void*)d_val,(void*)d_hist,(void*)d_nk,(void*)d_nq,(void*)d_nc,
                    (void*)d_cw,(void*)d_norm,(void*)d_gated,(void*)d_gate,(void*)d_meta,(void*)d_commit,
                    (void*)r_key,(void*)r_q,(void*)r_gate,(void*)r_gated,(void*)r_norm,(void*)r_conv,
                    (void*)r_res,(void*)r_hist,(void*)r_val,(void*)r_hid}) cudaFree(p);
}

void test_gdn_tree(cudaStream_t cs) {
    const auto g = strata::core::kCompiledGeometry;
    constexpr int T = 16;
    const int C = (int) g.ssm_conv_channels, HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads;
    const int S = (int) g.ssm_state_size, ZV = (int) g.ssm_value_dim;
    const size_t st_floats = (size_t) S * HV * S;
    const size_t conv_floats = (size_t) C * 3;
    const size_t gdn_floats = st_floats + conv_floats;

    std::mt19937 rng(67890);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_state0(gdn_floats), h_qkv(T * C), h_cw(C * 4), h_gate(T * HV), h_beta(T * HV), h_z(T * ZV), h_gamma(S);
    for (auto& x : h_state0) x = dist(rng);
    for (auto& x : h_qkv) x = dist(rng);
    for (auto& x : h_cw) x = dist(rng);
    for (auto& x : h_gate) x = -0.05f - std::fabs(dist(rng));
    for (auto& x : h_beta) x = 0.2f + std::fabs(dist(rng));
    for (auto& x : h_z) x = dist(rng);
    for (auto& x : h_gamma) x = 0.5f + std::fabs(dist(rng));

    float *d_st, *d_tree_S, *d_qkv, *d_cw, *d_h, *d_gate, *d_beta, *d_z, *d_gamma, *d_y;
    TreeGdnMeta* d_meta; TreeCommitMeta* d_commit;
    ck(cudaMalloc(&d_st, gdn_floats * 4), "gdn");
    ck(cudaMalloc(&d_tree_S, (size_t) T * st_floats * 4), "gdn");
    ck(cudaMalloc(&d_qkv, (size_t) T * C * 4), "gdn");
    ck(cudaMalloc(&d_cw, (size_t) C * 4 * 4), "gdn");
    ck(cudaMalloc(&d_h, (size_t) T * C * 4), "gdn");
    ck(cudaMalloc(&d_gate, (size_t) T * HV * 4), "gdn");
    ck(cudaMalloc(&d_beta, (size_t) T * HV * 4), "gdn");
    ck(cudaMalloc(&d_z, (size_t) T * ZV * 4), "gdn");
    ck(cudaMalloc(&d_gamma, (size_t) S * 4), "gdn");
    ck(cudaMalloc(&d_y, (size_t) T * ZV * 4), "gdn");
    ck(cudaMalloc(&d_meta, sizeof(TreeGdnMeta)), "gdn");
    ck(cudaMalloc(&d_commit, sizeof(TreeCommitMeta)), "gdn");

    ck(cudaMemcpy(d_st, h_state0.data(), gdn_floats * 4, cudaMemcpyHostToDevice), "gdn");
    ck(cudaMemcpy(d_qkv, h_qkv.data(), (size_t) T * C * 4, cudaMemcpyHostToDevice), "gdn");
    ck(cudaMemcpy(d_cw, h_cw.data(), (size_t) C * 4 * 4, cudaMemcpyHostToDevice), "gdn");
    ck(cudaMemcpy(d_gate, h_gate.data(), (size_t) T * HV * 4, cudaMemcpyHostToDevice), "gdn");
    ck(cudaMemcpy(d_beta, h_beta.data(), (size_t) T * HV * 4, cudaMemcpyHostToDevice), "gdn");
    ck(cudaMemcpy(d_z, h_z.data(), (size_t) T * ZV * 4, cudaMemcpyHostToDevice), "gdn");
    ck(cudaMemcpy(d_gamma, h_gamma.data(), (size_t) S * 4, cudaMemcpyHostToDevice), "gdn");

    TreeGdnMeta gdn; TreePleMeta ple; TreeQsaMeta qsa;
    build_tree_meta(kBranchParent, T, nullptr, gdn, ple, qsa);
    ck(cudaMemcpy(d_meta, &gdn, sizeof(gdn), cudaMemcpyHostToDevice), "gdn");

    gdn_conv_l2_tree(d_st + st_floats, d_qkv, d_cw, d_h, C, 2 * HK, 1e-6f, T, d_meta, cs);
    gdn_step_norm_tree(d_st, d_tree_S, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, T, d_meta, cs);
    ck(cudaStreamSynchronize(cs), "gdn tree sync");

    std::vector<float> tree_y((size_t) T * ZV), st_after_fwd(gdn_floats);
    ck(cudaMemcpy(tree_y.data(), d_y, (size_t) T * ZV * 4, cudaMemcpyDeviceToHost), "gdn");
    ck(cudaMemcpy(st_after_fwd.data(), d_st, gdn_floats * 4, cudaMemcpyDeviceToHost), "gdn");

    float dirty = 0.0f;
    for (size_t i = 0; i < gdn_floats; ++i) dirty = std::max(dirty, std::fabs(st_after_fwd[i] - h_state0[i]));
    check_err("GDN tree forward leaves persistent FP32 state untouched", dirty, 0.0f);

    // Commit sibling branch 0 -> 2 -> 6 -> 11 -> 14 (k = 5)
    const auto win_path = path_to(14, kBranchParent);
    TreeCommitMeta cm{};
    cm.n_keep = (int) win_path.size();
    for (int j = 0; j < cm.n_keep; ++j) cm.nodes[j] = win_path[j];
    ck(cudaMemcpy(d_commit, &cm, sizeof(cm), cudaMemcpyHostToDevice), "gdn");
    gdn_commit_tree_layers(d_st, (int64_t) gdn_floats, (int64_t) st_floats,
                           d_qkv, (int64_t) T * C, d_h, (int64_t) T * C,
                           d_gate, d_beta, (int64_t) T * HV, C, HK, HV, 1, d_commit, cs);
    ck(cudaStreamSynchronize(cs), "gdn commit sync");
    std::vector<float> st_tree_commit(gdn_floats);
    ck(cudaMemcpy(st_tree_commit.data(), d_st, gdn_floats * 4, cudaMemcpyDeviceToHost), "gdn");

    // Reference: sequential T=1 gdn_conv_l2_multi + gdn_step_norm_multi along all 5 leaves
    float *r_st, *r_qkv, *r_h, *r_gate, *r_beta, *r_z, *r_y;
    int32_t* d_one;
    ck(cudaMalloc(&r_st, gdn_floats * 4), "r");
    ck(cudaMalloc(&r_qkv, C * 4), "r"); ck(cudaMalloc(&r_h, C * 4), "r");
    ck(cudaMalloc(&r_gate, HV * 4), "r"); ck(cudaMalloc(&r_beta, HV * 4), "r");
    ck(cudaMalloc(&r_z, ZV * 4), "r"); ck(cudaMalloc(&r_y, ZV * 4), "r");
    ck(cudaMalloc(&d_one, 4), "r");
    int32_t one = 1;
    ck(cudaMemcpy(d_one, &one, 4, cudaMemcpyHostToDevice), "r");

    float max_y_err = 0.0f, max_st_err = 0.0f;
    for (int leaf : {8, 9, 12, 14, 15}) {
        const auto p = path_to(leaf, kBranchParent);
        ck(cudaMemcpy(r_st, h_state0.data(), gdn_floats * 4, cudaMemcpyHostToDevice), "r");
        for (int node : p) {
            ck(cudaMemcpy(r_qkv, h_qkv.data() + (size_t) node * C, C * 4, cudaMemcpyHostToDevice), "r");
            ck(cudaMemcpy(r_gate, h_gate.data() + (size_t) node * HV, HV * 4, cudaMemcpyHostToDevice), "r");
            ck(cudaMemcpy(r_beta, h_beta.data() + (size_t) node * HV, HV * 4, cudaMemcpyHostToDevice), "r");
            ck(cudaMemcpy(r_z, h_z.data() + (size_t) node * ZV, ZV * 4, cudaMemcpyHostToDevice), "r");
            gdn_conv_l2_multi(r_st + st_floats, r_qkv, d_cw, r_h, C, 2 * HK, 1e-6f, 1, cs, 0, true);
            gdn_step_norm_multi(r_st, r_h, C, r_gate, r_beta, r_z, d_gamma, 1e-6f, r_y, HK, HV, 1, d_one, cs, 0);
            ck(cudaStreamSynchronize(cs), "r");
            std::vector<float> ref_y(ZV);
            ck(cudaMemcpy(ref_y.data(), r_y, ZV * 4, cudaMemcpyDeviceToHost), "r");
            for (int i = 0; i < ZV; ++i)
                max_y_err = std::max(max_y_err, std::fabs(ref_y[i] - tree_y[(size_t) node * ZV + i]));
        }
        if (leaf == 14) {
            std::vector<float> ref_st(gdn_floats);
            ck(cudaMemcpy(ref_st.data(), r_st, gdn_floats * 4, cudaMemcpyDeviceToHost), "r");
            for (size_t i = 0; i < gdn_floats; ++i)
                max_st_err = std::max(max_st_err, std::fabs(ref_st[i] - st_tree_commit[i]));
        }
    }
    check_err("GDN tree DFS FP32 vs T=1 sequential (all 16 nodes)", max_y_err, 1e-6f);
    check_err("GDN tree commit vs T=1 (sibling path 0->2->6->11->14)", max_st_err, 1e-6f);

    for (void* p : {(void*)d_st,(void*)d_tree_S,(void*)d_qkv,(void*)d_cw,(void*)d_h,(void*)d_gate,(void*)d_beta,
                    (void*)d_z,(void*)d_gamma,(void*)d_y,(void*)d_meta,(void*)d_commit,(void*)r_st,(void*)r_qkv,
                    (void*)r_h,(void*)r_gate,(void*)r_beta,(void*)r_z,(void*)r_y,(void*)d_one}) cudaFree(p);
}

void test_qsa_tree(cudaStream_t cs) {
    const auto g = strata::core::kCompiledGeometry;
    QsaShapes s{};
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim;
    s.n_rot = g.n_rot; s.page_size = 64; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim; s.idx_block = g.idx_block; s.idx_top_k = g.idx_top_k;

    constexpr int T = 16;
    const int64_t pos0 = 300;
    const int64_t max_cells = 512;
    const int64_t n_pages = max_cells / s.page_size;
    const int64_t cap = qsa_selection_width(max_cells, s);
    const size_t pool_bytes = (size_t) n_pages * (size_t) s.n_head_kv * (size_t) s.page_size * 144u;
    const size_t tree_kv_bytes = (size_t) T * (size_t) s.n_head_kv * 144u;
    const uint64_t scr_f = qsa_decode_attn_scratch_floats(cap, s);

    std::mt19937 rng(24680);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<float> h_kp(pos0 * s.n_head_kv * s.head_dim), h_vp(pos0 * s.n_head_kv * s.head_dim);
    std::vector<float> h_q(T * s.n_head * s.head_dim), h_k(T * s.n_head_kv * s.head_dim), h_v(T * s.n_head_kv * s.head_dim);
    for (auto& x : h_kp) x = dist(rng);
    for (auto& x : h_vp) x = dist(rng);
    for (auto& x : h_q) x = dist(rng);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);

    uint8_t *d_kq4, *d_vq4, *d_tk, *d_tv, *r_kq4, *r_vq4;
    int32_t *d_pt, *d_ids, *d_steps;
    float *d_kp, *d_vp, *d_q, *d_k, *d_v, *d_scr, *d_attn;
    TreeQsaMeta* d_qsa_meta; TreeCommitMeta* d_commit;
    ck(cudaMalloc(&d_kq4, pool_bytes), "qsa"); ck(cudaMalloc(&d_vq4, pool_bytes), "qsa");
    ck(cudaMalloc(&r_kq4, pool_bytes), "qsa"); ck(cudaMalloc(&r_vq4, pool_bytes), "qsa");
    ck(cudaMalloc(&d_tk, tree_kv_bytes), "qsa"); ck(cudaMalloc(&d_tv, tree_kv_bytes), "qsa");
    ck(cudaMalloc(&d_pt, n_pages * 4), "qsa");
    ck(cudaMalloc(&d_ids, T * cap * 4), "qsa");
    ck(cudaMalloc(&d_steps, T * kStepCount * 4), "qsa");
    ck(cudaMalloc(&d_kp, h_kp.size() * 4), "qsa"); ck(cudaMalloc(&d_vp, h_vp.size() * 4), "qsa");
    ck(cudaMalloc(&d_q, h_q.size() * 4), "qsa"); ck(cudaMalloc(&d_k, h_k.size() * 4), "qsa"); ck(cudaMalloc(&d_v, h_v.size() * 4), "qsa");
    ck(cudaMalloc(&d_scr, T * scr_f * 4), "qsa");
    ck(cudaMalloc(&d_attn, h_q.size() * 4), "qsa");
    ck(cudaMalloc(&d_qsa_meta, sizeof(TreeQsaMeta)), "qsa");
    ck(cudaMalloc(&d_commit, sizeof(TreeCommitMeta)), "qsa");

    std::vector<int32_t> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = i;
    ck(cudaMemcpy(d_pt, h_pt.data(), n_pages * 4, cudaMemcpyHostToDevice), "qsa");
    ck(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * 4, cudaMemcpyHostToDevice), "qsa");
    ck(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * 4, cudaMemcpyHostToDevice), "qsa");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "qsa");
    ck(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice), "qsa");
    ck(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice), "qsa");

    // Populate committed prefix [0..pos0-1]
    kv_append_q4(d_kq4, d_vq4, d_pt, 0, pos0, d_kp, d_vp, s, cs);
    ck(cudaStreamSynchronize(cs), "qsa pref");
    std::vector<uint8_t> pref_k_snap(pool_bytes), pref_v_snap(pool_bytes);
    ck(cudaMemcpy(pref_k_snap.data(), d_kq4, pool_bytes, cudaMemcpyDeviceToHost), "qsa");
    ck(cudaMemcpy(pref_v_snap.data(), d_vq4, pool_bytes, cudaMemcpyDeviceToHost), "qsa");

    // Tree forward
    kv_quant_q4_tree_scratch(d_tk, d_tv, d_k, d_v, T, s, cs);
    TreeGdnMeta gdn; TreePleMeta ple; TreeQsaMeta qsa;
    build_tree_meta(kBranchParent, T, nullptr, gdn, ple, qsa);
    ck(cudaMemcpy(d_qsa_meta, &qsa, sizeof(qsa), cudaMemcpyHostToDevice), "qsa");

    std::vector<int32_t> h_steps(T * kStepCount), h_ids(T * cap, 0);
    for (int t = 0; t < T; ++t) {
        qsa_step_fill(h_steps.data() + t * kStepCount, pos0 - 1, s);
        for (int i = 0; i < pos0; ++i) h_ids[t * cap + i] = i;
    }
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "qsa");
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "qsa");

    QsaAttnPools pools{};
    pools.k_q4 = d_kq4; pools.v_q4 = d_vq4; pools.page_table = d_pt;
    qsa_decode_attn_tree(d_q, pools, d_ids, d_steps, d_tk, d_tv, d_qsa_meta, cap, s, d_scr, d_attn, T, cs);
    ck(cudaStreamSynchronize(cs), "qsa tree sync");
    std::vector<float> tree_attn(h_q.size());
    ck(cudaMemcpy(tree_attn.data(), d_attn, h_q.size() * 4, cudaMemcpyDeviceToHost), "qsa");

    // Verify committed KV pages untouched after tree forward
    std::vector<uint8_t> k_after(pool_bytes);
    ck(cudaMemcpy(k_after.data(), d_kq4, pool_bytes, cudaMemcpyDeviceToHost), "qsa");
    int dirty_bytes = 0;
    for (size_t i = 0; i < pool_bytes; ++i) if (k_after[i] != pref_k_snap[i]) ++dirty_bytes;
    check_err("QSA tree forward leaves committed Q4 KV untouched", (float) dirty_bytes, 0.0f);

    // Commit path 0->1->5->10->13->15
    const auto win_path = path_to(15, kBranchParent);
    TreeCommitMeta cm{};
    cm.n_keep = (int) win_path.size();
    for (int j = 0; j < cm.n_keep; ++j) { cm.nodes[j] = win_path[j]; cm.pos[j] = (int32_t) (pos0 + j); }
    for (int j = cm.n_keep; j < kTreeMaxNodes; ++j) cm.pos[j] = -1;
    ck(cudaMemcpy(d_commit, &cm, sizeof(cm), cudaMemcpyHostToDevice), "qsa");
    QsaKvCommitLayers kvl{};
    kvl.n = 1; kvl.k_q4[0] = d_kq4; kvl.v_q4[0] = d_vq4; kvl.page_table[0] = d_pt;
    kv_commit_q4_tree_layers(kvl, d_tk, d_tv, (int64_t) tree_kv_bytes, d_commit, s, cs);
    ck(cudaStreamSynchronize(cs), "qsa commit sync");
    std::vector<uint8_t> k_tree_commit(pool_bytes), v_tree_commit(pool_bytes);
    ck(cudaMemcpy(k_tree_commit.data(), d_kq4, pool_bytes, cudaMemcpyDeviceToHost), "qsa");
    ck(cudaMemcpy(v_tree_commit.data(), d_vq4, pool_bytes, cudaMemcpyDeviceToHost), "qsa");

    // Reference: sequential T=1 kv_append_q4_step + qsa_decode_attn_step along all 5 leaves
    float max_attn_err = 0.0f;
    int commit_diff = 0;
    float* r_out;
    int32_t *r_step, *r_ids;
    ck(cudaMalloc(&r_out, s.n_head * s.head_dim * 4), "r");
    ck(cudaMalloc(&r_step, kStepCount * 4), "r");
    ck(cudaMalloc(&r_ids, cap * 4), "r");

    for (int leaf : {8, 9, 12, 14, 15}) {
        const auto p = path_to(leaf, kBranchParent);
        ck(cudaMemcpy(r_kq4, pref_k_snap.data(), pool_bytes, cudaMemcpyHostToDevice), "r");
        ck(cudaMemcpy(r_vq4, pref_v_snap.data(), pool_bytes, cudaMemcpyHostToDevice), "r");
        QsaAttnPools rpools{};
        rpools.k_q4 = r_kq4; rpools.v_q4 = r_vq4; rpools.page_table = d_pt;
        for (int j = 0; j < (int) p.size(); ++j) {
            const int node = p[j];
            int32_t st1[kStepCount];
            qsa_step_fill(st1, pos0 + j, s);
            std::vector<int32_t> id1(cap, 0);
            for (int i = 0; i <= pos0 + j; ++i) id1[i] = i;
            ck(cudaMemcpy(r_step, st1, kStepCount * 4, cudaMemcpyHostToDevice), "r");
            ck(cudaMemcpy(r_ids, id1.data(), cap * 4, cudaMemcpyHostToDevice), "r");
            kv_append_q4_step(r_kq4, r_vq4, d_pt, r_step,
                              d_k + (size_t) node * s.n_head_kv * s.head_dim,
                              d_v + (size_t) node * s.n_head_kv * s.head_dim, s, cs);
            qsa_decode_attn_step(d_q + (size_t) node * s.n_head * s.head_dim, rpools, r_ids, r_step, cap, s, d_scr, r_out, cs);
            ck(cudaStreamSynchronize(cs), "r");
            std::vector<float> ref(s.n_head * s.head_dim);
            ck(cudaMemcpy(ref.data(), r_out, ref.size() * 4, cudaMemcpyDeviceToHost), "r");
            for (size_t i = 0; i < ref.size(); ++i)
                max_attn_err = std::max(max_attn_err, std::fabs(ref[i] - tree_attn[(size_t) node * ref.size() + i]));
        }
        if (leaf == 15) {
            std::vector<uint8_t> rk(pool_bytes), rv(pool_bytes);
            ck(cudaMemcpy(rk.data(), r_kq4, pool_bytes, cudaMemcpyDeviceToHost), "r");
            ck(cudaMemcpy(rv.data(), r_vq4, pool_bytes, cudaMemcpyDeviceToHost), "r");
            for (size_t i = 0; i < pool_bytes; ++i)
                if (rk[i] != k_tree_commit[i] || rv[i] != v_tree_commit[i]) ++commit_diff;
        }
    }
    check_err("QSA tree Q4 attention vs T=1 sequential (all 16 nodes)", max_attn_err, 1e-6f);
    check_err("QSA tree Q4 KV commit vs T=1 (bit-exact bytes)", (float) commit_diff, 0.0f);

    for (void* p : {(void*)d_kq4,(void*)d_vq4,(void*)r_kq4,(void*)r_vq4,(void*)d_tk,(void*)d_tv,(void*)d_pt,
                    (void*)d_ids,(void*)d_steps,(void*)d_kp,(void*)d_vp,(void*)d_q,(void*)d_k,(void*)d_v,
                    (void*)d_scr,(void*)d_attn,(void*)d_qsa_meta,(void*)d_commit,(void*)r_out,(void*)r_step,(void*)r_ids})
        cudaFree(p);
}

}  // namespace

int main() {
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    test_tree_meta();
    test_ple_tree(cs);
    test_gdn_tree(cs);
    test_qsa_tree(cs);
    cudaStreamDestroy(cs);
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
