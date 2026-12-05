// include/strata/kernels/tree_spec.hpp - Phase 3: Branch-Safe Tree Speculation topology & device metadata.
//
// Enforces topologically sorted tree indexing across all 5 stateful operators of Qwen4-35B-A3B:
//   parent[0] = -1,  0 <= parent[i] < i,  depth[i] = depth[parent[i]] + 1
// All metadata structs are fixed-size (kTreeMaxNodes = 16) so static CUDA Graphs for buckets
// B in {1, 8, 12, 16} are 100% topology-agnostic and never re-capture when tree shapes change.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::kernels {

inline constexpr int kTreeMaxNodes = 16;
inline constexpr int kTreeMaxLevels = 16;

/// Device-side GDN tree metadata (copied from mapped staging inside static CUDA Graph).
/// For each node t in [0, n_nodes):
///   conv_anc[t*3 + {0,1,2}] = {anc3(t), anc2(t), anc1(t)}:
///     >= 0 -> read qkv[idx * C + c]
///     <  0 -> read persistent conv_state[c * 3 + (-(val + 1))]
/// Depth-level-parallel FP32 state traversal (all siblings at depth d run concurrently across CTAs!):
///   n_levels              = max_depth + 1 (<= 8 for all DFlash2 trees)
///   lvl_count[d]          = number of tree nodes at depth d
///   lvl_node[d][k]        = node u at depth d, sibling index k
///   lvl_parent[d][k]      = parent node p of u (-1 for d == 0)
///   has_child[u]          = 1 iff u has >= 1 child (leaves skip writing tree_S[u]!)
struct TreeGdnMeta {
    int32_t conv_anc[kTreeMaxNodes * 3] = {};
    int32_t dfs_node[kTreeMaxNodes] = {};
    int32_t dfs_reload_slot[kTreeMaxNodes] = {};
    int32_t dfs_save_slot[kTreeMaxNodes] = {};
    int32_t lvl_count[kTreeMaxLevels] = {};
    int32_t lvl_node[kTreeMaxLevels][kTreeMaxNodes] = {};
    int32_t lvl_parent[kTreeMaxLevels][kTreeMaxNodes] = {};
    int32_t has_child[kTreeMaxNodes] = {};
    int32_t parent[kTreeMaxNodes] = {};
    int32_t depth[kTreeMaxNodes] = {};
    int32_t n_levels = 0;
    int32_t n_nodes = 0;
};

/// Device-side blk.1 PLE dilated conv1d (kern=4, dil=3, hist=9) tree metadata.
/// tap_anc[t*3 + k] for k in {0,1,2} corresponds to causal offsets {-9, -6, -3}:
///   >= 0 -> read ple_norm[idx * D + c]
///   <  0 -> read persistent ple.hist[c * 9 + (-(val + 1))]
struct TreePleMeta {
    int32_t tap_anc[kTreeMaxNodes * 3] = {};
    int32_t n_nodes = 0;
};

/// Device-side QSA in-flight tree causal mask & root-to-node ancestor lists.
/// anc_mask[t]: bit j is 1 iff j == t or j is an ancestor of t (j <= t < n_nodes).
/// anc_nodes[t][0..anc_len[t]-1]: exact root-to-node chain [0, ..., t] in ascending depth order.
struct TreeQsaMeta {
    uint32_t anc_mask[kTreeMaxNodes] = {};
    int32_t anc_len[kTreeMaxNodes] = {};
    int32_t anc_nodes[kTreeMaxNodes][kTreeMaxNodes] = {};
    int32_t n_nodes = 0;
};

/// Device-side post-verify commit metadata for the winning root-to-leaf path accepted_nodes[0..n_keep-1].
struct TreeCommitMeta {
    int32_t n_keep = 0;
    int32_t nodes[kTreeMaxNodes] = {};   ///< accepted node indices in [0, W-1], nodes[0] == 0
    int32_t pos[kTreeMaxNodes] = {};     ///< committed logical sequence positions pos0 + 0..n_keep-1 (-1 unused)
};

/// Host helper: build all 3 topology structs from topologically sorted parent[0..n_nodes-1]
/// (parent[0] == -1, 0 <= parent[i] < i for i >= 1). Also fills depth[0..n_nodes-1] if non-null.
inline void build_tree_meta(const int32_t* parent, int n_nodes, int32_t* depth_out,
                            TreeGdnMeta& gdn, TreePleMeta& ple, TreeQsaMeta& qsa) {
    gdn = TreeGdnMeta{};
    ple = TreePleMeta{};
    qsa = TreeQsaMeta{};
    if (n_nodes <= 0) return;
    if (n_nodes > kTreeMaxNodes) n_nodes = kTreeMaxNodes;
    gdn.n_nodes = n_nodes;
    ple.n_nodes = n_nodes;
    qsa.n_nodes = n_nodes;

    int32_t depth[kTreeMaxNodes] = {};
    int32_t max_d = 0;
    for (int i = 0; i < n_nodes; ++i) {
        depth[i] = (i == 0 || parent[i] < 0) ? 0 : depth[parent[i]] + 1;
        gdn.parent[i] = (i == 0) ? -1 : parent[i];
        gdn.depth[i] = depth[i];
        if (depth_out) depth_out[i] = depth[i];
        if (depth[i] > max_d) max_d = depth[i];
        if (i > 0 && parent[i] >= 0 && parent[i] < n_nodes) gdn.has_child[parent[i]] = 1;
        const int d = depth[i];
        if (d < kTreeMaxLevels) {
            const int k = gdn.lvl_count[d]++;
            gdn.lvl_node[d][k] = i;
            gdn.lvl_parent[d][k] = (i == 0) ? -1 : parent[i];
        }
    }
    gdn.n_levels = max_d + 1;

    // Walk `dist` steps up the ancestor chain from node `t`.
    // Returns >= 0 if landing on a tree node, or -(hist_len - rem_past_root) - 1 if falling into history.
    auto walk_anc = [&](int t, int dist, int hist_len) -> int32_t {
        int cur = t;
        int d = dist;
        while (d > 0 && cur >= 0) {
            cur = parent[cur];
            --d;
        }
        if (cur >= 0) return cur;
        // d steps remain BEFORE root:
        // When dist==1 at root (t=0): cur becomes -1 with d==0 -> rem_past_root = 1 -> hist[hist_len - 1].
        // In general, after stepping from root (depth 0) to -1 we consumed 1 step, leaving d more steps ->
        // total steps before root = d + 1 -> history index = hist_len - (d + 1).
        int h_idx = hist_len - (d + 1);
        if (h_idx < 0) h_idx = 0;
        return -(h_idx + 1);
    };

    for (int i = 0; i < n_nodes; ++i) {
        // GDN 4-tap causal conv: [anc3, anc2, anc1, self]
        gdn.conv_anc[i * 3 + 0] = walk_anc(i, 3, 3);
        gdn.conv_anc[i * 3 + 1] = walk_anc(i, 2, 3);
        gdn.conv_anc[i * 3 + 2] = walk_anc(i, 1, 3);

        // PLE dilated causal conv (kern=4, dil=3, hist=9): taps [-9, -6, -3, self]
        ple.tap_anc[i * 3 + 0] = walk_anc(i, 9, 9);
        ple.tap_anc[i * 3 + 1] = walk_anc(i, 6, 9);
        ple.tap_anc[i * 3 + 2] = walk_anc(i, 3, 9);

        // QSA ancestor bitmask and ascending root-to-node chain (includes self)
        uint32_t mask = 0u;
        int32_t rev[kTreeMaxNodes];
        int nr = 0;
        for (int cur = i; cur >= 0 && nr < kTreeMaxNodes; cur = parent[cur]) {
            mask |= (1u << cur);
            rev[nr++] = cur;
        }
        qsa.anc_mask[i] = mask;
        qsa.anc_len[i] = nr;
        for (int k = 0; k < nr; ++k) qsa.anc_nodes[i][k] = rev[nr - 1 - k];
    }

    // Build children adjacency list and pre-order DFS schedule for register-resident FP32 GDN traversal.
    int child_head[kTreeMaxNodes];
    int child_next[kTreeMaxNodes];
    int child_cnt[kTreeMaxNodes] = {};
    for (int i = 0; i < n_nodes; ++i) { child_head[i] = -1; child_next[i] = -1; }
    // Insert in reverse order so linked list visits children in ascending index order (main spine first!)
    for (int i = n_nodes - 1; i >= 1; --i) {
        const int p = parent[i];
        if (p >= 0 && p < n_nodes) {
            child_next[i] = child_head[p];
            child_head[p] = i;
            ++child_cnt[p];
        }
    }

    // Assign scratch save slots ONLY to nodes that have >= 2 children (branch points).
    // For a linear chain, ZERO scratch writes/reads occur!
    int save_slot_of[kTreeMaxNodes];
    int next_slot = 0;
    for (int i = 0; i < n_nodes; ++i) {
        save_slot_of[i] = (child_cnt[i] >= 2) ? next_slot++ : -1;
    }

    // Explicit DFS stack starting at root 0.
    int stack[kTreeMaxNodes];
    int sp = 0;
    stack[sp++] = 0;
    int step = 0;
    int cur_reg_node = -1;   // persistent state S_0 (before root)
    while (sp > 0 && step < n_nodes) {
        const int u = stack[--sp];
        const int p = (u == 0) ? -1 : parent[u];
        gdn.dfs_node[step] = u;
        gdn.dfs_reload_slot[step] = (p == cur_reg_node) ? -1 : save_slot_of[p];
        gdn.dfs_save_slot[step] = save_slot_of[u];
        cur_reg_node = u;
        ++step;

        // Push children in reverse so first child is popped next (zero reload down the spine!).
        int kids[kTreeMaxNodes];
        int nk = 0;
        for (int c = child_head[u]; c >= 0; c = child_next[c]) kids[nk++] = c;
        for (int k = nk - 1; k >= 0; --k) stack[sp++] = kids[k];
    }
}

}  // namespace strata::kernels
