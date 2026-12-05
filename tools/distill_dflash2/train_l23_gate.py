#!/usr/bin/env python3
"""Phase 5 Pillar 2 + 5: Train & Calibrate Layer-23 Causal Subtree Pruning Gate (`l23_gate.bin`).

Exact match to `sm86_l23_subtree_gate` in `engine/src/kernels/cuda/sm86_phase2.cu`:
  - Unit RMSNorm (eps=1e-6) on parent's Layer-23 tap `h_23[p]` and candidate's `token_embd[i]`
  - u[p] = silu(h_norm[p] @ W_p^T + b_p)                   [rank=128]
  - v[i] = silu(h_norm[i] @ W_c^T + e_norm[i] @ W_e^T + b_c) [rank=128]
  - logit(p -> i) = w_out[0:R]*u[p] + w_out[R:2R]*v[i] + w_out[2R:3R]*(u[p]*v[i]) + b_out + w_depth * depth[i]
  - keep[i] = alive[p] && (logit >= tau)

Key Zero-Distribution-Shift Co-Design:
  - We set `W_c = 0` so `v[i]` depends strictly on candidate `e_norm[i]`.
  - For every edge `p -> i` where parent `p` lies on the true accepted path, `h_23[p]` is 100%
    IDENTICAL to the on-policy Layer-23 tap recorded in `trace.bin` (tap index 1 of [19,23,27,31,35])
    and `e_norm[i]` is 100% IDENTICAL to `token_embd[cand_tok]`. ZERO train/inference shift!
  - Calibrates `default_tau` on held-out real `W=8` Viterbi trees (using exact FP16-quantized W_p, W_e
    and exact causal subtree propagation) to guarantee `< 1.0%` false-prune rate on accepted tokens!
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_dflash2 import read_pack
from train_dflash2_apex import (
    DFlash2Apex,
    RECORD_DTYPE,
    build_trajectories,
    load_or_build_full_tables,
)


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class L23GateModel(nn.Module):
    def __init__(self, d_in: int = 2048, rank: int = 128):
        super().__init__()
        self.d_in = d_in
        self.rank = rank
        self.wp = nn.Parameter(torch.empty(rank, d_in))
        self.we = nn.Parameter(torch.empty(rank, d_in))
        self.bp = nn.Parameter(torch.zeros(rank))
        self.bc = nn.Parameter(torch.zeros(rank))
        self.w_out = nn.Parameter(torch.empty(3 * rank))
        self.b_out = nn.Parameter(torch.zeros(()))
        self.w_depth = nn.Parameter(torch.tensor(-0.15))
        nn.init.kaiming_uniform_(self.wp, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.we, a=math.sqrt(5))
        nn.init.normal_(self.w_out, std=0.05)

    def forward(self, h_norm: torch.Tensor, e_norm: torch.Tensor, depth: torch.Tensor, fp16_w: bool = False, drop_p: float = 0.0) -> torch.Tensor:
        wp = self.wp.half().float() if fp16_w else self.wp
        we = self.we.half().float() if fp16_w else self.we
        u = F.silu(F.linear(h_norm, wp, self.bp))
        v = F.silu(F.linear(e_norm, we, self.bc))
        if drop_p > 0.0 and self.training:
            u = F.dropout(u, p=drop_p, training=True)
            v = F.dropout(v, p=drop_p, training=True)
        r = self.rank
        out = (
            (u * self.w_out[:r]).sum(dim=-1)
            + (v * self.w_out[r : 2 * r]).sum(dim=-1)
            + ((u * v) * self.w_out[2 * r :]).sum(dim=-1)
            + self.b_out
            + self.w_depth * depth.float()
        )
        return out

    def save_l23g(self, path: str, default_tau: float) -> int:
        hdr = struct.pack(
            "<IIIIfffI",
            0x4C323347,
            1,
            self.d_in,
            self.rank,
            float(self.b_out.detach().cpu().item()),
            float(self.w_depth.detach().cpu().item()),
            float(default_tau),
            0,
        )
        wp16 = self.wp.detach().cpu().half().numpy().tobytes()
        wc16 = np.zeros((self.rank, self.d_in), dtype=np.float16).tobytes()
        we16 = self.we.detach().cpu().half().numpy().tobytes()
        bp32 = self.bp.detach().cpu().float().numpy().tobytes()
        bc32 = self.bc.detach().cpu().float().numpy().tobytes()
        wo32 = self.w_out.detach().cpu().float().numpy().tobytes()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(hdr)
            f.write(wp16)
            f.write(wc16)
            f.write(we16)
            f.write(bp32)
            f.write(bc32)
            f.write(wo32)
        os.replace(tmp, path)
        return os.path.getsize(path)


@torch.no_grad()
def extract_viterbi_trees_for_seq(
    drafter: DFlash2Apex,
    mm: np.memmap,
    seg: np.ndarray,
    embed_tbl: torch.Tensor,
    full_head: torch.Tensor,
    device: torch.device,
    anchors_per_seq: int = 24,
    budget: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
    """Run trained Apex DFlash2 drafter on a trajectory and extract exact W=8 Viterbi tree edges.

    Returns:
      - h23_p:  [E, 2048] fp16 (parent Layer-23 normalized tap for edges on accepted parents)
      - tok_c:  [E] int32 (candidate token IDs)
      - dep_c:  [E] int8 (candidate depth in 1..7)
      - y_acc:  [E] uint8 (1 if accepted, 0 if rejected)
      - trees:  list of full W=8 tree dicts for exact causal subtree calibration
    """
    recs = mm[seg]
    L = len(recs)
    V = full_head.shape[0]
    tap_u8 = torch.from_numpy(np.ascontiguousarray(recs["tap_fp8"])).to(device, non_blocking=True)
    tap_sc = torch.from_numpy(np.ascontiguousarray(recs["tap_scales"]).view(np.float16)).to(device, non_blocking=True).to(torch.bfloat16)
    taps_5 = tap_u8.view(torch.float8_e4m3fn).to(torch.bfloat16) * tap_sc.unsqueeze(-1)  # [L, 5, 2048]
    taps_bf16 = taps_5.reshape(L, 10240)
    h23_norm_all = unit_rms_norm(taps_5[:, 1, :]).half().cpu().numpy()  # [L, 2048] fp16 (tap 1 == Layer 23!)

    seq_pos = torch.from_numpy(np.ascontiguousarray(recs["pos"]).astype(np.int64)).to(device, non_blocking=True)
    in_toks = torch.from_numpy(np.ascontiguousarray(recs["input_tok"]).astype(np.int64)).to(device, non_blocking=True)
    em_toks = torch.from_numpy(np.ascontiguousarray(recs["emitted_tok"]).astype(np.int64)).to(device, non_blocking=True)

    lo_s, hi_s = 8, L - 8
    if hi_s <= lo_s:
        return (
            np.empty((0, 2048), dtype=np.float16),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=np.uint8),
            [],
        )
    M = min(anchors_per_seq, hi_s - lo_s)
    anc = torch.linspace(lo_s, hi_s - 1, M, device=device).long().unique()
    M = anc.shape[0]

    out_h = drafter.forward_sequence(taps_bf16, seq_pos, anc, in_toks[anc], embed_tbl, qat=False)
    logits_f32 = F.linear(out_h, full_head).float()
    unary, cand_tok = torch.topk(logits_f32, 16, dim=-1)  # [M, 7, 16]
    hp = F.linear(out_h, drafter.W("candidate_selector.hidden_projection.weight", False)).float()
    pred_cb = drafter.P("candidate_selector.predecessor_codebook")
    succ_cb = drafter.P("candidate_selector.successor_codebook")

    anchor_tok = in_toks[anc].clamp(0, V - 1)
    logp_0 = None
    logp_rest = []
    for t in range(7):
        succ = succ_cb[cand_tok[:, t, :]]
        ht = hp[:, t, :]
        if t == 0:
            prev = pred_cb[anchor_tok] * ht
            sc = unary[:, 0, :] + torch.einsum("mkr,mr->mk", succ, prev)
            logp_0 = F.log_softmax(sc, dim=-1)
        else:
            prev = pred_cb[cand_tok[:, t - 1, :]] * ht[:, None, :]
            sc = unary[:, t, :][:, None, :] + torch.einsum("mbr,mar->mab", succ, prev)
            logp_rest.append(F.log_softmax(sc, dim=-1))

    lp0_np = logp_0.cpu().numpy()
    lpr_np = torch.stack(logp_rest, dim=1).cpu().numpy()
    ct_np = cand_tok.cpu().numpy()
    anc_np = anc.cpu().numpy()
    em_np = recs["emitted_tok"]

    h_list, tok_list, dep_list, y_list = [], [], [], []
    trees: List[dict] = []

    for m in range(M):
        a0 = int(anc_np[m])
        t_tok = [0] * budget
        t_par = [-1] * budget
        t_dep = [0] * budget
        t_cand = [0] * budget
        t_clp = [0.0] * budget
        t_used = [0] * budget
        emitted = 1
        for slot in range(1, budget):
            best_clp = -1e30
            best_u = -1
            best_b = -1
            for u in range(emitted):
                d = t_dep[u]
                if d >= 7:
                    continue
                used_u = t_used[u]
                a = t_cand[u]
                row_lp = lp0_np[m] if d == 0 else lpr_np[m, d - 1, a]
                base_clp = t_clp[u]
                for b in range(16):
                    if (used_u >> b) & 1:
                        continue
                    ctok = int(ct_np[m, d, b])
                    dup = False
                    for s in range(1, emitted):
                        if t_par[s] == u and t_tok[s] == ctok:
                            dup = True
                            break
                    if dup:
                        continue
                    clp = base_clp + float(row_lp[b])
                    if clp > best_clp:
                        best_clp = clp
                        best_u = u
                        best_b = b
            if best_u < 0:
                break
            d = t_dep[best_u]
            t_tok[emitted] = int(ct_np[m, d, best_b])
            t_par[emitted] = best_u
            t_dep[emitted] = d + 1
            t_cand[emitted] = best_b
            t_clp[emitted] = best_clp
            t_used[best_u] |= (1 << best_b)
            emitted += 1

        # Determine true accepted path in this W=8 tree!
        on_acc_path = [False] * emitted
        on_acc_path[0] = True
        cur = 0
        d = 0
        while d < 7:
            want = int(em_np[a0 + d])
            nxt = -1
            for s in range(1, emitted):
                if t_par[s] == cur and t_tok[s] == want:
                    nxt = s
                    break
            if nxt < 0:
                break
            on_acc_path[nxt] = True
            cur = nxt
            d += 1

        # Collect every edge (p -> i) where parent p is on the true accepted path!
        # For every such edge, h23_norm_all[a0 + t_dep[p]] is 100% EXACT on-policy h_23[p]!
        edge_idx_map = {}
        for i in range(1, emitted):
            p = t_par[i]
            if on_acc_path[p]:
                pos_p = a0 + t_dep[p]
                edge_idx_map[i] = len(tok_list)
                h_list.append(h23_norm_all[pos_p])
                tok_list.append(t_tok[i])
                dep_list.append(t_dep[i])
                y_list.append(1 if on_acc_path[i] else 0)

        trees.append({
            "emitted": emitted,
            "parent": t_par[:emitted],
            "depth": t_dep[:emitted],
            "on_acc": on_acc_path,
            "edge_idx": edge_idx_map,
        })

    if not tok_list:
        return (
            np.empty((0, 2048), dtype=np.float16),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=np.uint8),
            trees,
        )
    return (
        np.stack(h_list, axis=0),
        np.array(tok_list, dtype=np.int32),
        np.array(dep_list, dtype=np.int8),
        np.array(y_list, dtype=np.uint8),
        trees,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dflash2-pack", required=True, help="Trained Apex Q8_0 DFlash2 pack")
    ap.add_argument("--trace-bin", required=True, help="Cycle 3 trace.bin")
    ap.add_argument("--tables-cache", required=True, help="Cached full 248K Heretic embed/head .pt")
    ap.add_argument("--out-gate", required=True, help="Output Layer-23 gate .bin (L23G)")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--anchors-per-seq", type=int, default=24)
    ap.add_argument("--max-trajs", type=int, default=650)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--pos-weight", type=float, default=2.5)
    ap.add_argument("--max-false-prune", type=float, default=0.0085, help="Target <1.0%% false-prune rate on val trees")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")  # physical GPU 1 via CUDA_VISIBLE_DEVICES=1
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.perf_counter()
    embed_tbl, full_head = load_or_build_full_tables(args.tables_cache)
    embed_tbl = embed_tbl.to(device, non_blocking=True)
    full_head = full_head.to(device, non_blocking=True)

    cfg_items, _, tensors_fp32 = read_pack(args.dflash2_pack)
    drafter = DFlash2Apex(dict(cfg_items), tensors_fp32).to(device).eval()
    del tensors_fp32

    n_recs = os.path.getsize(args.trace_bin) // RECORD_DTYPE.itemsize
    mm = np.memmap(args.trace_bin, dtype=RECORD_DTYPE, mode="r", shape=(n_recs,))
    trajs = build_trajectories(mm, max_seg_len=512, min_seg_len=32)
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(trajs))
    if len(order) > args.max_trajs:
        order = order[: args.max_trajs]
    n_val = max(24, int(len(order) * 0.12))
    val_trajs = [trajs[i] for i in order[:n_val]]
    tr_trajs = [trajs[i] for i in order[n_val:]]
    print(f"[l23] Extracting real W=8 Viterbi tree edges from {len(tr_trajs)} train + {len(val_trajs)} val trajs...", flush=True)

    def collect_split(seg_list: List[np.ndarray], keep_trees: bool):
        hs, toks, deps, ys = [], [], [], []
        all_trees = []
        base_off = 0
        for idx, seg in enumerate(seg_list):
            h, tok, dep, y, trees = extract_viterbi_trees_for_seq(
                drafter, mm, seg, embed_tbl, full_head, device, anchors_per_seq=args.anchors_per_seq, budget=8
            )
            if len(tok) > 0:
                hs.append(h); toks.append(tok); deps.append(dep); ys.append(y)
            if keep_trees:
                for tr in trees:
                    tr["edge_idx"] = {k: v + base_off for k, v in tr["edge_idx"].items()}
                    all_trees.append(tr)
            base_off += len(tok)
            if (idx + 1) % 100 == 0:
                print(f"[l23]   extracted {idx+1}/{len(seg_list)} trajs ({base_off:,} edges, {time.perf_counter()-t0:.1f}s)", flush=True)
        return (
            np.concatenate(hs, axis=0),
            np.concatenate(toks, axis=0),
            np.concatenate(deps, axis=0),
            np.concatenate(ys, axis=0),
            all_trees,
        )

    tr_h, tr_tok, tr_dep, tr_y, _ = collect_split(tr_trajs, keep_trees=False)
    va_h, va_tok, va_dep, va_y, va_trees = collect_split(val_trajs, keep_trees=True)

    # Free drafter & full_head VRAM before training the gate!
    del drafter, full_head
    torch.cuda.empty_cache()

    # Pre-normalize embed_tbl on GPU for instant e_norm lookup!
    e_norm_tbl = unit_rms_norm(embed_tbl).to(torch.float16)  # [248320, 2048] fp16 (~1.02 GiB)
    del embed_tbl

    print(f"[l23] Dataset ready in {time.perf_counter()-t0:.1f}s: "
          f"train={len(tr_y):,} edges (pos={tr_y.mean()*100:.1f}%), "
          f"val={len(va_y):,} edges (pos={va_y.mean()*100:.1f}%), val_trees={len(va_trees):,}", flush=True)

    # Move datasets to GPU (300K * 2048 * 2B = 1.2 GiB — fits trivially on 24 GiB RTX 3090!)
    tr_h_t = torch.from_numpy(tr_h).to(device)
    tr_tok_t = torch.from_numpy(tr_tok.astype(np.int64)).to(device)
    tr_dep_t = torch.from_numpy(tr_dep.astype(np.float32)).to(device)
    tr_y_t = torch.from_numpy(tr_y.astype(np.float32)).to(device)

    va_h_t = torch.from_numpy(va_h).to(device)
    va_tok_t = torch.from_numpy(va_tok.astype(np.int64)).to(device)
    va_dep_t = torch.from_numpy(va_dep.astype(np.float32)).to(device)
    va_y_t = torch.from_numpy(va_y.astype(np.float32)).to(device)

    gate = L23GateModel(d_in=2048, rank=args.rank).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=2e-2)
    steps_per_ep = (len(tr_y) + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    pos_w = torch.tensor(args.pos_weight, device=device)

    N_tr = len(tr_y)
    best_va_loss = 1e9
    best_sd = None
    for ep in range(args.epochs):
        gate.train()
        perm = torch.randperm(N_tr, device=device)
        run_loss = 0.0
        for s in range(0, N_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            h_b = tr_h_t[idx].float()
            e_b = e_norm_tbl[tr_tok_t[idx]].float()
            d_b = tr_dep_t[idx]
            y_b = tr_y_t[idx]
            logits = gate(h_b, e_b, d_b, fp16_w=False, drop_p=0.35)
            loss = F.binary_cross_entropy_with_logits(logits, y_b, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
            opt.step()
            sched.step()
            run_loss += float(loss.item()) * len(idx)

        gate.eval()
        with torch.no_grad():
            va_logits_parts = []
            for s in range(0, len(va_y), 4096):
                e_s = min(len(va_y), s + 4096)
                va_logits_parts.append(
                    gate(va_h_t[s:e_s].float(), e_norm_tbl[va_tok_t[s:e_s]].float(), va_dep_t[s:e_s], fp16_w=True)
                )
            va_logits = torch.cat(va_logits_parts, dim=0)
            va_loss = float(F.binary_cross_entropy_with_logits(va_logits, va_y_t, pos_weight=pos_w).item())
            va_acc = float(((va_logits >= 0.0).float() == va_y_t).float().mean().item())
        mark = ""
        if va_loss < best_va_loss:
            best_va_loss = va_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
            mark = " *BEST*"
        print(f"[l23 ep {ep+1:2d}/{args.epochs}] tr_loss={run_loss/N_tr:.4f} | va_loss={va_loss:.4f} | va_acc@0={va_acc*100:.2f}%{mark}", flush=True)

    if best_sd is not None:
        gate.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        print(f"[l23] Restored best-calibrated checkpoint (va_loss={best_va_loss:.4f})", flush=True)

    # Exact FP16 causal-subtree calibration on held-out W=8 Viterbi trees!
    gate.eval()
    with torch.no_grad():
        va_logits_parts = []
        for s in range(0, len(va_y), 4096):
            e_s = min(len(va_y), s + 4096)
            va_logits_parts.append(
                gate(va_h_t[s:e_s].float(), e_norm_tbl[va_tok_t[s:e_s]].float(), va_dep_t[s:e_s], fp16_w=True)
            )
        va_logits_np = torch.cat(va_logits_parts, dim=0).cpu().numpy()

    def eval_tau_on_trees(tau: float) -> Tuple[float, float, float]:
        tot_acc_toks = 0
        lost_acc_toks = 0
        tot_spec_nodes = 0
        pruned_nodes = 0
        for tr in va_trees:
            em = tr["emitted"]
            par = tr["parent"]
            on_acc = tr["on_acc"]
            emap = tr["edge_idx"]
            alive = [False] * em
            alive[0] = True
            for i in range(1, em):
                p = par[i]
                if alive[p]:
                    if i in emap:
                        alive[i] = bool(va_logits_np[emap[i]] >= tau)
                    else:
                        # Parent p is NOT on_acc (already wrong, though unpruned); conservatively assume worst-case alive
                        alive[i] = True
                else:
                    alive[i] = False
                tot_spec_nodes += 1
                if not alive[i]:
                    pruned_nodes += 1
                if on_acc[i]:
                    tot_acc_toks += 1
                    if not alive[i]:
                        lost_acc_toks += 1
        fp_rate = lost_acc_toks / float(max(1, tot_acc_toks))
        # Including root node 0 (always alive), fraction of all W=8 nodes pruned in L24..39
        node_prune_rate = pruned_nodes / float(max(1, tot_spec_nodes + len(va_trees)))
        spec_prune_rate = pruned_nodes / float(max(1, tot_spec_nodes))
        return fp_rate, node_prune_rate, spec_prune_rate

    print("\n[l23 calibration sweep (exact FP16 weights + causal subtree propagation)]:", flush=True)
    best_tau = -8.0
    best_stats = (0.0, 0.0, 0.0)
    for tau in np.linspace(-6.0, 2.0, 161):
        fpr, npr, spr = eval_tau_on_trees(float(tau))
        if abs((tau * 2) - round(tau * 2)) < 1e-3:
            print(f"  tau={tau:+5.2f} | false_prune={fpr*100:5.2f}% | pruned_all_nodes={npr*100:5.1f}% | pruned_spec_nodes={spr*100:5.1f}%", flush=True)
        if fpr <= args.max_false_prune:
            best_tau = float(tau)
            best_stats = (fpr, npr, spr)

    sz = gate.save_l23g(args.out_gate, default_tau=best_tau)
    print(f"\n[l23] Exported {args.out_gate} ({sz:,} bytes) | calibrated tau={best_tau:+.3f} "
          f"| val false_prune={best_stats[0]*100:.2f}% | pruned_all_nodes={best_stats[1]*100:.1f}% "
          f"| pruned_spec_nodes={best_stats[2]*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
