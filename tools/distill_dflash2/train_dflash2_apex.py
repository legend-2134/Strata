#!/usr/bin/env python3
"""Phase 5 Pillar 5 ("Apex") Standalone GPU 1 DFlash2 Distillation Trainer.

Key Apex Co-Design Upgrades over Phase 4:
  1. Clean BF16 initialization directly from `RadixArk/Qwen4-35B-A3B-Dflash2`
     (`model.safetensors`, ZERO double-quantized Q4_0 degradation!).
  2. Full 248,320-vocab frozen Heretic-IQ3_M `output.weight` (Q6_K -> BF16) head
     matching Pillar 4's native shared head 100% (ZERO 40K sub-vocab OOV clipping!).
  3. TVP (`arXiv:2611.00588`) Total Variation Distance Annealing over full-248K
     top-32 target support + exact tail mass (`KL -> TVD` across Cycles 1 -> 3).
  4. Co-trained `CandidateSelector` (`Q8_0` full-248K codebooks + `hidden_projection`)
     with calibrated Viterbi transition loss (0.65 hard CE + 0.35 soft top-16 KL)
     so sibling branch probabilities are calibrated for our 1-CTA `W=8` Viterbi tree!
  5. Exact `Q8_0` STE QAT on ALL matrices & codebooks in Cycle 3 -> exported as
     `qwen4-35b-a3b-dflash2-apex.q8_0.pack` (~400.7 MiB).
  6. Held-out validation simulates BOTH greedy chain AND exact `W=8` Viterbi tree
     matching `select_tree_kernel` in `dflash2.cu`!
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_dflash2 import read_pack, write_pack

RECORD_DTYPE = np.dtype([
    ("slot_id", "<i4"),
    ("pos", "<i4"),
    ("input_tok", "<i4"),
    ("emitted_tok", "<i4"),
    ("logsumexp", "<f4"),
    ("tap_scales", "<u2", (5,)),
    ("flags", "<u2"),
    ("top_ids", "<i4", (32,)),
    ("top_logprobs", "<f4", (32,)),
    ("tap_fp8", "u1", (5, 2048)),
])
assert RECORD_DTYPE.itemsize == 10528

GGUF_PATH = os.environ.get("GGUF_PATH", "./Qwen4-35B-A3B-Heretic-IQ3_M.gguf")
GGUF_PY_DIR = os.environ.get("GGUF_PY_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../third_party/llama.cpp/gguf-py"))


def load_or_build_full_tables(cache_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load/cache exact Heretic-IQ3_M frozen token_embd [248320, 2048] bf16 and FULL Q6_K output.weight [248320, 2048] bf16."""
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=True)
        return d["embed"], d["full_head"]

    print(f"[tables] Dequantizing FULL 248,320-vocab Heretic-IQ3_M embed & Q6_K output.weight -> {cache_path} ...", flush=True)
    t0 = time.perf_counter()
    sys.path.insert(0, GGUF_PY_DIR)
    import gguf
    from gguf.quants import dequantize

    reader = gguf.GGUFReader(GGUF_PATH, "r")
    embed_t = None
    head_t = None
    for tensor in reader.tensors:
        if tensor.name in ("token_embd.weight", "output.weight"):
            rows = int(tensor.shape[1])
            cols = int(tensor.shape[0])
            out = torch.empty((rows, cols), dtype=torch.bfloat16)
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                dq = dequantize(tensor.data[r0:r1], tensor.tensor_type).astype(np.float32)
                out[r0:r1] = torch.from_numpy(dq).to(torch.bfloat16)
            if tensor.name == "token_embd.weight":
                embed_t = out
            else:
                head_t = out

    assert embed_t is not None and head_t is not None
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    obj = {"embed": embed_t, "full_head": head_t}
    torch.save(obj, cache_path)
    print(f"[tables] Built in {time.perf_counter()-t0:.1f}s: embed={tuple(embed_t.shape)}, full_head={tuple(head_t.shape)}", flush=True)
    return embed_t, head_t


def load_clean_bf16_tensors(safetensors_path: str, meta_list: List[dict]) -> Dict[str, np.ndarray]:
    """Load exact clean BF16 weights from RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors into FP32 numpy dict."""
    tensors: Dict[str, np.ndarray] = {}
    with safe_open(safetensors_path, framework="pt", device="cpu") as sf:
        for m in meta_list:
            name = m["name"]
            t = sf.get_tensor(name).float().numpy()
            if m["cols"] == 1:
                t = t.reshape(m["rows"])
            else:
                t = t.reshape(m["rows"], m["cols"])
            tensors[name] = np.ascontiguousarray(t, dtype=np.float32)
    return tensors


def q8_0_ste(w: torch.Tensor) -> torch.Tensor:
    """Exact ggml Q8_0 block-32 fake quantization with Straight-Through Estimator."""
    orig_shape = w.shape
    b = w.float().reshape(-1, 32)
    d = (b.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16).float()
    inv = torch.where(d != 0, 1.0 / torch.where(d == 0, torch.ones_like(d), d), torch.zeros_like(d))
    q = torch.clamp(torch.round(b * inv), -127.0, 127.0)
    wq = (q * d).reshape(orig_shape).to(w.dtype)
    return w + (wq - w).detach()


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(v + eps)
    return (y * w.float()).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class DFlash2Apex(nn.Module):
    def __init__(self, cfg_dict: Dict[str, str], tensors_fp32: Dict[str, np.ndarray]):
        super().__init__()
        self.H = int(cfg_dict["hidden"])
        self.L = int(cfg_dict["layers"])
        self.NH = int(cfg_dict["heads"])
        self.NKV = int(cfg_dict["kv_heads"])
        self.HD = int(cfg_dict["head_dim"])
        self.I = int(cfg_dict["inter"])
        self.win = int(cfg_dict["window"])
        self.theta = float(cfg_dict["rope_theta"])
        self.eps = float(cfg_dict["eps"])
        self.blk = int(cfg_dict["block"])
        self.gs = int(cfg_dict["conv_group"])
        self.ks = int(cfg_dict["conv_kernel"])
        self.mask_id = int(cfg_dict["mask_token"])
        self.rank = int(cfg_dict["rank"])
        self.top_k = int(cfg_dict["top_k"])

        self.key_map: Dict[str, str] = {}
        self.pdict = nn.ParameterDict()
        for name, arr in tensors_fp32.items():
            safe = name.replace(".", "__")
            self.key_map[name] = safe
            self.pdict[safe] = nn.Parameter(torch.from_numpy(arr.astype(np.float32).copy()))

        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.HD, 2, dtype=torch.float32) / self.HD))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def P(self, name: str) -> torch.Tensor:
        return self.pdict[self.key_map[name]]

    def W(self, name: str, qat: bool) -> torch.Tensor:
        w = self.P(name)
        if qat:
            w = q8_0_ste(w)
        return w.to(torch.bfloat16)

    def cos_sin(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fr = pos.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    def dyn_conv(self, x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        M, B, H = x.shape
        groups = H // self.gs
        blocks = x.view(M, B, groups, self.gs)
        out = torch.zeros_like(blocks)
        for o in range(self.ks):
            vals = blocks if o == 0 else F.pad(blocks[:, :-o], (0, 0, 0, 0, o, 0))
            kern = base[o].to(x.dtype).view(1, 1, groups, self.gs)
            out = out + kern * vals + dyn[:, :, o, :, None] * vals
        return out.view(M, B, H)

    def prepare_conv(self, x: torch.Tensor, prefix: str, qat: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        M, B, H = x.shape
        groups = H // self.gs
        dyn = F.linear(x, self.W(prefix + "kernel_projection.weight", qat)).view(M, B, 2, self.ks, groups)
        base = self.P(prefix + "base_kernel").view(2, self.ks, H)
        return self.dyn_conv(x, dyn[:, :, 0], base[0]), dyn[:, :, 1]

    def finish_conv(self, x: torch.Tensor, dyn_out: torch.Tensor, prefix: str) -> torch.Tensor:
        base = self.P(prefix + "base_kernel").view(2, self.ks, self.H)
        return self.dyn_conv(x, dyn_out, base[1])

    def forward_sequence(
        self,
        taps_bf16: torch.Tensor,
        seq_pos: torch.Tensor,
        anchors_idx: torch.Tensor,
        anchor_toks: torch.Tensor,
        embed_tbl: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        L = taps_bf16.shape[0]
        M = anchors_idx.shape[0]
        B = self.blk
        NH, NKV, HD = self.NH, self.NKV, self.HD
        rep = NH // NKV

        h_ctx = rms_norm(F.linear(taps_bf16, self.W("fc.weight", qat)), self.P("hidden_norm.weight"), self.eps)
        cos_c, sin_c = self.cos_sin(seq_pos)

        blk_ids = torch.full((M, B), self.mask_id, dtype=torch.long, device=taps_bf16.device)
        blk_ids[:, 0] = anchor_toks
        h = embed_tbl[blk_ids]

        anc_pos = seq_pos[anchors_idx]
        offs = torch.arange(B, device=taps_bf16.device, dtype=torch.long)
        blk_pos = anc_pos[:, None] + offs[None, :]
        cos_b, sin_b = self.cos_sin(blk_pos)

        ctx_idx = torch.arange(L, device=taps_bf16.device, dtype=torch.long)[None, :]
        diff = blk_pos[:, :, None] - seq_pos[None, None, :]
        vis_ctx = (ctx_idx[:, None, :] < anchors_idx[:, None, None]) & (diff > 0) & (diff < self.win)
        vis_blk = torch.ones((M, B, B), dtype=torch.bool, device=taps_bf16.device)
        vis = torch.cat([vis_ctx, vis_blk], dim=-1).unsqueeze(1)
        attn_bias = torch.zeros((M, 1, B, L + B), dtype=torch.bfloat16, device=taps_bf16.device)
        attn_bias.masked_fill_(~vis, float("-inf"))

        for l in range(self.L):
            p = f"layers.{l}."
            kc = F.linear(h_ctx, self.W(p + "self_attn.k_proj.weight", qat)).view(L, NKV, HD)
            vc = F.linear(h_ctx, self.W(p + "self_attn.v_proj.weight", qat)).view(L, NKV, HD)
            kc = rms_norm(kc, self.P(p + "self_attn.k_norm.weight"), self.eps)
            kc = kc * cos_c[:, None, :] + rotate_half(kc) * sin_c[:, None, :]
            kc = kc.permute(1, 0, 2).unsqueeze(0).expand(M, -1, -1, -1)
            vc = vc.permute(1, 0, 2).unsqueeze(0).expand(M, -1, -1, -1)

            r = h
            x = rms_norm(h, self.P(p + "input_layernorm.weight"), self.eps)
            x, kdyn = self.prepare_conv(x, p + "attention_conv.", qat)
            q = F.linear(x, self.W(p + "self_attn.q_proj.weight", qat)).view(M, B, NH, HD)
            kn = F.linear(x, self.W(p + "self_attn.k_proj.weight", qat)).view(M, B, NKV, HD)
            vn = F.linear(x, self.W(p + "self_attn.v_proj.weight", qat)).view(M, B, NKV, HD)
            q = rms_norm(q, self.P(p + "self_attn.q_norm.weight"), self.eps)
            kn = rms_norm(kn, self.P(p + "self_attn.k_norm.weight"), self.eps)
            q = q * cos_b[:, :, None, :] + rotate_half(q) * sin_b[:, :, None, :]
            kn = kn * cos_b[:, :, None, :] + rotate_half(kn) * sin_b[:, :, None, :]

            K = torch.cat([kc, kn.permute(0, 2, 1, 3)], dim=2)
            V = torch.cat([vc, vn.permute(0, 2, 1, 3)], dim=2)
            Kx = K.repeat_interleave(rep, dim=1)
            Vx = V.repeat_interleave(rep, dim=1)
            Q = q.permute(0, 2, 1, 3)

            att = F.scaled_dot_product_attention(Q, Kx, Vx, attn_mask=attn_bias)
            o = att.permute(0, 2, 1, 3).reshape(M, B, NH * HD)
            o = F.linear(o, self.W(p + "self_attn.o_proj.weight", qat))
            o = self.finish_conv(o, kdyn, p + "attention_conv.")
            h = r + o

            r = h
            x = rms_norm(h, self.P(p + "post_attention_layernorm.weight"), self.eps)
            x, mdyn = self.prepare_conv(x, p + "mlp_conv.", qat)
            gate = F.linear(x, self.W(p + "mlp.gate_proj.weight", qat))
            up = F.linear(x, self.W(p + "mlp.up_proj.weight", qat))
            m = F.linear(F.silu(gate) * up, self.W(p + "mlp.down_proj.weight", qat))
            m = self.finish_conv(m, mdyn, p + "mlp_conv.")
            h = r + m

        out_all = rms_norm(h, self.P("norm.weight"), self.eps)
        return out_all[:, 1:, :]

    def export_fp32_dict(self) -> Dict[str, np.ndarray]:
        return {name: self.P(name).detach().float().cpu().numpy() for name in self.key_map}


@torch.no_grad()
def simulate_viterbi_w8_acc(
    unary: torch.Tensor,      # [M, 7, 16] fp32
    cand_tok: torch.Tensor,   # [M, 7, 16] int64
    hp: torch.Tensor,         # [M, 7, 256] fp32
    anchor_tok: torch.Tensor, # [M] int64
    true_next: torch.Tensor,  # [M, 7] int64
    pred_cb: torch.Tensor,    # [V, 256] fp32
    succ_cb: torch.Tensor,    # [V, 256] fp32
    budget: int = 8,
) -> float:
    """Exact replica of `select_tree_kernel` (dflash2.cu lines 1818-1940) for W=8 Viterbi tree acceptance."""
    M, R, K = cand_tok.shape
    # Build full [M, 7, 16, 16] log_p transition tables on GPU!
    # Step 0: prev is anchor_tok [M, 1]; Steps 1..6: prev is cand_tok[:, t-1, :] [M, 16]
    logp_0 = None
    logp_rest = []
    for t in range(R):
        succ = succ_cb[cand_tok[:, t, :]]  # [M, 16, 256]
        ht = hp[:, t, :]                   # [M, 256]
        if t == 0:
            prev = pred_cb[anchor_tok] * ht                    # [M, 256]
            sc = unary[:, 0, :] + torch.einsum("mkr,mr->mk", succ, prev)  # [M, 16]
            logp_0 = F.log_softmax(sc, dim=-1)                 # [M, 16]
        else:
            prev = pred_cb[cand_tok[:, t - 1, :]] * ht[:, None, :]  # [M, 16, 256]
            sc = unary[:, t, :][:, None, :] + torch.einsum("mbr,mar->mab", succ, prev)  # [M, 16, 16]
            logp_rest.append(F.log_softmax(sc, dim=-1))        # [M, 16, 16]
    lp0_np = logp_0.cpu().numpy()                              # [M, 16]
    lpr_np = torch.stack(logp_rest, dim=1).cpu().numpy()       # [M, 6, 16, 16]
    ct_np = cand_tok.cpu().numpy()                             # [M, 7, 16]
    tn_np = true_next.cpu().numpy()                            # [M, 7]

    tot_acc = 0.0
    for m in range(M):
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
                if d >= R:
                    continue
                used_u = t_used[u]
                a = t_cand[u]
                row_lp = lp0_np[m] if d == 0 else lpr_np[m, d - 1, a]
                base_clp = t_clp[u]
                for b in range(K):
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

        # Walk accepted path from root 0 using ground-truth tn_np[m, 0..6]
        cur = 0
        acc = 0
        while acc < R:
            want = int(tn_np[m, acc])
            nxt = -1
            for s in range(1, emitted):
                if t_par[s] == cur and t_tok[s] == want:
                    nxt = s
                    break
            if nxt < 0:
                break
            cur = nxt
            acc += 1
        tot_acc += acc
    return tot_acc / float(max(1, M))


def build_trajectories(mm: np.memmap, max_seg_len: int = 512, min_seg_len: int = 32) -> List[np.ndarray]:
    slot_ids = np.array(mm["slot_id"], copy=False)
    poss = np.array(mm["pos"], copy=False)
    in_toks = np.array(mm["input_tok"], copy=False)
    em_toks = np.array(mm["emitted_tok"], copy=False)

    trajs: List[np.ndarray] = []
    for s in range(8):
        idxs = np.nonzero(slot_ids == s)[0]
        if len(idxs) < min_seg_len:
            continue
        p = poss[idxs]
        it = in_toks[idxs]
        et = em_toks[idxs]
        breaks = np.nonzero((p[1:] != p[:-1] + 1) | (it[1:] != et[:-1]))[0] + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [len(idxs)]))
        for a, b in zip(starts, ends):
            seg = idxs[a:b]
            if len(seg) < min_seg_len:
                continue
            if len(seg) <= max_seg_len:
                trajs.append(seg)
            else:
                step = max_seg_len - 64
                for o in range(0, len(seg) - min_seg_len + 1, step):
                    sub = seg[o:o + max_seg_len]
                    if len(sub) >= min_seg_len:
                        trajs.append(sub)
                    if o + max_seg_len >= len(seg):
                        break
    return trajs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-pack", required=True, help="Q8_0 template DF2P pack for cfg & tensor metadata")
    ap.add_argument("--init-safetensors", default="", help="Clean BF16 model.safetensors (Cycle 1 init)")
    ap.add_argument("--resume-pt", default="", help="FP32 state_dict checkpoint to resume (Cycles 2-3)")
    ap.add_argument("--save-pt", default="", help="Save FP32 state_dict checkpoint for next cycle")
    ap.add_argument("--out-pack", default="", help="Output Q8_0 DF2P .pack path")
    ap.add_argument("--trace-bin", required=True)
    ap.add_argument("--tables-cache", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--anchors-per-seq", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--tvd-alpha", type=float, default=0.20, help="TVP weight: (1-a)*KL + a*(tvd_scale*TVD)")
    ap.add_argument("--tvd-scale", type=float, default=2.5)
    ap.add_argument("--sel-weight", type=float, default=0.40)
    ap.add_argument("--qat", action="store_true", help="Enable exact Q8_0 STE fake-quantization on final epoch")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")  # Logical 0 = physical GPU 1 via CUDA_VISIBLE_DEVICES=1
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    embed_tbl, full_head = load_or_build_full_tables(args.tables_cache)
    embed_tbl = embed_tbl.to(device, non_blocking=True)
    full_head = full_head.to(device, non_blocking=True)
    V = full_head.shape[0]

    cfg_items, meta_list, tmpl_tensors = read_pack(args.template_pack)
    cfg_dict = dict(cfg_items)
    if args.init_safetensors and not (args.resume_pt and os.path.exists(args.resume_pt)):
        print(f"[train] Initializing FP32 master weights cleanly from BF16 {args.init_safetensors}", flush=True)
        init_tensors = load_clean_bf16_tensors(args.init_safetensors, meta_list)
        del tmpl_tensors
    else:
        init_tensors = tmpl_tensors

    model = DFlash2Apex(cfg_dict, init_tensors).to(device)
    del init_tensors
    if args.resume_pt and os.path.exists(args.resume_pt):
        sd = torch.load(args.resume_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        del sd
        print(f"[train] Resumed FP32 master weights from {args.resume_pt}", flush=True)

    n_recs = os.path.getsize(args.trace_bin) // RECORD_DTYPE.itemsize
    mm = np.memmap(args.trace_bin, dtype=RECORD_DTYPE, mode="r", shape=(n_recs,))
    trajs = build_trajectories(mm, max_seg_len=512, min_seg_len=32)
    tot_toks = sum(len(t) for t in trajs)
    print(f"[train] Loaded {n_recs:,} recs -> {len(trajs)} trajectories ({tot_toks:,} tokens) | "
          f"tvd_alpha={args.tvd_alpha:.2f} | init VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB", flush=True)
    if len(trajs) == 0:
        raise RuntimeError("No valid trajectories found in trace.bin!")

    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(trajs))
    n_val = max(6, min(32, int(len(trajs) * 0.03)))
    val_trajs = [trajs[i] for i in order[:n_val]]
    train_trajs = [trajs[i] for i in order[n_val:]]

    cb_params, main_params = [], []
    for name, safe in model.key_map.items():
        p = model.pdict[safe]
        if "codebook" in name:
            cb_params.append(p)
        else:
            main_params.append(p)
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": cb_params, "lr": args.lr * 0.5, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), eps=1e-8)

    total_opt_steps = max(1, (len(train_trajs) * args.epochs) // args.grad_accum)
    warmup_steps = max(10, int(0.05 * total_opt_steps))
    pos_weights = torch.tensor([1.8, 1.5, 1.3, 1.1, 0.9, 0.75, 0.65], device=device, dtype=torch.float32)
    pos_weights = pos_weights / pos_weights.mean()

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            mult = (step + 1) / float(warmup_steps)
        else:
            prog = min(1.0, (step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            mult = (args.min_lr / args.lr) + 0.5 * (1.0 - args.min_lr / args.lr) * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * mult
        opt.param_groups[1]["lr"] = args.lr * 0.5 * mult
        return opt.param_groups[0]["lr"]

    def compute_seq_loss(
        seg: np.ndarray, qat: bool, deterministic_anchors: bool = False, run_viterbi: bool = False
    ) -> Tuple[torch.Tensor, float, float, float, float, float, float]:
        recs = mm[seg]
        L = len(recs)
        tap_u8 = torch.from_numpy(np.ascontiguousarray(recs["tap_fp8"])).to(device, non_blocking=True)
        tap_sc = torch.from_numpy(np.ascontiguousarray(recs["tap_scales"]).view(np.float16)).to(device, non_blocking=True).to(torch.bfloat16)
        taps_bf16 = (tap_u8.view(torch.float8_e4m3fn).to(torch.bfloat16) * tap_sc.unsqueeze(-1)).reshape(L, 10240)

        seq_pos = torch.from_numpy(np.ascontiguousarray(recs["pos"]).astype(np.int64)).to(device, non_blocking=True)
        in_toks = torch.from_numpy(np.ascontiguousarray(recs["input_tok"]).astype(np.int64)).to(device, non_blocking=True)
        em_toks = torch.from_numpy(np.ascontiguousarray(recs["emitted_tok"]).astype(np.int64)).to(device, non_blocking=True)
        top_ids = torch.from_numpy(np.ascontiguousarray(recs["top_ids"]).astype(np.int64)).to(device, non_blocking=True)
        top_lp = torch.from_numpy(np.ascontiguousarray(recs["top_logprobs"]).astype(np.float32)).to(device, non_blocking=True)

        lo_s, hi_s = 8, L - 8
        if hi_s <= lo_s:
            lo_s, hi_s = 1, max(2, L - 7)
        n_avail = hi_s - lo_s
        M = min(args.anchors_per_seq, n_avail)
        if deterministic_anchors:
            anc = torch.linspace(lo_s, hi_s - 1, M, device=device).long().unique()
        else:
            anc = (torch.randperm(n_avail, device=device)[:M] + lo_s).sort().values
        M = anc.shape[0]

        out_h = model.forward_sequence(taps_bf16, seq_pos, anc, in_toks[anc], embed_tbl, qat=qat)  # [M, 7, 2048] bf16
        logits_full = F.linear(out_h, full_head)  # [M, 7, 248320] bf16
        # Numerically stable logsumexp in FP32 without materializing a giant FP32 full-vocab copy unnecessarily
        # Cast per-call is [M*7, 248320] fp32 ~ 111 MB for M=16 — super fast & exact!
        logits_f32 = logits_full.float()
        lse_q = torch.logsumexp(logits_f32, dim=-1, keepdim=True)  # [M, 7, 1]

        d_offs = torch.arange(7, device=device, dtype=torch.long)[None, :]
        t_idx = anc[:, None] + d_offs  # [M, 7]
        t_top_ids = top_ids[t_idx].clamp(0, V - 1)  # [M, 7, 32]
        t_top_lp = top_lp[t_idx].clamp(-40.0, 0.0)  # [M, 7, 32]

        # Exact full-vocab target probabilities over top-32 + tail bucket!
        p_top = torch.exp(t_top_lp)  # [M, 7, 32]
        p_top_sum = p_top.sum(dim=-1)  # [M, 7]
        # Guard against rare rounding > 1.0
        scale_fix = torch.where(p_top_sum > 1.0, 1.0 / p_top_sum.clamp_min(1.0), torch.ones_like(p_top_sum))
        p_top = p_top * scale_fix.unsqueeze(-1)
        p_tail = (1.0 - p_top.sum(dim=-1)).clamp(0.0, 1.0)  # [M, 7]

        log_q_top = logits_f32.gather(-1, t_top_ids) - lse_q  # [M, 7, 32]
        q_top = torch.exp(log_q_top.clamp(-40.0, 0.0))        # [M, 7, 32]
        q_tail = (1.0 - q_top.sum(dim=-1)).clamp(1e-7, 1.0)   # [M, 7]

        # 1. Exact Full-Vocab Forward KL (top-32 + tail mass)
        kl_top = (p_top * (torch.log(p_top.clamp_min(1e-12)) - log_q_top)).sum(dim=-1)
        kl_tail = torch.where(
            p_tail > 1e-6,
            p_tail * (torch.log(p_tail.clamp_min(1e-12)) - torch.log(q_tail)),
            torch.zeros_like(p_tail),
        )
        kl_pos = kl_top + kl_tail  # [M, 7]

        # 2. Exact Full-Vocab Total Variation Distance (TVP — arXiv:2611.00588)
        # TVD = 0.5 * (sum_{k=1..32} |p_k - q_k| + |p_tail - q_tail|)
        # Since p_top + p_tail = 1 and q_top + q_tail = 1, TVD in [0, 1] and 1 - TVD = exact draft acceptance prob!
        tvd_pos = 0.5 * ((p_top - q_top).abs().sum(dim=-1) + (p_tail - q_tail).abs())  # [M, 7]

        pw = pos_weights[None, :]
        kl_loss = (kl_pos * pw).mean()
        tvd_loss = (tvd_pos * pw).mean()
        dist_loss = (1.0 - args.tvd_alpha) * kl_loss + args.tvd_alpha * (args.tvd_scale * tvd_loss)

        # 3. Co-Trained Full-248K Top-16 Calibrated Viterbi CandidateSelector Loss
        unary, cand_full = torch.topk(logits_f32.detach(), 16, dim=-1)  # [M, 7, 16]
        hp = F.linear(out_h, model.W("candidate_selector.hidden_projection.weight", qat)).float()  # [M, 7, 256]
        pred_cb = model.P("candidate_selector.predecessor_codebook")
        succ_cb = model.P("candidate_selector.successor_codebook")
        prev_toks = in_toks[t_idx].clamp(0, V - 1)   # [M, 7]
        true_next = em_toks[t_idx].clamp(0, V - 1)   # [M, 7]
        pred_rows = pred_cb[prev_toks]               # [M, 7, 256]
        succ_rows = succ_cb[cand_full]               # [M, 7, 16, 256]
        if qat:
            pred_rows = q8_0_ste(pred_rows)
            succ_rows = q8_0_ste(succ_rows)
        A_vec = pred_rows.float() * hp
        B_mat = succ_rows.float()
        sel_scores = unary + torch.einsum("mdkr,mdr->mdk", B_mat, A_vec)  # [M, 7, 16]
        log_p_sel = F.log_softmax(sel_scores, dim=-1)                     # [M, 7, 16]

        # Hard CE against true_next when present in top-16
        matches = (cand_full == true_next.unsqueeze(-1))  # [M, 7, 16]
        in_top16 = matches.any(dim=-1)                    # [M, 7]
        if in_top16.any():
            tgt_j = matches.float().argmax(dim=-1)
            ce_hard = F.nll_loss(log_p_sel.reshape(-1, 16), tgt_j.reshape(-1), reduction="none").reshape(M, 7)
            sw = in_top16.float() * pw
            sel_hard = (ce_hard * sw).sum() / sw.sum().clamp_min(1.0)
        else:
            sel_hard = torch.zeros((), device=device)

        # Soft calibrated target distribution over the 16 candidate tokens (matches t_top_ids -> cand_full)
        # Keeps sibling branch probabilities well-calibrated for W=8 Viterbi tree allocation!
        eq_mat = (cand_full.unsqueeze(-1) == t_top_ids.unsqueeze(-2))  # [M, 7, 16, 32]
        p_cands = (eq_mat.float() * p_top.unsqueeze(-2)).sum(dim=-1)   # [M, 7, 16]
        p_cands_sum = p_cands.sum(dim=-1, keepdim=True)                # [M, 7, 1]
        has_soft = (p_cands_sum.squeeze(-1) > 1e-4)
        if has_soft.any():
            p_cands_norm = p_cands / p_cands_sum.clamp_min(1e-8)
            kl_soft = (p_cands_norm * (torch.log(p_cands_norm.clamp_min(1e-12)) - log_p_sel)).sum(dim=-1)
            sws = has_soft.float() * pw
            sel_soft = (kl_soft * sws).sum() / sws.sum().clamp_min(1.0)
        else:
            sel_soft = torch.zeros((), device=device)

        sel_loss = 0.65 * sel_hard + 0.35 * sel_soft

        with torch.no_grad():
            picks = cand_full.gather(-1, sel_scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
            eq = (picks == true_next)
            acc_chain = eq.cumprod(dim=-1).float().sum(dim=-1).mean().item()
            d1_acc = eq[:, 0].float().mean().item()
            acc_vit = 0.0
            if run_viterbi:
                pcb = q8_0_ste(pred_cb) if qat else pred_cb
                scb = q8_0_ste(succ_cb) if qat else succ_cb
                acc_vit = simulate_viterbi_w8_acc(
                    unary, cand_full, hp.detach(), in_toks[anc].clamp(0, V - 1),
                    true_next, pcb, scb, budget=8
                )

        total_loss = dist_loss + args.sel_weight * sel_loss
        return total_loss, float(kl_loss.item()), float(tvd_loss.item()), float(sel_loss.item()), float(acc_chain), float(acc_vit), float(d1_acc)

    def eval_val(tag: str, qat: bool) -> None:
        model.eval()
        kls, tvds, chs, vits, d1s = [], [], [], [], []
        with torch.no_grad():
            for seg in val_trajs:
                _, kl, tvd, _, ch, vit, d1 = compute_seq_loss(seg, qat=qat, deterministic_anchors=True, run_viterbi=True)
                kls.append(kl); tvds.append(tvd); chs.append(ch); vits.append(vit); d1s.append(d1)
        model.train()
        print(f"[val {tag}] KL={np.mean(kls):.4f} TVD={np.mean(tvds):.4f} | "
              f"chain_tok/rd={1+np.mean(chs):.3f} | viterbi_W8_tok/rd={1+np.mean(vits):.3f} | "
              f"d1={np.mean(d1s)*100:.1f}% | peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GiB", flush=True)

    eval_val("pre-train", qat=False)

    opt_step = 0
    t_start = time.perf_counter()
    for ep in range(args.epochs):
        use_qat = args.qat and (ep == args.epochs - 1)
        perm = rng.permutation(len(train_trajs))
        opt.zero_grad(set_to_none=True)
        r_kl = r_tvd = r_sel = r_ch = r_d1 = 0.0
        cnt = 0
        for si, ti in enumerate(perm):
            loss, kl, tvd, sl, ch, _, d1 = compute_seq_loss(train_trajs[ti], qat=use_qat, run_viterbi=False)
            (loss / args.grad_accum).backward()
            r_kl += kl; r_tvd += tvd; r_sel += sl; r_ch += ch; r_d1 += d1; cnt += 1
            if (si + 1) % args.grad_accum == 0 or (si + 1) == len(perm):
                lr_now = set_lr(opt_step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 40 == 0 or (si + 1) == len(perm):
                    dt = time.perf_counter() - t_start
                    print(f"[ep {ep+1}/{args.epochs} step {opt_step}/{total_opt_steps} qat={int(use_qat)}] "
                          f"lr={lr_now:.2e} KL={r_kl/cnt:.4f} TVD={r_tvd/cnt:.4f} sel={r_sel/cnt:.4f} "
                          f"chain={1+r_ch/cnt:.2f} d1={r_d1/cnt*100:.1f}% ({dt:.1f}s)", flush=True)
                    r_kl = r_tvd = r_sel = r_ch = r_d1 = 0.0; cnt = 0
        eval_val(f"ep{ep+1}", qat=use_qat)

    if args.save_pt:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.save_pt)
        print(f"[train] Saved FP32 checkpoint {args.save_pt}", flush=True)

    if args.out_pack:
        # Export ALL 2D matrices & both 248K codebooks in Q8_0 (norms/base_kernels stay f32)
        ov: Dict[str, str] = {}
        for m in meta_list:
            if m["dtype"] != "f32":
                ov[m["name"]] = "q8_0"
        cfg_out = [(k, "heretic-iq3m-apex-tvp-q8_0" if k == "source" else v) for k, v in cfg_items]
        sz = write_pack(cfg_out, meta_list, model.export_fp32_dict(), args.out_pack, dtype_overrides=ov)
        print(f"[train] Exported {args.out_pack} ({sz/1e6:.2f} MB) | peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
