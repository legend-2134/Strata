#!/usr/bin/env python3
"""Standalone GPU 1 DFlash2 Distillation Trainer for Qwen4-35B-A3B-Heretic-IQ3_M.

Runs strictly on physical GPU 1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`)
with Strata stopped (`< 6 GiB` VRAM, BF16 mixed precision + FP32 master weights).

Matches `dflash2.cu` / `dflash2_ref.py` exactly:
  - 5 GQA layers (16Q / 2KV x 128), sliding window 2048, RoPE theta=1e7
  - Grouped dynamic 2-tap convolutions (conv_group=16, conv_kernel=2) before & after attn/MLP
  - Context KV from 5 tapped Heretic-IQ3_M layers [19,23,27,31,35] (FP8 E4M3fn + FP16 scale)
  - Exact parallel block drafting (`[anchor, MASK x 7]`) with causal-to-anchor context + block self-attn
  - Position-weighted Forward KL divergence over the frozen 40,525-vocab Q6_K Heretic draft head
  - Rank-256 top-16 bilinear selector cross-entropy loss
  - Exact ggml Q4_0 / Q8_0 STE fake-quantization during the QAT phase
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
DVOCAB_PATH = os.environ.get("DVOCAB_PATH", "./qwen4_draft_vocab_en.bin")
GGUF_PY_DIR = os.environ.get("GGUF_PY_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../third_party/llama.cpp/gguf-py"))


def load_or_build_frozen_tables(cache_path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load/cache exact Heretic-IQ3_M frozen token_embd [248320, 2048] bf16 and 40,525 sub-vocab Q6_K head [40525, 2048] bf16."""
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=True)
        return d["embed"], d["sub_head"], d["dvocab"], d["vocab_to_sub"]

    print(f"[tables] Dequantizing frozen Heretic-IQ3_M token_embd & 40,525 Q6_K sub-head -> {cache_path} ...", flush=True)
    t0 = time.perf_counter()
    sys.path.insert(0, GGUF_PY_DIR)
    import gguf
    from gguf.quants import dequantize

    dvocab_np = np.fromfile(DVOCAB_PATH, dtype=np.int32)
    V = 248320
    vocab_to_sub = np.full(V, -1, dtype=np.int32)
    vocab_to_sub[dvocab_np] = np.arange(len(dvocab_np), dtype=np.int32)

    reader = gguf.GGUFReader(GGUF_PATH, "r")
    embed_t = None
    head_t = None
    for tensor in reader.tensors:
        if tensor.name == "token_embd.weight":
            # Dequantize in 16K-row chunks to keep host RAM low
            rows = int(tensor.shape[1])
            cols = int(tensor.shape[0])
            out = torch.empty((rows, cols), dtype=torch.bfloat16)
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                dq = dequantize(tensor.data[r0:r1], tensor.tensor_type).astype(np.float32)
                out[r0:r1] = torch.from_numpy(dq).to(torch.bfloat16)
            embed_t = out
        elif tensor.name == "output.weight":
            sub_raw = np.ascontiguousarray(tensor.data[dvocab_np])
            dq = dequantize(sub_raw, tensor.tensor_type).astype(np.float32)
            head_t = torch.from_numpy(dq).to(torch.bfloat16)

    assert embed_t is not None and head_t is not None
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    obj = {
        "embed": embed_t,
        "sub_head": head_t,
        "dvocab": torch.from_numpy(dvocab_np.copy()).to(torch.int64),
        "vocab_to_sub": torch.from_numpy(vocab_to_sub).to(torch.int64),
    }
    torch.save(obj, cache_path)
    print(f"[tables] Built in {time.perf_counter()-t0:.1f}s: embed={tuple(embed_t.shape)}, sub_head={tuple(head_t.shape)}", flush=True)
    return obj["embed"], obj["sub_head"], obj["dvocab"], obj["vocab_to_sub"]


def q4_0_ste(w: torch.Tensor) -> torch.Tensor:
    """Exact ggml Q4_0 block-32 fake quantization with Straight-Through Estimator."""
    orig_shape = w.shape
    b = w.float().reshape(-1, 32)
    idx = b.abs().argmax(dim=-1, keepdim=True)
    mx = b.gather(-1, idx)
    d = (mx / -8.0).to(torch.float16).float()
    inv = torch.where(d != 0, 1.0 / torch.where(d == 0, torch.ones_like(d), d), torch.zeros_like(d))
    q = torch.clamp(torch.floor(b * inv + 8.5), 0.0, 15.0) - 8.0
    wq = (q * d).reshape(orig_shape).to(w.dtype)
    return w + (wq - w).detach()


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


class DFlash2Trainable(nn.Module):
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

        # Register every pack tensor as an FP32 master nn.Parameter (exact key mapping via '.')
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

    def W(self, name: str, qat: bool, q8: bool = False) -> torch.Tensor:
        w = self.P(name)
        if qat:
            w = q8_0_ste(w) if q8 else q4_0_ste(w)
        return w.to(torch.bfloat16)

    def cos_sin(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fr = pos.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    def dyn_conv(self, x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Exact grouped dynamic 2-tap conv over [M, B, H]; dyn [M, B, ks, groups]; base [ks, H]."""
        M, B, H = x.shape
        groups = H // self.gs
        blocks = x.view(M, B, groups, self.gs)
        out = torch.zeros_like(blocks)
        for o in range(self.ks):
            if o == 0:
                vals = blocks
            else:
                vals = F.pad(blocks[:, :-o], (0, 0, 0, 0, o, 0))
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
        taps_bf16: torch.Tensor,      # [L, 10240] bf16
        seq_pos: torch.Tensor,        # [L] int64 logical positions
        anchors_idx: torch.Tensor,    # [M] int64 local indices in [0..L-8]
        anchor_toks: torch.Tensor,    # [M] int64 token IDs at anchors_idx
        embed_tbl: torch.Tensor,      # [V, 2048] bf16 frozen
        qat: bool = False,
    ) -> torch.Tensor:
        """Return final normalized draft hidden states [M, 7, 2048] bf16 for all M anchors in parallel."""
        L = taps_bf16.shape[0]
        M = anchors_idx.shape[0]
        B = self.blk  # 8
        NH, NKV, HD = self.NH, self.NKV, self.HD
        rep = NH // NKV

        # 1. Context projection once for the entire sequence [L, 10240] -> [L, 2048]
        h_ctx = rms_norm(F.linear(taps_bf16, self.W("fc.weight", qat, q8=True)), self.P("hidden_norm.weight"), self.eps)
        cos_c, sin_c = self.cos_sin(seq_pos)  # [L, HD]

        # 2. Block embeddings: [anchor, MASK, ..., MASK] -> [M, 8, 2048]
        blk_ids = torch.full((M, B), self.mask_id, dtype=torch.long, device=taps_bf16.device)
        blk_ids[:, 0] = anchor_toks
        h = embed_tbl[blk_ids]  # [M, B, H] bf16

        # Block logical positions: [M, 8]
        anc_pos = seq_pos[anchors_idx]  # [M]
        offs = torch.arange(B, device=taps_bf16.device, dtype=torch.long)
        blk_pos = anc_pos[:, None] + offs[None, :]  # [M, B]
        cos_b, sin_b = self.cos_sin(blk_pos)        # [M, B, HD]

        # Precompute exact attention visibility mask [M, 1, B, L + B]:
        #   - Context pos j in [0..L-1] visible to block m row r iff:
        #       j < anchors_idx[m]  AND  (blk_pos[m, r] - seq_pos[j]) < win  AND  (blk_pos[m, r] - seq_pos[j]) > 0
        #   - All B block keys [L..L+B-1] are mutually visible within block m!
        ctx_idx = torch.arange(L, device=taps_bf16.device, dtype=torch.long)[None, :]  # [1, L]
        diff = blk_pos[:, :, None] - seq_pos[None, None, :]  # [M, B, L]
        vis_ctx = (ctx_idx[:, None, :] < anchors_idx[:, None, None]) & (diff > 0) & (diff < self.win)  # [M, B, L]
        vis_blk = torch.ones((M, B, B), dtype=torch.bool, device=taps_bf16.device)
        vis = torch.cat([vis_ctx, vis_blk], dim=-1).unsqueeze(1)  # [M, 1, B, L + B]
        attn_bias = torch.zeros((M, 1, B, L + B), dtype=torch.bfloat16, device=taps_bf16.device)
        attn_bias.masked_fill_(~vis, float("-inf"))

        for l in range(self.L):
            p = f"layers.{l}."
            # Context K/V for layer l
            kc = F.linear(h_ctx, self.W(p + "self_attn.k_proj.weight", qat)).view(L, NKV, HD)
            vc = F.linear(h_ctx, self.W(p + "self_attn.v_proj.weight", qat)).view(L, NKV, HD)
            kc = rms_norm(kc, self.P(p + "self_attn.k_norm.weight"), self.eps)
            kc = kc * cos_c[:, None, :] + rotate_half(kc) * sin_c[:, None, :]
            kc = kc.permute(1, 0, 2).unsqueeze(0).expand(M, -1, -1, -1)  # [M, NKV, L, HD]
            vc = vc.permute(1, 0, 2).unsqueeze(0).expand(M, -1, -1, -1)

            # Block pre-norm + attn_conv prepare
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

            K = torch.cat([kc, kn.permute(0, 2, 1, 3)], dim=2)  # [M, NKV, L+B, HD]
            V = torch.cat([vc, vn.permute(0, 2, 1, 3)], dim=2)
            # Repeat KV heads for GQA (16Q / 2KV = 8x)
            Kx = K.repeat_interleave(rep, dim=1)  # [M, NH, L+B, HD]
            Vx = V.repeat_interleave(rep, dim=1)
            Q = q.permute(0, 2, 1, 3)             # [M, NH, B, HD]

            att = F.scaled_dot_product_attention(Q, Kx, Vx, attn_mask=attn_bias)  # [M, NH, B, HD]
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

        out_all = rms_norm(h, self.P("norm.weight"), self.eps)  # [M, 8, 2048]
        return out_all[:, 1:, :]  # [M, 7, 2048]

    def export_fp32_dict(self) -> Dict[str, np.ndarray]:
        return {name: self.P(name).detach().float().cpu().numpy() for name in self.key_map}


def build_trajectories(mm: np.memmap, max_seg_len: int = 512, min_seg_len: int = 32) -> List[np.ndarray]:
    """Group memmapped DistillRecords by slot_id into contiguous verified trajectories (returns lists of record indices)."""
    n = len(mm)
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
        # Contiguous break whenever pos != prev_pos + 1 OR input_tok != prev_emitted_tok
        breaks = np.nonzero((p[1:] != p[:-1] + 1) | (it[1:] != et[:-1]))[0] + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [len(idxs)]))
        for a, b in zip(starts, ends):
            seg = idxs[a:b]
            if len(seg) < min_seg_len:
                continue
            # Split long trajectories into <= max_seg_len windows (with 64-tok overlap for context)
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
    ap.add_argument("--init-pack", required=True, help="Starting DF2P .pack (stock or previous cycle checkpoint)")
    ap.add_argument("--resume-pt", default="", help="Optional FP32 state_dict checkpoint to resume seamlessly across cycles")
    ap.add_argument("--save-pt", default="", help="Optional path to save FP32 state_dict checkpoint for next cycle")
    ap.add_argument("--out-pack", default="", help="Optional output DF2P .pack path")
    ap.add_argument("--trace-bin", required=True, help="Path to cycle trace.bin")
    ap.add_argument("--tables-cache", required=True, help="Path to cached frozen Heretic embed/head .pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--anchors-per-seq", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--sel-weight", type=float, default=0.35)
    ap.add_argument("--qat", action="store_true", help="Enable Q4_0/Q8_0 STE fake-quantization on final epoch")
    ap.add_argument("--hi-prec-sensitive", action="store_true", help="Export fc.weight and selector.hidden_projection as q8_0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")  # Logical 0 = physical GPU 1 via CUDA_VISIBLE_DEVICES=1
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    embed_tbl, sub_head, dvocab, vocab_to_sub = load_or_build_frozen_tables(args.tables_cache)
    embed_tbl = embed_tbl.to(device, non_blocking=True)
    sub_head = sub_head.to(device, non_blocking=True)
    dvocab = dvocab.to(device, non_blocking=True)
    vocab_to_sub = vocab_to_sub.to(device, non_blocking=True)

    cfg_items, meta_list, tensors_fp32 = read_pack(args.init_pack)
    cfg_dict = dict(cfg_items)
    model = DFlash2Trainable(cfg_dict, tensors_fp32).to(device)
    del tensors_fp32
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
          f"init VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB", flush=True)
    if len(trajs) == 0:
        raise RuntimeError("No valid trajectories found in trace.bin!")

    # Split 97% train / 3% val for live acceptance & KL telemetry
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(trajs))
    n_val = max(4, min(32, int(len(trajs) * 0.03)))
    val_trajs = [trajs[i] for i in order[:n_val]]
    train_trajs = [trajs[i] for i in order[n_val:]]

    # Optimizer: AdamW with lower LR on huge selector codebooks for stability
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

    def compute_seq_loss(seg: np.ndarray, qat: bool, deterministic_anchors: bool = False) -> Tuple[torch.Tensor, float, float, float]:
        recs = mm[seg]  # contiguous host copy of this trajectory (~5 MB)
        L = len(recs)
        # Dequantize FP8 E4M3fn taps on GPU!
        tap_u8 = torch.from_numpy(np.ascontiguousarray(recs["tap_fp8"])).to(device, non_blocking=True)  # [L, 5, 2048]
        tap_sc = torch.from_numpy(np.ascontiguousarray(recs["tap_scales"]).view(np.float16)).to(device, non_blocking=True).to(torch.bfloat16)  # [L, 5]
        taps_bf16 = (tap_u8.view(torch.float8_e4m3fn).to(torch.bfloat16) * tap_sc.unsqueeze(-1)).reshape(L, 10240)

        seq_pos = torch.from_numpy(np.ascontiguousarray(recs["pos"]).astype(np.int64)).to(device, non_blocking=True)
        in_toks = torch.from_numpy(np.ascontiguousarray(recs["input_tok"]).astype(np.int64)).to(device, non_blocking=True)
        em_toks = torch.from_numpy(np.ascontiguousarray(recs["emitted_tok"]).astype(np.int64)).to(device, non_blocking=True)
        top_ids = torch.from_numpy(np.ascontiguousarray(recs["top_ids"]).astype(np.int64)).to(device, non_blocking=True)        # [L, 32]
        top_lp = torch.from_numpy(np.ascontiguousarray(recs["top_logprobs"]).astype(np.float32)).to(device, non_blocking=True) # [L, 32]

        # Valid anchor range: s in [8, L - 8] so context >= 8 and targets s+0..s+6 exist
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
        logits_sub = F.linear(out_h, sub_head)  # [M, 7, 40525] bf16
        log_q = F.log_softmax(logits_sub.float(), dim=-1)  # [M, 7, 40525] fp32

        # Target step indices for d = 0..6: rec_idx = anc[:, None] + d
        d_offs = torch.arange(7, device=device, dtype=torch.long)[None, :]
        t_idx = anc[:, None] + d_offs  # [M, 7]
        t_top_ids = top_ids[t_idx]     # [M, 7, 32]
        t_top_lp = top_lp[t_idx]       # [M, 7, 32]
        t_sub_ids = vocab_to_sub[t_top_ids.clamp(0, vocab_to_sub.shape[0] - 1)]  # [M, 7, 32]
        valid = t_sub_ids >= 0

        # Exact target probabilities over in-subvocab top-32 support
        p_raw = torch.where(valid, torch.exp(t_top_lp.clamp(-40.0, 0.0)), torch.zeros_like(t_top_lp))
        p_sum = p_raw.sum(dim=-1, keepdim=True)  # [M, 7, 1]
        has_mass = (p_sum.squeeze(-1) > 1e-6)    # [M, 7]
        p_norm = p_raw / p_sum.clamp_min(1e-8)

        safe_sub = t_sub_ids.clamp_min(0)
        log_q_gather = log_q.gather(-1, safe_sub)  # [M, 7, 32]
        # Forward KL: sum_k p_t * (log p_t - log q_draft)
        kl_pos = (p_norm * (torch.log(p_norm.clamp_min(1e-12)) - log_q_gather)).sum(dim=-1)  # [M, 7]
        w_mask = has_mass.float() * pos_weights[None, :]
        kl_loss = (kl_pos * w_mask).sum() / w_mask.sum().clamp_min(1.0)

        # Exact Rank-256 Top-16 Bilinear Selector Loss
        unary, cand_sub = torch.topk(logits_sub.detach().float(), 16, dim=-1)  # [M, 7, 16]
        cand_full = dvocab[cand_sub]  # [M, 7, 16]
        hp = F.linear(out_h, model.W("candidate_selector.hidden_projection.weight", qat, q8=True)).float()  # [M, 7, 256]
        pred_cb = model.P("candidate_selector.predecessor_codebook")
        succ_cb = model.P("candidate_selector.successor_codebook")
        prev_toks = in_toks[t_idx]    # [M, 7] (at d=0, in_toks[anc] == anchor; at d=1, in_toks[anc+1])
        true_next = em_toks[t_idx]    # [M, 7] (true Heretic token at anc+d+1)
        pred_rows = pred_cb[prev_toks]
        succ_rows = succ_cb[cand_full]
        if qat:
            pred_rows = q4_0_ste(pred_rows)
            succ_rows = q4_0_ste(succ_rows)
        A_vec = pred_rows.float() * hp                     # [M, 7, 256]
        B_mat = succ_rows.float()                          # [M, 7, 16, 256]
        sel_scores = unary + torch.einsum("mdkr,mdr->mdk", B_mat, A_vec)  # [M, 7, 16]

        matches = (cand_full == true_next.unsqueeze(-1))  # [M, 7, 16]
        in_top16 = matches.any(dim=-1)                    # [M, 7]
        if in_top16.any():
            tgt_j = matches.float().argmax(dim=-1)        # [M, 7]
            ce = F.cross_entropy(sel_scores.reshape(-1, 16), tgt_j.reshape(-1), reduction="none").reshape(M, 7)
            sw = in_top16.float() * pos_weights[None, :]
            sel_loss = (ce * sw).sum() / sw.sum().clamp_min(1.0)
        else:
            sel_loss = torch.zeros((), device=device)

        # Simulate greedy selector acceptance length (expected accepted drafts out of 7!)
        with torch.no_grad():
            picks = cand_full.gather(-1, sel_scores.argmax(dim=-1, keepdim=True)).squeeze(-1)  # [M, 7]
            eq = (picks == true_next)  # [M, 7]
            # Exact prefix acceptance: product along d=0..6
            acc_prefix = eq.cumprod(dim=-1).float().sum(dim=-1).mean().item()
            d1_acc = eq[:, 0].float().mean().item()

        total_loss = kl_loss + args.sel_weight * sel_loss
        return total_loss, float(kl_loss.item()), float(sel_loss.item()), float(acc_prefix), float(d1_acc)

    def eval_val(tag: str, qat: bool) -> Tuple[float, float, float]:
        model.eval()
        kls, accs, d1s = [], [], []
        with torch.no_grad():
            for seg in val_trajs:
                _, kl, _, acc, d1 = compute_seq_loss(seg, qat=qat, deterministic_anchors=True)
                kls.append(kl); accs.append(acc); d1s.append(d1)
        model.train()
        mk, ma, md1 = float(np.mean(kls)), float(np.mean(accs)), float(np.mean(d1s))
        print(f"[val {tag}] KL={mk:.4f} | sim_acc_drafts={ma:.3f} (tok/rd={1+ma:.3f}) | d1_acc={md1*100:.1f}% | "
              f"peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GiB", flush=True)
        return mk, ma, md1

    eval_val("pre-train", qat=False)

    opt_step = 0
    t_start = time.perf_counter()
    for ep in range(args.epochs):
        use_qat = args.qat and (ep == args.epochs - 1)
        perm = rng.permutation(len(train_trajs))
        opt.zero_grad(set_to_none=True)
        run_kl, run_sel, run_acc, run_d1, cnt = 0.0, 0.0, 0.0, 0.0, 0
        for si, ti in enumerate(perm):
            loss, kl, sl, acc, d1 = compute_seq_loss(train_trajs[ti], qat=use_qat)
            (loss / args.grad_accum).backward()
            run_kl += kl; run_sel += sl; run_acc += acc; run_d1 += d1; cnt += 1
            if (si + 1) % args.grad_accum == 0 or (si + 1) == len(perm):
                lr_now = set_lr(opt_step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 40 == 0 or (si + 1) == len(perm):
                    dt = time.perf_counter() - t_start
                    print(f"[ep {ep+1}/{args.epochs} step {opt_step}/{total_opt_steps} qat={int(use_qat)}] "
                          f"lr={lr_now:.2e} KL={run_kl/cnt:.4f} sel={run_sel/cnt:.4f} "
                          f"acc={1+run_acc/cnt:.2f} d1={run_d1/cnt*100:.1f}% ({dt:.1f}s)", flush=True)
                    run_kl = run_sel = run_acc = run_d1 = 0.0; cnt = 0
        eval_val(f"ep{ep+1}", qat=use_qat)

    if args.save_pt:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.save_pt)
        print(f"[train] Saved FP32 checkpoint {args.save_pt}", flush=True)

    # Export updated DF2P pack
    if args.out_pack:
        ov = {}
        if args.hi_prec_sensitive:
            ov["fc.weight"] = "q8_0"
            ov["candidate_selector.hidden_projection.weight"] = "q8_0"
        cfg_out = [(k, "heretic-iq3m-distilled" if k == "source" else v) for k, v in cfg_items]
        sz = write_pack(cfg_out, meta_list, model.export_fp32_dict(), args.out_pack, dtype_overrides=ov)
        print(f"[train] Exported {args.out_pack} ({sz/1e6:.2f} MB) | peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
