#!/usr/bin/env python3
"""Lossless DF2P v1 reader/writer for Qwen4-35B-A3B DFlash2 distillation.

Supports unpacking any DF2P v1 `.pack` (q4_0, q8_0, bf16, f32) into float32
numpy/torch tensors and re-packing trained float32 weights back to DF2P v1
matching Strata's exact ggml Q4_0 / Q8_0 / BF16 / F32 layouts.

Usage:
    python3 pack_dflash2.py --from-hf-dir /path/to/RadixArk-Qwen4-35B-A3B-Dflash2 --out qwen4-35b-a3b-dflash2-stock.q8_0.pack
    python3 pack_dflash2.py --roundtrip in.pack out.pack
    python3 pack_dflash2.py --inspect in.pack
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np


def dequant_q4_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    assert cols % 32 == 0
    nb = cols // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 18)
    d = arr[..., :2].copy().view(np.float16).astype(np.float32).reshape(rows, nb, 1)
    qs = arr[..., 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int32) - 8
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)
    return (q * d).reshape(rows, cols)


def dequant_q8_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    assert cols % 32 == 0
    nb = cols // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
    d = arr[..., :2].copy().view(np.float16).astype(np.float32).reshape(rows, nb, 1)
    q = arr[..., 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, cols)


def quant_q8_0(w: np.ndarray) -> bytes:
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / np.float32(127.0)
    inv = np.where(d != 0, np.float32(1.0) / np.where(d == 0, np.float32(1.0), d), np.float32(0.0))
    q = np.clip(np.rint(b * inv[..., None]), -127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w: np.ndarray) -> bytes:
    """Exact ggml quantize_row_q4_0_ref matching tools/dflash2_pack.py."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, np.float32(1.0) / np.where(d == 0, np.float32(1.0), d), np.float32(0.0))
    q = np.clip((b * inv[..., None] + np.float32(8.5)).astype(np.int32), 0, 15).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def quant_bf16(w: np.ndarray) -> bytes:
    w = np.ascontiguousarray(w, dtype=np.float32)
    u32 = w.view(np.uint32)
    # Round-to-nearest-even FP32 -> BF16
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def dequant_bf16(raw: bytes, rows: int, cols: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()


def read_pack(path: str) -> Tuple[List[Tuple[str, str]], List[dict], Dict[str, np.ndarray]]:
    """Read DF2P v1 pack -> (cfg_items, tensor_meta_list, tensors_fp32)."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != b"DF2P":
            raise ValueError(f"{path}: expected DF2P magic, got {magic!r}")
        version, idx_len = struct.unpack("<II", fh.read(8))
        if version != 1:
            raise ValueError(f"{path}: unsupported DF2P version {version}")
        idx_text = fh.read(idx_len).decode("utf-8")
        base = 12 + idx_len
        cfg_items: List[Tuple[str, str]] = []
        meta_list: List[dict] = []
        for line in idx_text.splitlines():
            parts = line.split()
            if not parts or parts[0] == "end":
                continue
            if parts[0] == "cfg":
                cfg_items.append((parts[1], parts[2]))
            elif parts[0] == "t":
                meta_list.append({
                    "name": parts[1],
                    "dtype": parts[2],
                    "rows": int(parts[3]),
                    "cols": int(parts[4]),
                    "offset": int(parts[5]),
                    "bytes": int(parts[6]),
                })
        tensors: Dict[str, np.ndarray] = {}
        for m in meta_list:
            fh.seek(base + m["offset"])
            raw = fh.read(m["bytes"])
            if len(raw) != m["bytes"]:
                raise ValueError(f"{path}: truncated tensor {m['name']}")
            dt, r, c = m["dtype"], m["rows"], m["cols"]
            if dt == "f32":
                arr = np.frombuffer(raw, dtype=np.float32).copy()
                arr = arr.reshape(r) if c == 1 else arr.reshape(r, c)
            elif dt == "q4_0":
                arr = dequant_q4_0(raw, r, c)
            elif dt == "q8_0":
                arr = dequant_q8_0(raw, r, c)
            elif dt == "bf16":
                arr = dequant_bf16(raw, r, c)
            else:
                raise ValueError(f"{path}: unknown dtype {dt} for {m['name']}")
            tensors[m["name"]] = arr
    return cfg_items, meta_list, tensors


def write_pack(
    cfg_items: List[Tuple[str, str]],
    meta_list: List[dict],
    tensors: Dict[str, np.ndarray],
    out_path: str,
    dtype_overrides: Optional[Dict[str, str]] = None,
) -> int:
    """Write float32 tensors into DF2P v1 pack with optional per-tensor dtype overrides."""
    overrides = dtype_overrides or {}
    blobs: List[bytes] = []
    out_meta: List[dict] = []
    off = 0
    for m in meta_list:
        name = m["name"]
        dt = overrides.get(name, m["dtype"])
        arr = np.asarray(tensors[name], dtype=np.float32)
        if arr.ndim == 1:
            rows, cols = int(arr.shape[0]), 1
        else:
            rows, cols = int(np.prod(arr.shape[:-1])), int(arr.shape[-1])
            arr = arr.reshape(rows, cols)
        if dt == "f32":
            blob = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dt == "q4_0":
            blob = quant_q4_0(arr)
        elif dt == "q8_0":
            blob = quant_q8_0(arr)
        elif dt == "bf16":
            blob = quant_bf16(arr)
        else:
            raise ValueError(f"Unsupported output dtype {dt} for {name}")
        off = (off + 255) & ~255
        out_meta.append({
            "name": name, "dtype": dt, "rows": rows, "cols": cols,
            "offset": off, "bytes": len(blob),
        })
        blobs.append(blob)
        off += len(blob)

    lines = [f"cfg {k} {v}" for k, v in cfg_items]
    for m in out_meta:
        lines.append(f"t {m['name']} {m['dtype']} {m['rows']} {m['cols']} {m['offset']} {m['bytes']}")
    lines.append("end")
    idx_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    idx_bytes += b" " * ((-(len(idx_bytes) + 12)) % 4096)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as out:
        out.write(b"DF2P" + struct.pack("<II", 1, len(idx_bytes)) + idx_bytes)
        base = out.tell()
        for m, b in zip(out_meta, blobs):
            out.seek(base + m["offset"])
            out.write(b)
        out.seek(base + off)
        out.truncate(base + off)
    os.replace(tmp_path, out_path)
    return base + off


def convert_hf_dir_to_q8_pack(hf_dir: str, out_path: str, dtype: str = "q8_0") -> int:
    """Convert stock HF RadixArk/Qwen4-35B-A3B-Dflash2 (config.json + model.safetensors) to DF2P v1 .pack."""
    try:
        from safetensors import safe_open
        import torch
    except ImportError as e:
        raise RuntimeError("Converting from Hugging Face safetensors requires `safetensors` and `torch`") from e

    cfg_path = os.path.join(hf_dir, "config.json")
    sf_path = os.path.join(hf_dir, "model.safetensors")
    if not os.path.isfile(sf_path):
        raise FileNotFoundError(f"Missing {sf_path}")
    hc = json.load(open(cfg_path, "r", encoding="utf-8")) if os.path.isfile(cfg_path) else {}

    hidden = int(hc.get("hidden_size", 2048))
    layers = int(hc.get("num_hidden_layers", 5))
    heads = int(hc.get("num_attention_heads", 16))
    kv_heads = int(hc.get("num_key_value_heads", 2))
    head_dim = int(hc.get("head_dim", 128))
    inter = int(hc.get("intermediate_size", 6144))
    window = int(hc.get("sliding_window", hc.get("window_size", 2048)))
    rope_theta = hc.get("rope_theta", 10000000)
    eps = hc.get("rms_norm_eps", 1e-6)
    dflash = hc.get("dflash_config", {})
    block = int(hc.get("block_size", dflash.get("block_size", 8)))
    conv_group = int(hc.get("conv_group", dflash.get("conv_group", 16)))
    conv_kernel = int(hc.get("conv_kernel", dflash.get("conv_kernel", 2)))
    mask_token = int(hc.get("mask_token_id", dflash.get("mask_token_id", 248077)))
    rank = int(hc.get("selector_rank", dflash.get("selector_rank", 256)))
    top_k = int(hc.get("top_k", dflash.get("top_k", 16)))
    taps_raw = hc.get("target_layer_ids", dflash.get("target_layer_ids", [19, 23, 27, 31, 35]))
    taps = ",".join(str(x) for x in taps_raw) if isinstance(taps_raw, list) else str(taps_raw)
    vocab = int(hc.get("vocab_size", 248320))

    cfg_items = [
        ("hidden", str(hidden)),
        ("layers", str(layers)),
        ("heads", str(heads)),
        ("kv_heads", str(kv_heads)),
        ("head_dim", str(head_dim)),
        ("inter", str(inter)),
        ("window", str(window)),
        ("rope_theta", str(rope_theta)),
        ("eps", str(eps)),
        ("block", str(block)),
        ("conv_group", str(conv_group)),
        ("conv_kernel", str(conv_kernel)),
        ("mask_token", str(mask_token)),
        ("rank", str(rank)),
        ("top_k", str(top_k)),
        ("taps", taps),
        ("vocab", str(vocab)),
        ("source", f"stock-hf-{dtype}"),
    ]

    tensor_order = ["fc.weight", "hidden_norm.weight", "norm.weight"]
    for l in range(layers):
        p = f"layers.{l}."
        tensor_order += [
            p + "self_attn.q_proj.weight",
            p + "self_attn.k_proj.weight",
            p + "self_attn.v_proj.weight",
            p + "self_attn.o_proj.weight",
            p + "mlp.gate_proj.weight",
            p + "mlp.up_proj.weight",
            p + "mlp.down_proj.weight",
            p + "attention_conv.kernel_projection.weight",
            p + "mlp_conv.kernel_projection.weight",
            p + "input_layernorm.weight",
            p + "post_attention_layernorm.weight",
            p + "self_attn.q_norm.weight",
            p + "self_attn.k_norm.weight",
            p + "attention_conv.base_kernel",
            p + "mlp_conv.base_kernel",
        ]
    tensor_order += [
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ]

    metas: List[dict] = []
    tensors: Dict[str, np.ndarray] = {}
    with safe_open(sf_path, framework="pt", device="cpu") as sf:
        avail = set(sf.keys())
        for name in tensor_order:
            src_key = name if name in avail else (f"model.{name}" if f"model.{name}" in avail else None)
            if src_key is None:
                raise KeyError(f"Tensor '{name}' not found in {sf_path}")
            arr = sf.get_tensor(src_key).float().numpy()
            if arr.ndim == 1:
                rows, cols = int(arr.shape[0]), 1
                dt = "f32"
            elif arr.ndim == 2:
                rows, cols = int(arr.shape[0]), int(arr.shape[1])
                dt = "f32" if name.endswith("base_kernel") else dtype
            else:
                arr = arr.reshape(arr.shape[0], -1)
                rows, cols = int(arr.shape[0]), int(arr.shape[1])
                dt = "f32" if name.endswith("base_kernel") else dtype
            metas.append({"name": name, "dtype": dt, "rows": rows, "cols": cols, "offset": 0, "bytes": 0})
            tensors[name] = np.ascontiguousarray(arr, dtype=np.float32)

    return write_pack(cfg_items, metas, tensors, out_path)


def read_pack_header(path: str) -> Tuple[List[Tuple[str, str]], List[dict]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"DF2P", f"Bad magic: {magic!r}"
        ver, idx_len = struct.unpack("<II", f.read(8))
        assert ver == 1, f"Unsupported version: {ver}"
        idx = f.read(idx_len).decode("utf-8")
    cfg_items: List[Tuple[str, str]] = []
    metas: List[dict] = []
    for raw in idx.splitlines():
        line = raw.strip()
        if not line or line == "end":
            continue
        parts = line.split()
        if parts[0] == "cfg":
            cfg_items.append((parts[1], parts[2]))
        elif parts[0] == "t":
            metas.append({
                "name": parts[1],
                "dtype": parts[2],
                "rows": int(parts[3]),
                "cols": int(parts[4]),
                "offset": int(parts[5]),
                "bytes": int(parts[6]),
            })
    return cfg_items, metas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", metavar="PACK")
    ap.add_argument("--roundtrip", nargs=2, metavar=("IN_PACK", "OUT_PACK"))
    ap.add_argument("--from-hf-dir", metavar="HF_DIR",
                    help="Convert HF RadixArk/Qwen4-35B-A3B-Dflash2 dir (config.json + model.safetensors) to DF2P .pack")
    ap.add_argument("--out", metavar="OUT_PACK", help="Output path for --from-hf-dir")
    ap.add_argument("--dtype", choices=["q8_0", "q4_0", "bf16"], default="q8_0",
                    help="Matrix & codebook quant type for --from-hf-dir (default: q8_0)")
    ap.add_argument("--hi-prec-sensitive", action="store_true",
                    help="Upgrade solo-launch sensitive mats (fc.weight, selector.hidden_projection) to q8_0")
    args = ap.parse_args()
    if args.inspect:
        cfg, metas = read_pack_header(args.inspect)
        print(f"DF2P pack: {args.inspect} ({os.path.getsize(args.inspect)/1e6:.2f} MB), {len(metas)} tensors")
        for k, v in cfg:
            print(f"  cfg {k} = {v}")
        for m in metas:
            print(f"  {m['name']:52s} {m['dtype']:4s} {m['rows']:6d}x{m['cols']:<5d} ({m['bytes']/1e6:6.2f} MB)")
        return
    if args.from_hf_dir:
        if not args.out:
            ap.error("--from-hf-dir requires --out OUT_PACK")
        sz = convert_hf_dir_to_q8_pack(args.from_hf_dir, args.out, dtype=args.dtype)
        print(f"Packed {args.from_hf_dir} -> {args.out} ({sz/1e6:.2f} MB, dtype={args.dtype})")
        return
    if args.roundtrip:
        src, dst = args.roundtrip
        cfg, metas, tensors = read_pack(src)
        ov = {}
        if args.hi_prec_sensitive:
            ov["fc.weight"] = "q8_0"
            ov["candidate_selector.hidden_projection.weight"] = "q8_0"
        sz = write_pack(cfg, metas, tensors, dst, dtype_overrides=ov)
        _, _, tensors2 = read_pack(dst)
        max_err = 0.0
        worst_name = ""
        for name, a in tensors.items():
            e = float(np.max(np.abs(a - tensors2[name])))
            if e > max_err:
                max_err = e
                worst_name = name
        print(f"Round-trip {src} -> {dst} ({sz/1e6:.2f} MB): max_abs_err={max_err:.3e} (worst={worst_name})")
        return
    ap.print_help()


if __name__ == "__main__":
    main()
