#!/usr/bin/env python3
"""Lossless DF2P v1 reader/writer for Qwen4-35B-A3B DFlash2 distillation.

Supports unpacking any DF2P v1 `.pack` (q4_0, q8_0, bf16, f32) into float32
numpy/torch tensors and re-packing trained float32 weights back to DF2P v1
matching Strata's exact ggml Q4_0 / Q8_0 / BF16 / F32 layouts.

Usage:
    python3 pack_dflash2.py --roundtrip in.pack out.pack
    python3 pack_dflash2.py --inspect in.pack
"""
from __future__ import annotations

import argparse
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", metavar="PACK")
    ap.add_argument("--roundtrip", nargs=2, metavar=("IN_PACK", "OUT_PACK"))
    ap.add_argument("--hi-prec-sensitive", action="store_true",
                    help="Upgrade solo-launch sensitive mats (fc.weight, selector.hidden_projection) to q8_0")
    args = ap.parse_args()
    if args.inspect:
        cfg, metas, _ = read_pack(args.inspect)
        print(f"DF2P pack: {args.inspect} ({os.path.getsize(args.inspect)/1e6:.2f} MB), {len(metas)} tensors")
        for k, v in cfg:
            print(f"  cfg {k} = {v}")
        for m in metas:
            print(f"  {m['name']:52s} {m['dtype']:4s} {m['rows']:6d}x{m['cols']:<5d} ({m['bytes']/1e6:6.2f} MB)")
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
