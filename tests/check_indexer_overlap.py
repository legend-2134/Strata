#!/usr/bin/env python3
"""Compare QSA top-512 selected block IDs dumped via STRATA_QSA_DUMP_SEL (FP32 vs FP8 Indexer)."""
import json
import struct
import sys
from pathlib import Path
import numpy as np


def load_sel_dump(path: Path) -> list[tuple[int, int, int, int, np.ndarray]]:
    data = path.read_bytes()
    out = []
    off = 0
    while off < len(data):
        qi, p0, T, cap = struct.unpack_from("<4i", data, off)
        off += 16
        arr = np.frombuffer(data, dtype=np.int32, count=T * cap, offset=off).reshape(T, cap)
        off += T * cap * 4
        out.append((qi, p0, T, cap, arr))
    return out


def main():
    ref_p, cand_p = Path(sys.argv[1]), Path(sys.argv[2])
    ref = load_sel_dump(ref_p)
    cand = load_sel_dump(cand_p)
    assert len(ref) == len(cand), f"Chunk mismatch: {len(ref)} vs {len(cand)}"
    overlaps = []
    per_layer = {}
    for (qi1, p1, T1, cap1, a1), (qi2, p2, T2, cap2, a2) in zip(ref, cand):
        assert (qi1, p1, T1, cap1) == (qi2, p2, T2, cap2)
        for t in range(T1):
            pos = p1 + t
            if pos < 2048:
                continue   # sparse top-512 selection only trims past 2048 tokens
            # Convert selected cell IDs to 4-token block IDs
            b1 = set((a1[t] // 4).tolist())
            b2 = set((a2[t] // 4).tolist())
            if not b1:
                continue
            ov = len(b1 & b2) / len(b1)
            overlaps.append(ov)
            per_layer.setdefault(qi1, []).append(ov)
    res = {
        "n_queries_checked": len(overlaps),
        "mean_top512_block_overlap": float(np.mean(overlaps)) if overlaps else 1.0,
        "min_top512_block_overlap": float(np.min(overlaps)) if overlaps else 1.0,
        "per_layer_mean": {str(k): round(float(np.mean(v)), 5) for k, v in sorted(per_layer.items())},
    }
    print(json.dumps(res, indent=2))
    if res["mean_top512_block_overlap"] < 0.98:
        sys.exit(1)


if __name__ == "__main__":
    main()
