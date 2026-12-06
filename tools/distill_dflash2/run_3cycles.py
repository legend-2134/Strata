#!/usr/bin/env python3
"""Orchestrate 3 alternating Dump -> Train -> Delete cycles (~1.4M on-policy Heretic-IQ3_M tokens).

Peak NVMe usage stays <= 6 GiB (with hard >= 30 GiB free-space guard on /).
Strata is completely stopped before each standalone GPU 1 training phase, and trace.bin
is deleted immediately after each cycle finishes.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

PY = os.environ.get("PYTHON_BIN", sys.executable)
DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("STRATA_DATA_DIR", "./data")
TMP_DIR = os.environ.get("STRATA_DISTILL_TMP", os.path.expanduser("~/.cache/strata-nvme/distill_tmp"))
TABLES = os.path.join(TMP_DIR, "heretic_frozen_tables.pt")
STOCK_PACK = os.environ.get("DFLASH2_STOCK_PACK", os.path.join(DATA_DIR, "dflash2/qwen4-35b-a3b-dflash2.q4_0.pack"))
FINAL_PACK = os.environ.get("DFLASH2_FINAL_PACK", os.path.join(DATA_DIR, "dflash2/qwen4-35b-a3b-dflash2-heretic.q4_0.pack"))


def free_gib() -> float:
    st = os.statvfs("/")
    return (st.f_bavail * st.f_frsize) / (1024.0 ** 3)


def gpu1_stat() -> str:
    return subprocess.check_output([
        "nvidia-smi", "-i", "00000000:07:00.0",
        "--query-gpu=memory.used,memory.free,power.draw,clocks.sm",
        "--format=csv,noheader",
    ], text=True).strip()


def run_step(cmd: list[str], extra_env: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    p = subprocess.run(cmd, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed rc={p.returncode}: {' '.join(cmd)}")


def main() -> None:
    os.makedirs(TMP_DIR, exist_ok=True)
    ckpt_pt = os.path.join(TMP_DIR, "master_fp32.pt")
    if os.path.exists(ckpt_pt):
        os.remove(ckpt_pt)
    cycles = [
        # (cycle_id, target_tokens, resume_pt, save_pt, out_pack, epochs, lr, min_lr, qat, hi_prec)
        (1, 460000, "",      ckpt_pt, "",         2, "2.0e-4", "6.0e-5", False, True),
        (2, 460000, ckpt_pt, ckpt_pt, "",         2, "1.2e-4", "3.0e-5", False, True),
        (3, 480000, ckpt_pt, "",      FINAL_PACK, 2, "6.0e-5", "5.0e-6", True,  True),
    ]

    t_all = time.perf_counter()
    trace_bin = os.path.join(TMP_DIR, "trace.bin")
    for cid, target_toks, res_pt, sav_pt, out_p, ep, lr, min_lr, qat, hi_prec in cycles:
        print(f"\n================ CYCLE {cid}/3 (target={target_toks:,} tok, free={free_gib():.2f} GiB) ================", flush=True)
        # 1. Dump on-policy Heretic-IQ3_M traces via Strata --serve --batch 8
        run_step([
            PY, os.path.join(DIR, "collect_traces.py"),
            "--out-dir", TMP_DIR,
            "--cycle", str(cid),
            "--target-tokens", str(target_toks),
            "--port", "18096",
            "--min-free-gib", "30.0",
        ])
        print(f"[cycle {cid}] Post-collect GPU1 idle: {gpu1_stat()} | free_disk={free_gib():.2f} GiB", flush=True)

        # 2. Standalone GPU 1 Training (Strata completely stopped!)
        train_cmd = [
            PY, os.path.join(DIR, "train_dflash2_standalone.py"),
            "--init-pack", STOCK_PACK,
            "--trace-bin", trace_bin,
            "--tables-cache", TABLES,
            "--epochs", str(ep),
            "--lr", lr,
            "--min-lr", min_lr,
            "--anchors-per-seq", "24",
            "--grad-accum", "4",
            "--sel-weight", "0.35",
            "--seed", str(42 + cid * 100),
        ]
        if res_pt:
            train_cmd += ["--resume-pt", res_pt]
        if sav_pt:
            train_cmd += ["--save-pt", sav_pt]
        if out_p:
            train_cmd += ["--out-pack", out_p]
        if qat:
            train_cmd.append("--qat")
        if hi_prec:
            train_cmd.append("--hi-prec-sensitive")
        run_step(train_cmd, extra_env={
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": "1",
        })

        # 3. Delete trace.bin immediately to protect / NVMe!
        if os.path.exists(trace_bin):
            os.remove(trace_bin)
        print(f"[cycle {cid}] Deleted trace shard | free_disk={free_gib():.2f} GiB | GPU1={gpu1_stat()}", flush=True)

    # Clean up temporary frozen tables & FP32 checkpoint & tmp dir
    for f in (TABLES, ckpt_pt, trace_bin):
        if os.path.exists(f):
            os.remove(f)
    try:
        os.rmdir(TMP_DIR)
    except OSError:
        pass
    print(f"\n=== ALL 3 DISTILLATION CYCLES COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min ===", flush=True)
    print(f"Final distilled pack: {FINAL_PACK} ({os.path.getsize(FINAL_PACK)/1e6:.2f} MB) | free_disk={free_gib():.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
