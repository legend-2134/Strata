#!/usr/bin/env python3
"""Phase 5 Pillar 5 ("Apex") 3-Cycle Orchestrator:
  - 3 alternating Dump -> Train -> Delete cycles (~1.60M on-policy Heretic-IQ3_M tokens)
  - Clean BF16 init (`RadixArk/Qwen4-35B-A3B-Dflash2`), Full 248,320-vocab Q6_K head
  - TVP annealing (tvd_alpha: 0.20 -> 0.50 -> 0.75) + Co-trained Viterbi CandidateSelector + Q8_0 STE QAT
  - Trains Pillar 2 Layer-23 Subtree Pruning Gate (`qwen4-35b-a3b-l23-gate.bin`) on Cycle 3 traces
  - Enforces GPU 1 isolation (`00000000:07:00.0`) & `/` free-space >= 30 GiB throughout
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
TABLES = os.path.join(TMP_DIR, "heretic_frozen_full248k_tables.pt")
BF16_SF = os.environ.get("DFLASH2_BF16_SAFETENSORS", os.path.join(TMP_DIR, "radixark-dflash2-bf16/model.safetensors"))
TEMPLATE_PACK = os.environ.get("DFLASH2_TEMPLATE_PACK", os.path.join(DATA_DIR, "dflash2/qwen4-35b-a3b-dflash2-stock.q8_0.pack"))
FINAL_PACK = os.environ.get("DFLASH2_FINAL_PACK", os.path.join(DATA_DIR, "dflash2/qwen4-35b-a3b-dflash2-apex.q8_0.pack"))
FINAL_GATE = os.environ.get("DFLASH2_FINAL_GATE", os.path.join(DATA_DIR, "dflash2/qwen4-35b-a3b-l23-gate.bin"))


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
    ckpt_pt = os.path.join(TMP_DIR, "apex_master_fp32.pt")
    if os.path.exists(ckpt_pt):
        os.remove(ckpt_pt)

    cycles = [
        # (cid, target_toks, init_sf, resume_pt, save_pt, out_pack, epochs, lr, min_lr, tvd_alpha, qat)
        (1, 520000, BF16_SF, "",      ckpt_pt, "",         2, "1.5e-4", "4.0e-5", "0.20", False),
        (2, 530000, "",      ckpt_pt, ckpt_pt, "",         2, "9.0e-5", "2.0e-5", "0.50", False),
        (3, 550000, "",      ckpt_pt, "",      FINAL_PACK, 2, "5.0e-5", "4.0e-6", "0.75", True),
    ]

    t_all = time.perf_counter()
    trace_bin = os.path.join(TMP_DIR, "trace.bin")
    gpu1_env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "1",
    }

    for cid, target_toks, init_sf, res_pt, sav_pt, out_p, ep, lr, min_lr, tvd_a, qat in cycles:
        print(f"\n================ APEX CYCLE {cid}/3 (target={target_toks:,} tok, tvd={tvd_a}, free={free_gib():.2f} GiB) ================", flush=True)
        run_step([
            PY, os.path.join(DIR, "collect_traces.py"),
            "--out-dir", TMP_DIR,
            "--cycle", str(10 + cid),
            "--target-tokens", str(target_toks),
            "--port", "18096",
            "--min-free-gib", "30.0",
        ])
        print(f"[cycle {cid}] Post-collect GPU1 idle: {gpu1_stat()} | free_disk={free_gib():.2f} GiB", flush=True)

        train_cmd = [
            PY, os.path.join(DIR, "train_dflash2_apex.py"),
            "--template-pack", TEMPLATE_PACK,
            "--trace-bin", trace_bin,
            "--tables-cache", TABLES,
            "--epochs", str(ep),
            "--lr", lr,
            "--min-lr", min_lr,
            "--anchors-per-seq", "16",
            "--grad-accum", "4",
            "--tvd-alpha", tvd_a,
            "--tvd-scale", "2.5",
            "--sel-weight", "0.40",
            "--seed", str(1000 + cid * 100),
        ]
        if init_sf:
            train_cmd += ["--init-safetensors", init_sf]
        if res_pt:
            train_cmd += ["--resume-pt", res_pt]
        if sav_pt:
            train_cmd += ["--save-pt", sav_pt]
        if out_p:
            train_cmd += ["--out-pack", out_p]
        if qat:
            train_cmd.append("--qat")
        run_step(train_cmd, extra_env=gpu1_env)

        # On Cycle 3, train Pillar 2 Layer-23 Subtree Pruning Gate BEFORE deleting trace.bin!
        if cid == 3:
            print(f"\n================ LAYER-23 CAUSAL SUBTREE GATE TRAINING (free={free_gib():.2f} GiB) ================", flush=True)
            run_step([
                PY, os.path.join(DIR, "train_l23_gate.py"),
                "--dflash2-pack", FINAL_PACK,
                "--trace-bin", trace_bin,
                "--tables-cache", TABLES,
                "--out-gate", FINAL_GATE,
                "--rank", "128",
                "--anchors-per-seq", "24",
                "--max-trajs", "650",
                "--epochs", "12",
                "--max-false-prune", "0.0085",
            ], extra_env=gpu1_env)

        if os.path.exists(trace_bin):
            os.remove(trace_bin)
        print(f"[cycle {cid}] Deleted trace shard | free_disk={free_gib():.2f} GiB | GPU1={gpu1_stat()}", flush=True)

    for f in (TABLES, ckpt_pt, trace_bin):
        if os.path.exists(f):
            os.remove(f)
    try:
        os.rmdir(TMP_DIR)
    except OSError:
        pass
    print(f"\n=== APEX PILLAR 5 COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min ===", flush=True)
    print(f"Apex DFlash2 Pack: {FINAL_PACK} ({os.path.getsize(FINAL_PACK)/1e6:.2f} MB)", flush=True)
    print(f"Layer-23 Gate Bin: {FINAL_GATE} ({os.path.getsize(FINAL_GATE)/1e6:.2f} MB)", flush=True)
    print(f"Free disk /: {free_gib():.2f} GiB | GPU1: {gpu1_stat()}", flush=True)


if __name__ == "__main__":
    main()
