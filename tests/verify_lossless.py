#!/usr/bin/env python3
"""
Deterministic Reference Verification Harness for Strata (Gates 0, 1a, 1b, 2, 3).

Hardware safety invariants:
  - STRICT GPU ISOLATION: Always runs with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
    and queries ONLY physical GPU 1 (00000000:07:00.0). Never touches physical GPU 0.
  - POWER/CLOCK SAFETY: Never modifies GPU power limits or clocks.
  - STORAGE HIERARCHY: Writes artifacts only under /home/qwen/.cache/strata-nvme/gates/ (1 TB NVMe /).
    Never touches /mnt/archive.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

GPU1_PCI = "00000000:07:00.0"
STRATA_BIN = "/home/qwen/builds/strata-qwen4/build/strata"
PACK_DIR = "/home/qwen/src/Strata-data/packs/qwen4-35b-heretic-iq3m"
GGUF_PATH = "/home/qwen/models/qwen4-35b-a3b-heretic-iq3m/Qwen4-35B-A3B-Heretic-IQ3_M.gguf"
EXPERT_PROFILE = "/home/qwen/src/Strata-data/packs/qwen4-35b-heretic-iq3m/expert-profile.bin"
DFLASH2_PACK = "/home/qwen/src/Strata-data/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack"
MTP_DIR = "/home/qwen/src/Strata-data/mtp/rt"
DRAFT_VOCAB = "/home/qwen/src/Strata-data/dflash2/qwen4_draft_vocab_en.bin"
TOKENIZER_DIR = "/home/qwen/src/Strata-data/packs/qwen4-35b-heretic-iq3m/tokenizer"
LIB_DIR = "/home/qwen/vllm-env/lib/python3.14/site-packages/nvidia/cu13/lib"
GATES_ROOT = Path("/home/qwen/.cache/strata-nvme/gates")
VOCAB_SIZE = 248320


def load_tokenizer():
    sys.path.insert(0, "/home/qwen/src/Strata/tools")
    sys.path.insert(0, "/home/qwen/src/Strata/serve")
    import strata_tokenizer as ST
    tpath = Path(TOKENIZER_DIR)
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tpath / "token_type.json").read_text())
    tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    raw_tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)

    class _Wrap:
        def encode(self, s: str):
            class _Enc:
                ids = raw_tok.encode(s, parse_special=True)
            return _Enc()
        def decode(self, ids: list[int]) -> str:
            return raw_tok.decode(ids)
    return _Wrap()


def query_gpu1_vram():
    cmd = [
        "nvidia-smi",
        "-i", GPU1_PCI,
        "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "vram_used_mib": int(float(parts[0])),
        "vram_total_mib": int(float(parts[1])),
        "temp_c": int(float(parts[2])),
        "power_w": float(parts[3]),
    }


def make_coding_prose_512(tok) -> list[int]:
    """Deterministic 512-token multi-turn coding + prose fixture."""
    prompt = (
        "<|im_start|>system\n"
        "You are a concise systems engineer. Answer precisely with code and explanation.<|im_end|>\n"
        "<|im_start|>user\n"
        "Explain how an Ampere sm_86 warp-level mma.sync.aligned.m16n8k16 instruction maps fragments "
        "across 32 lanes, and write a clean C++ helper that packs 8 signed 4-bit integers into a "
        "uint32_t with a shared per-16 FP8 scale.<|im_end|>\n"
        "<|im_start|>assistant\n"
        "On NVIDIA Ampere (sm_86), m16n8k16 executes across one 32-thread warp where each lane owns "
        "specific elements of the A (16x16), B (16x8), and C/D (16x8) tiles. For row-major A and "
        "column-major B, group_id = lane_id >> 2 selects rows while tid_in_group = lane_id & 3 selects "
        "pairs of elements along k. Packing 8 int4 values into one uint32_t places nibble i at bit "
        "offset 4*i, enabling fast LOP3/shift extraction inside registers without shared-memory LUTs.\n"
        "```cpp\n"
        "inline uint32_t pack8_i4(const int8_t v[8]) {\n"
        "    uint32_t out = 0;\n"
        "    for (int i = 0; i < 8; ++i) out |= (uint32_t(v[i] & 0xF) << (4 * i));\n"
        "    return out;\n"
        "}\n"
        "```\n<|im_end|>\n"
        "<|im_start|>user\n"
        "Great. Now describe why paged KV caches with 64-token blocks align naturally with 4-token "
        "sparse attention indexers, and then write a short paragraph contrasting memory-bound GEMV "
        "latency against compute-bound GEMM throughput during speculative tree verification. Also "
        "provide a compact CUDA device function that computes rotary positional embeddings on-the-fly "
        "with __sincosf so we avoid a 256 MiB precomputed cos/sin table at 1M context. Keep the "
        "explanation concrete, technical, and include exact byte counts and register estimates for "
        "a 256-dim attention head with 64 rotary dimensions.<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n</think>\n"
    )
    # Pad deterministically with extra technical prose if under 512 tokens, then trim cleanly to 512
    filler = (
        " In addition, consider bandwidth efficiency on GDDR6X at 936 GB/s: when verifying T=16 "
        "candidates in parallel, each loaded weight byte is amortized over 16 activations, shifting "
        "the arithmetic intensity from 1 FLOP/byte into the tensor-core sweet spot while keeping "
        "register pressure under 128 registers per thread for 2 warps per sub-partition."
    )
    ids = tok.encode(prompt).ids
    while len(ids) < 512:
        # Insert filler before the closing user turn
        prompt = prompt.replace("<|im_end|>\n<|im_start|>assistant\n", filler + "<|im_end|>\n<|im_start|>assistant\n", 1)
        ids = tok.encode(prompt).ids
    if len(ids) > 512:
        # Preserve the exact assistant prefix at the end (last 12 tokens)
        tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n").ids
        ids = ids[: 512 - len(tail)] + tail
    assert len(ids) == 512, f"Expected 512 tokens, got {len(ids)}"
    return ids


def make_multi_needle_tokens(tok, target_len: int) -> tuple[list[int], list[str]]:
    """Build a deterministic multi-needle prompt of exact length `target_len`."""
    needles = [
        ("ALPHA_KEY", "COBALT-7491-NEBULA"),
        ("BETA_KEY", "QUARTZ-3820-ZENITH"),
        ("GAMMA_KEY", "FALCON-9156-PRISM"),
        ("DELTA_KEY", "VECTOR-6042-ORBIT"),
    ]
    header = tok.encode(
        "<|im_start|>system\n"
        "You are a precise retrieval engine. Read the archive carefully and output ONLY the exact "
        "four keys requested.<|im_end|>\n<|im_start|>user\nArchive log begins:\n"
    ).ids
    question = tok.encode(
        "\nArchive log ends. List the exact values for ALPHA_KEY, BETA_KEY, GAMMA_KEY, and DELTA_KEY "
        "in order.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ).ids
    needle_toks = [
        tok.encode(f"\n[CRITICAL RECORD] The secret value for {k} is {v}.\n").ids
        for k, v in needles
    ]
    # Non-repetitive deterministic filler sentences
    base_sentences = [
        "Telemetry node {i} reported nominal thermal headroom across chassis bus {j} during cycle {k}.\n",
        "Packet scheduler batch {i} flushed {j} descriptors through ring queue {k} without retry.\n",
        "Storage controller sector {i} verified checksum epoch {j} on NVMe namespace {k} cleanly.\n",
        "Compiler pass {i} scheduled {j} fused multiply-add instructions inside loop nest {k}.\n",
    ]
    body_budget = target_len - len(header) - len(question) - sum(len(n) for n in needle_toks)
    assert body_budget > 200, f"target_len={target_len} too small"

    # Build a 4K-token reusable varied block, then tile with distinct indices
    chunk_toks = []
    idx = 0
    while len(chunk_toks) < min(body_budget, 8192):
        s = base_sentences[idx % len(base_sentences)].format(i=idx * 7 + 3, j=(idx * 13) % 997, k=(idx * 29) % 4093)
        chunk_toks.extend(tok.encode(s).ids)
        idx += 1

    # Construct body of exact length `body_budget`
    reps = body_budget // len(chunk_toks)
    rem = body_budget % len(chunk_toks)
    body = chunk_toks * reps + chunk_toks[:rem]

    # Insert 4 needles at 15%, 40%, 65%, 90%
    positions = [int(body_budget * frac) for frac in (0.15, 0.40, 0.65, 0.90)]
    out = list(header)
    prev = 0
    for pos, ntok in zip(positions, needle_toks):
        out.extend(body[prev:pos])
        out.extend(ntok)
        prev = pos
    out.extend(body[prev:])
    out.extend(question)
    assert len(out) == target_len, f"Expected {target_len}, got {len(out)}"
    return out, [v for _, v in needles]


def run_strata(
    tokens: list[int],
    max_new: int,
    max_context: int,
    kv_mode: str,
    kv_resident: int,
    ple_io: str,
    extra_args: list[str],
    extra_env: dict[str, str],
    dump_logits_path: Path | None = None,
    use_draft: bool = False,
) -> dict:
    tok_file = GATES_ROOT / "_tmp_tokens.txt"
    tok_file.parent.mkdir(parents=True, exist_ok=True)
    tok_file.write_text(",".join(str(t) for t in tokens))

    cmd = [
        STRATA_BIN,
        "--pack", PACK_DIR,
        "--native", GGUF_PATH,
        "--ple-gguf", GGUF_PATH,
        "--expert-profile", EXPERT_PROFILE,
        "--expert-cache", "auto",
        "--prefill", "auto",
        "--max-context", str(max_context),
        "--kv", kv_mode,
        "--kv-resident", str(kv_resident),
        "--vram-reserve-mib", "280",
        "--ple-io", ple_io,
        "--ram-keep-gib", "8",
        "--tokens-file", str(tok_file),
        "--max-new", str(max_new),
        "--greedy",
        "--spec", "16" if use_draft else "2",
    ]
    if use_draft:
        cmd.extend([
            "--draft", "dflash2",
            "--draft-model", DFLASH2_PACK,
            "--draft-fallback", "none",
            "--draft-cap", "16",
            "--draft-conf", "0.25",
            "--mtp", MTP_DIR,
            "--mtp-draft-vocab", DRAFT_VOCAB,
        ])
    cmd.extend(extra_args)

    env = os.environ.copy()
    # STRICT GPU 1 ISOLATION
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["LD_LIBRARY_PATH"] = f"{LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    env["STRATA_NO_ACQUIRE"] = "1"
    env["STRATA_EXP_MODE"] = "9"
    env["STRATA_NV_CHUNK"] = "0"
    env["STRATA_BF16_TC"] = "1"
    env["STRATA_EMBED_VRAM"] = "1"
    if dump_logits_path is not None:
        env["STRATA_DUMP_ALL_LOGITS"] = str(dump_logits_path)
    env.update(extra_env)

    t0 = time.perf_counter()
    peak_vram = 0
    out_file = GATES_ROOT / "_tmp_stdout.log"
    err_file = GATES_ROOT / "_tmp_stderr.log"
    with open(out_file, "w") as fout, open(err_file, "w") as ferr:
        proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr, text=True, env=env)
        # Poll GPU 1 VRAM lightly while running
        while proc.poll() is None:
            try:
                st = query_gpu1_vram()
                if st["vram_used_mib"] > peak_vram:
                    peak_vram = st["vram_used_mib"]
            except Exception:
                pass
            time.sleep(0.5)
        proc.wait()
    stdout = out_file.read_text(errors="replace")
    stderr = err_file.read_text(errors="replace")
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print("=== STRATA STDOUT ===\n" + stdout[-2000:], file=sys.stderr)
        print("=== STRATA STDERR ===\n" + stderr[-3000:], file=sys.stderr)
        raise RuntimeError(f"strata exited with code {proc.returncode}")

    # Parse generated token IDs from stdout (`generated                123 456 ...` or `tokens ...`)
    gen_ids = []
    for line in stdout.splitlines():
        m = re.match(r"^(?:generated|produced|tokens)\s+([0-9\s]+)$", line.strip())
        if m:
            gen_ids = [int(x) for x in m.group(1).split()]
    return {
        "stdout": stdout,
        "stderr": stderr,
        "elapsed_s": round(elapsed, 3),
        "peak_vram_mib": peak_vram,
        "generated_ids": gen_ids,
    }


def compute_metrics(ref: np.ndarray, cand: np.ndarray) -> dict:
    assert ref.shape == cand.shape, f"Shape mismatch: {ref.shape} vs {cand.shape}"
    n_steps = ref.shape[0]
    abs_diff = np.abs(ref - cand)
    max_abs = float(abs_diff.max())
    mean_abs = float(abs_diff.mean())
    cos_list = []
    kl_list = []
    top1_matches = 0
    for i in range(n_steps):
        r = ref[i].astype(np.float64)
        c = cand[i].astype(np.float64)
        cos = float(np.dot(r, c) / (np.linalg.norm(r) * np.linalg.norm(c) + 1e-12))
        cos_list.append(cos)
        # Exact FP64 log-softmax for KL(P_ref || P_cand)
        r_lse = np.max(r) + np.log(np.sum(np.exp(r - np.max(r))))
        c_lse = np.max(c) + np.log(np.sum(np.exp(c - np.max(c))))
        log_p = r - r_lse
        log_q = c - c_lse
        p = np.exp(log_p)
        kl = float(np.sum(p * (log_p - log_q)))
        kl_list.append(max(0.0, kl))
        if int(np.argmax(r)) == int(np.argmax(c)):
            top1_matches += 1
    return {
        "n_steps": n_steps,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "min_cosine_sim": min(cos_list),
        "mean_cosine_sim": float(np.mean(cos_list)),
        "max_kl_div": max(kl_list),
        "mean_kl_div": float(np.mean(kl_list)),
        "top1_match": f"{top1_matches}/{n_steps}",
        "top1_exact": top1_matches == n_steps,
    }


def cmd_capture(args):
    tok = load_tokenizer()
    out_dir = GATES_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_args = args.extra_arg or []
    extra_env = {}
    for kv in (args.env or []):
        k, v = kv.split("=", 1)
        extra_env[k] = v

    summary = {"tag": args.tag, "kv": args.kv, "kv_resident": args.kv_resident, "ple_io": args.ple_io}

    if not args.skip_logits:
        print(f"[{args.tag}] Running 512-tok coding+prose + 64-tok logit capture...")
        ids512 = make_coding_prose_512(tok)
        logits_path = out_dir / "logits_512_64.f32"
        res = run_strata(
            ids512,
            max_new=64,
            max_context=args.max_context,
            kv_mode=args.kv,
            kv_resident=args.kv_resident,
            ple_io=args.ple_io,
            extra_args=extra_args,
            extra_env=extra_env,
            dump_logits_path=logits_path,
            use_draft=args.use_draft,
        )
        arr = np.fromfile(logits_path, dtype=np.float32)
        assert arr.size == 64 * VOCAB_SIZE, f"Expected {64 * VOCAB_SIZE} floats, got {arr.size}"
        logits = arr.reshape(64, VOCAB_SIZE)
        greedy_from_logits = [int(np.argmax(logits[i])) for i in range(64)]
        decoded = tok.decode(greedy_from_logits)
        summary["fixture_512_64"] = {
            "elapsed_s": res["elapsed_s"],
            "peak_vram_mib": res["peak_vram_mib"],
            "greedy_tokens": greedy_from_logits,
            "decoded_preview": decoded[:300],
            "logits_file": str(logits_path),
        }
        (out_dir / "fixture_512_64.stdout.txt").write_text(res["stdout"])
        (out_dir / "fixture_512_64.stderr.txt").write_text(res["stderr"])
        print(f"[{args.tag}] Captured 64x{VOCAB_SIZE} FP32 logits in {res['elapsed_s']}s (peak VRAM: {res['peak_vram_mib']} MiB)")
        print(f"[{args.tag}] Preview: {decoded[:160]!r}")

    if args.needles:
        summary["needles"] = {}
        size_map = {"4k": 4096, "32k": 32768, "128k": 131072, "1m": 1048000}
        for label in args.needles.split(","):
            label = label.strip().lower()
            n_len = size_map[label] if label in size_map else int(label)
            ctx = max(args.max_context, n_len + 512)
            print(f"[{args.tag}] Running multi-needle retrieval @ {label} ({n_len} tokens, max_context={ctx})...")
            ntoks, expected = make_multi_needle_tokens(tok, n_len)
            n_logits = out_dir / f"needle_{label}.f32"
            res = run_strata(
                ntoks,
                max_new=64,
                max_context=ctx,
                kv_mode=args.kv,
                kv_resident=args.kv_resident,
                ple_io=args.ple_io,
                extra_args=extra_args,
                extra_env=extra_env,
                dump_logits_path=n_logits,
                use_draft=args.use_draft,
            )
            arr = np.fromfile(n_logits, dtype=np.float32).reshape(-1, VOCAB_SIZE)
            gen = [int(np.argmax(arr[i])) for i in range(arr.shape[0])]
            text = tok.decode(gen)
            hits = {v: (v in text) for v in expected}
            n_hits = sum(hits.values())
            n_logits.unlink(missing_ok=True)
            summary["needles"][label] = {
                "prompt_len": n_len,
                "max_context": ctx,
                "elapsed_s": res["elapsed_s"],
                "peak_vram_mib": res["peak_vram_mib"],
                "score": f"{n_hits}/{len(expected)}",
                "hits": hits,
                "decoded": text[:400],
            }
            print(f"[{args.tag}] Needle @ {label}: {n_hits}/{len(expected)} in {res['elapsed_s']}s (peak VRAM: {res['peak_vram_mib']} MiB)")
            print(f"    output: {text[:220]!r}")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.tag}] Saved summary to {out_dir / 'summary.json'}")


def cmd_compare(args):
    ref_path = GATES_ROOT / args.ref / "logits_512_64.f32"
    cand_path = GATES_ROOT / args.cand / "logits_512_64.f32"
    ref = np.fromfile(ref_path, dtype=np.float32).reshape(-1, VOCAB_SIZE)
    cand = np.fromfile(cand_path, dtype=np.float32).reshape(-1, VOCAB_SIZE)
    m = compute_metrics(ref, cand)
    print(json.dumps({"ref": args.ref, "cand": args.cand, "metrics": m}, indent=2))
    ok = True
    if args.max_abs is not None and m["max_abs_diff"] > args.max_abs:
        print(f"FAIL: max_abs_diff {m['max_abs_diff']:.6e} > {args.max_abs:.6e}", file=sys.stderr)
        ok = False
    if args.min_cos is not None and m["min_cosine_sim"] < args.min_cos:
        print(f"FAIL: min_cosine_sim {m['min_cosine_sim']:.6f} < {args.min_cos:.6f}", file=sys.stderr)
        ok = False
    if args.max_kl is not None and m["max_kl_div"] > args.max_kl:
        print(f"FAIL: max_kl_div {m['max_kl_div']:.6e} > {args.max_kl:.6e}", file=sys.stderr)
        ok = False
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture")
    c.add_argument("--tag", required=True)
    c.add_argument("--kv", default="int8")
    c.add_argument("--kv-resident", type=int, default=65536)
    c.add_argument("--max-context", type=int, default=65536)
    c.add_argument("--ple-io", default="mmap")
    c.add_argument("--needles", default="4k")
    c.add_argument("--use-draft", action="store_true")
    c.add_argument("--skip-logits", action="store_true")
    c.add_argument("--extra-arg", action="append")
    c.add_argument("--env", action="append")
    c.set_defaults(func=cmd_capture)

    cmp_p = sub.add_parser("compare")
    cmp_p.add_argument("ref")
    cmp_p.add_argument("cand")
    cmp_p.add_argument("--max-abs", type=float)
    cmp_p.add_argument("--min-cos", type=float)
    cmp_p.add_argument("--max-kl", type=float)
    cmp_p.set_defaults(func=cmd_compare)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
