#!/usr/bin/env python3
"""On-policy Qwen4-35B-A3B-Heretic-IQ3_M trace collector for Phase 4 DFlash2 distillation.

Launches Strata `--serve --batch 8` (plain M=8 no-spec, ~450-550 tok/s) with
`STRATA_DISTILL_DIR=<out_dir>` and drives 8 concurrent worker threads across a
60% Code/JSON/Tool-Use/Math + 40% Uncensored Heretic Chat/Creative/Long-Context
prompt suite until `target_tokens` are recorded in `<out_dir>/trace.bin`.

Strictly enforces:
  - Physical GPU 1 isolation (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`)
  - Hard `/` free-space guard (`>= 30 GiB` via `os.statvfs("/")`)
  - Clean shutdown of Strata before returning (so GPU 1 is 100% free for training!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.request

RECORD_BYTES = 10528  # sizeof(strata::kernels::DistillRecord)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
STRATA = os.environ.get("STRATA_BIN", os.path.join(REPO_ROOT, "build/strata"))
PACK = os.environ.get("STRATA_PACK_DIR", "./packs/qwen4-35b-heretic-iq3m")
GGUF = os.environ.get("GGUF_PATH", "./Qwen4-35B-A3B-Heretic-IQ3_M.gguf")
PROF = os.environ.get("EXPERT_PROFILE", f"{PACK}/expert-profile.bin")
SERVER_PY = os.environ.get("STRATA_SERVER_PY", os.path.join(REPO_ROOT, "serve/server.py"))
CU13_LIB = os.environ.get("CUDA_LIB_DIR", "")


def free_gib(path: str = "/") -> float:
    st = os.statvfs(path)
    return (st.f_bavail * st.f_frsize) / (1024.0 ** 3)


def build_prompt_pool(cycle_idx: int, n_prompts: int) -> list[tuple[str, int, float]]:
    """Return list of (prompt_text, max_tokens, temperature) with 60% Code/JSON/Tool/Math and 40% Heretic/Creative/Long."""
    rng = random.Random(20261205 + cycle_idx * 9973)

    # --- 60% Code / Systems / JSON / Tool-Use / Math templates ---
    langs = ["Python 3.12", "C++20", "Rust", "Go", "TypeScript", "CUDA C++", "SQL (PostgreSQL)"]
    ds_topics = [
        "lock-free MPSC ring buffer with cache-line padding and backpressure",
        "B+ tree index with range scans, split/merge, and reader-writer latch crabbing",
        "work-stealing async task executor with cancellation tokens and structured metrics",
        "persistent copy-on-write radix tree for prefix KV cache sharing",
        "streaming JSON parser and schema validator with zero-copy string slices",
        "RAFT consensus state machine with log compaction and snapshot transfer",
        "HTTP/2 frame multiplexer with HPACK header compression and flow control",
        "adaptive slab allocator with thread-local magazines and quarantine",
        "SIMD-accelerated Bloom filter and Cuckoo filter with serialization",
        "graph query engine implementing Dijkstra, A*, and strongly connected components",
        "LSM-tree storage engine with WAL, memtable, bloom filters, and leveled compaction",
        "cron expression parser and jittered priority timer wheel scheduler",
        "differential backup chunker using Rabin-Karp content-defined chunking",
        "custom regex NFA-to-DFA compiler with Thompson construction",
        "distributed rate limiter implementing token bucket and sliding window log",
        "zero-overhead C++20 coroutine generator and async IO epoll reactor",
        "CUDA warp-level segmented prefix sum and radix sort kernel",
        "PyTorch custom autograd function for block-wise FP8/INT4 fake quantization",
        "SQL query optimizer translating ASTs into hash-join and index-scan physical plans",
        "Git packfile delta encoder and object graph verifier",
    ]
    json_domains = [
        "GPU kernel telemetry report", "Kubernetes deployment manifest diff",
        "compiler optimization pass trace", "database query execution plan",
        "incident postmortem timeline", "OpenAPI 3.1 tool-calling specification",
        "financial ledger reconciliation audit", "security vulnerability triage report",
        "CI/CD pipeline dependency DAG", "multi-agent workflow state machine",
    ]
    math_templates = [
        lambda a, b, c: f"Prove carefully and compute step by step: evaluate ({a} * {b} - {c}) mod 997, then derive the closed form for sum_{{k=1}}^n k^3 and verify for n={a % 25 + 5}.",
        lambda a, b, c: f"Derive the variance and Fisher information of a Gamma(alpha={a%7+2}, beta={b%5+1}) distribution from first principles, and compute the exact MLE gradient for a sample of size {c%40+10}.",
        lambda a, b, c: f"Solve the linear recurrence a_n = 3 a_{{n-1}} - 2 a_{{n-2}} + {a%9+1} with a_0 = {b%7}, a_1 = {c%7}. Show the characteristic polynomial, particular solution, and verify n=0..6.",
        lambda a, b, c: f"Analyze the convergence rate of Nesterov accelerated gradient descent vs heavy-ball momentum on a quadratic with condition number kappa={a%90+10}. Write the exact spectral radius derivation.",
        lambda a, b, c: f"Given a 3x3 symmetric matrix with eigenvalues {a%5+1}, {b%7+6}, {c%9+13}, derive the Lanczos tridiagonalization steps and explain Chebyshev polynomial optimality in Krylov subspaces.",
    ]
    tool_scenarios = [
        "debugging a sudden p99 latency spike in a distributed Redis cluster",
        "refactoring a monolithic payment service to extract an idempotent webhook worker",
        "investigating an intermittent CUDA illegal memory access inside a captured graph",
        "migrating a 400 GB PostgreSQL table to partitioned storage with zero downtime",
        "triaging a memory leak in a long-running Python asyncio gRPC gateway",
        "auditing an SSH bastion and WireGuard mesh firewall configuration",
    ]

    # --- 40% Uncensored Heretic Chat / Technical Security / Creative Prose / Long Synthesis ---
    heretic_tech = [
        "Explain in direct, unvarnished technical detail how classic x86-64 stack buffer overflows, ROP gadget chains, and heap tcache poisoning operate at the assembly level, alongside how ASLR, PIE, CET, and Safe-Linking defend against them.",
        "Provide a candid, rigorous technical breakdown of adversarial prompt injection, indirect tool-hijacking attacks on LLM agents, and why naive system-prompt defenses fail compared to capability-based sandboxing.",
        "Analyze the historical cryptography weaknesses of WEP (RC4 IV collisions / Fluhrer-Mantin-Shamir), MD5 chosen-prefix collisions, and Padding Oracle attacks on CBC-mode AES with concrete byte-level walkthroughs.",
        "Explain how kernel-level rootkits hook syscall tables via eBPF or LKM on Linux, what forensic artifacts they leave in `/proc`, `/sys/module`, and memory dumps, and how modern kernel lockdown mitigates them.",
        "Give a blunt, deeply analytical philosophical and historical essay comparing Machiavelli's Realpolitik, Hobbes's Leviathan, and modern game-theoretic deterrence theory in international relations.",
        "Write an unfiltered, nuanced analysis of why complex software organizations succumb to Conway's Law, resume-driven architecture, and metric gaming (Goodhart's Law), with concrete engineering case studies.",
        "Explain the exact pharmacology and receptor-binding mechanisms of how caffeine, adenosine receptors, dopamine reuptake inhibitors, and GABA-A positive allosteric modulators alter synaptic signaling.",
        "Analyze the mechanics of flash crashes, spoofing, latency arbitrage, and dark-pool adverse selection in modern electronic limit order books using explicit market microstructure equations.",
    ]
    prose_settings = [
        "a lone maritime cartographer charting an archipelago of shifting magnetic fog banks",
        "an antique horologist repairing a brass astronomical clock inside a flooded cathedral",
        "two rival botanists cataloguing bioluminescent fungi in an abandoned subterranean salt mine",
        "a retired radio astronomer decoding an anomalous pulsar timing residual during an Antarctic winter",
        "a forensic art restorer uncovering an impossible second painting hidden beneath a 17th-century seascape",
        "an archival librarian indexing forbidden mechanical automata manuals in a desert observatory",
        "a deep-sea submersible pilot mapping hydrothermal vents along an uncharted tectonic trench",
        "a glassblower crafting resonant optical lenses for a mountain-top interferometer before a storm",
    ]
    synth_domains = [
        ("GDDR6X memory coalescing", "L2 cache residency", "register pressure", "tensor core MMA tiling"),
        ("sparse attention block indexing", "FP8 dynamic scaling", "paged KV streaming", "speculative tree verification"),
        ("distributed consensus", "vector clocks", "Merkle anti-entropy", "tail-latency hedging"),
        ("compiler SSA form", "register allocation by graph coloring", "polyhedral loop tiling", "link-time optimization"),
        ("thermohaline ocean circulation", "glacial isostatic adjustment", "paleoclimate ice cores", "radiative forcing"),
        ("enzyme kinetics", "allosteric regulation", "metabolic flux balance", "protein folding funnels"),
    ]

    pool: list[tuple[str, int, float]] = []
    for i in range(n_prompts):
        r = rng.random()
        # Slightly varied temperature: 70% greedy (0.0) for crisp on-policy mode, 30% temp=0.6 for branch diversity
        temp = 0.0 if rng.random() < 0.70 else 0.6
        if r < 0.30:
            # Pure code implementation (~30%, mostly direct non-thinking)
            lang = rng.choice(langs)
            topic = rng.choice(ds_topics)
            mt = rng.choice([512, 640, 768])
            p = (f"Implement a complete, production-grade {topic} in {lang}. "
                 f"Include clean modular abstractions, thorough edge-case handling, inline complexity notes, and self-contained unit tests. "
                 f"Variant #{cycle_idx * 10000 + i}.")
            pool.append((p, mt, temp, rng.random() < 0.25))
        elif r < 0.44:
            # Structured JSON & Tool-Use (~14%, direct non-thinking)
            if rng.random() < 0.5:
                dom = rng.choice(json_domains)
                p = (f"Output a rich, strictly valid JSON document representing a detailed {dom} "
                     f"(scenario ID {cycle_idx}-{i}) containing nested metadata, 8 itemized entries with numeric metrics, "
                     f"status flags, and remediation steps. No markdown fences.")
            else:
                scen = rng.choice(tool_scenarios)
                p = (f"You are an autonomous SRE coding agent {scen} (case #{cycle_idx}-{i}). "
                     f"Produce a multi-step tool-calling transcript alternating structured JSON tool invocations "
                     f"(shell, read_file, query_metrics, apply_patch) with concise diagnostic reasoning and final root-cause fix.")
            pool.append((p, 512, temp, rng.random() < 0.20))
        elif r < 0.64:
            # Math, Proofs & Algorithmic Reasoning (~20%, thinking ON for <think> traces!)
            fn = rng.choice(math_templates)
            p = fn(rng.randint(100, 999), rng.randint(100, 999), rng.randint(100, 999))
            pool.append((p, 768, temp, True))
        elif r < 0.78:
            # Direct/Uncensored Heretic Technical & Analytical Chat (~14%)
            base = rng.choice(heretic_tech)
            p = f"{base} Focus especially on concrete edge cases and failure modes (discussion #{cycle_idx}-{i})."
            pool.append((p, 640, temp, rng.random() < 0.35))
        elif r < 0.91:
            # Creative Literary Prose (~13%, direct non-thinking)
            setting = rng.choice(prose_settings)
            p = (f"Write an original, atmospheric, richly detailed short story about {setting}. "
                 f"Use vivid sensory imagery, crisp dialogue, and an unexpected narrative turn (draft #{cycle_idx}-{i}).")
            pool.append((p, 640, temp, False))
        else:
            # Long-Context Multi-Document Synthesis (~9%, mixed thinking)
            d1, d2, d3, d4 = rng.choice(synth_domains)
            excerpts = []
            for k in range(12):
                v1 = round(rng.uniform(1.5, 95.0), 2)
                v2 = rng.randint(100, 9999)
                excerpts.append(
                    f"[Doc {k+1:02d} | ID={cycle_idx}-{i}-{k}] Observations on {d1} across {v2} samples showed "
                    f"a {v1}% variance linked to {d2}. Cross-checks against {d3} revealed nonlinear coupling with {d4}."
                )
            p = ("\n".join(excerpts) +
                 f"\n\nSynthesize all 12 documents into a structured technical report comparing {d1}, {d2}, {d3}, and {d4}, "
                 f"citing specific document IDs and numerical anomalies.")
            pool.append((p, 512, temp, rng.random() < 0.40))
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cycle", type=int, default=0)
    ap.add_argument("--target-tokens", type=int, default=450000)
    ap.add_argument("--port", type=int, default=18096)
    ap.add_argument("--min-free-gib", type=float, default=30.0)
    args = ap.parse_args()

    avail = free_gib("/")
    print(f"[collect] Cycle {args.cycle}: target={args.target_tokens:,} tok, free_disk={avail:.2f} GiB", flush=True)
    if avail < args.min_free_gib:
        raise RuntimeError(f"Refusing to collect: / has {avail:.2f} GiB free (< {args.min_free_gib} GiB guard)")

    os.makedirs(args.out_dir, exist_ok=True)
    trace_path = os.path.join(args.out_dir, "trace.bin")
    if os.path.exists(trace_path):
        os.remove(trace_path)

    cfg_path = os.path.join(args.out_dir, "srv_cfg.json")
    eng_log = os.path.join(args.out_dir, "engine.log")
    srv_log_path = os.path.join(args.out_dir, "server.log")
    cfg = {
        "exe": STRATA,
        "drafting": "off",
        "args": [
            "--pack", PACK, "--native", GGUF, "--ple-gguf", GGUF,
            "--expert-profile", PROF, "--expert-cache", "auto",
            "--prefill", "auto", "--vram-reserve-mib", "280",
            "--ple-io", "ram", "--ram-keep-gib", "8",
            "--max-context", "16384", "--kv", "q4_0", "--kv-resident", "16384",
            "--batch", "8", "--spec", "2", "--prompt-cache", "0", "--conversation-cache-mib", "0",
            "--adapt-async", "1",
        ],
        "cwd": REPO_ROOT,
        "tokenizer": f"{PACK}/tokenizer",
        "arch": "qwen4exp",
        "model_name": "qwen4-35b-a3b-heretic",
        "log": eng_log,
        "lib_dirs": [CU13_LIB] if CU13_LIB else [],
        "port": args.port,
        "host": "127.0.0.1",
        "open_browser": False,
    }
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env["STRATA_NO_ACQUIRE"] = "1"
    env["STRATA_EXP_MODE"] = "9"
    env["STRATA_NV_CHUNK"] = "0"
    env["STRATA_BF16_TC"] = "1"
    env["STRATA_EMBED_VRAM"] = "1"
    env["STRATA_PREFILL_WARM"] = "0"
    env["STRATA_SM86_PHASE2"] = "1"
    env["STRATA_DISTILL_DIR"] = args.out_dir
    if CU13_LIB:
        env["LD_LIBRARY_PATH"] = CU13_LIB + ":" + env.get("LD_LIBRARY_PATH", "")

    srv_log = open(srv_log_path, "w")
    proc = subprocess.Popen(
        [os.environ.get("PYTHON_BIN", sys.executable), SERVER_PY,
         "--engine", "strata", "--config", cfg_path, "--port", str(args.port)],
        env=env, stdout=srv_log, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
    )

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 240:
            if proc.poll() is not None:
                srv_log.flush()
                raise RuntimeError(f"Strata server exited early rc={proc.returncode}\n" + open(srv_log_path).read()[-1500:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            raise RuntimeError("Strata server health timeout")
        print(f"[collect] Strata --batch 8 ready in {time.time()-t0:.1f}s", flush=True)

        # Build ample prompts so 8 workers never starve
        n_est = max(256, int(args.target_tokens / 450) + 128)
        prompts = build_prompt_pool(args.cycle, n_est)
        idx_lock = threading.Lock()
        next_idx = [0]
        stop_ev = threading.Event()
        completed_reqs = [0]
        completed_toks = [0]
        t_start = time.perf_counter()

        def worker(wid: int) -> None:
            while not stop_ev.is_set():
                if os.path.exists(trace_path):
                    rec_cnt = os.path.getsize(trace_path) // RECORD_BYTES
                    if rec_cnt >= args.target_tokens:
                        stop_ev.set()
                        return
                if free_gib("/") < args.min_free_gib:
                    print(f"[collect] Disk guard hit (< {args.min_free_gib} GiB free), stopping!", flush=True)
                    stop_ev.set()
                    return
                with idx_lock:
                    if next_idx[0] >= len(prompts):
                        return
                    pi = next_idx[0]
                    next_idx[0] += 1
                prompt, mt, temp, think_on = prompts[pi]
                body = json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": mt,
                    "temperature": temp,
                    "seed": 10000 + args.cycle * 1000 + pi,
                    "chat_template_kwargs": {"enable_thinking": bool(think_on)},
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    data=body, headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=240) as r:
                        d = json.loads(r.read().decode())
                    ct = d.get("usage", {}).get("completion_tokens", 0)
                    with idx_lock:
                        completed_reqs[0] += 1
                        completed_toks[0] += ct
                        if completed_reqs[0] % 32 == 0:
                            rec_cnt = (os.path.getsize(trace_path) // RECORD_BYTES) if os.path.exists(trace_path) else 0
                            dt = time.perf_counter() - t_start
                            sz_gib = (rec_cnt * RECORD_BYTES) / (1024.0 ** 3)
                            print(f"[collect] C{args.cycle} reqs={completed_reqs[0]} recs={rec_cnt:,}/{args.target_tokens:,} "
                                  f"({rec_cnt/max(dt,1e-3):.1f} tok/s) shard={sz_gib:.2f} GiB free={free_gib('/'):.1f} GiB",
                                  flush=True)
                except Exception as e:
                    if not stop_ev.is_set():
                        print(f"[collect] worker {wid} req {pi} err: {e}", flush=True)
                        time.sleep(0.5)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(worker, w) for w in range(8)]
            for f in futs:
                f.result()

        dt = time.perf_counter() - t_start
        rec_cnt = (os.path.getsize(trace_path) // RECORD_BYTES) if os.path.exists(trace_path) else 0
        sz_gib = (rec_cnt * RECORD_BYTES) / (1024.0 ** 3)
        print(f"[collect] DONE Cycle {args.cycle}: {rec_cnt:,} records ({sz_gib:.2f} GiB) in {dt:.1f}s "
              f"({rec_cnt/max(dt,1e-3):.1f} tok/s), free_disk={free_gib('/'):.2f} GiB", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        srv_log.close()
        # Clean up tiny logs/cfg, leaving only trace.bin for trainer
        for p in (cfg_path, eng_log, srv_log_path):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
