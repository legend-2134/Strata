# Strata Qwen4-35B-A3B Apex

**`376.6 tok/s` reasoning · `341.7 tok/s` live HTTP code · `206–223 tok/s` at 1,048,576 (1M) context on a single 24 GB RTX 3090 (238–250W stock cap).**

All `10,240` routed MoE experts stay 100% resident in GDDR6X (`21.84 GiB` VRAM used, `1.76+ GiB` free post-graph), with **`0 / 512` greedy token drift** vs. `T=1` decode and **zero 2-bit quantization** (`IQ3_M` backbone + `Q6_K` full `248,320`-vocab head + `Q8_0` DFlash2 Apex drafter).

---

## Verified Benchmark Scoreboard

Measured on a **single stock RTX 3090 24 GB (`238–250W`, stock clocks)** · Ryzen 5 5600X · DDR4 · PCIe Gen4 x16 · `Qwen4-35B-A3B-Heretic-IQ3_M` · `qwen4-35b-a3b-dflash2-apex.q8_0.pack` · `STRATA_SM86_PHASE2=1` · `STRATA_TREE_SPEC=auto` · `Q4_0` KV (`--kv-resident 894784` / `auto`) · `--ple-io ram` · Layer-23 pruning gate OFF.

| Workload | Context | Mode | Steady / HTTP Speed | Acceptance / Quality | Post-Graph Free VRAM |
|---|---:|---|---:|---|---:|
| **Math (`<think>`)** | 4K | `W=8` / `auto-EMA` | **`376.56`** / `369.44 tok/s` | `4.61` / `4.45 tok/rd` | `6,848 MiB` |
| **Code (Python LRU)** | 4K | `W=8` / `auto-EMA` | **`322.55`** / `320.09 tok/s` | `4.00` / `3.82 tok/rd` | `6,848 MiB` |
| **Live HTTP Code (`:8090`)** | 1M armed | `auto-EMA` (`128` tok) | **`341.7 tok/s`** (HTTP wall) | `finish=stop`, `<think>` + code | `1,764 MiB` |
| **Raw Target Baseline** | 4K | `T=1` (no draft) | `152.96 tok/s` | `1.00 tok/rd` (`6.53 ms/tok`) | `6,848 MiB` |
| **Prose (`W=1` skip active)** | 4K | `auto-EMA` | `178.33 tok/s` | `W=1` skips DF2 (`6.26 ms/rd`) | `6,848 MiB` |
| **1M Multi-Needle Recall** | **1,000,000** | `auto-EMA` / `W=8` | **`223.29`** / `219.16 tok/s` | **`4 / 4` exact hits** (`2.94` / `3.24 tok/rd`) | `1,866 MiB` |
| **1M Code (Python LRU)** | **999,483** | `auto-EMA` / `W=8` | **`206.03`** / `197.35 tok/s` | `2.81` / `2.96 tok/rd` (Window-Rel RoPE) | `1,916 MiB` |
| **1M Raw Target Baseline** | **1,000,000** | `T=1` (no draft) | `124.09 tok/s` | `1.00 tok/rd` | `1,860 MiB` |
| **1M Warm NVMe Prefix Restore** | **1,000,000** | 16K GDN/QSA ckpts | **`14.42 s`** (`78,183 tok/s`) | 61/61 cached blocks bit-exact | `1,866 MiB` |
| **8x128K Concurrent Batch** | 8 x 128K | `--batch 8` (`Plain M=8`) | **`599.0 tok/s`** GPU (`459.2` HTTP) | `11.84 ms/win` | `2,819 MiB` |
| **8x128K Batched Apex DF2** | 8 x 128K | `--batch 8` (`kVerifyMaxT=32`) | **`532.0 tok/s`** GPU (`405.8` HTTP) | `2.48 tok/slot/rd` (`147.9%`, 0 deferred) | `1,869 MiB` |
| **Greedy Parity (`P2_UNIFIED_TC=1`)** | 4K | `W=8` & `auto-EMA` vs `T=1` | **`0 / 512` drift** | `0/256` Code + `0/256` Prose bit-exact | — |

---

## 3-Command Quickstart

### 1. Get the Multi-Arch Binary (`sm_86` · `sm_89` · `sm_120`)

Download the prebuilt Linux x86_64 release tarball (supports RTX 3090, RTX 4090, and RTX 5090 in a single fatbinary):

```bash
tar -xzf strata-qwen4-apex-linux-x86_64.tar.gz
cd strata-qwen4-apex-linux-x86_64
```

Or build from source in 3 lines (requires CUDA Toolkit >= 12.8; CUDA 13.0+ for native `sm_120` Blackwell SASS):

```bash
cmake -S engine -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DSTRATA_WINDOW_MAX_T=32 \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build build-release --target strata -j "$(nproc)"
```

### 2. Download the Model Weights & Apex Drafter

```bash
export MODEL_DIR="./models/qwen4-35b-a3b-iq3m"
export DFLASH2_PACK="./models/qwen4-35b-a3b-dflash2-apex.q8_0.pack"

# Target Qwen4-35B-A3B IQ3_M GGUF + Strata pack (replace <HF_ORG> with your chosen GGUF repo)
hf download <HF_ORG>/Qwen4-35B-A3B-Heretic-IQ3_M-GGUF --local-dir "$MODEL_DIR"

# Distilled Apex Q8_0 DFlash2 drafter (401 MiB, full 248K shared head)
hf download ginger-of-east/Qwen4-35B-A3B-Heretic-DFlash2-Apex-Q8_0 \
  qwen4-35b-a3b-dflash2-apex.q8_0.pack --local-dir "$(dirname "$DFLASH2_PACK")"
```

### 3. Launch at 1M Context & Test

```bash
PACK_DIR="$MODEL_DIR/pack" \
GGUF_PATH="$MODEL_DIR/Qwen4-35B-A3B-Heretic-IQ3_M.gguf" \
DFLASH2_PATH="$DFLASH2_PACK" \
./bin/run-apex-1m.sh
```

Query the live OpenAI-compatible server on `http://127.0.0.1:8090`:

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-heretic",
    "messages": [{"role": "user", "content": "Write a C++20 lock-free SPSC ring buffer."}],
    "max_tokens": 512,
    "temperature": 0.0
  }'
```

> **Stock (Un-Abliterated) `Qwen4-35B-A3B` Users:** You can convert upstream BF16 `RadixArk/Qwen4-35B-A3B-Dflash2` into an Apex-format `.q8_0.pack` (full 248,320 shared head, 0 MiB duplicate LM head) in under 60 seconds:
> ```bash
> hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./radixark-dflash2
> python3 tools/distill_dflash2/pack_dflash2.py \
>   --from-hf-dir ./radixark-dflash2 \
>   --out ./qwen4-35b-a3b-dflash2-stock.q8_0.pack
> ```

---

## Hardware Requirements

| Component | Minimum (24 GB Tier) | Recommended (32 GB+ Tier) |
|---|---|---|
| **GPU** | NVIDIA Ampere (`sm_86`: RTX 3090 / 3090 Ti / A5000) or Ada (`sm_89`: RTX 4090 / L40S), **>= 24 GB VRAM** | NVIDIA Blackwell (`sm_120`: RTX 5090 32 GB) or RTX A6000 / L40S (48 GB) |
| **1M KV Placement (`--kv-resident auto`)** | `~894,784` Q4_0 cells hot in VRAM + `1.25 GiB` cold spillover in pinned RAM (`~1.85 GiB` VRAM headroom) | Full `1,048,576` tokens **100% VRAM-resident** (zero cold spillover) |
| **System RAM** | **32 GB** (`~13.5 GiB` host footprint at 1M: `10.73 GiB` pinned Layer-2 Engram + `1.25 GiB` cold KV + runtime) | **64 GB** (multi-session RAM conversation parking & `--batch 8`) |
| **OS** | Linux x86_64 or Windows **WSL2** (CUDA driver >= 560; optional `sudo sysctl -w vm.nr_hugepages=5600` for lowest-latency Engram pinning) | Linux x86_64 with NVMe SSD for 16K prefix checkpoints |

Ready-made configs are shipped in `configs/strata-apex-24gb-1m.json` and `configs/strata-apex-32gb-1m.json`.

---

## How It Works — The 5 Architectural Unlocks

1. **Bypassing GeForce Ampere's 2x `HMMA.F32` Throttle (`IMMA.16832.S8` + Zero-Padding SoA):**
   GeForce `sm_86` (RTX 3090) caps `HMMA.16816.F32` at half rate, whereas `IMMA.16832.S8` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) runs at full tensor throughput. All `IQ3_S` dense & routed MoE projections are repacked into a 5-plane Warp-Line SoA (`+0.0 MiB` padding) and `Q4_K` layers into Marlin SoA, paired with dynamic `Q8_1` activation quantization and a 4-CTA/SM zero-spill `Q6_K` LM head running at **`819–866 GB/s`** (`0.509 ms` for all `248,320` logits).
2. **4-Tier 1M Context Memory Engine:**
   - **Tier 1 (GDDR6X):** `894K`–`1M` tokens of Hadamard-rotated 4-bit `UE5M3` QSA KV + `325 MiB` `FP8` Indexer (`530 GB/s`, `80.1 us/layer`) + `32 KiB` SMEM 262K-bit block-union gather.
   - **Tier 2 (Pinned DDR4 Zero-Copy):** `10.73 GiB` Layer-2 (`blk.1`) Engram table loaded into `MADV_HUGEPAGE` RAM and mapped via `cudaHostRegister(Portable | Mapped)` for `4.1 us` single-kernel GPU gather over PCIe Gen4 x16.
   - **Tier 3 (Cold Pinned RAM):** Automatic `--kv-resident auto` cold KV tail with `/proc/meminfo` `MemAvailable` swap protection.
   - **Tier 4 (NVMe 16K Checkpoints):** Content-addressed 16K-token GDN FP32 + QSA/PLE checkpoints with automatic 16 GiB LRU & 25 GiB free-space guards (`14.42 s` warm 1M restore).
3. **Full `248,320`-Vocab Shared Head + 1-CTA `16x16` Viterbi Tree (`0 MiB` Extra Head VRAM):**
   Instead of clipping `DFlash2` to a `40K` English sub-vocabulary, `DFlash2` binds directly to the target model's repacked `Q6_K` `output.weight` and `token_embd.weight`, compresses its bilinear `CandidateSelector` codebooks to `Q8_0`, and builds optimal `W <= 8` speculation trees in a single CTA (`select_tree_kernel`) inside static CUDA Graphs (`auto-EMA {W1, W4, W8}` with full DFlash2 bypass on `W=1` stretches).
4. **Window-Relative `[0..2055]` `DFlash2` RoPE + `f64` QSA Modulo:**
   At `pos = 1,000,000`, `float32` / hardware `RRO.SINCOS` loses `0.0625 rad/ULP` and pushes a 2K-window drafter out of distribution. `DFlash2` stores un-rotated `BF16` K in its `2,064`-slot ring buffer and applies precomputed `f64`-exact FP16 window-relative angles `[0..2055]` on-the-fly during attention, while QSA and the Indexer perform `double` `fmod(pos * inv_freq, 2*pi)` range reduction — lifting 1M decode to **`206–223 tok/s`**.
5. **Clean `BF16 -> Q8_0` TVP Distillation (`arXiv:2611.00588`):**
   Three alternating on-policy cycles (`1.60M` target tokens across Math `<think>`, Code/JSON/Tool-use, Tech, and Prose) initialized from clean BF16 `RadixArk/Qwen4-35B-A3B-Dflash2`, annealing KL -> Total Variation Distance (`0.20 -> 0.50 -> 0.75`) with co-trained Viterbi `CandidateSelector` and exact `Q8_0` STE QAT, lifting held-out `W=8` acceptance from `2.53 -> 3.89 tok/rd` (`d1`: `52.3% -> 74.4%`).

---

## License & Credits

- **Engine & Fork Code:** MIT License ([LICENSE](LICENSE)) — built on upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT) and vendored `ggml` (MIT).
- **Base Target Model:** `Qwen/Qwen4-35B-A3B` by Alibaba Qwen (Apache-2.0).
- **Upstream Draft Architecture & Base Weights:** `RadixArk/Qwen4-35B-A3B-Dflash2` (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream license metadata).
