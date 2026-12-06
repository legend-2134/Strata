#!/usr/bin/env bash
# Reproducible multi-arch Linux x86_64 release builder & packager for Strata Qwen4-35B-A3B Apex.
# Builds out-of-tree in build-release/ (never modifies an existing build/ directory).
#
# Optional environment overrides:
#   CMAKE_BIN         Path to cmake executable (default: cmake on PATH)
#   NVCC_BIN          Path to nvcc executable (default: nvcc on PATH)
#   CUDA_ARCHS        Override CMake CUDA architectures (default: auto 86;89;120 on CUDA >= 12.8)
#   JOBS              Parallel build jobs (default: nproc)
#   DFLASH2_PACK_PATH Optional path to qwen4-35b-a3b-dflash2-apex.q8_0.pack for SHA256SUMS

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build-release"
DIST_ROOT="$REPO_ROOT/dist"
PKG_NAME="strata-qwen4-apex-linux-x86_64"
PKG_DIR="$DIST_ROOT/$PKG_NAME"
TARBALL="$DIST_ROOT/${PKG_NAME}.tar.gz"

CMAKE_BIN="${CMAKE_BIN:-$(command -v cmake || true)}"
NVCC_BIN="${NVCC_BIN:-$(command -v nvcc || true)}"
JOBS="${JOBS:-$(nproc)}"

if [[ -z "$CMAKE_BIN" || ! -x "$CMAKE_BIN" ]]; then
    echo "ERROR: cmake not found (set CMAKE_BIN or add cmake to PATH)" >&2
    exit 1
fi
if [[ -z "$NVCC_BIN" || ! -x "$NVCC_BIN" ]]; then
    echo "ERROR: nvcc not found (set NVCC_BIN or add nvcc to PATH)" >&2
    exit 1
fi

NVCC_VER="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)"
NVCC_MAJ="${NVCC_VER%%.*}"
NVCC_MIN="${NVCC_VER#*.}"
echo "[package] Found cmake=$CMAKE_BIN, nvcc=$NVCC_BIN (CUDA $NVCC_VER)"

if [[ -z "${CUDA_ARCHS:-}" ]]; then
    if (( NVCC_MAJ > 12 || (NVCC_MAJ == 12 && NVCC_MIN >= 8) )); then
        CUDA_ARCHS="86;89;120"
    else
        CUDA_ARCHS="86-real;89-real;89-virtual"
    fi
fi
echo "[package] Target CUDA architectures: $CUDA_ARCHS"

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-G Ninja)
fi

echo "[package] Configuring out-of-tree Release build in $BUILD_DIR ..."
"$CMAKE_BIN" -S "$REPO_ROOT/engine" -B "$BUILD_DIR" "${GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_PORTABLE=ON \
    -DSTRATA_WINDOW_MAX_T=32

echo "[package] Building strata (-j $JOBS) ..."
"$CMAKE_BIN" --build "$BUILD_DIR" --target strata -j "$JOBS"

BIN_SRC="$BUILD_DIR/strata"
if [[ ! -x "$BIN_SRC" ]]; then
    echo "ERROR: Expected binary not found at $BIN_SRC" >&2
    exit 1
fi

echo "[package] Assembling $PKG_DIR ..."
rm -rf "$PKG_DIR"
mkdir -p "$PKG_DIR/bin" "$PKG_DIR/configs" "$PKG_DIR/tools/distill_dflash2"

cp -f "$BIN_SRC" "$PKG_DIR/bin/strata"
if command -v strip >/dev/null 2>&1; then
    strip --strip-unneeded "$PKG_DIR/bin/strata" || true
fi
chmod 0755 "$PKG_DIR/bin/strata"

echo "[package] Verifying dynamic library dependencies (ldd):"
ldd "$PKG_DIR/bin/strata" || true

# Verify CUDA fatbinary contains target architectures
CUOBJDUMP="$(dirname "$NVCC_BIN")/cuobjdump"
if [[ -x "$CUOBJDUMP" ]]; then
    echo "[package] Verifying CUDA fatbinary architectures:"
    "$CUOBJDUMP" --list-elf "$PKG_DIR/bin/strata" 2>/dev/null | sed -n 's/.*\.sm_\([0-9a-z]\+\)\..*/sm_\1/p' | sort -u | tr '\n' ' '
    echo ""
fi

# 1. Turnkey 1M launcher script (zero hardcoded local paths)
cat > "$PKG_DIR/bin/run-apex-1m.sh" << 'EOF'
#!/usr/bin/env bash
# Turnkey 1M-context launcher for Strata Qwen4-35B-A3B Apex.
#
# Usage:
#   MODEL_DIR=/path/to/model \
#   DFLASH2_PATH=/path/to/qwen4-35b-a3b-dflash2-apex.q8_0.pack \
#   ./bin/run-apex-1m.sh
#
# Or pass explicit paths via environment variables:
#   PACK_DIR, GGUF_PATH, EXPERT_PROFILE, DFLASH2_PATH, PORT, HOST, KV_RESIDENT, GPU_ID

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_BIN="${STRATA_BIN:-$SCRIPT_DIR/strata}"

MODEL_DIR="${MODEL_DIR:-./models/qwen4-35b-a3b-iq3m}"
PACK_DIR="${PACK_DIR:-$MODEL_DIR/pack}"
GGUF_PATH="${GGUF_PATH:-$MODEL_DIR/Qwen4-35B-A3B-Heretic-IQ3_M.gguf}"
EXPERT_PROFILE="${EXPERT_PROFILE:-$PACK_DIR/expert-profile.bin}"
DFLASH2_PATH="${DFLASH2_PATH:-${DFLASH2_PACK:-$MODEL_DIR/qwen4-35b-a3b-dflash2-apex.q8_0.pack}}"
PORT="${PORT:-8090}"
HOST="${HOST:-127.0.0.1}"
KV_RESIDENT="${KV_RESIDENT:-auto}"

if [[ ! -x "$STRATA_BIN" ]]; then
    echo "ERROR: strata binary not found at $STRATA_BIN" >&2
    exit 1
fi
if [[ ! -f "$GGUF_PATH" ]]; then
    echo "ERROR: GGUF model not found at $GGUF_PATH (set GGUF_PATH or MODEL_DIR)" >&2
    exit 1
fi
if [[ ! -f "$DFLASH2_PATH" ]]; then
    echo "ERROR: DFlash2 pack not found at $DFLASH2_PATH (set DFLASH2_PATH or DFLASH2_PACK)" >&2
    exit 1
fi

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
if [[ -n "${GPU_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
export STRATA_NO_ACQUIRE="${STRATA_NO_ACQUIRE:-1}"
export STRATA_EXP_MODE="${STRATA_EXP_MODE:-9}"
export STRATA_NV_CHUNK="${STRATA_NV_CHUNK:-0}"
export STRATA_BF16_TC="${STRATA_BF16_TC:-1}"
export STRATA_EMBED_VRAM="${STRATA_EMBED_VRAM:-1}"
export STRATA_PREFILL_WARM="${STRATA_PREFILL_WARM:-0}"
export STRATA_SM86_PHASE2="${STRATA_SM86_PHASE2:-1}"
export STRATA_TREE_SPEC="${STRATA_TREE_SPEC:-auto}"

EXTRA_ARGS=()
if [[ -f "$EXPERT_PROFILE" ]]; then
    EXTRA_ARGS+=(--expert-profile "$EXPERT_PROFILE")
fi
if [[ -n "${DRAFT_VOCAB:-}" && -f "$DRAFT_VOCAB" ]]; then
    EXTRA_ARGS+=(--mtp-draft-vocab "$DRAFT_VOCAB")
fi

exec "$STRATA_BIN" \
    --serve \
    --host "$HOST" \
    --port "$PORT" \
    --pack "$PACK_DIR" \
    --native "$GGUF_PATH" \
    --ple-gguf "$GGUF_PATH" \
    --expert-cache auto \
    --prefill auto \
    --draft dflash2 \
    --draft-model "$DFLASH2_PATH" \
    --draft-fallback none \
    --draft-cap 8 \
    --spec 8 \
    --draft-conf 0.0 \
    --max-context 1048576 \
    --kv q4_0 \
    --kv-resident "$KV_RESIDENT" \
    --vram-reserve-mib 280 \
    --ple-io ram \
    --ram-keep-gib 8 \
    --suffix-draft 0 \
    --prompt-cache-root 64 \
    --adapt-async 1 \
    --lookup-chain 0 \
    "${EXTRA_ARGS[@]}" \
    "$@"
EOF
chmod 0755 "$PKG_DIR/bin/run-apex-1m.sh"

# 2. Portable JSON configs for 24 GB (RTX 3090 / 4090) and 32 GB+ (RTX 5090 / A6000)
cat > "$PKG_DIR/configs/strata-apex-24gb-1m.json" << 'EOF'
{
 "exe": "./bin/strata",
 "args": [
  "--pack", "$MODEL_DIR/pack",
  "--native", "$MODEL_DIR/Qwen4-35B-A3B-Heretic-IQ3_M.gguf",
  "--ple-gguf", "$MODEL_DIR/Qwen4-35B-A3B-Heretic-IQ3_M.gguf",
  "--expert-profile", "$MODEL_DIR/pack/expert-profile.bin",
  "--expert-cache", "auto",
  "--prefill", "auto",
  "--draft", "dflash2",
  "--draft-model", "$DFLASH2_PACK",
  "--draft-fallback", "none",
  "--draft-cap", "8",
  "--spec", "8",
  "--draft-conf", "0.0",
  "--max-context", "1048576",
  "--kv", "q4_0",
  "--kv-resident", "auto",
  "--vram-reserve-mib", "280",
  "--ple-io", "ram",
  "--ram-keep-gib", "8",
  "--suffix-draft", "0",
  "--prompt-cache-root", "64",
  "--adapt-async", "1",
  "--lookup-chain", "0"
 ],
 "tokenizer": "$MODEL_DIR/pack/tokenizer",
 "arch": "qwen4exp",
 "model_name": "qwen4-35b-a3b-heretic",
 "port": 8090,
 "host": "127.0.0.1",
 "open_browser": false
}
EOF

cat > "$PKG_DIR/configs/strata-apex-32gb-1m.json" << 'EOF'
{
 "exe": "./bin/strata",
 "args": [
  "--pack", "$MODEL_DIR/pack",
  "--native", "$MODEL_DIR/Qwen4-35B-A3B-Heretic-IQ3_M.gguf",
  "--ple-gguf", "$MODEL_DIR/Qwen4-35B-A3B-Heretic-IQ3_M.gguf",
  "--expert-profile", "$MODEL_DIR/pack/expert-profile.bin",
  "--expert-cache", "auto",
  "--prefill", "auto",
  "--draft", "dflash2",
  "--draft-model", "$DFLASH2_PACK",
  "--draft-fallback", "none",
  "--draft-cap", "8",
  "--spec", "8",
  "--draft-conf", "0.0",
  "--max-context", "1048576",
  "--kv", "q4_0",
  "--kv-resident", "0",
  "--vram-reserve-mib", "280",
  "--ple-io", "ram",
  "--ram-keep-gib", "8",
  "--suffix-draft", "0",
  "--prompt-cache-root", "64",
  "--adapt-async", "1",
  "--lookup-chain", "0"
 ],
 "tokenizer": "$MODEL_DIR/pack/tokenizer",
 "arch": "qwen4exp",
 "model_name": "qwen4-35b-a3b-heretic",
 "port": 8090,
 "host": "127.0.0.1",
 "open_browser": false
}
EOF

# 3. Tools, legal notices, and README
cp -f "$REPO_ROOT/tools/distill_dflash2/pack_dflash2.py" "$PKG_DIR/tools/distill_dflash2/pack_dflash2.py"
chmod 0755 "$PKG_DIR/tools/distill_dflash2/pack_dflash2.py"
cp -f "$REPO_ROOT/LICENSE" "$PKG_DIR/LICENSE"
cp -f "$REPO_ROOT/THIRD_PARTY_NOTICES.md" "$PKG_DIR/THIRD_PARTY_NOTICES.md"
cp -f "$REPO_ROOT/README.md" "$PKG_DIR/README.md"

echo "[package] Creating tarball $TARBALL ..."
rm -f "$TARBALL"
tar -C "$DIST_ROOT" -czf "$TARBALL" "$PKG_NAME"

echo "[package] Writing $DIST_ROOT/SHA256SUMS ..."
(
    cd "$DIST_ROOT"
    sha256sum "${PKG_NAME}.tar.gz" > SHA256SUMS
)
if [[ -n "${DFLASH2_PACK_PATH:-}" && -f "${DFLASH2_PACK_PATH}" ]]; then
    (
        cd "$(dirname "$DFLASH2_PACK_PATH")"
        sha256sum "$(basename "$DFLASH2_PACK_PATH")" >> "$DIST_ROOT/SHA256SUMS"
    )
fi

echo "[package] Done!"
ls -lh "$TARBALL" "$DIST_ROOT/SHA256SUMS"
cat "$DIST_ROOT/SHA256SUMS"
