#!/usr/bin/env bash
# Publish template for Strata Qwen4-35B-A3B Apex (GitHub Release + Hugging Face Hub).
# DRY-RUN BY DEFAULT: prints exact commands without executing network/push operations.
#
# Usage:
#   GITHUB_USER=yourhandle HF_USER=yourhandle ./scripts/publish_commands.sh
#   # Review every command, then run them manually or pass --execute only when ready.

set -euo pipefail

GITHUB_USER="${GITHUB_USER:-<GITHUB_USER>}"
GITHUB_REPO="${GITHUB_REPO:-strata-qwen4-apex}"
RELEASE_TAG="${RELEASE_TAG:-v0.1.65-apex-p5.5}"
HF_USER="${HF_USER:-<HF_USER>}"
HF_REPO="${HF_REPO:-Qwen4-35B-A3B-Heretic-DFlash2-Apex-Q8_0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cat << EOF
====================================================================
1. PUSH GIT BRANCH & TAG TO GITHUB
====================================================================
cd "$REPO_ROOT"
git remote add origin "https://github.com/${GITHUB_USER}/${GITHUB_REPO}.git"  # or git remote set-url origin ...
git push -u origin opt/sm86-qwen4-35b
git tag -a "${RELEASE_TAG}" -m "Strata Qwen4-35B-A3B Apex (Phase 5.5, sm_86/89/120, 1M context)"
git push origin "${RELEASE_TAG}"

====================================================================
2. CREATE GITHUB RELEASE & UPLOAD MULTI-ARCH TARBALL + SHA256SUMS
====================================================================
gh release create "${RELEASE_TAG}" \\
  --repo "${GITHUB_USER}/${GITHUB_REPO}" \\
  --title "Strata Qwen4-35B-A3B Apex ${RELEASE_TAG}" \\
  --notes "376.6 tok/s reasoning, 341.7 tok/s live HTTP code, and 206-223 tok/s at 1M context on a single 24 GB RTX 3090 (0/512 greedy drift, sm_86/sm_89/sm_120 fatbinary)." \\
  "$REPO_ROOT/dist/strata-qwen4-apex-linux-x86_64.tar.gz" \\
  "$REPO_ROOT/dist/SHA256SUMS"

====================================================================
3. CREATE HUGGING FACE MODEL REPO & UPLOAD STAGED APEX DRAFTER
====================================================================
hf repo create "${HF_USER}/${HF_REPO}" --type model
hf upload "${HF_USER}/${HF_REPO}" \\
  "$REPO_ROOT/dist/hf-dflash2-apex" . \\
  --commit-message "Upload Qwen4-35B-A3B-Heretic DFlash2 Apex Q8_0 (full-248K shared head)"
EOF
