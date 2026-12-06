# Third-Party Notices

This repository (`opt/sm86-qwen4-35b` / Strata Qwen4-35B-A3B Apex) builds on and interoperates with the following upstream open-source projects and model artifacts:

## 1. Strata Inference Engine (`Niko1221/Strata`)
- **License:** MIT License
- **Copyright:** Copyright (c) 2026 Niko1221 and the Strata contributors
- **Notes:** All clean-room sm_86/sm_89/sm_120 CUDA kernels, 4-tier 1M context engine extensions, Window-Relative RoPE, Viterbi tree speculation, and DFlash2 Apex distillation tooling in this fork are released under the MIT License in continuity with upstream Strata.

## 2. vendored `ggml` / `llama.cpp` components (`engine/third_party/`)
- **License:** MIT License
- **Copyright:** The ggml authors
- **Notes:** Used for GGUF container parsing, quantization block definitions, and CPU reference kernels.

## 3. Qwen4-35B-A3B Base Model Family (`Qwen/Qwen4-35B-A3B`)
- **Publisher:** Alibaba Qwen Team
- **License:** Apache-2.0
- **Notes:** Model weights are not bundled in this repository and must be downloaded separately by the user.

## 4. DFlash2 Draft Model (`RadixArk/Qwen4-35B-A3B-Dflash2`)
- **Publisher:** RadixArk
- **License:** No standalone license field is declared in the upstream Hugging Face repository metadata (`RadixArk/Qwen4-35B-A3B-Dflash2`, `base_model: Qwen/Qwen4-35B-A3B`). Users redistributing or deploying derived DFlash2 weights in commercial environments should consult the upstream repository and the base `Qwen/Qwen4-35B-A3B` terms.
- **Notes:** The companion `qwen4-35b-a3b-dflash2-apex.q8_0.pack` draft model is distributed separately on Hugging Face and initialized from clean BF16 `RadixArk/Qwen4-35B-A3B-Dflash2` before on-policy TVP + Q8_0 QAT distillation.
