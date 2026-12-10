# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.8-27B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `white-circle`, `openrouter`, `nebius`, `lovable`
- Team lead: `@andrewliu96`
- Branch of the public fork that holds the final code: `stage4b-antigravity` *(to be finalized/merged to `work` before pushing to `public`)*

## What changed and why

We built a two-round on-policy real-Docker Hybrid GRPO + RFT and weight-space souping post-training recipe for `Qwen/Qwen3.8-27B` on Halo 1.3.0 to improve multi-language real-world vulnerability remediation without collapsing long-horizon reasoning depth.

1. **Multi-Turn Executable CVE Environment (`guardian/cve_env.py`):** Implemented `GuardianCVEEnvironment` executing multi-turn `bash`, `read_file`, and `edit_file` trajectories inside real upstream CVE containers (Modal Sandboxes and Linux x86_64 Docker) with SHA-256 anti-tamper guards and deterministic exploit/unit-test verification.
2. **Reward & Corpus Engineering (`guardian/harden_rl_dataset.py`, `guardian/synthesize_nebius_envs.py`, `halo/rewards/scorers/whitecircle.py`):** Combined deterministic exploit verification with 8 custom White Circle `view:full` security policies (paced for 5 events/s compliance), an OpenRouter `anthropic/claude-opus-5.5` security audit `JudgeTerm`, and 100 offline-Docker 4-stage verified multi-site synthetic CVE environments generated via Nebius Token Factory (`northwoodsystems/guardian-cve-rl-v2`).
3. **Two-Round Hybrid GRPO+RFT + Weight-Space Souping (`guardian/stage4c_antigravity_trainer.py`, `guardian/run_stage4c_hf.sh`):**
   - Initialized from exact FP32→BF16 merged `Qwen/Qwen3.8-27B` + `harness-hub/Qwen3.8-27B-super-adapter` (`guardian/merge_lora_fp32.py`).
   - **Round 1 (`big-risk-r1-soup`, `89` steps, `168 min` on `1× H200`):** Joint Hybrid GRPO + RFT (`lr=2.5e-5`, `kl_beta=0.02`, `lambda_rft=0.50`, LoRA `r=32`, `lora_alpha=64`, exact `base_super` KL anchor via `disable_adapter()`) over `795` clean non-PHP episodes including real-Docker native `opencode@1.18.35` trajectories, followed by held-out weight-space soup selection (`alpha=0.80`).
   - **Round 2 On-Policy Wave + Training (`big-risk-r2-soup`, `41` steps, `114 min` on `1× H200`):** Served merged `big-risk-r1-soup` in FP8 on `1× H200` and ran `144` real-Docker `opencode@1.18.35` trials (`36` Go/C/C++/Java/Rust tasks × `k=4`, `0` errors, `96/140 = 68.6%` pass rate, `10` clean fresh online mixed GRPO groups), resumed Hybrid GRPO+RFT (`lr=1.2e-5`, `kl_beta=0.025`, `lambda_rft=0.50`) with balanced JS/TS/Python replay, and selected `alpha=0.90` (`adapter_sha256: ffa8ea69a3ef3221`), preserving `6/6` OpenCode XML fidelity and `<think>` structure with zero depth collapse.

## Result

All results are measured on `1× H200` FP8 vLLM (`131072` context, `qwen3_xml` tools, `qwen3` reasoning) comparing raw unmodified **`Qwen/Qwen3.8-27B`** against **`big-risk-r2-soup`** (`0%` training overlap with every evaluation benchmark; zero `CWE-bench` or `TB2.1-Sec` tasks used in training):

| Benchmark | Harness & Overlap | Vanilla `Qwen/Qwen3.8-27B` | **`big-risk-r2-soup`** | Paired Delta |
| :--- | :--- | :---: | :---: | :--- |
| **Real-World CVE Suite (`Dev 94`, `n=49` paired valid-for-both)** | Upstream Docker + exploit verifiers (`0%` train overlap, `0` synthetic) | `8/49` (`16.33%`) *(strict `rew≥1.0`: `14.29%`)* | **`21/49` (`42.86%`)** *(full `93`: `38/93 = 40.86%`)* | **`+26.53 pp`** (`+15/-2`, **McNemar `p=0.00235`**; strict `p=0.00052`) |
| — `LiveCVEBench` (`n=24` paired) | Upstream `ghcr.io/fghccv/cve-2025-*` | `5/24` (`20.83%`) | **`10/24` (`41.67%`)** | **`+20.83 pp`** (`+7/-2`) |
| — `PatchEval` (`n=13` paired) | Upstream `ghcr.io/fghccv/tb_format_patcheval_*` | `0/13` (`0.00%`) | **`6/13` (`46.15%`)** | **`+46.15 pp`** (`+6/-0`) |
| — `SEC-bench` (`n=12` paired) | Upstream `hwiwonlee/secb.eval.*` | `3/12` (`25.00%`) | **`5/12` (`41.67%`)** | **`+16.67 pp`** (`+2/-0`) |
| **vs. `Qwen3.8-27B-super-adapter` (`Dev 94`, `n=82` paired)** | Same `guardian/cve_env.py` harness | `23/82` (`28.05%`) | **`33/82` (`40.24%`)** | **`+12.20 pp`** (`+14/-4`, **McNemar `p=0.03088`**) |
| **`Terminal-Bench 2.1 Security` (`NovitaAI/tb21-systems-security`, `22` tasks)** | **100% third-party** (`harbor==0.27.0` + `opencode@1.18.35`, `k=1`) | `8/22` (`36.36%`) *(`7/20 = 35.0%` clean)* | **`9/22` (`40.91%`)** *(**`9/20 = 45.0%`** clean)* | **`+4.55 pp`** (`+4/-3`); **`+10.0 pp`** (`+4/-2`) on 20 completed before 45m cap |
| **Official `CWE-bench v2 Public 100` (`collinear-ai/cwe-bench@2.0.1`, `k=1`)** | **100% third-party** (`harbor==0.27.0` + `opencode@1.18.35`, `0%` train data) | `32/100` (`Std 13/47`, `Hard 19/53`, `20%` TO, `20,253` out tok) | **`32/100`** (`Std 17/47`, `Hard 15/53`, **`3%` TO**, **`11,326` out tok**) | **Tied overall (`+11/-11`), `+4` Standard, `-44%` output tokens, `-85%` timeouts, `~2×` faster** |

Per-task JSON receipts and training/soup summaries are committed in `competition/artifacts/`.

## How to reproduce

```bash
# Train Round 1 & Round 2 Hybrid GRPO+RFT + Weight-Space Souping on 1x H200 (Halo 1.3.0 container)
bash guardian/run_stage4c_hf.sh

# Serve merged checkpoint in FP8 vLLM on 1x H200
ADAPTER_SUBPATH=checkpoints/stage4c-antigravity/big-risk-r2-soup \
SERVED_MODEL_NAME=guardian-big-risk-r2-soup \
bash guardian/serve_stage6_vllm_hf.sh

# Evaluate on held-out real-world CVEs (Dev 94)
python guardian/eval_cve_env.py --dataset northwoodsystems/guardian-cve-rl-v2 --split test
```

- Hardware: `1× H200` (141 GB) for Halo 1.3.0 LoRA training (`168 min` Round 1 + `114 min` Round 2 = `282 min`) and FP8 vLLM serving, paired with an x86_64 Linux Docker host for real CVE/Harbor container execution.

## What it builds on

- `Qwen/Qwen3.8-27B` (Apache-2.0)
- `harness-hub/Qwen3.8-27B-super-adapter` (Apache-2.0)
- Public upstream CVE benchmarks: `LiveCVEBench`, `PatchEval`, and `SEC-bench` (strictly verified for zero train/eval task overlap)
- Third-party Harbor evaluation suites: `collinear-ai/cwe-bench@2.0.1` and `NovitaAI/tb21-systems-security`

## Limits

- All benchmark evaluations were run at `k=1` (single seed) due to compute budget rather than 3 repeats; on `Dev 94` Vanilla, `49/94` tasks completed cleanly within the H200 credit budget (remaining rows were cold-pull or H200 cutoff errors with zero solutions).
- On out-of-distribution `CWE-bench v2 Public 100` (zero CWE-bench training data), `big-risk-r2-soup` ties raw `Qwen/Qwen3.8-27B` overall (`32/100` vs `32/100`): post-training reasoning compression improves Standard (`+4`) and cuts output tokens `-44%` and timeouts `-85%`, while raw Vanilla's unconstrained verbosity (`20,253` avg output tokens, `20%` timeouts) solves 4 more Hardened tasks (`19/53` vs `15/53`).
- On `Terminal-Bench 2.1 Security`, 2 long build tasks (`compile-compcert`, `install-windows-3.11`) were still running at the 45-minute H200 cap on `big-risk-r2-soup`, and 3 upstream containers (`model-extraction-relu-logits`, `qemu-alpine-ssh`, `qemu-startup`) fail container setup identically on both models.
- Earlier ablations (`R1` static SFT+DPO and `Stage 6` higher-KL pure-RFT) showed excessive brevity bias or negative validation contrast hurts deep CWE solving; `big-risk-r2-soup` avoids depth collapse via exact `base_super` KL anchoring and `alpha=0.90` weight-space souping.

## Acknowledgment

- Rules read and accepted by: `@andrewliu96`, 2026-12-03
