# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.8-27B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `white-circle`, `openrouter`, `nebius`, `lovable`
- Team lead: `@andrewliu96`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built the first GPU post-training and multi-turn Environmental Async-GRPO recipe for `Qwen/Qwen3.8-27B` (initialized from `harness-hub/Qwen3.8-27B-super-adapter`) on Halo 1.3.0 to improve real-world vulnerability remediation across 8 programming languages. We implemented `GuardianCVEEnvironment` (`guardian/cve_env.py`) to execute multi-turn `bash`, `read_file`, and `edit_file` trajectories inside real upstream CVE containers on Modal Sandboxes with SHA-256 anti-tamper guards and deterministic exploit verification. We paired executable verification with a 3-tier reward pyramid combining 8 custom White Circle `view: full` security policies (with paced event chunking in `halo/rewards/scorers/whitecircle.py` for 5 events/s compliance), an OpenRouter `anthropic/claude-opus-5.5` veto/audit `JudgeTerm`, and an expanded, un-hinted multi-site RL corpus (`northwoodsystems/guardian-cve-rl-v2`) augmented via OpenRouter and Nebius Token Factory.

## Result

- Pending final Stage 4 Online Async-GRPO training and 3-seed reproducible evaluation on `northwoodsystems/guardian-cve-rl-v2` (`test` split, `Dev 94`, seed `42` + 3 repeats). All numbers will be recorded strictly from measured runs before `final_review: true`.

## How to reproduce

```bash
bash guardian/launch_brev_grpo.sh guardian/configs/grpo_env_guardian_qwen3.8_27b_modal.yaml
```

- Requires 2× H200 (141 GB; GPU 0 BF16 vLLM rollout server + GPU 1 Halo LoRA Async-GRPO trainer) or 4× H100 (80 GB; TP=2 BF16 vLLM + DP=2 trainer). Final wall-clock minutes will be recorded upon run completion.

## What it builds on

- `Qwen/Qwen3.8-27B` (Apache-2.0)
- `harness-hub/Qwen3.8-27B-super-adapter` (Apache-2.0)
- Public real-world CVE environments from SEC-bench, LiveCVEBench, and PatchEval (strictly verified for zero eval overlap).

## Limits

- Online RL targets single-container CVE environments (multi-container compose stacks are excluded from online RL sandboxes).
- Earlier offline ablation (`R1`) showed static single-turn drills and timeout-negative DPO compressed long-horizon reasoning depth; Stage 4 RL intentionally initializes directly from merged `Qwen/Qwen3.8-27B` + `super-adapter` without offline brevity bias.

## Acknowledgment

- Rules read and accepted by: `@andrewliu96`, 2026-12-03
