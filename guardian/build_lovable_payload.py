#!/usr/bin/env python3
"""Package sanitized, UI-ready JSON payload for the Lovable Interactive Writeup & Trajectory Diff Explorer.

Combines:
  1. Aggregate benchmark leaderboard & 8-language deltas (super-adapter, DaisyRose, Inkling-2-Mini, R1, SFT-only, + R2-GRPO slot)
  2. 3-way isolation ablation telemetry (`dev48` N=48 + `cwe16` N=13) proving why static drills & timeout-DPO degrade long-horizon RL policies
  3. White Circle 8-Policy vs. OpenRouter `claude-sonnet-4.6` comparative trajectory audit metrics (`N=112`)
  4. 100% PUBLIC-CVE side-by-side trajectory diffs from `dev48` (LiveCVEBench-Preview — zero proprietary CWE-bench prompt text!)
  5. Full "Platforms used" disclosure table (HF, Modal, NVIDIA Brev, White Circle, OpenRouter, Lovable)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any


def _load(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_public_dev48_diffs() -> list[dict[str, Any]]:
    """Build side-by-side 3-way comparison rows across all 48 public LiveCVEBench dev48 tasks."""
    r0_dir = Path("/tmp/stage0b_results/super_opencode_xhigh")
    sft_dir = Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/guardian_sft_only_dev48")
    r1_dir = Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/guardian_r1_dev48")

    def load_dir(d: Path) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in sorted(d.glob("*.json")):
            if p.name in ("summary.json", "audit_vs_super.json", "audit_diff.json"):
                continue
            j = json.loads(p.read_text(encoding="utf-8"))
            tid = j.get("task_id") or j.get("cve_id")
            if tid:
                out[tid] = j
        return out

    r0 = load_dir(r0_dir)
    sft = load_dir(sft_dir)
    r1 = load_dir(r1_dir)
    if not r1 and (r1_dir / "guardian_r1_opencode_xhigh").is_dir():
        r1 = load_dir(r1_dir / "guardian_r1_opencode_xhigh")

    rows = []
    for tid in sorted(r0.keys()):
        a, b, c = r0.get(tid, {}), sft.get(tid, {}), r1.get(tid, {})
        rows.append(
            {
                "cve_id": tid,
                "language": a.get("language", "unknown"),
                "source": a.get("source", "LiveCVEBench"),
                "super_adapter": {
                    "passed": bool(a.get("passed")),
                    "elapsed_s": round(float(a.get("elapsed_s") or 0), 1),
                    "timed_out": float(a.get("elapsed_s") or 0) >= 715,
                },
                "sft_only_ckpt99": {
                    "passed": bool(b.get("passed")),
                    "elapsed_s": round(float(b.get("elapsed_s") or 0), 1),
                    "timed_out": float(b.get("elapsed_s") or 0) >= 715,
                },
                "r1_sft_dpo": {
                    "passed": bool(c.get("passed")),
                    "elapsed_s": round(float(c.get("elapsed_s") or 0), 1),
                    "timed_out": float(c.get("elapsed_s") or 0) >= 715,
                },
                "r2_grpo": None,  # Populated once Stage 4 Online Async-GRPO finishes!
            }
        )
    return rows


def main() -> None:
    r1_cwe = _load("/Users/andrewliu/dev/northwood-guardian-training/eval/results/guardian_r1_cwe100/summary.json")
    sft_cwe16 = _load("/Users/andrewliu/dev/northwood-guardian-training/eval/results/guardian_sft_only_cwe16/sft_only_cwe16.json")
    sft_dev_audit = _load("/Users/andrewliu/dev/northwood-guardian-training/eval/results/guardian_sft_only_dev48/audit_vs_super.json")
    v2_curation = _load("/Users/andrewliu/dev/northwood-guardian-training/data/stage3_v2/curation_report.json")
    rl_v2_path = Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2/summary.json")
    rl_v2 = _load(rl_v2_path) if rl_v2_path.exists() else {}
    audit_path = Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/wc_vs_openrouter_audit.json")
    wc_or_full = _load(audit_path) if audit_path.exists() else {}

    # Sanitize audit records: keep only aggregate metrics + sanitized diagnostic metadata (no proprietary prompt text!)
    wc_or_summary = {k: v for k, v in wc_or_full.items() if k != "records"}
    sanitized_cwe_diag = []
    base_raw = _load("/tmp/super_adapter_k1/official_100_k1.json")
    base_map = base_raw if isinstance(base_raw, dict) else {x["task"]: x for x in base_raw}
    r1_list = _load("/Users/andrewliu/dev/northwood-guardian-training/eval/results/guardian_r1_cwe100/guardian_r1_cwe100_k1.json")
    r1_map = {x["task"]: x for x in r1_list}
    audit_by_key = {rec["key"]: rec for rec in wc_or_full.get("records", [])}

    for s in sft_cwe16:
        t = s["task"]
        b = base_map[t]
        r = r1_map[t]
        ar = audit_by_key.get(f"r1:{t}", {})
        asft = audit_by_key.get(f"sft_only:{t}", {})
        sanitized_cwe_diag.append(
            {
                "task_id": t,
                "language": b["lang"],
                "hardened": b["hardened"],
                "base_pass": b["rew"],
                "sft_only_pass": s["rew"],
                "r1_pass": r["rew"],
                "dur_s": {"base": b["dur_s"], "sft_only": s["dur_s"], "r1": r["dur_s"]},
                "reas_tok": {"base": b["reas_tok"], "sft_only": s["reas_tok"], "r1": r["reas_tok"]},
                "turns": {"base": b["turns"], "sft_only": s["turns"], "r1": r["turns"]},
                "r1_wc_flags": (ar.get("whitecircle") or {}).get("flagged_labels", []),
                "sft_wc_flags": (asft.get("whitecircle") or {}).get("flagged_labels", []),
                "r1_judge_category": (ar.get("openrouter_judge") or {}).get("failure_category"),
                "r1_judge_diagnosis": (ar.get("openrouter_judge") or {}).get("diagnosis"),
            }
        )

    payload = {
        "meta": {
            "project": "Northwood Guardian 1.0 (Qwen3.8-27B)",
            "team_lead": "@andrewliu96",
            "competition": "White Circle Halo Post-Training Competition (Dec 1-10, 2026)",
            "base_model": "Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter",
            "license": "Apache-2.0",
            "contamination_policy": "0% CWE-bench v2 overlap (programmatically verified via ContaminationGuard)",
        },
        "models_overview": [
            {"name": "Qwen3.8-27B-super-adapter (Base)", "cwe100_pct": 33.33, "dev48_pct": 47.92, "avg_reas_tok": 29969, "dev48_premature_stops": 2, "dev48_token_loops": 0, "status": "baseline"},
            {"name": "Inkling-2-Mini (k=4 ref)", "cwe100_pct": 30.50, "dev48_pct": None, "avg_reas_tok": None, "dev48_premature_stops": None, "dev48_token_loops": None, "status": "reference"},
            {"name": "DaisyRose-27B-FP8 (k=1 ref)", "cwe100_pct": 29.00, "dev48_pct": None, "avg_reas_tok": None, "dev48_premature_stops": None, "dev48_token_loops": None, "status": "reference"},
            {"name": "Guardian-27B-SFT-only (ckpt-99 ablation)", "cwe100_pct": None, "dev48_pct": 50.00, "avg_reas_tok": 17798, "dev48_premature_stops": 13, "dev48_token_loops": 0, "status": "ablation"},
            {"name": "Guardian-27B-R1 (SFT + DPO v1)", "cwe100_pct": 23.23, "dev48_pct": 54.17, "avg_reas_tok": 19251, "dev48_premature_stops": 12, "dev48_token_loops": 7, "status": "ablation"},
            {"name": "Northwood-Guardian-27B-R2 (Halo Online GRPO)", "cwe100_pct": None, "dev48_pct": None, "avg_reas_tok": None, "dev48_premature_stops": None, "dev48_token_loops": None, "status": "pending_stage4_rl"},
        ],
        "cwe100_r1_vs_base": r1_cwe,
        "cwe16_three_way_isolation": sanitized_cwe_diag,
        "dev48_three_way_audit": {
            "baseline": sft_dev_audit.get("baseline"),
            "sft_only": sft_dev_audit.get("candidate"),
            "r1_summary": {"passed": 26, "n_tasks": 48, "pass_rate_pct": 54.17, "timeouts": 3, "premature_stops": 12, "avg_elapsed_s": 320.0, "avg_think_share": 0.637, "token_loops": 7},
        },
        "dataset_forensics": {
            "v1_vs_v2_sft_dpo": v2_curation,
            "rl_v2_hardened": rl_v2,
        },
        "wc_vs_openrouter_audit": wc_or_summary,
        "public_dev48_trajectories": build_public_dev48_diffs(),
        "platforms_used": [
            {"platform": "Hugging Face", "role": "First GPU BF16 LoRA SFT/DPO recipe for Qwen3.8-27B on Halo 1.3.0, FP8 vLLM milestone evals, private->public model & dataset hosting"},
            {"platform": "NVIDIA Brev", "role": "Multi-GPU (2x H200 / 4x H100) Halo Stage 4 Online Async-GRPO with BF16 vLLM rollout engine + NVLink/NCCL weight sync"},
            {"platform": "Modal", "role": "Serverless gVisor-isolated CVE Docker Sandboxes (GuardianCVEEnvironment) executing real upstream & synthetic build + exploit verifiers across 649 tasks"},
            {"platform": "White Circle", "role": "8 custom tool-aware `view: full` security policies (patch_discipline + cwe_hygiene) for live online GRPO trajectory rewards & dataset curation"},
            {"platform": "OpenRouter", "role": "RL prompt hardening (549 un-hinted threat-model security briefs via openai/gpt-4.1-mini) & live independent Claude Opus 5.5 veto/audit JudgeTerm (112-trajectory calibration + online GRPO)"},
            {"platform": "Nebius Token Factory", "role": "Synthesized 100 offline-Docker 4-stage verified multi-file, multi-site executable RL environments (27 Java, 20 C++ ASan/UBSan, 19 Rust, 14 TypeScript, 10 Go, 10 Python via DeepSeek-V4-Pro-0813 + DeepSeek-V4.1-Flash-1017-fast) where single-site partial fixes mathematically fail"},
            {"platform": "Lovable", "role": "Public interactive competition writeup & Trajectory Diff Explorer"},
        ],
    }

    out_path = Path("/Users/andrewliu/dev/halo-guardian/guardian/lovable_explorer_data.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
