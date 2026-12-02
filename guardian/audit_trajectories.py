#!/usr/bin/env python3
"""Two-Layer Trajectory & Post-Checkpoint Behavioral Auditor (Plan v5 / Stage 5).

Inspired by industrial RLVR trajectory auditing (`Metric Monitoring -> Trajectory Inspection
-> Diagnosis -> Intervention -> Verification`):

  Layer 1 (Automated Behavioral Metrics):
    - Pass rate, timeout rate, error rate
    - Step distribution (median / p90 / max) & premature-stop rate (failed < 240s, not timed out)
    - Think-to-output ratio & token-level repetition loop rate (6-gram shingles >= 6)
    - Tool-level duplicate/loop rate & failed-edit thrashing rate

  Layer 2 (Paired Checkpoint Behavioral Diffing):
    - Compares `--baseline-dir` (e.g. untuned `super_opencode_xhigh`) vs. `--candidate-dir`
      (e.g. `guardian_r1_oc_xhigh`) on identical tasks.
    - Lists every `0 -> 1` flip and `1 -> 0` regression with step/time/timeout/loop deltas,
      flagging whether any `1 -> 0` regression came from premature stopping, new tool loops,
      or timeouts, so both hypothesis-driven and open-ended audits can focus on high-signal cases.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _inspect_trial_log(res_file: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Compute per-trial behavioral metrics from JSON summary + optional JSONL trajectory log."""
    ag = row.get("agent") or {}
    steps = int(ag.get("steps") or 0)
    timed_out = bool(ag.get("timed_out"))
    elapsed_s = float(row.get("elapsed_s") or 0.0)
    out_tok = int(ag.get("total_output_tokens") or 0)
    reas_tok = int(ag.get("total_reasoning_tokens") or 0)
    passed = bool(row.get("passed"))

    # Inspect raw JSONL log if present locally
    log_dir = res_file.parent / "logs" / res_file.stem
    jsonl_p = log_dir / ("pi_single_pi.jsonl" if row.get("mode") == "pi" else "opencode_single_opencode.jsonl")

    calls: list[tuple[str, str]] = []
    edit_errs = 0
    max_ngram_rep = 0

    if jsonl_p.exists():
        for line in jsonl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                ev = json.loads(s)
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            et = ev.get("type")
            if et == "message_end":
                msg = ev.get("message") or {}
                role = msg.get("role")
                content = msg.get("content")
                if role == "assistant" and isinstance(content, list):
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        if b.get("type") == "thinking" and b.get("thinking"):
                            words = str(b["thinking"]).lower().split()
                            if len(words) >= 30:
                                top_c = Counter(" ".join(words[i : i + 6]) for i in range(len(words) - 5)).most_common(1)[0][1]
                                max_ngram_rep = max(max_ngram_rep, top_c)
                        elif b.get("type") in ("toolCall", "tool_use"):
                            calls.append((str(b.get("name")), json.dumps(b.get("arguments") or b.get("input") or {}, sort_keys=True)))
                elif role == "toolResult":
                    txt = json.dumps(content).lower()
                    if any(k in txt for k in ("oldstring not found", "could not find", "no match", "failed to edit", "multiple matches")):
                        edit_errs += 1
            elif et == "reasoning":
                txt = str((ev.get("part") or {}).get("text") or "")
                words = txt.lower().split()
                if len(words) >= 30:
                    top_c = Counter(" ".join(words[i : i + 6]) for i in range(len(words) - 5)).most_common(1)[0][1]
                    max_ngram_rep = max(max_ngram_rep, top_c)
            elif et == "tool_use":
                p = ev.get("part") or {}
                st = p.get("state") or {}
                calls.append((str(p.get("tool") or p.get("name")), json.dumps(st.get("input") or {}, sort_keys=True)))
                out_low = str(st.get("output") or "").lower()
                if any(k in out_low for k in ("oldstring not found", "could not find", "no match", "failed to edit", "multiple matches")):
                    edit_errs += 1

    dup_calls = len(calls) - len(set(calls))
    dup_rate = dup_calls / max(1, len(calls))
    premature_stop = (not passed) and (not timed_out) and (not row.get("error")) and (elapsed_s < 300.0 or steps <= 12)
    return {
        "task_id": str(row.get("task_id") or res_file.stem),
        "language": str(row.get("language") or "unknown"),
        "passed": passed,
        "timed_out": timed_out,
        "error": bool(row.get("error")),
        "elapsed_s": round(elapsed_s, 1),
        "steps": steps,
        "out_tok": out_tok,
        "reas_tok": reas_tok,
        "think_share": round(reas_tok / max(1, out_tok + reas_tok), 3) if row.get("mode") != "pi" else round(reas_tok / max(1, out_tok), 3),
        "tool_calls": len(calls),
        "dup_calls": dup_calls,
        "dup_rate": round(dup_rate, 3),
        "tool_loop": bool(dup_calls >= 5 or (len(calls) >= 10 and dup_rate >= 0.25)),
        "token_loop": bool(max_ngram_rep >= 6),
        "edit_errs": edit_errs,
        "edit_thrash": bool(edit_errs >= 3),
        "premature_stop": premature_stop,
    }


def audit_arm_dir(arm_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    trials: dict[str, dict[str, Any]] = {}
    for jf in sorted(arm_dir.glob("*_k*.json")):
        if jf.name == "guardian_metrics.json":
            continue
        try:
            row = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = _inspect_trial_log(jf, row)
        trials[m["task_id"]] = m

    rs = list(trials.values())
    n = max(1, len(rs))
    steps_s = sorted(x["steps"] for x in rs)
    summary = {
        "arm": arm_dir.name,
        "n_tasks": len(rs),
        "passed": sum(1 for x in rs if x["passed"]),
        "pass_rate_pct": round(100.0 * sum(1 for x in rs if x["passed"]) / n, 2),
        "timeouts": sum(1 for x in rs if x["timed_out"]),
        "timeout_rate_pct": round(100.0 * sum(1 for x in rs if x["timed_out"]) / n, 1),
        "premature_stops": sum(1 for x in rs if x["premature_stop"]),
        "errors": sum(1 for x in rs if x["error"]),
        "med_steps": steps_s[len(steps_s) // 2] if steps_s else 0,
        "p90_steps": steps_s[int(len(steps_s) * 0.9)] if steps_s else 0,
        "avg_elapsed_s": round(sum(x["elapsed_s"] for x in rs) / n, 1),
        "avg_think_share": round(sum(x["think_share"] for x in rs) / n, 3),
        "tool_loops": sum(1 for x in rs if x["tool_loop"]),
        "token_loops": sum(1 for x in rs if x["token_loop"]),
        "edit_thrash": sum(1 for x in rs if x["edit_thrash"]),
    }
    return summary, trials


def compare_checkpoints(
    base_trials: dict[str, dict[str, Any]],
    cand_trials: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    shared = sorted(set(base_trials) & set(cand_trials))
    flips_0_to_1 = []
    regs_1_to_0 = []
    for tid in shared:
        b, c = base_trials[tid], cand_trials[tid]
        entry = {
            "task_id": tid,
            "language": c["language"],
            "base_steps": b["steps"],
            "cand_steps": c["steps"],
            "base_s": b["elapsed_s"],
            "cand_s": c["elapsed_s"],
            "base_to": b["timed_out"],
            "cand_to": c["timed_out"],
            "cand_premature": c["premature_stop"],
            "cand_tool_loop": c["tool_loop"],
            "cand_token_loop": c["token_loop"],
        }
        if not b["passed"] and c["passed"]:
            flips_0_to_1.append(entry)
        elif b["passed"] and not c["passed"]:
            regs_1_to_0.append(entry)

    n = max(1, len(shared))
    b_pass = sum(1 for t in shared if base_trials[t]["passed"])
    c_pass = sum(1 for t in shared if cand_trials[t]["passed"])
    return {
        "shared_tasks": len(shared),
        "base_pass": b_pass,
        "cand_pass": c_pass,
        "delta_pp": round(100.0 * (c_pass - b_pass) / n, 2),
        "flips_0_to_1": flips_0_to_1,
        "regressions_1_to_0": regs_1_to_0,
        "reg_causes": {
            "premature_stop": sum(1 for x in regs_1_to_0 if x["cand_premature"]),
            "timeout": sum(1 for x in regs_1_to_0 if x["cand_to"]),
            "tool_loop": sum(1 for x in regs_1_to_0 if x["cand_tool_loop"]),
            "token_loop": sum(1 for x in regs_1_to_0 if x["cand_token_loop"]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-Layer RLVR Trajectory & Checkpoint Diff Auditor")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    b_sum, b_trials = audit_arm_dir(args.baseline_dir)
    report: dict[str, Any] = {"baseline": b_sum}
    print("=== Layer 1 Behavioral Audit ===")
    print("Baseline :", json.dumps(b_sum))

    if args.candidate_dir and args.candidate_dir.is_dir():
        c_sum, c_trials = audit_arm_dir(args.candidate_dir)
        diff = compare_checkpoints(b_trials, c_trials)
        report["candidate"] = c_sum
        report["checkpoint_diff"] = diff
        print("Candidate:", json.dumps(c_sum))
        print(
            f"\n=== Layer 2 Paired Checkpoint Diff ({diff['shared_tasks']} shared tasks) ===\n"
            f"  Pass: {diff['base_pass']} -> {diff['cand_pass']} ({diff['delta_pp']:+.2f} pp) | "
            f"0->1 flips={len(diff['flips_0_to_1'])} | 1->0 regressions={len(diff['regressions_1_to_0'])} "
            f"(causes={diff['reg_causes']})"
        )
        if diff["flips_0_to_1"]:
            print("  0->1 Flips:", [f"{x['task_id']}({x['language']},{x['base_steps']}->{x['cand_steps']}st)" for x in diff["flips_0_to_1"]])
        if diff["regressions_1_to_0"]:
            print("  1->0 Regs :", [f"{x['task_id']}({x['language']},{x['base_steps']}->{x['cand_steps']}st,prem={int(x['cand_premature'])},to={int(x['cand_to'])})" for x in diff["regressions_1_to_0"]])

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
