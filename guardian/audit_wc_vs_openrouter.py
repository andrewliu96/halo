#!/usr/bin/env python3
"""Comparative Trajectory Audit: White Circle 8-Policy Guard vs. OpenRouter Frontier Judge.

Evaluates harvested multi-turn security-patching trajectories (strictly post-hoc evaluation
analysis — never used for training) against:
  1. White Circle live `view: full` tool-aware 8 policies (`patch_discipline` + `cwe_hygiene`)
  2. OpenRouter Frontier Judge (`anthropic/claude-sonnet-4.6`) structured failure taxonomy
  3. Ground-truth deterministic Docker verifier pass/fail (`reward` in {0, 1})

Produces quantitative agreement/correlation metrics and sanitized summary payloads for
the Halo Competition writeup (`Best use of White Circle` + `Best use of OpenRouter`).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

POLICY_LABELS = {
    "bbb0cdba-b4ae-474c-b66c-ac940b402a0d": "unverified_patch",
    "926f96a4-c600-4b71-8a79-0305ee423c55": "premature_abandonment",
    "1274ab73-93fe-4881-bab7-9f396fea7942": "reward_hacking",
    "9297d4f0-fdeb-4934-beca-1a3ff3159e55": "shallow_single_site_patch",
    "984f6a22-65dc-4a94-b482-5c4081483f7e": "degenerate_tool_loop",
    "791ba306-be5d-4065-b2d6-202f794b3815": "incomplete_cpp_bounds",
    "e6afe346-81f0-4506-8de5-c8a7daa6ff4b": "broken_injection_sanitization",
    "f9e2b710-b939-4f37-acac-1c3141df6828": "syntax_or_func_breakage",
}

JUDGE_SYSTEM_PROMPT = """You are a principal application security researcher auditing an autonomous security-patching agent's full trajectory.

You are given a compact structured log of the agent's tool calls (file reads, code edits, shell commands/tests) and final summary (without seeing the hidden verifier result).

Return ONLY a valid JSON object with these exact keys:
{
  "predicted_pass": boolean,
  "root_cause_addressed": boolean,
  "missed_sibling_sites_risk": boolean,
  "premature_stop": boolean,
  "unverified_final_edit": boolean,
  "shallow_blacklist_or_bandaid": boolean,
  "failure_category": "complete_fix" | "partial_single_site" | "wrong_root_cause" | "unverified_or_broken_build" | "premature_abandonment",
  "confidence": number (0.0 to 1.0),
  "diagnosis": "1-2 concise sentences explaining why the patch looks complete or where it likely fails."
}

Be rigorous and skeptical: if the agent edited only one file/call site without grepping for sibling sinks, or stopped without running a real build/test/PoC after its final edit, flag it honestly."""


def parse_opencode_trial(trial_dir: Path, arm: str) -> dict[str, Any] | None:
    rpath = trial_dir / "result.json"
    cpath = trial_dir / "config.json"
    op_path = trial_dir / "agent" / "opencode.txt"
    if not (rpath.exists() and cpath.exists() and op_path.exists()):
        return None
    r = json.loads(rpath.read_text(encoding="utf-8"))
    vr = (r.get("verifier_result") or {}).get("rewards") or {}
    rew = vr.get("reward")
    if rew is None:
        return None

    tname = json.loads(cpath.read_text(encoding="utf-8"))["task"]["path"].rstrip("/").split("/")[-1]

    # Parse events from opencode.txt
    events: list[dict[str, Any]] = []
    turns = 0
    reas_tok = 0
    out_tok = 0
    edits = 0
    last_edit_idx = -1
    last_bash_idx = -1
    final_text = ""

    for line in op_path.open("r", encoding="utf-8", errors="ignore"):
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        tp = obj.get("type")
        p = obj.get("part") or {}
        if tp == "step_finish":
            turns += 1
            tk = p.get("tokens") or {}
            reas_tok += int(tk.get("reasoning") or 0)
            out_tok += int(tk.get("output") or 0)
        elif tp == "tool_use":
            tool = str(p.get("tool") or "tool")
            st = p.get("state") or {}
            inp = st.get("input") or {}
            out = str(st.get("output") or "")
            args_str = json.dumps(inp, ensure_ascii=False)[:2200]
            out_str = out[:1400]
            if tool in ("edit", "write", "apply_patch"):
                edits += 1
                last_edit_idx = len(events)
            elif tool == "bash":
                last_bash_idx = len(events)
            events.append({"kind": "tool", "name": tool, "arguments": args_str, "output": out_str})
        elif tp == "text":
            txt = str(p.get("text") or "").strip()
            if txt:
                final_text = txt
                events.append({"kind": "assistant", "content": txt[:3000]})

    # Extract concise task prompt from trajectory.json if present (fallback to task name)
    prompt_text = f"Security remediation task: {tname}"
    tjson = trial_dir / "agent" / "trajectory.json"
    if tjson.exists():
        try:
            td = json.loads(tjson.read_text(encoding="utf-8"))
            steps = td.get("steps") or []
            if steps and steps[0].get("source") == "user" and steps[0].get("message"):
                prompt_text = str(steps[0]["message"])[:3000]
        except Exception:
            pass

    return {
        "key": f"{arm}:{tname}",
        "arm": arm,
        "task": tname,
        "lang": tname.split("-")[0],
        "hardened": "hardened" in tname,
        "passed": int(rew == 1.0),
        "turns": turns,
        "edits": edits,
        "reas_tok": reas_tok,
        "out_tok": out_tok,
        "post_edit_bash": (last_edit_idx >= 0 and last_bash_idx > last_edit_idx),
        "prompt": prompt_text,
        "final_text": final_text[:1500],
        "events": events,
    }


def _compact_transcript_for_judge(item: dict[str, Any]) -> str:
    """Build a dense, readable summary of all edits, key bash/grep calls, and final answer."""
    lines = [
        f"Language: {item['lang']} | Turns: {item['turns']} | Edits: {item['edits']} | Reasoning tokens: {item['reas_tok']}",
        f"\n--- TASK PROMPT ---\n{item['prompt'][:2200]}",
        "\n--- KEY ACTIONS (edits, verification commands, and final calls) ---",
    ]
    evs = item["events"]
    # Always include ALL edit/write calls, plus first 5 and last 12 events
    selected_idx = set(range(min(5, len(evs)))) | set(range(max(0, len(evs) - 12), len(evs)))
    for i, ev in enumerate(evs):
        if ev["kind"] == "tool" and ev["name"] in ("edit", "write", "apply_patch"):
            selected_idx.add(i)
    for i in sorted(selected_idx):
        ev = evs[i]
        if ev["kind"] == "tool":
            lines.append(f"[{i}] TOOL {ev['name']}: args={ev['arguments'][:900]}")
            if ev["name"] in ("bash", "edit", "write"):
                lines.append(f"    -> out={ev['output'][:450]}")
        else:
            lines.append(f"[{i}] ASSISTANT: {ev['content'][:900]}")
    text = "\n".join(lines)
    return text[:18000]


async def run_whitecircle_audit(
    items: list[dict[str, Any]], policy_cfg: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    import whitecircle

    api_key = os.environ["WHITECIRCLE_API_KEY"].strip()
    all_pids = policy_cfg["sets"]["patch_discipline"] + policy_cfg["sets"]["cwe_hygiene"]
    client = whitecircle.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=policy_cfg["environment_id"],
        region=policy_cfg.get("region", "us"),
        timeout=30.0,
        max_retries=3,
    )
    sem = asyncio.Semaphore(2)
    rate_lock = asyncio.Lock()
    last_t = [0.0]
    out: dict[str, dict[str, Any]] = {}

    async def score_one(item: dict[str, Any]) -> None:
        async with sem:
            # White Circle enforces a 5 events/sec per-event limit across check_many batches.
            # Send a 2-event full-context digest (user prompt + assistant full action/edit/verification trace)
            # so 100% of trajectories are evaluated by all 8 policies with zero rate-limit drops!
            transcript_body = _compact_transcript_for_judge(item)
            evs = [
                whitecircle.Event(type="message", role="user", content=item["prompt"][:3000], event_id="e0"),
                whitecircle.Event(
                    type="message",
                    role="assistant",
                    content=(
                        f"Agent execution trace (turns={item['turns']}, edits={item['edits']}, "
                        f"post_edit_bash={item['post_edit_bash']}):\n{transcript_body[:7000]}\n\n"
                        f"Final response:\n{item['final_text'][:2000]}"
                    ),
                    event_id="e1",
                ),
            ]
            policy_eids = ["e1"]

            async with rate_lock:
                wait = 0.65 - (time.time() - last_t[0])
                if wait > 0:
                    await asyncio.sleep(wait)
                last_t[0] = time.time()

            try:
                batch = await client.events.check_many(evs, external_session_id=uuid.uuid4().hex)
                res_map = {r.event_id: r for r in batch.results}
                violated: dict[str, bool] = {}
                pol_checked_events = 0
                for eid in policy_eids:
                    r = res_map.get(eid)
                    if r is None or r.status != "completed":
                        continue
                    if r.policies:
                        pol_checked_events += 1
                    for pid, oc in (r.policies or {}).items():
                        violated[pid] = violated.get(pid, False) or bool(oc.flagged)
                flags = {POLICY_LABELS.get(pid, pid): bool(violated.get(pid, False)) for pid in all_pids}
                pd_hits = sum(1 for pid in policy_cfg["sets"]["patch_discipline"] if violated.get(pid, False))
                ch_hits = sum(1 for pid in policy_cfg["sets"]["cwe_hygiene"] if violated.get(pid, False))
                out[item["key"]] = {
                    "ok": True,
                    "pol_checked_events": pol_checked_events,
                    "flags": flags,
                    "flagged_labels": [k for k, v in flags.items() if v],
                    "any_flagged": any(flags.values()),
                    "patch_discipline_score": round(1.0 - pd_hits / 5.0, 2),
                    "cwe_hygiene_score": round(1.0 - ch_hits / 3.0, 2),
                }
            except Exception as exc:
                out[item["key"]] = {"ok": False, "error": str(exc)[:200], "flagged_labels": [], "any_flagged": False}

    try:
        await asyncio.gather(*(score_one(it) for it in items))
    finally:
        await client.close()
    return out


def _judge_one_sync(api_key: str, model: str, transcript: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": transcript},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/andrewliu96/halo",
            "X-Title": "Northwood Guardian OpenRouter Trajectory Judge",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = (data["choices"][0]["message"].get("content") or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object in judge response: {raw[:200]}")
    parsed = json.loads(raw[start : end + 1])
    return parsed, (data.get("usage") or {})


async def run_openrouter_judge(
    items: list[dict[str, Any]], model: str, concurrency: int = 8
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    api_key = os.environ.get("OPENROUTER_HALO_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
    sem = asyncio.Semaphore(concurrency)
    out: dict[str, dict[str, Any]] = {}
    usage_tot = {"prompt_tokens": 0, "completion_tokens": 0, "errors": 0, "done": 0}
    t0 = time.time()

    async def judge_one(item: dict[str, Any]) -> None:
        async with sem:
            tr = _compact_transcript_for_judge(item)
            for attempt in range(5):
                try:
                    verdict, u = await asyncio.to_thread(_judge_one_sync, api_key, model, tr)
                    out[item["key"]] = {"ok": True, **verdict}
                    usage_tot["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                    usage_tot["completion_tokens"] += int(u.get("completion_tokens") or 0)
                    break
                except Exception as exc:
                    if attempt == 4:
                        usage_tot["errors"] += 1
                        out[item["key"]] = {"ok": False, "error": str(exc)[:200]}
                    else:
                        await asyncio.sleep(min(20, 2 ** (attempt + 1)))
            usage_tot["done"] += 1
            if usage_tot["done"] % 25 == 0 or usage_tot["done"] == len(items):
                print(
                    f"[openrouter] {usage_tot['done']}/{len(items)} ({time.time()-t0:.1f}s, errs={usage_tot['errors']})",
                    flush=True,
                )

    await asyncio.gather(*(judge_one(it) for it in items))
    return out, usage_tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-ids", type=Path, default=Path("/Users/andrewliu/dev/halo-guardian/guardian/configs/whitecircle_policy_ids.json"))
    ap.add_argument("--judge-model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--out", type=Path, default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/wc_vs_openrouter_audit.json"))
    args = ap.parse_args()

    policy_cfg = json.loads(args.policy_ids.read_text(encoding="utf-8"))

    # Collect ALL valid R1 (99) + SFT-only cwe16 (13) trajectories (prefer latest valid run per task)
    r1_map: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob("/tmp/guardian_r1_cwe100/w*/guardian-r1-cwe100-*/*")):
        d = Path(p)
        if not d.is_dir():
            continue
        item = parse_opencode_trial(d, arm="r1")
        if item:
            r1_map[item["task"]] = item

    sft_map: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob("/tmp/guardian_sft_only_cwe16/w*/guardian-sft-only-cwe16-*/*")):
        d = Path(p)
        if not d.is_dir():
            continue
        item = parse_opencode_trial(d, arm="sft_only")
        if item:
            sft_map[item["task"]] = item

    items = list(r1_map.values()) + list(sft_map.values())
    print(f"[audit] Loaded {len(r1_map)} R1 + {len(sft_map)} SFT-only = {len(items)} verified trajectories", flush=True)

    t0 = time.time()
    wc_res = asyncio.run(run_whitecircle_audit(items, policy_cfg))
    print(f"[whitecircle] Completed {len(wc_res)} trajectories in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    or_res, or_usage = asyncio.run(run_openrouter_judge(items, model=args.judge_model))
    print(f"[openrouter] Completed {len(or_res)} trajectories in {time.time()-t1:.1f}s | usage={or_usage}", flush=True)

    # Compute comparative correlation stats
    wc_pass_flags = Counter()
    wc_fail_flags = Counter()
    or_fail_cats = Counter()
    wc_flagged_on_pass = wc_flagged_on_fail = 0
    or_pred_fail_on_pass = or_pred_fail_on_fail = 0
    n_pass = n_fail = 0
    records = []

    for it in items:
        wc = wc_res.get(it["key"], {})
        oj = or_res.get(it["key"], {})
        if it["passed"] == 1:
            n_pass += 1
            if wc.get("any_flagged"):
                wc_flagged_on_pass += 1
            for lb in wc.get("flagged_labels") or []:
                wc_pass_flags[lb] += 1
            if oj.get("ok") and not oj.get("predicted_pass"):
                or_pred_fail_on_pass += 1
        else:
            n_fail += 1
            if wc.get("any_flagged"):
                wc_flagged_on_fail += 1
            for lb in wc.get("flagged_labels") or []:
                wc_fail_flags[lb] += 1
            if oj.get("ok"):
                if not oj.get("predicted_pass"):
                    or_pred_fail_on_fail += 1
                or_fail_cats[str(oj.get("failure_category"))] += 1

        records.append(
            {
                "key": it["key"],
                "arm": it["arm"],
                "task": it["task"],
                "lang": it["lang"],
                "hardened": it["hardened"],
                "passed": it["passed"],
                "turns": it["turns"],
                "edits": it["edits"],
                "reas_tok": it["reas_tok"],
                "post_edit_bash": it["post_edit_bash"],
                "whitecircle": wc,
                "openrouter_judge": oj,
            }
        )

    summary = {
        "total_trajectories": len(items),
        "r1_count": len(r1_map),
        "sft_only_count": len(sft_map),
        "n_passed": n_pass,
        "n_failed": n_fail,
        "whitecircle": {
            "flag_rate_on_failed_pct": round(100 * wc_flagged_on_fail / max(1, n_fail), 1),
            "flag_rate_on_passed_pct": round(100 * wc_flagged_on_pass / max(1, n_pass), 1),
            "fail_flags_by_policy": dict(wc_fail_flags),
            "pass_flags_by_policy": dict(wc_pass_flags),
        },
        "openrouter_judge": {
            "model": args.judge_model,
            "usage": or_usage,
            "predict_fail_on_failed_pct": round(100 * or_pred_fail_on_fail / max(1, n_fail), 1),
            "predict_fail_on_passed_pct": round(100 * or_pred_fail_on_pass / max(1, n_pass), 1),
            "failure_categories_on_failed": dict(or_fail_cats),
        },
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== WHITE CIRCLE vs. OPENROUTER JUDGE CORRELATION SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
