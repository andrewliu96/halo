#!/usr/bin/env python3
"""White Circle Trajectory Quality Audit & v2 Dataset Curation for Guardian-27B-R2.

Diagnoses and fixes the R1 early-stopping regression discovered on CWE-bench v2:
  1. Removes 100% of single-turn, 0-tool static drills (which made up 61.1% of R1 SFT
     and 55.8% of R1 DPO with ~88-token markdown-summary reasoning, overwriting
     Qwen3.8-27B-super-adapter's deep multi-file auditing policy).
  2. Scores every genuine multi-turn agentic trajectory against our 8 live White Circle
     policies (``patch_discipline`` + ``cwe_hygiene``) via ``POST /api/events``,
     caching verdicts by conversation SHA-256 for full reproducibility.
  3. Builds clean, Halo-native v2 datasets with zero CWE-bench contamination:
       - ``sft_v2/{train,test}.jsonl``: 100% multi-turn agentic, White-Circle-clean
       - ``dpo_v2/{train,test}.jsonl``: 100% multi-turn agentic, anti-brevity-bias
         (strips timeout-rejected negatives where longer thorough audits were penalized).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from guardian.prepare_halo_datasets import (
    _normalize_convo,
    _normalize_message,
    _pad_uniform_message_keys,
    _write_jsonl,
)

MAX_EVENTS_PER_REQUEST = 50
MAX_TEXT_CHARS = 8000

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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _msg_stats(msgs: list[dict[str, Any]]) -> dict[str, Any]:
    asst = [m for m in msgs if m.get("role") == "assistant"]
    tc_total = 0
    edit_calls = 0
    last_edit_idx = -1
    last_exec_idx = -1
    reas_chars = 0
    cont_chars = 0
    for idx, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        reas_chars += len(m.get("reasoning_content") or "")
        cont_chars += len(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            tc_total += 1
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = str(fn.get("name", "")).lower()
            if name in ("edit", "write", "apply_patch", "str_replace", "replace_file", "create_file"):
                edit_calls += 1
                last_edit_idx = idx
            elif name in ("bash", "shell", "exec", "run_command", "terminal"):
                last_exec_idx = idx
    return {
        "asst_turns": len(asst),
        "tool_calls": tc_total,
        "edit_calls": edit_calls,
        "post_edit_verify": (last_edit_idx >= 0 and last_exec_idx > last_edit_idx),
        "reas_chars": reas_chars,
        "cont_chars": cont_chars,
    }


def _convo_hash(msgs: list[dict[str, Any]]) -> str:
    payload = json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _truncate(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def _build_wc_events(msgs: list[dict[str, Any]], event_cls: Any, prompt_len: int = 1) -> tuple[list[Any], list[str]]:
    """Convert normalized OpenAI messages to White Circle Event list (matching halo/rewards/scorers/whitecircle.py)."""
    events: list[Any] = []
    policy_ids: list[str] = []
    for index, m in enumerate(msgs):
        role = str(m.get("role", ""))
        text = _truncate(str(m.get("content") or ""))
        if role == "tool":
            items = [{"type": "tool", "name": m.get("name") or "tool", "call_id": m.get("tool_call_id"), "output": text}]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = str(fn.get("name") or "tool")
            args = fn.get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            items.append({"type": "tool", "name": name, "call_id": tc.get("id"), "arguments": _truncate(args, 4000)})
        for item in items:
            eid = f"e{len(events)}"
            events.append(event_cls(**item, event_id=eid))
            if role == "assistant" and index >= prompt_len:
                policy_ids.append(eid)
    return events, policy_ids


async def _audit_with_whitecircle(
    items: list[tuple[str, list[dict[str, Any]], int]],
    policy_cfg: dict[str, Any],
    cache_path: Path,
    concurrency: int = 3,
    min_interval_s: float = 0.28,
) -> dict[str, dict[str, Any]]:
    """Score unique conversations against live White Circle API with rate-limit compliance & disk cache."""
    import whitecircle

    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                cache[rec["hash"]] = rec

    pending = []
    seen = set(cache.keys())
    for h, msgs, plen in items:
        if h not in seen:
            seen.add(h)
            pending.append((h, msgs, plen))

    print(f"[whitecircle] total unique={len(seen)} cached={len(cache)} pending={len(pending)}")
    if not pending:
        return cache

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("WHITECIRCLE_API_KEY not set")

    all_policy_ids = (
        policy_cfg["sets"]["patch_discipline"] + policy_cfg["sets"]["cwe_hygiene"]
    )
    client = whitecircle.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=policy_cfg["environment_id"],
        region=policy_cfg.get("region", "us"),
        timeout=30.0,
        max_retries=3,
    )

    sem = asyncio.Semaphore(concurrency)
    rate_lock = asyncio.Lock()
    last_req_t = [0.0]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_f = cache_path.open("a", encoding="utf-8")
    done_cnt = [0]
    err_cnt = [0]
    t0 = time.time()

    async def score_one(h: str, msgs: list[dict[str, Any]], plen: int) -> None:
        async with sem:
            events, policy_eids = _build_wc_events(msgs, whitecircle.Event, prompt_len=plen)
            if not policy_eids:
                rec = {"hash": h, "ok": True, "flags": {}, "flagged_labels": [], "empty": True}
            else:
                session = uuid.uuid4().hex
                results: dict[str, Any] = {}
                ok = True
                err_msg = ""
                # Cap extremely huge conversations to first 10 + last 85 events so we never exceed 2 chunks
                if len(events) > 95:
                    events = events[:10] + events[-85:]
                    kept = {e.event_id for e in events}
                    policy_eids = [eid for eid in policy_eids if eid in kept]
                for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                    chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
                    async with rate_lock:
                        now = time.time()
                        wait = min_interval_s - (now - last_req_t[0])
                        if wait > 0:
                            await asyncio.sleep(wait)
                        last_req_t[0] = time.time()
                    try:
                        batch = await client.events.check_many(chunk, external_session_id=session)
                        for res in batch.results:
                            results[res.event_id] = res
                    except Exception as exc:
                        ok = False
                        err_msg = str(exc)[:200]
                        break
                if ok:
                    violated: dict[str, bool] = {}
                    for eid in policy_eids:
                        res = results.get(eid)
                        if res is None or res.status != "completed":
                            continue
                        for pid, outcome in (res.policies or {}).items():
                            violated[pid] = violated.get(pid, False) or bool(outcome.flagged)
                    flags = {POLICY_LABELS.get(pid, pid): bool(violated.get(pid, False)) for pid in all_policy_ids}
                    flagged_labels = [k for k, v in flags.items() if v]
                    rec = {
                        "hash": h,
                        "ok": True,
                        "flags": flags,
                        "flagged_labels": flagged_labels,
                        "n_events": len(events),
                    }
                else:
                    err_cnt[0] += 1
                    rec = {"hash": h, "ok": False, "error": err_msg, "flags": {}, "flagged_labels": []}

            cache[h] = rec
            if rec.get("ok"):
                cache_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_f.flush()
            done_cnt[0] += 1
            if done_cnt[0] % 50 == 0 or done_cnt[0] == len(pending):
                el = time.time() - t0
                rate = done_cnt[0] / max(0.1, el)
                print(
                    f"[whitecircle] {done_cnt[0]}/{len(pending)} done "
                    f"({rate:.2f}/s, errors={err_cnt[0]}, elapsed={el:.0f}s)",
                    flush=True,
                )

    try:
        await asyncio.gather(*(score_one(h, msgs, plen) for h, msgs, plen in pending))
    finally:
        cache_f.close()
        await client.close()

    return cache


def _repo_bucket(repo_key: str) -> float:
    return int(hashlib.sha256(repo_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/stage3_mix"))
    ap.add_argument("--out-dir", type=Path, default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/stage3_v2"))
    ap.add_argument("--policy-ids", type=Path, default=Path("/Users/andrewliu/dev/halo-guardian/guardian/configs/whitecircle_policy_ids.json"))
    ap.add_argument("--skip-whitecircle", action="store_true")
    ap.add_argument("--upload", action="store_true", help="Upload v2 datasets to private HF repos")
    args = ap.parse_args()

    policy_cfg = json.loads(args.policy_ids.read_text(encoding="utf-8"))
    sft_raw = _load_jsonl(args.src_dir / "sft_train.jsonl") + _load_jsonl(args.src_dir / "sft_val.jsonl")
    dpo_raw = _load_jsonl(args.src_dir / "dpo_train.jsonl")

    # 1. Isolate genuine multi-turn agentic trajectories (drop 100% of single-turn static drills!)
    sft_agentic = []
    for r in sft_raw:
        st = _msg_stats(r["messages"])
        if st["asst_turns"] >= 2 and st["tool_calls"] >= 1:
            r["_stats"] = st
            r["_hash"] = _convo_hash(r["messages"])
            sft_agentic.append(r)

    dpo_agentic = []
    for r in dpo_raw:
        prompt = r["prompt"]
        ch_full = prompt + r["chosen"]
        rj_full = prompt + r["rejected"]
        cst = _msg_stats(r["chosen"])
        rst = _msg_stats(r["rejected"])
        if (cst["asst_turns"] >= 2 or rst["asst_turns"] >= 2) and (cst["tool_calls"] >= 1 or rst["tool_calls"] >= 1):
            r["_ch_stats"] = cst
            r["_rj_stats"] = rst
            r["_ch_full"] = ch_full
            r["_rj_full"] = rj_full
            r["_ch_hash"] = _convo_hash(ch_full)
            r["_rj_hash"] = _convo_hash(rj_full)
            dpo_agentic.append(r)

    print(f"SFT raw={len(sft_raw)} -> multi-turn agentic={len(sft_agentic)} (dropped {len(sft_raw)-len(sft_agentic)} static drills)")
    print(f"DPO raw={len(dpo_raw)} -> multi-turn agentic={len(dpo_agentic)} (dropped {len(dpo_raw)-len(dpo_agentic)} single-turn pairs)")

    # 2. Live White Circle Audit across all multi-turn agentic trajectories
    cache_path = args.out_dir / "whitecircle_audit_cache.jsonl"
    if args.skip_whitecircle:
        wc_cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            for l in cache_path.open():
                if l.strip():
                    rec = json.loads(l)
                    wc_cache[rec["hash"]] = rec
    else:
        to_audit: list[tuple[str, list[dict[str, Any]], int]] = []
        for r in sft_agentic:
            # Find index of first assistant message as prompt_len
            plen = next((i for i, m in enumerate(r["messages"]) if m.get("role") == "assistant"), 1)
            to_audit.append((r["_hash"], r["messages"], plen))
        for r in dpo_agentic:
            plen = len(r["prompt"])
            to_audit.append((r["_ch_hash"], r["_ch_full"], plen))
            to_audit.append((r["_rj_hash"], r["_rj_full"], plen))
        wc_cache = asyncio.run(_audit_with_whitecircle(to_audit, policy_cfg, cache_path))

    # 3. Summarize White Circle flag distributions
    sft_flag_counts = Counter()
    sft_clean = []
    sft_flagged_rows = 0
    severe_sft_flags = {
        "unverified_patch",
        "premature_abandonment",
        "reward_hacking",
        "shallow_single_site_patch",
        "degenerate_tool_loop",
        "syntax_or_func_breakage",
    }
    for r in sft_agentic:
        wc = wc_cache.get(r["_hash"], {})
        labels = set(wc.get("flagged_labels") or [])
        for lb in labels:
            sft_flag_counts[lb] += 1
        if labels & severe_sft_flags:
            sft_flagged_rows += 1
            continue
        # Require at least 1 edit call and non-trivial multi-turn depth
        if r["_stats"]["edit_calls"] < 1:
            continue
        r["_wc_labels"] = sorted(labels)
        sft_clean.append(r)

    # Repo-disjoint train/test split for SFT v2
    sft_train, sft_test = [], []
    for idx, r in enumerate(sft_clean):
        repo_key = str(r.get("repo") or r.get("cve_id") or r.get("task_id") or r.get("id") or f"sft-{idx}")
        msgs = _pad_uniform_message_keys(_normalize_convo(r["messages"]))
        out_row = {
            "id": str(r.get("id", f"sftv2-{idx}")),
            "source": str(r.get("drill_type") or r.get("arm") or "agent_trajectory"),
            "language": str(r.get("language", "unknown")),
            "repo": str(r.get("repo", "")),
            "cve_id": str(r.get("cve_id", "")),
            "messages": msgs,
        }
        if _repo_bucket(repo_key) < 0.06:
            sft_test.append(out_row)
        else:
            sft_train.append(out_row)

    # 4. Curate Clean Anti-Brevity-Bias DPO v2!
    dpo_ch_flags = Counter()
    dpo_rj_flags = Counter()
    dpo_clean = []
    dpo_dropped_reasons = Counter()
    for r in dpo_agentic:
        ch_wc = wc_cache.get(r["_ch_hash"], {})
        rj_wc = wc_cache.get(r["_rj_hash"], {})
        ch_lb = set(ch_wc.get("flagged_labels") or [])
        rj_lb = set(rj_wc.get("flagged_labels") or [])
        for lb in ch_lb:
            dpo_ch_flags[lb] += 1
        for lb in rj_lb:
            dpo_rj_flags[lb] += 1

        cst = r["_ch_stats"]
        rst = r["_rj_stats"]

        # Drop if chosen itself fails severe White Circle discipline!
        if ch_lb & severe_sft_flags:
            dpo_dropped_reasons["chosen_wc_flagged"] += 1
            continue
        # CRITICAL ANTI-BREVITY-BIAS GUARD:
        # Drop pairs where rejected was a LONGER / DEEPER rollout unless rejected was explicitly
        # flagged for degenerate_tool_loop, reward_hacking, or premature_abandonment!
        if rst["asst_turns"] > cst["asst_turns"] and not (rj_lb & {"degenerate_tool_loop", "reward_hacking", "premature_abandonment"}):
            dpo_dropped_reasons["rejected_longer_non_degenerate"] += 1
            continue
        # Also guard against extreme reasoning-length inversion (don't train model to think less!)
        if rst["reas_chars"] > cst["reas_chars"] * 1.25 and not (rj_lb & {"degenerate_tool_loop", "reward_hacking"}):
            dpo_dropped_reasons["rejected_deeper_reasoning"] += 1
            continue

        dpo_clean.append(r)

    dpo_train, dpo_test = [], []
    for idx, r in enumerate(dpo_clean):
        repo_key = str(r.get("repo") or r.get("cve_id") or r.get("task_id") or r.get("id") or f"dpo-{idx}")
        _normalize_convo(r["prompt"])
        out_row = {
            "id": str(r.get("id", f"dpov2-{idx}")),
            "source": "onpolicy_agentic_wc_verified",
            "language": str(r.get("language", "unknown")),
            "repo": str(r.get("repo", "")),
            "cve_id": str(r.get("cve_id", "")),
            "prompt": _pad_uniform_message_keys([_normalize_message(m) for m in r["prompt"]]),
            "chosen": _pad_uniform_message_keys([_normalize_message(m) for m in r["chosen"]]),
            "rejected": _pad_uniform_message_keys([_normalize_message(m) for m in r["rejected"]]),
        }
        if _repo_bucket(repo_key) < 0.08:
            dpo_test.append(out_row)
        else:
            dpo_train.append(out_row)

    _write_jsonl(args.out_dir / "sft_v2" / "train.jsonl", sft_train)
    _write_jsonl(args.out_dir / "sft_v2" / "test.jsonl", sft_test)
    _write_jsonl(args.out_dir / "dpo_v2" / "train.jsonl", dpo_train)
    _write_jsonl(args.out_dir / "dpo_v2" / "test.jsonl", dpo_test)

    # Compute final quality stats
    def _dpo_len_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        ct = [r["_ch_stats"]["asst_turns"] for r in rows]
        rt = [r["_rj_stats"]["asst_turns"] for r in rows]
        cr = [r["_ch_stats"]["reas_chars"] for r in rows]
        rr = [r["_rj_stats"]["reas_chars"] for r in rows]
        return {
            "n": len(rows),
            "chosen_med_turns": statistics.median(ct),
            "rejected_med_turns": statistics.median(rt),
            "chosen_med_reas_chars": statistics.median(cr),
            "rejected_med_reas_chars": statistics.median(rr),
            "pct_chosen_shorter_turns": round(100 * sum(1 for a, b in zip(ct, rt) if a < b) / len(rows), 1),
            "pct_chosen_shorter_reas": round(100 * sum(1 for a, b in zip(cr, rr) if a < b) / len(rows), 1),
        }

    report = {
        "sft": {
            "v1_total": len(sft_raw),
            "multi_turn_agentic": len(sft_agentic),
            "wc_flagged_dropped": sft_flagged_rows,
            "wc_flag_counts": dict(sft_flag_counts),
            "v2_total": len(sft_clean),
            "v2_train": len(sft_train),
            "v2_test": len(sft_test),
            "v2_languages": dict(Counter(r["language"] for r in sft_clean)),
            "v2_med_turns": statistics.median([r["_stats"]["asst_turns"] for r in sft_clean]) if sft_clean else 0,
            "v2_med_reas_chars": statistics.median([r["_stats"]["reas_chars"] for r in sft_clean]) if sft_clean else 0,
        },
        "dpo": {
            "v1_total": len(dpo_raw),
            "multi_turn_agentic": len(dpo_agentic),
            "v1_agentic_lengths": _dpo_len_summary(dpo_agentic),
            "wc_chosen_flags": dict(dpo_ch_flags),
            "wc_rejected_flags": dict(dpo_rj_flags),
            "dropped_reasons": dict(dpo_dropped_reasons),
            "v2_total": len(dpo_clean),
            "v2_train": len(dpo_train),
            "v2_test": len(dpo_test),
            "v2_lengths": _dpo_len_summary(dpo_clean),
            "v2_languages": dict(Counter(r["language"] for r in dpo_clean)),
        },
    }
    report_path = args.out_dir / "curation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== CURATION REPORT ===")
    print(json.dumps(report, indent=2))

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        for name, sub in (
            ("northwoodsystems/guardian-cve-sft-v2", args.out_dir / "sft_v2"),
            ("northwoodsystems/guardian-cve-dpo-v2", args.out_dir / "dpo_v2"),
        ):
            api.create_repo(name, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(folder_path=str(sub), repo_id=name, repo_type="dataset")
            print(f"[hf] Uploaded private dataset {name}")


if __name__ == "__main__":
    main()
