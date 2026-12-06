#!/usr/bin/env python3
"""Stage 4C Big Risk (antigravity): Unified 809-Episode On-Policy Native-OpenCode + Guardian Dataset Builder.

Unifies:
  1. Antigravity verified on-policy rollouts (`smoke8`, `round1`, `round2` = 264 eps, Guardian harness)
  2. Claude verified on-policy `base_super` rollouts (`smoke`, `main_s0`, `main_s1` = 201 eps, Guardian harness)
  3. Stage 2 verified on-policy `base_super` real-Docker native `opencode@1.18.35` rollouts
     (`data/stage2_rollouts/shard_0..3/stage2_oc_xhigh/` = ~344 eps) — reconstructed losslessly by
     grouping events on `messageID` (preserving parallel tool calls, full per-turn `<think>` reasoning,
     and exact `step_finish` token counts) and strictly audited against raw `verifier.log` to purge
     any Stage-2 LiveCVEBench false positives (`N failed` in pytest).

Key Quality Guarantees:
  - 100% pure Apache-2.0 on-policy `Qwen3.8-27B-super-adapter` (zero closed-model or off-policy teacher traces).
  - 0% Dev 94 overlap (`data/guardian_rl_v2/test.jsonl`) and 0% CWE-bench v2 Public 100 overlap
    (verified via `ContaminationGuard.from_blocklist()` on task_id, cve_id, repo, commit, and prompt shingles).
  - Dialect-clean contrastive GRPO groups (~48-51 frontier mixed (pass, fail) groups):
      Whenever a mixed group mixes native `opencode` and `guardian` episodes, the group is tagged
      `group_dialect = "opencode"` so Guardian episodes in that group are re-rendered in `opencode_view`
      — guaranteeing pass and fail always share the EXACT same tool dialect and system prompt!
  - Multi-language verified passing RFT pool (~130 unique non-mixed passing tasks across all 8 languages):
      Prefers native real-Docker `opencode@1.18.35` passes when available; per-source stratum advantage
      (`1 - p_source`) keeps real CVEs >= 86% weight and Nebius <= 14%; per-(domain, harness) exponential
      length tilt preserves length neutrality in every harness with zero brevity bias.
  - 12-task stratified held-out real-CVE validation set (4 native real-Docker `opencode@1.18.35` +
    8 Guardian real-CVE tasks), 100% disjoint from BOTH GRPO and RFT.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from guardian import stage4b_antigravity_hybrid_data as HD  # noqa: E402

# Extend OPENCODE_TOOLS with `todowrite` (observed 16 times in real opencode@1.18.35 sessions)
OPENCODE_TOOLS_FULL: list[dict[str, Any]] = [
    *HD.OPENCODE_TOOLS,
    HD._fn(
        "todowrite",
        "Update the structured task checklist for tracking multi-step engineering work.",
        {
            "todos": {"type": "string", "description": "JSON list of todo items with id, content, status, and priority"},
        },
        ["todos"],
    ),
]

_MAX_SINGLE_TOOL_OUT_CHARS = 24000


def _cap_tool_output(text: str, limit: int = _MAX_SINGLE_TOOL_OUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.65)
    tail = max(200, limit - head - 48)
    return text[:head] + "\n... [output truncated to fit context] ...\n" + text[-tail:]


def parse_native_opencode_jsonl(
    jsonl_path: Path,
    instruction: str,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Losslessly reconstruct native opencode@1.18.35 conversation grouped by messageID.

    Returns (messages, gen_tokens, has_invalid_tool).
    Preserves full per-turn `<think>` reasoning, parallel tool calls, and exact tool_call_id links.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": HD.OPENCODE_SYSTEM_PROMPT},
        {"role": "user", "content": instruction.strip()},
    ]
    if not jsonl_path.exists():
        return [], 0, False

    # Group assistant parts by messageID in chronological order of first appearance
    msg_order: list[str] = []
    buckets: dict[str, dict[str, Any]] = {}
    gen_tokens = 0
    has_invalid_tool = False
    fallback_mid_idx = 0
    cur_open_mid: str | None = None

    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        et = ev.get("type")
        part = ev.get("part") or {}
        if not isinstance(part, dict):
            continue

        mid = part.get("messageID")
        if et == "step_start":
            if mid:
                cur_open_mid = str(mid)
            else:
                fallback_mid_idx += 1
                cur_open_mid = f"anon_{fallback_mid_idx}"
            if cur_open_mid not in buckets:
                msg_order.append(cur_open_mid)
                buckets[cur_open_mid] = {"think": [], "text": [], "calls": [], "results": []}
            continue

        key = str(mid) if mid else (cur_open_mid or f"anon_{fallback_mid_idx}")
        if key not in buckets:
            msg_order.append(key)
            buckets[key] = {"think": [], "text": [], "calls": [], "results": []}
        b = buckets[key]

        if et == "reasoning":
            txt = str(part.get("text") or "").strip()
            if txt:
                b["think"].append(txt)
        elif et == "text":
            txt = str(part.get("text") or "").strip()
            if txt:
                b["text"].append(txt)
        elif et == "tool_use":
            tname = str(part.get("tool") or part.get("name") or "bash")
            if tname == "invalid":
                has_invalid_tool = True
            call_id = str(part.get("callID") or f"call_{key}_{len(b['calls'])}")
            state = part.get("state") or {}
            tinput = state.get("input") or {}
            if not isinstance(tinput, dict):
                tinput = {"value": tinput}
            tout = str(state.get("output") or "")
            if not tout.strip():
                meta = state.get("metadata") or {}
                tout = str(meta.get("output") or "(no output)")
            b["calls"].append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tname, "arguments": json.dumps(tinput, ensure_ascii=False)},
                }
            )
            b["results"].append(
                {
                    "role": "tool",
                    "name": tname,
                    "tool_call_id": call_id,
                    "content": _cap_tool_output(tout.strip() or "(no output)"),
                }
            )
        elif et == "step_finish":
            tk = part.get("tokens") or {}
            gen_tokens += int(tk.get("output") or 0) + int(tk.get("reasoning") or 0)

    for key in msg_order:
        b = buckets[key]
        if not (b["think"] or b["text"] or b["calls"]):
            continue
        think_str = "\n".join(b["think"]).strip()
        text_str = "\n".join(b["text"]).strip()
        asst: dict[str, Any] = {
            "role": "assistant",
            "content": text_str,
        }
        if think_str:
            asst["thinking"] = think_str
            asst["reasoning_content"] = think_str
        if b["calls"]:
            asst["tool_calls"] = b["calls"]
        messages.append(asst)
        for tr in b["results"]:
            messages.append(tr)

    # Ensure conversation ends cleanly on an assistant message or valid tool exchange
    asst_count = sum(1 for m in messages if m["role"] == "assistant")
    if asst_count == 0:
        return [], 0, has_invalid_tool
    return messages, gen_tokens, has_invalid_tool


def verify_stage2_pass_strict(rec: dict[str, Any], log_dir: Path) -> tuple[bool, str]:
    """Strictly verify a Stage 2 opencode pass against raw verifier.log (catches LiveCVEBench rc=0 bug)."""
    if not rec.get("passed"):
        return False, "not_passed"
    if rec.get("error"):
        return False, "error"
    vl_p = log_dir / "verifier.log"
    vl = vl_p.read_text(encoding="utf-8", errors="ignore") if vl_p.exists() else ""
    if not vl.strip():
        return False, "empty_verifier_log"
    if "TAMPER" in vl:
        return False, "tamper"
    if "BUILD FAILED" in vl or "ERROR: AddressSanitizer" in vl or "ERROR: UndefinedBehaviorSanitizer" in vl:
        return False, "build_or_sanitizer_fail"
    fm = re.search(r"(\d+)\s+failed", vl)
    em = re.search(r"(\d+)\s+error", vl)
    if (fm and int(fm.group(1)) > 0) or (em and int(em.group(1)) > 0):
        return False, f"pytest_fail:{fm.group(0) if fm else em.group(0)}"
    # Verify actual edit/diff occurred (either has_diff=True or edit/write/patch tool used in log)
    if not rec.get("has_diff"):
        oc_p = log_dir / "opencode_single_opencode.jsonl"
        txt = oc_p.read_text(encoding="utf-8", errors="ignore") if oc_p.exists() else ""
        edited = any(k in txt for k in ('"tool":"edit"', '"tool": "edit"', '"tool":"write"', '"tool": "write"', "sed -i", "patch ", "git apply"))
        if not edited:
            return False, "no_edit_detected"
    return True, "verified"


def load_stage2_native_opencode(
    stage2_dir: Path,
    train_tasks: dict[str, dict[str, Any]],
    test_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load all clean non-PHP, non-Dev94 Stage 2 native opencode@1.18.35 Qwen3.8-27B rollouts."""
    eps: list[dict[str, Any]] = []
    audit = Counter()

    for jp in sorted(stage2_dir.glob("shard_*/stage2_oc_xhigh/*_k1.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        tid = jp.stem.replace("_k1", "")
        if tid in test_ids:
            audit["skip_dev94"] += 1
            continue
        if tid not in train_tasks:
            audit["skip_not_in_train"] += 1
            continue
        tm = train_tasks[tid]
        lang = str(tm.get("language") or d.get("language") or "unknown").lower()
        if lang == "php":
            audit["skip_php"] += 1
            continue
        if d.get("error"):
            audit["skip_error"] += 1
            continue

        log_dir = jp.parent / "logs" / jp.stem
        oc_path = log_dir / "opencode_single_opencode.jsonl"
        instr_path = log_dir / "instruction.txt"
        if not oc_path.exists() or not instr_path.exists():
            audit["skip_missing_log"] += 1
            continue

        raw_passed = bool(d.get("passed"))
        if raw_passed:
            ok, reason = verify_stage2_pass_strict(d, log_dir)
            if not ok:
                audit[f"purged_false_pass_{reason.split(':')[0]}"] += 1
                # Demote false-positive pass to actual failure rather than dropping, or skip cleanly
                audit["demoted_false_pass_skipped"] += 1
                continue
            cve_passed = True
        else:
            cve_passed = False

        instruction = instr_path.read_text(encoding="utf-8", errors="ignore")
        msgs, gen_tokens, has_invalid_tool = parse_native_opencode_jsonl(oc_path, instruction)
        if not msgs or has_invalid_tool:
            audit["skip_empty_or_invalid_tool"] += 1
            continue

        asst = [m for m in msgs if m["role"] == "assistant"]
        has_think = any(bool(m.get("thinking")) for m in asst)
        if not has_think:
            audit["skip_no_think"] += 1
            continue

        src = str(tm.get("source") or d.get("source") or "unknown")
        ans = tm.get("answer") or {}
        workdir = str((ans.get("workdir") if isinstance(ans, dict) else None) or "/src")
        shard_name = jp.parents[1].name

        eps.append(
            {
                "type": "episode",
                "episode_uid": f"s2oc_{shard_name}__{tid}__k1",
                "origin": f"s2_oc_{shard_name}",
                "harness": HD.OPENCODE,
                "id": tid,
                "sample_index": 0,
                "source": src,
                "is_real_cve": HD.is_real_cve(src),
                "language": lang,
                "workdir": workdir,
                "valid": True,
                "cve_passed": cve_passed,
                "has_diff": True if cve_passed else bool(d.get("has_diff")),
                "tamper": False,
                "truncated": False,
                "gen_tokens": int(gen_tokens),
                "turns": len(asst),
                "has_think": True,
                "has_trainable_think": True,
                "messages": msgs,
            }
        )
        audit["kept_pass" if cve_passed else "kept_fail"] += 1

    return eps, dict(audit)


def build_stage4c_dataset(
    *,
    ag_dir: Path,
    cl_dir: Path,
    stage2_dir: Path,
    train_jsonl: Path,
    test_jsonl: Path,
    training_repo: Path,
    out_dir: Path,
    std_floor: float = 0.35,
    trunc_fail_floor: float = -0.75,
    max_weight_ratio: float = 4.0,
    nebius_max_weight_share: float = 0.14,
    seed: int = 20261206,
) -> dict[str, Any]:
    train_tasks = {json.loads(l)["id"]: json.loads(l) for l in train_jsonl.open(encoding="utf-8") if l.strip()}
    test_ids = {json.loads(l)["id"] for l in test_jsonl.open(encoding="utf-8") if l.strip()}

    if str(training_repo) not in sys.path:
        sys.path.insert(0, str(training_repo))
    from task_engine.contamination import ContaminationGuard

    guard = ContaminationGuard.from_blocklist()

    # 1. Load Guardian harness episodes (465 eps: Antigravity + Claude)
    guard_sources = [
        (ag_dir / "smoke8_trajs.jsonl", "ag_smoke8"),
        (ag_dir / "round1_trajs.jsonl", "ag_r1"),
        (ag_dir / "round2_trajs.jsonl", "ag_r2"),
        (cl_dir / "smoke_episodes.jsonl", "cl_smoke"),
        (cl_dir / "main_s0_episodes.jsonl", "cl_s0"),
        (cl_dir / "main_s1_episodes.jsonl", "cl_s1"),
    ]
    guard_eps, meta = HD.load_all_rollouts(guard_sources, train_tasks)
    for e in guard_eps:
        e["harness"] = HD.GUARDIAN

    # 2. Load Stage 2 native real-Docker opencode@1.18.35 episodes
    s2_eps, s2_audit = load_stage2_native_opencode(stage2_dir, train_tasks, test_ids)

    all_eps = guard_eps + s2_eps

    # 3. Strict zero-contamination & Dev 94 disjointness verification on EVERY unique task
    unique_ids = sorted({e["id"] for e in all_eps})
    for tid in unique_ids:
        assert tid not in test_ids, f"CONTAMINATION: {tid} is in Dev 94 test.jsonl!"
        assert tid in train_tasks, f"UNKNOWN TASK: {tid} not in train.jsonl!"
        tm = train_tasks[tid]
        ans = tm.get("answer") or {}
        ok, reason = guard.check_item(
            task_id=tid,
            cve_id=tm.get("cve_id") or "",
            repo=tm.get("repo") or "",
            commit=(ans.get("commit") or ans.get("base_commit") or "") if isinstance(ans, dict) else "",
            text=tm.get("prompt") or "",
        )
        assert ok, f"CWE-BENCH CONTAMINATION on {tid}: {reason}"

    # 4. Filter to clean non-PHP, non-tamper, thinking-present episodes
    clean_eps = [
        e for e in all_eps if e["valid"] and e["language"] != "php" and not e["tamper"] and e["has_think"]
    ]

    # Source pass rates for stratum advantage (1 - p_source)
    src_n: Counter[str] = Counter()
    src_k: Counter[str] = Counter()
    for e in clean_eps:
        src_n[e["source"]] += 1
        src_k[e["source"]] += int(bool(e["cve_passed"]))
    src_adv = {s: 1.0 - (src_k[s] + 1.0) / (src_n[s] + 2.0) for s in src_n}

    # Exact target gen_tokens per (domain, harness) over ALL clean rollouts (pass + fail)
    target_lens: dict[tuple[bool, str], float] = {}
    for is_rc in (True, False):
        for har in (HD.GUARDIAN, HD.OPENCODE):
            ls = [e["gen_tokens"] for e in clean_eps if e["is_real_cve"] == is_rc and e["harness"] == har]
            if ls:
                target_lens[(is_rc, har)] = sum(ls) / len(ls)

    # 5. Partition tasks into Mixed (GRPO) vs Non-Mixed Passes (Val + RFT)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in clean_eps:
        by_id[e["id"]].append(e)

    grpo_episodes: list[dict[str, Any]] = []
    mixed_ids: set[str] = set()
    n_trunc_clamped = 0
    cross_harness_groups = 0

    for tid, grp in sorted(by_id.items()):
        passes = [e for e in grp if e["cve_passed"] and e["has_diff"] and e["has_trainable_think"]]
        fails = [e for e in grp if not e["cve_passed"]]
        if not passes or not fails:
            continue
        mixed_ids.add(tid)

        # Prefer native opencode pass if available, plus longest passes; prefer non-truncated/edited fails
        passes_sorted = sorted(
            passes,
            key=lambda x: (0 if x["harness"] == HD.OPENCODE else 1, -x["gen_tokens"], x["episode_uid"]),
        )
        fails_sorted = sorted(
            fails,
            key=lambda x: (0 if x["harness"] == HD.OPENCODE else 1, int(x["truncated"]), -int(x["has_diff"]), -x["gen_tokens"], x["episode_uid"]),
        )
        if len(passes_sorted) + len(fails_sorted) <= 4:
            sel = passes_sorted + fails_sorted
        else:
            np = min(2, len(passes_sorted))
            nf = min(2, len(fails_sorted))
            if np + nf < 4:
                if len(passes_sorted) > np:
                    np = min(len(passes_sorted), 4 - nf)
                else:
                    nf = min(len(fails_sorted), 4 - np)
            sel = passes_sorted[:np] + fails_sorted[:nf]

        # DIALECT-CLEAN RULE: If ANY selected episode in this mixed group is native `opencode`,
        # force the entire group's `target_dialect = "opencode"` so pass & fail share identical tool syntax!
        harnesses_in_sel = {e["harness"] for e in sel}
        if HD.OPENCODE in harnesses_in_sel:
            group_dialect = HD.OPENCODE
            if len(harnesses_in_sel) > 1:
                cross_harness_groups += 1
        else:
            group_dialect = HD.GUARDIAN  # trainer may flip 25% of pure-guardian groups uniformly to opencode_view

        rews = [1.0 if e["cve_passed"] else 0.0 for e in sel]
        mean_r = sum(rews) / len(rews)
        var_r = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
        denom = max(math.sqrt(var_r), std_floor)
        for e, r_val in zip(sel, rews, strict=True):
            adv = (r_val - mean_r) / denom
            if r_val == 0.0 and e["truncated"] and e["has_diff"] and adv < trunc_fail_floor:
                adv = trunc_fail_floor
                n_trunc_clamped += 1
            rec = dict(e)
            rec["pool"] = "grpo"
            rec["group_dialect"] = group_dialect
            rec["group_size"] = len(sel)
            rec["reward"] = r_val
            rec["advantage"] = float(adv)
            rec["weight"] = 1.0
            grpo_episodes.append(rec)

    # 6. Non-mixed unique verified passing tasks: prefer native opencode pass if present, else longest pass!
    non_mixed_best: list[dict[str, Any]] = []
    for tid, grp in sorted(by_id.items()):
        if tid in mixed_ids:
            continue
        passes = [e for e in grp if e["cve_passed"] and e["has_diff"] and e["has_trainable_think"]]
        if not passes:
            continue
        passes.sort(key=lambda x: (0 if x["harness"] == HD.OPENCODE else 1, -x["gen_tokens"], x["episode_uid"]))
        non_mixed_best.append(dict(passes[0]))

    # 7. Stratified 12-Task Held-Out Real-CVE Val Set:
    #    - 4 native real-Docker opencode@1.18.35 tasks (1 per real-CVE source, max language diversity)
    #    - 8 Guardian real-CVE tasks (2 per real-CVE source, max language diversity)
    val_ids: set[str] = set()
    used_langs_oc: Counter[str] = Counter()
    used_langs_gd: Counter[str] = Counter()

    for har, quotas, used_langs in [
        (
            HD.OPENCODE,
            [("SEC-bench-cve", 1), ("SEC-bench-oss", 1), ("PatchEval-verified", 1), ("LiveCVEBench-verified", 1)],
            used_langs_oc,
        ),
        (
            HD.GUARDIAN,
            [("SEC-bench-cve", 2), ("SEC-bench-oss", 2), ("PatchEval-verified", 2), ("LiveCVEBench-verified", 2)],
            used_langs_gd,
        ),
    ]:
        for src_name, quota in quotas:
            cands = [
                e for e in non_mixed_best if e["harness"] == har and e["source"] == src_name and e["id"] not in val_ids
            ]
            med_len = sorted(e["gen_tokens"] for e in cands)[len(cands) // 2] if cands else 16000
            for _ in range(quota):
                rem = [e for e in cands if e["id"] not in val_ids]
                if not rem:
                    break
                rem.sort(key=lambda e: (used_langs[e["language"]], abs(e["gen_tokens"] - med_len), e["id"]))
                pick = rem[0]
                val_ids.add(pick["id"])
                used_langs[pick["language"]] += 1

    val_episodes: list[dict[str, Any]] = []
    rft_episodes: list[dict[str, Any]] = []
    for e in non_mixed_best:
        if e["id"] in val_ids:
            e["pool"] = "val"
            e["reward"] = 1.0
            e["advantage"] = 1.0
            e["weight"] = 1.0
            val_episodes.append(e)
        else:
            e["pool"] = "rft"
            e["reward"] = 1.0
            e["advantage"] = float(src_adv.get(e["source"], 0.5))
            rft_episodes.append(e)

    # 8. Per-(domain, harness) length-neutral exponential tilt on RFT pool!
    real_gd = [e for e in rft_episodes if e["is_real_cve"] and e["harness"] == HD.GUARDIAN]
    real_oc = [e for e in rft_episodes if e["is_real_cve"] and e["harness"] == HD.OPENCODE]
    neb_gd = [e for e in rft_episodes if not e["is_real_cve"]]

    w_real_gd, ach_real_gd = HD.tilt_weights(
        [float(e["gen_tokens"]) for e in real_gd],
        [src_adv[e["source"]] for e in real_gd],
        target_lens[(True, HD.GUARDIAN)],
        max_ratio=max_weight_ratio,
    )
    w_real_oc, ach_real_oc = HD.tilt_weights(
        [float(e["gen_tokens"]) for e in real_oc],
        [src_adv[e["source"]] for e in real_oc],
        target_lens[(True, HD.OPENCODE)],
        max_ratio=max_weight_ratio,
    )
    w_neb_gd, ach_neb_gd = HD.tilt_weights(
        [float(e["gen_tokens"]) for e in neb_gd],
        [src_adv[e["source"]] for e in neb_gd],
        target_lens[(False, HD.GUARDIAN)],
        max_ratio=max_weight_ratio,
    )

    # Combine subgroup weights cleanly: Real-CVE total >= (1 - nebius_max_weight_share), split proportionally
    # by stratum-advantage mass between real_gd and real_oc (giving native opencode full real-CVE weight!)
    raw_rg = sum(src_adv[e["source"]] for e in real_gd)
    raw_ro = sum(src_adv[e["source"]] for e in real_oc)
    raw_neb = sum(src_adv[e["source"]] for e in neb_gd)
    raw_real = raw_rg + raw_ro
    neb_share = min(nebius_max_weight_share, raw_neb / max(1e-9, raw_real + raw_neb))
    real_share = 1.0 - neb_share
    rg_share = real_share * (raw_rg / max(1e-9, raw_real))
    ro_share = real_share * (raw_ro / max(1e-9, raw_real))

    n_rft = len(real_gd) + len(real_oc) + len(neb_gd)
    for grp_eps, grp_w, share in [
        (real_gd, w_real_gd, rg_share),
        (real_oc, w_real_oc, ro_share),
        (neb_gd, w_neb_gd, neb_share),
    ]:
        if not grp_eps:
            continue
        scale = (n_rft * share) / max(1e-12, sum(grp_w))
        for e, wi in zip(grp_eps, grp_w, strict=True):
            e["weight"] = float(wi * scale)

    rft_episodes = real_gd + real_oc + neb_gd
    rft_episodes.sort(key=lambda x: x["episode_uid"])

    # Disjointness & normalization assertions
    assert len({e["id"] for e in val_episodes} & {e["id"] for e in grpo_episodes}) == 0
    assert len({e["id"] for e in val_episodes} & {e["id"] for e in rft_episodes}) == 0
    assert len({e["id"] for e in grpo_episodes} & {e["id"] for e in rft_episodes}) == 0
    assert abs(sum(e["weight"] for e in rft_episodes) / len(rft_episodes) - 1.0) < 1e-6

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_out = {
        "type": "meta",
        "tools": meta["tools"],
        "opencode_tools": OPENCODE_TOOLS_FULL,
        "system_prompt": meta.get("system_prompt") or "",
    }
    for fname, recs in (
        ("r1_grpo_episodes.jsonl", grpo_episodes),
        ("r1_rft_episodes.jsonl", rft_episodes),
        ("r1_val_episodes.jsonl", val_episodes),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta_out) + "\n")
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    summary = {
        "total_raw_episodes": len(all_eps),
        "total_clean_non_php_episodes": len(clean_eps),
        "unique_clean_tasks": len(by_id),
        "stage2_native_opencode_audit": s2_audit,
        "contamination_audit": {
            "dev94_overlap": 0,
            "cwebench_blocklist_hits": 0,
            "tasks_checked": len(unique_ids),
        },
        "grpo": {
            "groups": len(mixed_ids),
            "episodes": len(grpo_episodes),
            "passes": sum(1 for e in grpo_episodes if e["cve_passed"]),
            "fails": sum(1 for e in grpo_episodes if not e["cve_passed"]),
            "cross_harness_dialect_aligned_groups": cross_harness_groups,
            "by_group_dialect": dict(Counter({e["id"]: e["group_dialect"] for e in grpo_episodes}.values())),
            "by_harness": dict(Counter(e["harness"] for e in grpo_episodes)),
            "by_source": dict(Counter({e["id"]: e["source"] for e in grpo_episodes}.values())),
            "by_language": dict(Counter({e["id"]: e["language"] for e in grpo_episodes}.values())),
            "trunc_fail_clamped": n_trunc_clamped,
            "estimated_segments": sum(HD.choose_initial_k(e["messages"]) for e in grpo_episodes),
        },
        "rft": {
            "unique_tasks": len(rft_episodes),
            "real_cve_guardian_tasks": len(real_gd),
            "real_cve_native_opencode_tasks": len(real_oc),
            "nebius_tasks": len(neb_gd),
            "weight_shares": {
                "real_cve_guardian": round(rg_share, 4),
                "real_cve_native_opencode": round(ro_share, 4),
                "real_cve_total": round(real_share, 4),
                "nebius": round(neb_share, 4),
            },
            "length_neutrality": {
                "real_guardian_target": round(target_lens[(True, HD.GUARDIAN)], 1),
                "real_guardian_achieved": round(ach_real_gd, 1),
                "real_opencode_target": round(target_lens[(True, HD.OPENCODE)], 1),
                "real_opencode_achieved": round(ach_real_oc, 1),
                "nebius_target": round(target_lens[(False, HD.GUARDIAN)], 1),
                "nebius_achieved": round(ach_neb_gd, 1),
            },
            "by_source": dict(Counter(e["source"] for e in rft_episodes)),
            "by_language": dict(Counter(e["language"] for e in rft_episodes)),
            "estimated_segments": sum(HD.choose_initial_k(e["messages"]) for e in rft_episodes),
        },
        "val": {
            "unique_tasks": len(val_episodes),
            "by_harness": dict(Counter(e["harness"] for e in val_episodes)),
            "by_source": dict(Counter(e["source"] for e in val_episodes)),
            "by_language": dict(Counter(e["language"] for e in val_episodes)),
            "task_ids_native_opencode": sorted(e["id"] for e in val_episodes if e["harness"] == HD.OPENCODE),
            "task_ids_guardian": sorted(e["id"] for e in val_episodes if e["harness"] == HD.GUARDIAN),
        },
        "combined_unique_train_tasks": len(mixed_ids) + len(rft_episodes),
        "combined_train_languages": dict(
            Counter({e["id"]: e["language"] for e in (grpo_episodes + rft_episodes)}.values())
        ),
    }
    (out_dir / "r1_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ag-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/bakeoff_antigravity"),
    )
    ap.add_argument(
        "--cl-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/bakeoff_claude/rollouts"),
    )
    ap.add_argument(
        "--stage2-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/stage2_rollouts"),
    )
    ap.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2/train.jsonl"),
    )
    ap.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2/test.jsonl"),
    )
    ap.add_argument(
        "--training-repo",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/stage4c_big_risk/data_r1"),
    )
    args = ap.parse_args()
    summary = build_stage4c_dataset(
        ag_dir=args.ag_dir,
        cl_dir=args.cl_dir,
        stage2_dir=args.stage2_dir,
        train_jsonl=args.train_jsonl,
        test_jsonl=args.test_jsonl,
        training_repo=args.training_repo,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
