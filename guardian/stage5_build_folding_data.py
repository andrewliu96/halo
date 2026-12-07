#!/usr/bin/env python3
"""Stage 5 CWE-Native Data-Space Contrast Folding Dataset Builder.

Folds on-policy native `opencode@1.18.35` rollouts from BOTH:
  - Wave 2A (`base_super`, `33/100` on CWE-bench Public 100 — strong on C++/Java multi-file apps)
  - Wave 2B (`big-risk-r2-soup`, `32/100` on CWE-bench Public 100, `42/100` union — strong on Go/Rust/Python)

on our newly synthesized, 4-gate leave-one-out verified Stage 5 CWE-Native multi-file apps, plus
a `20%` weight anchor of real-CVE native-`opencode@1.18.35` OSS trajectories (strictly disjoint from
CWE-bench Public 100, Dev 94, and held-out Stage 5 val tasks).

Outputs (`--out-dir`):
  - `s5_grpo_episodes.jsonl`   (~80% weight Stage 5 folded cross-policy contrast groups + ~20% real-CVE OSS anchor)
  - `s5_rft_episodes.jsonl`    (~80% weight Stage 5 all-pass multi-file tasks + ~20% real-CVE OSS anchor, length-neutral)
  - `s5_val_episodes.jsonl`    (held-out Stage 5 CWE-Native val tasks + real-CVE val anchor; strictly disjoint from train!)
  - `s5_folding_summary.json`  (full head-to-head scorecard, 2x2 folding matrix by language, length & contamination audits)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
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
from guardian import stage4c_antigravity_data as D4C  # noqa: E402


def _load_eps(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {}
    eps: list[dict[str, Any]] = []
    if not path.exists():
        return eps, meta
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "meta":
                meta = meta or r
            elif r.get("type") == "episode":
                eps.append(r)
    return eps, meta


def _clean_ep(e: dict[str, Any], blocked_ids: set[str]) -> bool:
    tid = str(e.get("id") or "").lower()
    if not tid or tid in blocked_ids:
        return False
    if not e.get("valid") or e.get("tamper") or not e.get("has_think"):
        return False
    if str(e.get("language") or "").lower() == "php":
        return False
    return bool(e.get("messages"))


def _compute_head_to_head(
    base_by_id: dict[str, list[dict[str, Any]]],
    br_by_id: dict[str, list[dict[str, Any]]],
    task_ids: list[str],
) -> dict[str, Any]:
    by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    overall: Counter[str] = Counter()
    base_turns, br_turns = [], []
    base_toks, br_toks = [], []

    for tid in task_ids:
        b_eps = base_by_id.get(tid, [])
        r_eps = br_by_id.get(tid, [])
        if not b_eps and not r_eps:
            continue
        lang = str((b_eps or r_eps)[0].get("language") or "unknown").lower()
        b_pass = any(e["cve_passed"] and e["has_diff"] for e in b_eps)
        r_pass = any(e["cve_passed"] and e["has_diff"] for e in r_eps)
        b_k1 = bool(b_eps and b_eps[0]["cve_passed"] and b_eps[0]["has_diff"])
        r_k1 = bool(r_eps and r_eps[0]["cve_passed"] and r_eps[0]["has_diff"])

        for c in (overall, by_lang[lang]):
            c["tasks"] += 1
            c["base_pass_any"] += int(b_pass)
            c["bigrisk_pass_any"] += int(r_pass)
            c["union_pass_any"] += int(b_pass or r_pass)
            c["base_pass_k1"] += int(b_k1)
            c["bigrisk_pass_k1"] += int(r_k1)
            c["base_trials"] += len(b_eps)
            c["base_trial_passes"] += sum(1 for e in b_eps if e["cve_passed"] and e["has_diff"])
            c["bigrisk_trials"] += len(r_eps)
            c["bigrisk_trial_passes"] += sum(1 for e in r_eps if e["cve_passed"] and e["has_diff"])
            if b_pass and r_pass:
                c["both_pass"] += 1
            elif b_pass and not r_pass:
                c["base_only_wins"] += 1
            elif r_pass and not b_pass:
                c["bigrisk_only_wins"] += 1
            else:
                c["both_fail"] += 1

        base_turns.extend(e["turns"] for e in b_eps)
        br_turns.extend(e["turns"] for e in r_eps)
        base_toks.extend(e["gen_tokens"] for e in b_eps)
        br_toks.extend(e["gen_tokens"] for e in r_eps)

    def _fmt(c: Counter[str]) -> dict[str, Any]:
        n = max(1, c["tasks"])
        return {
            **dict(c),
            "base_trial_rate_pct": round(100.0 * c["base_trial_passes"] / max(1, c["base_trials"]), 2),
            "bigrisk_trial_rate_pct": round(100.0 * c["bigrisk_trial_passes"] / max(1, c["bigrisk_trials"]), 2),
            "base_pass2_pct": round(100.0 * c["base_pass_any"] / n, 2),
            "bigrisk_pass2_pct": round(100.0 * c["bigrisk_pass_any"] / n, 2),
            "union_pass_pct": round(100.0 * c["union_pass_any"] / n, 2),
        }

    return {
        "overall": _fmt(overall),
        "by_language": {lang: _fmt(cnt) for lang, cnt in sorted(by_lang.items())},
        "depth": {
            "base_mean_turns": round(statistics.mean(base_turns), 2) if base_turns else 0.0,
            "bigrisk_mean_turns": round(statistics.mean(br_turns), 2) if br_turns else 0.0,
            "base_mean_gen_tokens": round(statistics.mean(base_toks), 1) if base_toks else 0.0,
            "bigrisk_mean_gen_tokens": round(statistics.mean(br_toks), 1) if br_toks else 0.0,
        },
    }


def _select_contrast_group(
    b_eps: list[dict[str, Any]],
    r_eps: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], float]:
    """Build a balanced up-to-4 episode cross-policy contrast group (passes vs fails).

    Returns `(contrast_kind, selected_episodes, group_weight)`.
    Prioritizes:
      1. `disagree_base_wins`    (`base_super` passes vs `big-risk-r2` fails) -> weight 1.25
      2. `disagree_bigrisk_wins` (`big-risk-r2` passes vs `base_super` fails) -> weight 1.25
      3. `mixed_both_policies`   (mixed within/across policies)               -> weight 1.00
    Prefers longer passing trajectories (anti-brevity-collapse) and non-truncated fails when available.
    """
    b_pass = sorted([e for e in b_eps if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
    b_fail = sorted([e for e in b_eps if not e["cve_passed"]], key=lambda x: (int(bool(x.get("truncated"))), -x["gen_tokens"]))
    r_pass = sorted([e for e in r_eps if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
    r_fail = sorted([e for e in r_eps if not e["cve_passed"]], key=lambda x: (int(bool(x.get("truncated"))), -x["gen_tokens"]))

    if b_pass and (len(b_pass) > len(r_pass)) and r_fail:
        sel = b_pass[:2] + r_fail[:2]
        if len(sel) < 4 and b_fail:
            sel.extend(b_fail[: 4 - len(sel)])
        return "disagree_base_wins", sel, 1.25

    if r_pass and (len(r_pass) > len(b_pass)) and b_fail:
        sel = r_pass[:2] + b_fail[:2]
        if len(sel) < 4 and r_fail:
            sel.extend(r_fail[: 4 - len(sel)])
        return "disagree_bigrisk_wins", sel, 1.25

    all_pass = sorted(b_pass + r_pass, key=lambda x: -x["gen_tokens"])
    all_fail = sorted(b_fail + r_fail, key=lambda x: (int(bool(x.get("truncated"))), -x["gen_tokens"]))
    if all_pass and all_fail:
        # Prefer one pass from each policy if both passed, plus up to 2 fails
        sel_p: list[dict[str, Any]] = []
        if b_pass:
            sel_p.append(b_pass[0])
        if r_pass:
            sel_p.append(r_pass[0])
        for e in all_pass:
            if len(sel_p) >= 2:
                break
            if e not in sel_p:
                sel_p.append(e)
        sel_f = all_fail[:2]
        sel = sel_p + sel_f
        if len(sel) < min(4, len(all_pass) + len(all_fail)):
            rem = [e for e in (all_pass + all_fail) if e not in sel]
            sel.extend(rem[: 4 - len(sel)])
        return "mixed_within_or_both", sel, 1.0

    return "none", [], 0.0


def build_stage5_folding_dataset(
    *,
    base_episodes_jsonl: Path,
    bigrisk_episodes_jsonl: Path,
    val_ids_json: Path,
    r1_dir: Path,
    r2_episodes_jsonl: Path,
    blocklist_json: Path,
    out_dir: Path,
    grpo_s5_weight_share: float = 0.55,
    rft_s5_weight_share: float = 0.75,
    std_floor: float = 0.35,
    trunc_fail_floor: float = -0.75,
    max_weight_ratio: float = 4.0,
    max_s5_grpo_groups: int = 75,
    max_anchor_grpo_groups: int = 22,
    max_anchor_rft_tasks: int = 28,
    seed: int = 20261206,
) -> dict[str, Any]:
    bl = json.loads(blocklist_json.read_text(encoding="utf-8"))
    blocked_ids = {str(x).lower() for x in (bl.get("task_ids") or [])}

    val_ids_raw = json.loads(val_ids_json.read_text(encoding="utf-8"))
    s5_val_ids = set(val_ids_raw if isinstance(val_ids_raw, list) else val_ids_raw.get("val_task_ids") or [])

    base_raw, base_meta = _load_eps(base_episodes_jsonl)
    br_raw, br_meta = _load_eps(bigrisk_episodes_jsonl)
    r1_grpo, r1_meta = _load_eps(r1_dir / "r1_grpo_episodes.jsonl")
    r1_rft, _ = _load_eps(r1_dir / "r1_rft_episodes.jsonl")
    r1_val, _ = _load_eps(r1_dir / "r1_val_episodes.jsonl")
    r2_raw, _ = _load_eps(r2_episodes_jsonl)

    r1_val_ids = {e["id"] for e in r1_val}
    all_val_ids = s5_val_ids | r1_val_ids

    clean_base = [e for e in base_raw if _clean_ep(e, blocked_ids)]
    clean_br = [e for e in br_raw if _clean_ep(e, blocked_ids)]

    base_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    br_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in clean_base:
        base_by_id[e["id"]].append(e)
    for e in clean_br:
        br_by_id[e["id"]].append(e)

    all_s5_ids = sorted(set(base_by_id) | set(br_by_id))
    train_s5_ids = [tid for tid in all_s5_ids if tid not in all_val_ids]
    val_s5_present = [tid for tid in all_s5_ids if tid in s5_val_ids]

    h2h_all = _compute_head_to_head(base_by_id, br_by_id, all_s5_ids)
    h2h_train = _compute_head_to_head(base_by_id, br_by_id, train_s5_ids)
    h2h_val = _compute_head_to_head(base_by_id, br_by_id, val_s5_present)

    # 1. Held-out Validation Set (`s5_val_episodes.jsonl`):
    #    - 1 passing native_opencode trajectory per passing Stage 5 val task (preferring the winning policy on disagreements, longest pass on ties)
    #    - PLUS existing r1_val (4 real-CVE native_opencode + 8 real-CVE guardian_served) as real-CVE regression canary
    val_out: list[dict[str, Any]] = []
    s5_val_added = 0
    s5_val_by_origin: Counter[str] = Counter()
    for tid in val_s5_present:
        b_pass = sorted([e for e in base_by_id.get(tid, []) if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
        r_pass = sorted([e for e in br_by_id.get(tid, []) if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
        chosen = None
        if b_pass and not r_pass:
            chosen = b_pass[0]
        elif r_pass and not b_pass:
            chosen = r_pass[0]
        elif b_pass and r_pass:
            # Alternate / prefer longest passing trajectory
            chosen = b_pass[0] if b_pass[0]["gen_tokens"] >= r_pass[0]["gen_tokens"] else r_pass[0]
        if chosen is not None:
            rec = dict(chosen)
            rec["pool"] = "val"
            rec["reward"] = 1.0
            rec["advantage"] = 1.0
            rec["weight"] = 1.0
            val_out.append(rec)
            s5_val_added += 1
            s5_val_by_origin[str(rec.get("origin") or "unknown")] += 1

    val_out.extend(dict(e) for e in r1_val)

    # 2. Folded Stage 5 GRPO Contrast Groups & All-Pass RFT Candidates
    rng = random.Random(seed)
    s5_grpo_candidates: list[tuple[int, str, str, list[dict[str, Any]], float]] = []
    s5_rft_raw: list[dict[str, Any]] = []
    contrast_counts: Counter[str] = Counter()

    for tid in train_s5_ids:
        b_eps = base_by_id.get(tid, [])
        r_eps = br_by_id.get(tid, [])
        kind, sel, gw = _select_contrast_group(b_eps, r_eps)
        if kind != "none" and sel:
            contrast_counts[kind] += 1
            # Priority 0: cross-policy disagreements (pure folding gold!), Priority 1: within-policy mixed
            prio = 0 if kind.startswith("disagree_") else 1
            s5_grpo_candidates.append((prio, tid, kind, sel, gw))
        else:
            b_pass = sorted([e for e in b_eps if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
            r_pass = sorted([e for e in r_eps if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
            all_pass = sorted(b_pass + r_pass, key=lambda x: -x["gen_tokens"])
            if all_pass:
                lang = str(all_pass[0].get("language") or "").lower()
                # Prefer base_super's deepest pass on C++/Go/JS/C (where base_super excels), deepest pass across both elsewhere
                chosen = b_pass[0] if (lang in ("cpp", "go", "javascript", "c") and b_pass) else all_pass[0]
                rec = dict(chosen)
                rec["pool"] = "rft"
                rec["reward"] = 1.0
                s5_rft_raw.append(rec)

    # Prioritize all cross-policy disagreement groups first, then stratified within-policy mixed up to max_s5_grpo_groups
    disagree_cands = [c for c in s5_grpo_candidates if c[0] == 0]
    mixed_cands = [c for c in s5_grpo_candidates if c[0] == 1]
    rng.shuffle(mixed_cands)
    if len(disagree_cands) + len(mixed_cands) > max_s5_grpo_groups:
        keep_mixed = max(0, max_s5_grpo_groups - len(disagree_cands))
        selected_s5_grpo = disagree_cands + mixed_cands[:keep_mixed]
        # Any dropped mixed task's best passing episode can still serve in RFT!
        for _, _tid, _k, sel, _gw in mixed_cands[keep_mixed:]:
            ps = sorted([e for e in sel if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
            if ps:
                rec = dict(ps[0])
                rec["pool"] = "rft"
                rec["reward"] = 1.0
                s5_rft_raw.append(rec)
    else:
        selected_s5_grpo = disagree_cands + mixed_cands

    s5_grpo_eps: list[dict[str, Any]] = []
    s5_grpo_ids: set[str] = set()
    trunc_clamped = 0
    for _prio, tid, kind, sel, gw in selected_s5_grpo:
        s5_grpo_ids.add(tid)
        rews = [1.0 if (e["cve_passed"] and e["has_diff"]) else 0.0 for e in sel]
        mean_r = sum(rews) / len(rews)
        var_r = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
        denom = max(math.sqrt(var_r), std_floor)
        for e, r_val in zip(sel, rews, strict=True):
            adv = (r_val - mean_r) / denom
            if r_val == 0.0 and e.get("truncated") and e.get("has_diff") and adv < trunc_fail_floor:
                adv = trunc_fail_floor
                trunc_clamped += 1
            rec = dict(e)
            rec["pool"] = "grpo"
            rec["contrast_kind"] = kind
            rec["group_dialect"] = HD.OPENCODE
            rec["group_size"] = len(sel)
            rec["reward"] = r_val
            rec["advantage"] = float(adv)
            rec["weight"] = float(gw)
            s5_grpo_eps.append(rec)

    # 3. Real-CVE Native-OpenCode OSS Anchor GRPO (~20% of total GRPO weight)
    clean_r2 = [
        e for e in r2_raw
        if _clean_ep(e, blocked_ids) and e.get("is_real_cve") and (e.get("harness") == HD.OPENCODE) and e["id"] not in all_val_ids
    ]
    r2_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in clean_r2:
        r2_by_id[e["id"]].append(e)

    anchor_grpo_groups: list[tuple[str, list[dict[str, Any]]]] = []
    anchor_grpo_ids: set[str] = set()
    for tid, grp in sorted(r2_by_id.items()):
        if tid in s5_grpo_ids or tid in all_val_ids:
            continue
        ps = sorted([e for e in grp if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
        fs = sorted([e for e in grp if not e["cve_passed"]], key=lambda x: (int(bool(x.get("truncated"))), -x["gen_tokens"]))
        if ps and fs:
            sel = ps[:2] + fs[:2]
            if len(sel) < min(4, len(ps) + len(fs)):
                rem = [e for e in (ps + fs) if e not in sel]
                sel.extend(rem[: 4 - len(sel)])
            anchor_grpo_groups.append((tid, sel))
            anchor_grpo_ids.add(tid)

    # Also top up anchor GRPO groups from R1 native-opencode/cross-harness real-CVE groups (especially JS/TS/Python) if needed
    r1_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in r1_grpo:
        if e["id"] not in all_val_ids and e["id"] not in s5_grpo_ids and e["id"] not in anchor_grpo_ids and e.get("is_real_cve") and str(e["id"]).lower() not in blocked_ids:
            if e.get("group_dialect") == HD.OPENCODE:
                r1_by_tid[e["id"]].append(e)

    r1_extra_ids = sorted(r1_by_tid.keys())
    rng.shuffle(r1_extra_ids)
    # Prioritize languages under-represented in R2 anchor (JS/TS/Python/C++/Java)
    r2_anchor_langs = Counter(grp[0]["language"] for _, grp in anchor_grpo_groups)
    r1_extra_ids.sort(key=lambda t: r2_anchor_langs.get(r1_by_tid[t][0]["language"], 0))
    for tid in r1_extra_ids:
        if len(anchor_grpo_groups) >= max_anchor_grpo_groups:
            break
        anchor_grpo_groups.append((tid, r1_by_tid[tid]))
        anchor_grpo_ids.add(tid)

    rng.shuffle(anchor_grpo_groups)
    anchor_grpo_groups = anchor_grpo_groups[:max_anchor_grpo_groups]
    anchor_grpo_ids = {tid for tid, _ in anchor_grpo_groups}

    anchor_grpo_eps: list[dict[str, Any]] = []
    for tid, sel in anchor_grpo_groups:
        # Recompute advantages if raw R2 episodes, keep if already computed from R1
        if "advantage" in sel[0] and sel[0].get("pool") == "grpo":
            for e in sel:
                rec = dict(e)
                rec["contrast_kind"] = "real_cve_anchor"
                rec["weight"] = 1.0
                anchor_grpo_eps.append(rec)
        else:
            rews = [1.0 if (e["cve_passed"] and e["has_diff"]) else 0.0 for e in sel]
            mean_r = sum(rews) / len(rews)
            var_r = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
            denom = max(math.sqrt(var_r), std_floor)
            for e, r_val in zip(sel, rews, strict=True):
                adv = (r_val - mean_r) / denom
                if r_val == 0.0 and e.get("truncated") and e.get("has_diff") and adv < trunc_fail_floor:
                    adv = trunc_fail_floor
                rec = dict(e)
                rec["pool"] = "grpo"
                rec["contrast_kind"] = "real_cve_anchor"
                rec["group_dialect"] = HD.OPENCODE
                rec["group_size"] = len(sel)
                rec["reward"] = r_val
                rec["advantage"] = float(adv)
                rec["weight"] = 1.0
                anchor_grpo_eps.append(rec)

    # Scale GRPO weights so Stage 5 CWE-Native = `grpo_s5_weight_share` and Real-CVE Anchor = 1 - grpo_s5_weight_share
    grpo_out: list[dict[str, Any]] = []
    if s5_grpo_eps and anchor_grpo_eps:
        sum_s5 = sum(e["weight"] for e in s5_grpo_eps)
        sum_an = sum(e["weight"] for e in anchor_grpo_eps)
        total_n = len(s5_grpo_eps) + len(anchor_grpo_eps)
        s5_scale = (grpo_s5_weight_share * total_n) / sum_s5
        an_scale = ((1.0 - grpo_s5_weight_share) * total_n) / sum_an
        for e in s5_grpo_eps:
            e["weight"] = float(e["weight"] * s5_scale)
            grpo_out.append(e)
        for e in anchor_grpo_eps:
            e["weight"] = float(e["weight"] * an_scale)
            grpo_out.append(e)
    else:
        grpo_out = s5_grpo_eps + anchor_grpo_eps

    all_grpo_ids = {e["id"] for e in grpo_out}

    # 4. Folded RFT Pool (Stage 5 all-pass multi-file tasks = 80% weight + Real-CVE native-opencode anchor = 20% weight)
    #    Length-neutral tilting on Stage 5 RFT so reasoning depth NEVER shrinks!
    s5_rft_raw = [e for e in s5_rft_raw if e["id"] not in all_grpo_ids and e["id"] not in all_val_ids]
    s5_all_lens = [float(e["gen_tokens"]) for e in (clean_base + clean_br) if e["id"] in train_s5_ids] or [16000.0]
    s5_target_len = sum(s5_all_lens) / len(s5_all_lens)
    s5_rft_w, _ = HD.tilt_weights(
        [float(e["gen_tokens"]) for e in s5_rft_raw],
        [1.0 for _ in s5_rft_raw],
        s5_target_len,
        max_ratio=max_weight_ratio,
    )
    for e, w in zip(s5_rft_raw, s5_rft_w, strict=True):
        e["advantage"] = 1.0
        e["weight"] = float(w)

    # Real-CVE native-opencode anchor RFT (strictly disjoint from GRPO & Val)
    anchor_rft_by_id: dict[str, dict[str, Any]] = {}
    for tid, grp in sorted(r2_by_id.items()):
        if tid in all_grpo_ids or tid in all_val_ids:
            continue
        ps = sorted([e for e in grp if e["cve_passed"] and e["has_diff"]], key=lambda x: -x["gen_tokens"])
        if ps:
            anchor_rft_by_id[tid] = dict(ps[0])
    for e in r1_rft:
        tid = e["id"]
        if (
            tid not in anchor_rft_by_id
            and tid not in all_grpo_ids
            and tid not in all_val_ids
            and str(tid).lower() not in blocked_ids
            and e.get("is_real_cve")
            and (e.get("harness") == HD.OPENCODE)
        ):
            anchor_rft_by_id[tid] = dict(e)

    # Stratified sample across languages for anchor RFT
    by_lang_an: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in anchor_rft_by_id.values():
        by_lang_an[str(e["language"]).lower()].append(e)
    for lst in by_lang_an.values():
        lst.sort(key=lambda x: -x["gen_tokens"])

    anchor_rft_sel: list[dict[str, Any]] = []
    langs_cycle = sorted(by_lang_an.keys())
    idx_map = {l: 0 for l in langs_cycle}
    while len(anchor_rft_sel) < max_anchor_rft_tasks:
        progressed = False
        for l in langs_cycle:
            if idx_map[l] < len(by_lang_an[l]) and len(anchor_rft_sel) < max_anchor_rft_tasks:
                rec = dict(by_lang_an[l][idx_map[l]])
                rec["pool"] = "rft"
                rec["reward"] = 1.0
                rec["advantage"] = 1.0
                rec["weight"] = 1.0
                anchor_rft_sel.append(rec)
                idx_map[l] += 1
                progressed = True
        if not progressed:
            break

    rft_out: list[dict[str, Any]] = []
    if s5_rft_raw and anchor_rft_sel:
        sum_s5 = sum(e["weight"] for e in s5_rft_raw)
        sum_an = sum(e["weight"] for e in anchor_rft_sel)
        total_n = len(s5_rft_raw) + len(anchor_rft_sel)
        s5_scale = (rft_s5_weight_share * total_n) / sum_s5
        an_scale = ((1.0 - rft_s5_weight_share) * total_n) / sum_an
        for e in s5_rft_raw:
            e["weight"] = float(e["weight"] * s5_scale)
            rft_out.append(e)
        for e in anchor_rft_sel:
            e["weight"] = float(e["weight"] * an_scale)
            rft_out.append(e)
    else:
        rft_out = s5_rft_raw + anchor_rft_sel

    # Hard Safety Assertions (Contamination & Split Disjointness)
    train_ids = {e["id"] for e in grpo_out} | {e["id"] for e in rft_out}
    val_out_ids = {e["id"] for e in val_out}
    assert not (train_ids & val_out_ids), f"Train/Val leakage detected: {train_ids & val_out_ids}"
    assert not ({e["id"] for e in grpo_out} & {e["id"] for e in rft_out}), "GRPO/RFT task overlap detected!"
    bl_hits = [tid for tid in (train_ids | val_out_ids) if str(tid).lower() in blocked_ids]
    assert not bl_hits, f"CWE-bench contamination detected: {bl_hits}"

    meta_out = {
        "type": "meta",
        "tools": r1_meta.get("tools") or [],
        "opencode_tools": D4C.OPENCODE_TOOLS_FULL,
        "system_prompt": r1_meta.get("system_prompt") or HD.OPENCODE_SYSTEM_PROMPT,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, recs in (
        ("s5_grpo_episodes.jsonl", grpo_out),
        ("s5_rft_episodes.jsonl", rft_out),
        ("s5_val_episodes.jsonl", val_out),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta_out) + "\n")
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    grpo_s5_w = sum(e["weight"] for e in grpo_out if e.get("source") == "Stage5-CWENative-MultiFile")
    grpo_tot_w = max(1e-9, sum(e["weight"] for e in grpo_out))
    rft_s5_w = sum(e["weight"] for e in rft_out if e.get("source") == "Stage5-CWENative-MultiFile")
    rft_tot_w = max(1e-9, sum(e["weight"] for e in rft_out))
    s5_rft_achieved_len = (
        sum(e["weight"] * e["gen_tokens"] for e in s5_rft_raw) / max(1e-9, sum(e["weight"] for e in s5_rft_raw))
        if s5_rft_raw
        else 0.0
    )

    summary = {
        "head_to_head_all": h2h_all,
        "head_to_head_train": h2h_train,
        "head_to_head_val": h2h_val,
        "contamination_audit": {
            "cwebench_blocklist_hits": len(bl_hits),
            "train_val_overlap": len(train_ids & val_out_ids),
            "grpo_rft_overlap": len({e["id"] for e in grpo_out} & {e["id"] for e in rft_out}),
        },
        "grpo": {
            "total_episodes": len(grpo_out),
            "total_groups": len({e["id"] for e in grpo_out}),
            "s5_groups": len(s5_grpo_ids),
            "anchor_groups": len(anchor_grpo_ids),
            "s5_weight_share": round(grpo_s5_w / grpo_tot_w, 4),
            "contrast_kind_counts_available": dict(contrast_counts),
            "contrast_kind_counts_selected": dict(Counter({e["id"]: e.get("contrast_kind") for e in grpo_out}.values())),
            "trunc_fail_clamped": trunc_clamped,
            "by_language": dict(Counter({e["id"]: e["language"] for e in grpo_out}.values())),
        },
        "rft": {
            "total_episodes": len(rft_out),
            "s5_tasks": len(s5_rft_raw),
            "anchor_tasks": len(anchor_rft_sel),
            "s5_weight_share": round(rft_s5_w / rft_tot_w, 4),
            "s5_length_neutrality": {
                "target_mean_gen_tokens": round(s5_target_len, 1),
                "achieved_weighted_gen_tokens": round(s5_rft_achieved_len, 1),
            },
            "by_language": dict(Counter(e["language"] for e in rft_out)),
        },
        "val": {
            "total_episodes": len(val_out),
            "s5_cwe_native_tasks": s5_val_added,
            "s5_val_by_origin": dict(s5_val_by_origin),
            "real_cve_anchor_tasks": len(r1_val),
            "by_harness": dict(Counter(e.get("harness") or HD.GUARDIAN for e in val_out)),
            "by_language": dict(Counter(e["language"] for e in val_out)),
        },
    }
    (out_dir / "s5_folding_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-episodes-jsonl", type=Path, required=True)
    ap.add_argument("--bigrisk-episodes-jsonl", type=Path, required=True)
    ap.add_argument("--val-ids-json", type=Path, required=True)
    ap.add_argument("--r1-dir", type=Path, required=True)
    ap.add_argument("--r2-episodes-jsonl", type=Path, required=True)
    ap.add_argument("--blocklist", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--grpo-s5-weight-share", type=float, default=0.55)
    ap.add_argument("--rft-s5-weight-share", type=float, default=0.75)
    ap.add_argument("--max-s5-grpo-groups", type=int, default=75)
    ap.add_argument("--max-anchor-grpo-groups", type=int, default=22)
    ap.add_argument("--max-anchor-rft-tasks", type=int, default=28)
    args = ap.parse_args()
    build_stage5_folding_dataset(
        base_episodes_jsonl=args.base_episodes_jsonl,
        bigrisk_episodes_jsonl=args.bigrisk_episodes_jsonl,
        val_ids_json=args.val_ids_json,
        r1_dir=args.r1_dir,
        r2_episodes_jsonl=args.r2_episodes_jsonl,
        blocklist_json=args.blocklist,
        out_dir=args.out_dir,
        grpo_s5_weight_share=args.grpo_s5_weight_share,
        rft_s5_weight_share=args.rft_s5_weight_share,
        max_s5_grpo_groups=args.max_s5_grpo_groups,
        max_anchor_grpo_groups=args.max_anchor_grpo_groups,
        max_anchor_rft_tasks=args.max_anchor_rft_tasks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
