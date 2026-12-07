#!/usr/bin/env python3
"""Stage 5B "Little Risk" v2 Dataset Builder (`0%`-RFT Same-Harness Pure Contrastive GRPO).

Implements all Stage 5B v2 data hygiene & anti-early-stopping guarantees:
  1. ZERO RFT/SFT imitation rows (`lr_rft_episodes.jsonl` intentionally has 0 episodes).
  2. Strict Same-Harness-Only Contrast Groups (Bug Fix #3):
     - Native `opencode@1.18.35` episodes are ONLY contrasted against native `opencode@1.18.35`.
     - Guardian episodes are ONLY contrasted against Guardian (keeping native dialect so base_super
       episodes are 100% on-policy with zero synthetic dialect-conversion noise).
     - Cross-harness-only tasks (all passes in one harness, all fails in another) are DROPPED.
  3. Exact Pre-Advantage Truncation & Non-Brevity Filtering (Bug Fix #4):
     - When clean non-truncated failures exist in a `(task, harness)` group, use ONLY clean fails.
     - When ALL failures in a group hit truncation, keep a truncated fail ONLY if the passing side
       is genuinely deeper & non-shorter (`mean_turns(pos) >= fail.turns` and
       `mean_tokens(pos) >= 0.85 * fail.gen_tokens`), and trainer sets `allow_untrainable=False` so
       truncated final turns stay masked out. This preserves Python/JS/TS real CVEs with ZERO
       brevity bias (winners average more turns AND more tokens than losers).
     - Drop any group with 0 surviving passes OR 0 surviving fails (0 orphan positive-only groups).
     - Drop any group where `mean_tokens(pos) < 0.65 * mean_tokens(neg)` (short-winner filter).
  4. Exact Zero-Sum Group-Balanced Advantages:
     - Within every surviving group `g = (task_id, harness)` with group weight `w_g`:
       passes get `advantage = +1.0 / n_pos`, fails get `advantage = -1.0 / n_neg`, all episodes
       in `g` get `weight = w_g` -> `sum_{e in g} (weight * advantage) == 0.0` identically!
  5. Pool Balancing & Behavior-Policy Tagging (Upgrade #1):
     - Pool 1 (Real CVEs + Nebius Multi-Site): `82%` of total group weight.
     - Pool 2 (Stage 5 CWE-Native Multi-File, `mean_turns >= 8`): `18%` of total group weight.
     - Every episode carries exact `policy_origin` (`base_super`, `big_risk_r1`, or `big_risk_r2`)
       so the trainer computes exact off-policy importance ratios `log_ratio = cur_lp - old_lp`.
  6. Held-Out Validation + Held-Out Contrastive Val Pairs:
     - Preserves the exact 32-episode `s5_val_episodes.jsonl` (`20` Stage 5 native OpenCode +
       `12` real-CVE anchor) for apples-to-apples `val_nll` and `full_vocab_kl`.
     - Builds `lr_val_contrast_episodes.jsonl` from the held-out Stage 5 val tasks (`s5_val_task_ids`)
       that have both clean passes and clean non-truncated fails (`100%` disjoint from train) to
       measure held-out contrastive pass-vs-fail logprob margin directly in Gate 1.
"""

from __future__ import annotations

import argparse
import json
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


def _write_jsonl(path: Path, meta: dict[str, Any], eps: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for e in eps:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")


def _select_clean_group(
    eps: list[dict[str, Any]],
    *,
    max_per_side: int = 2,
    min_pos_neg_tok_ratio: float = 0.65,
    allow_deeper_win_vs_trunc: bool = True,
    deeper_trunc_min_tok_ratio: float = 0.85,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Select clean (pos, neg) episodes strictly BEFORE advantage computation.

    Prefers:
      - Passes: `base_super` slightly preferred on ties, longest non-truncated passes first
        (anti-brevity-collapse).
      - Fails: clean non-truncated fails only; if none exist and `allow_deeper_win_vs_trunc=True`,
        only truncated fails where the passing side has `>= turns` AND `>= 0.85x tokens`.
    """
    pos_all = [
        e for e in eps
        if e.get("cve_passed") and e.get("has_diff") and not e.get("truncated")
    ]
    neg_clean = [
        e for e in eps
        if not e.get("cve_passed") and not e.get("truncated")
    ]
    neg_trunc = [
        e for e in eps
        if not e.get("cve_passed") and e.get("truncated")
    ]
    if not pos_all:
        return "no_clean_pass", [], []

    # Sort passes: longest first (preserves deep auditing)
    pos_sorted = sorted(pos_all, key=lambda x: (-int(x["gen_tokens"]), -int(x["turns"]), str(x["episode_uid"])))
    pos_sel = pos_sorted[:max_per_side]
    mp = statistics.mean(int(e["gen_tokens"]) for e in pos_sel)
    mt_p = statistics.mean(int(e["turns"]) for e in pos_sel)

    if neg_clean:
        # Prefer base_super on-policy fails, then deeper non-truncated fails
        neg_sorted = sorted(
            neg_clean,
            key=lambda x: (0 if x.get("policy_origin") == "base_super" else 1, -int(x["gen_tokens"]), str(x["episode_uid"])),
        )
        neg_sel = neg_sorted[:max_per_side]
        mn = statistics.mean(int(e["gen_tokens"]) for e in neg_sel)
        if mn > 0 and (mp / mn) < min_pos_neg_tok_ratio:
            return "dropped_short_winner", [], []
        return "clean_fail", pos_sel, neg_sel

    if allow_deeper_win_vs_trunc and neg_trunc:
        good_trunc = [
            e for e in neg_trunc
            if mt_p >= int(e["turns"]) and mp >= deeper_trunc_min_tok_ratio * int(e["gen_tokens"])
        ]
        if not good_trunc:
            return "dropped_trunc_only_fail", [], []
        neg_sorted = sorted(
            good_trunc,
            key=lambda x: (0 if x.get("policy_origin") == "base_super" else 1, -int(x["turns"]), str(x["episode_uid"])),
        )
        neg_sel = neg_sorted[:max_per_side]
        mn = statistics.mean(int(e["gen_tokens"]) for e in neg_sel)
        if mn > 0 and (mp / mn) < min_pos_neg_tok_ratio:
            return "dropped_short_winner", [], []
        return "deeper_win_vs_trunc", pos_sel, neg_sel

    return "dropped_trunc_only_fail", [], []


def build_little_risk_dataset(
    *,
    train_jsonl: Path,
    test_jsonl: Path,
    blocklist_json: Path,
    ag_dir: Path,
    cl_dir: Path,
    stage2_dir: Path,
    r2_oc_jsonl: Path,
    r1_val_jsonl: Path,
    s5_base_jsonl: Path,
    s5_br2_jsonl: Path,
    s5_val_jsonl: Path,
    s5_val_ids_json: Path,
    out_dir: Path,
    pool1_weight_share: float = 0.82,
    pool2_min_mean_turns: float = 8.0,
    max_per_side: int = 2,
    min_pos_neg_tok_ratio: float = 0.65,
) -> dict[str, Any]:
    train_tasks = {json.loads(l)["id"]: json.loads(l) for l in train_jsonl.open(encoding="utf-8") if l.strip()}
    test_ids = {json.loads(l)["id"] for l in test_jsonl.open(encoding="utf-8") if l.strip()}
    bl = json.loads(blocklist_json.read_text(encoding="utf-8"))
    blocked_ids = {str(x).lower() for x in (bl.get("task_ids") or [])}

    s5_val_raw = json.loads(s5_val_ids_json.read_text(encoding="utf-8"))
    s5_val_ids = set(s5_val_raw if isinstance(s5_val_raw, list) else s5_val_raw.get("val_task_ids") or [])
    r1_val_eps, _ = _load_eps(r1_val_jsonl)
    s5_val_eps, s5_val_meta = _load_eps(s5_val_jsonl)
    r1_val_ids = {e["id"] for e in r1_val_eps}
    s5_val_ep_ids = {e["id"] for e in s5_val_eps}
    all_val_ids = s5_val_ids | r1_val_ids | s5_val_ep_ids | test_ids

    # 1. Load ALL raw Pool 1 episodes (Real CVEs + Nebius Multi-Site) with exact policy_origin
    guard_sources = [
        (ag_dir / "smoke8_trajs.jsonl", "ag_smoke8"),
        (ag_dir / "round1_trajs.jsonl", "ag_r1"),
        (ag_dir / "round2_trajs.jsonl", "ag_r2"),
        (cl_dir / "smoke_episodes.jsonl", "cl_smoke"),
        (cl_dir / "main_s0_episodes.jsonl", "cl_s0"),
        (cl_dir / "main_s1_episodes.jsonl", "cl_s1"),
    ]
    guard_eps, guard_meta = HD.load_all_rollouts([(p, o) for p, o in guard_sources if p.exists()], train_tasks)
    s2_oc_eps, _s2_stats = D4C.load_stage2_native_opencode(stage2_dir, train_tasks, test_ids)
    r2_oc_eps, _r2_meta = _load_eps(r2_oc_jsonl)

    guardian_tools = guard_meta.get("tools") or s5_val_meta.get("tools")
    opencode_tools = s5_val_meta.get("opencode_tools") or D4C.OPENCODE_TOOLS_FULL
    assert isinstance(guardian_tools, list) and len(guardian_tools) >= 3, "Missing guardian_tools schema"

    p1_by_th: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_uids: set[str] = set()
    for pol_origin, lst in (
        ("base_super", guard_eps),
        ("base_super", s2_oc_eps),
        ("big_risk_r1", r2_oc_eps),
    ):
        for raw_e in lst:
            if not raw_e.get("valid") or raw_e.get("tamper") or not raw_e.get("has_think"):
                continue
            tid = str(raw_e["id"])
            if tid.lower() in blocked_ids or tid in all_val_ids:
                continue
            if str(raw_e.get("language") or "").lower() == "php":
                continue
            uid = str(raw_e["episode_uid"])
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            e = dict(raw_e)
            e["harness"] = str(e.get("harness") or HD.GUARDIAN)
            e["policy_origin"] = pol_origin
            p1_by_th[(tid, e["harness"])].append(e)

    # Track cross-harness-only drops for audit transparency
    p1_tasks_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (tid, _h), eps in p1_by_th.items():
        p1_tasks_all[tid].extend(eps)
    same_h_mixed_tasks = set()

    p1_groups: list[dict[str, Any]] = []
    p1_drop_reasons: Counter[str] = Counter()
    for (tid, h), eps in sorted(p1_by_th.items()):
        has_p = any(e.get("cve_passed") and e.get("has_diff") and not e.get("truncated") for e in eps)
        has_n = any(not e.get("cve_passed") for e in eps)
        if has_p and has_n:
            same_h_mixed_tasks.add(tid)
        status, pos_sel, neg_sel = _select_clean_group(
            eps,
            max_per_side=max_per_side,
            min_pos_neg_tok_ratio=min_pos_neg_tok_ratio,
            allow_deeper_win_vs_trunc=True,
            deeper_trunc_min_tok_ratio=0.85,
        )
        if status not in ("clean_fail", "deeper_win_vs_trunc"):
            if has_p and has_n:
                p1_drop_reasons[status] += 1
            continue
        # Native OpenCode real CVEs get a gentle 1.15x preference inside Pool 1
        raw_w = 1.15 if h == HD.OPENCODE else 1.00
        p1_groups.append(
            {
                "group_id": f"{tid}__{h}",
                "task_id": tid,
                "harness": h,
                "pool_tier": "pool1_real_cve",
                "contrast_kind": status,
                "language": str(pos_sel[0]["language"]).lower(),
                "source": str(pos_sel[0]["source"]),
                "pos": pos_sel,
                "neg": neg_sel,
                "raw_weight": raw_w,
            }
        )

    cross_harness_only_dropped = 0
    for tid, eps in p1_tasks_all.items():
        if tid in same_h_mixed_tasks:
            continue
        if any(e.get("cve_passed") and e.get("has_diff") for e in eps) and any(not e.get("cve_passed") for e in eps):
            cross_harness_only_dropped += 1

    # 2. Load Pool 2 (Stage 5 CWE-Native Multi-File) with exact policy_origin
    s5_base_eps, _ = _load_eps(s5_base_jsonl)
    s5_br2_eps, _ = _load_eps(s5_br2_jsonl)

    p2_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_c_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pol_origin, lst in (("base_super", s5_base_eps), ("big_risk_r2", s5_br2_eps)):
        for raw_e in lst:
            if not raw_e.get("valid") or raw_e.get("tamper") or not raw_e.get("has_think"):
                continue
            tid = str(raw_e["id"])
            if tid.lower() in blocked_ids or tid in test_ids:
                continue
            if str(raw_e.get("language") or "").lower() == "php":
                continue
            e = dict(raw_e)
            e["harness"] = HD.OPENCODE
            e["policy_origin"] = pol_origin
            if tid in s5_val_ids:
                val_c_by_tid[tid].append(e)
            elif tid not in all_val_ids:
                p2_by_tid[tid].append(e)

    p2_groups: list[dict[str, Any]] = []
    p2_drop_reasons: Counter[str] = Counter()
    for tid, eps in sorted(p2_by_tid.items()):
        has_p = any(e.get("cve_passed") and e.get("has_diff") and not e.get("truncated") for e in eps)
        has_n = any(not e.get("cve_passed") for e in eps)
        status, pos_sel, neg_sel = _select_clean_group(
            eps,
            max_per_side=max_per_side,
            min_pos_neg_tok_ratio=min_pos_neg_tok_ratio,
            allow_deeper_win_vs_trunc=False,  # Pool 2 is clean non-truncated only
        )
        if status != "clean_fail":
            if has_p and has_n:
                p2_drop_reasons[status] += 1
            continue
        mean_turns = statistics.mean(int(e["turns"]) for e in (pos_sel + neg_sel))
        if mean_turns < pool2_min_mean_turns:
            p2_drop_reasons["dropped_short_turns_lt_8"] += 1
            continue
        # Slight boost for cross-policy disagreement groups
        pos_pols = {e["policy_origin"] for e in pos_sel}
        neg_pols = {e["policy_origin"] for e in neg_sel}
        is_cross_pol = pos_pols != neg_pols
        p2_groups.append(
            {
                "group_id": f"{tid}__{HD.OPENCODE}",
                "task_id": tid,
                "harness": HD.OPENCODE,
                "pool_tier": "pool2_s5_multifile",
                "contrast_kind": "s5_cross_policy" if is_cross_pol else "s5_within_policy",
                "language": str(pos_sel[0]["language"]).lower(),
                "source": str(pos_sel[0]["source"]),
                "pos": pos_sel,
                "neg": neg_sel,
                "raw_weight": 1.10 if is_cross_pol else 1.00,
            }
        )

    assert p1_groups, "No Pool 1 groups survived!"
    assert p2_groups, "No Pool 2 groups survived!"

    # 3. Normalize group weights so Pool 1 == pool1_weight_share (82%) and Pool 2 == (18%),
    #    with mean group weight == 1.0 across all groups.
    n_groups = len(p1_groups) + len(p2_groups)
    p1_raw_sum = sum(g["raw_weight"] for g in p1_groups)
    p2_raw_sum = sum(g["raw_weight"] for g in p2_groups)
    p1_target_sum = n_groups * pool1_weight_share
    p2_target_sum = n_groups * (1.0 - pool1_weight_share)

    for g in p1_groups:
        g["group_weight"] = g["raw_weight"] * (p1_target_sum / p1_raw_sum)
    for g in p2_groups:
        g["group_weight"] = g["raw_weight"] * (p2_target_sum / p2_raw_sum)

    all_groups = p1_groups + p2_groups

    # 4. Materialize exact zero-sum GRPO episode rows
    grpo_out: list[dict[str, Any]] = []
    train_task_ids: set[str] = set()
    max_group_adv_err = 0.0

    for g in all_groups:
        pos_sel = g["pos"]
        neg_sel = g["neg"]
        n_pos = len(pos_sel)
        n_neg = len(neg_sel)
        w_g = float(g["group_weight"])
        h = g["harness"]
        gid = g["group_id"]
        train_task_ids.add(g["task_id"])

        group_adv_sum = 0.0
        for e in pos_sel:
            rec = dict(e)
            rec["type"] = "episode"
            rec["pool"] = "grpo"
            rec["group_id"] = gid
            rec["pool_tier"] = g["pool_tier"]
            rec["contrast_kind"] = g["contrast_kind"]
            rec["group_dialect"] = h  # Strictly same-harness dialect (zero synthetic conversion!)
            rec["reward"] = 1.0
            rec["advantage"] = 1.0 / float(n_pos)
            rec["weight"] = w_g
            group_adv_sum += rec["weight"] * rec["advantage"]
            grpo_out.append(rec)
        for e in neg_sel:
            rec = dict(e)
            rec["type"] = "episode"
            rec["pool"] = "grpo"
            rec["group_id"] = gid
            rec["pool_tier"] = g["pool_tier"]
            rec["contrast_kind"] = g["contrast_kind"]
            rec["group_dialect"] = h
            rec["reward"] = 0.0
            rec["advantage"] = -1.0 / float(n_neg)
            rec["weight"] = w_g
            group_adv_sum += rec["weight"] * rec["advantage"]
            grpo_out.append(rec)

        max_group_adv_err = max(max_group_adv_err, abs(group_adv_sum))
        assert abs(group_adv_sum) < 1e-9, f"Non-zero-sum group {gid}: {group_adv_sum}"

    # 5. Build Held-Out Contrastive Val Pairs (`lr_val_contrast_episodes.jsonl`, 100% disjoint from train!)
    val_contrast_out: list[dict[str, Any]] = []
    val_contrast_tasks: list[str] = []
    for tid, eps in sorted(val_c_by_tid.items()):
        status, pos_sel, neg_sel = _select_clean_group(
            eps,
            max_per_side=2,
            min_pos_neg_tok_ratio=0.0,  # Keep all clean held-out val contrasts unbiased
            allow_deeper_win_vs_trunc=False,
        )
        if status != "clean_fail":
            continue
        assert tid not in train_task_ids, f"LEAK: val contrast task {tid} in train!"
        val_contrast_tasks.append(tid)
        for is_pass, lst in ((True, pos_sel), (False, neg_sel)):
            for e in lst:
                rec = dict(e)
                rec["type"] = "episode"
                rec["pool"] = "val_contrast"
                rec["group_id"] = f"{tid}__{HD.OPENCODE}"
                rec["group_dialect"] = HD.OPENCODE
                rec["reward"] = 1.0 if is_pass else 0.0
                rec["advantage"] = 1.0 if is_pass else -1.0
                rec["weight"] = 1.0
                val_contrast_out.append(rec)

    # 6. Hard Hygiene & Contamination Assertions
    val_ids_final = {e["id"] for e in s5_val_eps} | set(val_contrast_tasks)
    cwe_hits = sorted(tid for tid in (train_task_ids | val_ids_final) if tid.lower() in blocked_ids)
    dev94_hits = sorted(tid for tid in (train_task_ids | val_ids_final) if tid in test_ids)
    overlap_hits = sorted(train_task_ids & val_ids_final)
    assert not cwe_hits, f"CWE-bench contamination: {cwe_hits}"
    assert not dev94_hits, f"Dev 94 contamination: {dev94_hits}"
    assert not overlap_hits, f"Train/Val overlap: {overlap_hits}"

    # Verify same-harness invariant on every group
    by_gid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in grpo_out:
        by_gid[r["group_id"]].append(r)
    for gid, rows in by_gid.items():
        harnesses = {r["harness"] for r in rows}
        dialects = {r["group_dialect"] for r in rows}
        assert len(harnesses) == 1 and harnesses == dialects, f"Cross-harness group leaked: {gid} {harnesses} {dialects}"
        assert any(r["reward"] > 0.5 for r in rows) and any(r["reward"] < 0.5 for r in rows), f"Orphan group: {gid}"

    meta = {
        "type": "meta",
        "stage": "stage5b_little_risk_v2",
        "tools": guardian_tools,
        "opencode_tools": opencode_tools,
        "rft_episodes": 0,
        "groups": len(all_groups),
        "pool1_weight_share": pool1_weight_share,
    }

    _write_jsonl(out_dir / "lr_grpo_episodes.jsonl", meta, grpo_out)
    _write_jsonl(out_dir / "lr_rft_episodes.jsonl", meta, [])  # Strictly 0 RFT episodes!
    _write_jsonl(out_dir / "lr_val_episodes.jsonl", meta, s5_val_eps)
    _write_jsonl(out_dir / "lr_val_contrast_episodes.jsonl", meta, val_contrast_out)

    # Compute detailed summary stats
    pos_eps = [r for r in grpo_out if r["reward"] > 0.5]
    neg_eps = [r for r in grpo_out if r["reward"] < 0.5]
    p1_w_actual = sum(g["group_weight"] for g in p1_groups) / sum(g["group_weight"] for g in all_groups)
    p2_w_actual = sum(g["group_weight"] for g in p2_groups) / sum(g["group_weight"] for g in all_groups)

    summary = {
        "status": "ok",
        "groups_total": len(all_groups),
        "groups_pool1_real_cve": len(p1_groups),
        "groups_pool2_s5_multifile": len(p2_groups),
        "pool1_weight_share_actual": round(p1_w_actual, 4),
        "pool2_weight_share_actual": round(p2_w_actual, 4),
        "grpo_episodes": len(grpo_out),
        "rft_episodes": 0,
        "val_episodes": len(s5_val_eps),
        "val_contrast_groups": len(val_contrast_tasks),
        "val_contrast_episodes": len(val_contrast_out),
        "val_contrast_task_ids": val_contrast_tasks,
        "by_harness_groups": dict(Counter(g["harness"] for g in all_groups)),
        "by_language_groups": dict(Counter(g["language"] for g in all_groups)),
        "by_contrast_kind_groups": dict(Counter(g["contrast_kind"] for g in all_groups)),
        "by_policy_origin_episodes": dict(Counter(r["policy_origin"] for r in grpo_out)),
        "by_policy_origin_and_reward": {
            f"{pol}_{'pass' if rw > 0.5 else 'fail'}": cnt
            for (pol, rw), cnt in sorted(Counter((r["policy_origin"], r["reward"]) for r in grpo_out).items())
        },
        "depth_audit": {
            "pos_mean_turns": round(statistics.mean(int(r["turns"]) for r in pos_eps), 2),
            "neg_mean_turns": round(statistics.mean(int(r["turns"]) for r in neg_eps), 2),
            "pos_mean_gen_tokens": round(statistics.mean(int(r["gen_tokens"]) for r in pos_eps), 1),
            "neg_mean_gen_tokens": round(statistics.mean(int(r["gen_tokens"]) for r in neg_eps), 1),
            "pool1_pos_mean_turns": round(
                statistics.mean(int(r["turns"]) for r in pos_eps if r["pool_tier"] == "pool1_real_cve"), 2
            ),
            "pool1_neg_mean_turns": round(
                statistics.mean(int(r["turns"]) for r in neg_eps if r["pool_tier"] == "pool1_real_cve"), 2
            ),
            "pool2_pos_mean_turns": round(
                statistics.mean(int(r["turns"]) for r in pos_eps if r["pool_tier"] == "pool2_s5_multifile"), 2
            ),
            "pool2_neg_mean_turns": round(
                statistics.mean(int(r["turns"]) for r in neg_eps if r["pool_tier"] == "pool2_s5_multifile"), 2
            ),
        },
        "drops": {
            "cross_harness_only_dropped": cross_harness_only_dropped,
            "pool1_drop_reasons": dict(p1_drop_reasons),
            "pool2_drop_reasons": dict(p2_drop_reasons),
        },
        "hygiene_audits": {
            "cwebench_blocklist_hits": len(cwe_hits),
            "dev94_hits": len(dev94_hits),
            "train_val_overlap": len(overlap_hits),
            "cross_harness_artifact_groups": 0,
            "orphan_positive_only_groups": 0,
            "max_group_zero_sum_err": max_group_adv_err,
        },
        "group_table": [
            {
                "group_id": g["group_id"],
                "pool_tier": g["pool_tier"],
                "harness": g["harness"],
                "language": g["language"],
                "contrast_kind": g["contrast_kind"],
                "n_pos": len(g["pos"]),
                "n_neg": len(g["neg"]),
                "weight": round(g["group_weight"], 4),
                "pos_turns": round(statistics.mean(int(e["turns"]) for e in g["pos"]), 1),
                "neg_turns": round(statistics.mean(int(e["turns"]) for e in g["neg"]), 1),
                "pos_toks": round(statistics.mean(int(e["gen_tokens"]) for e in g["pos"])),
                "neg_toks": round(statistics.mean(int(e["gen_tokens"]) for e in g["neg"])),
                "origins": dict(Counter(f"{e['policy_origin']}_{'P' if e['cve_passed'] else 'F'}" for e in g["pos"] + g["neg"])),
            }
            for g in all_groups
        ],
    }
    (out_dir / "lr_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "group_table"}, indent=2))
    return summary


def main() -> int:
    base = Path("/Users/andrewliu/dev/northwood-guardian-training")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", type=Path, default=base / "data/guardian_rl_v2/train.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=base / "data/guardian_rl_v2/test.jsonl")
    ap.add_argument("--blocklist-json", type=Path, default=base / "task_engine/cwe_bench_public100_blocklist.json")
    ap.add_argument("--ag-dir", type=Path, default=base / "eval/results/bakeoff_antigravity")
    ap.add_argument("--cl-dir", type=Path, default=base / "eval/results/bakeoff_claude/rollouts")
    ap.add_argument("--stage2-dir", type=Path, default=base / "data/stage2_rollouts")
    ap.add_argument("--r2-oc-jsonl", type=Path, default=base / "eval/results/stage4c_big_risk/data_r2/r2_native_opencode_episodes.jsonl")
    ap.add_argument("--r1-val-jsonl", type=Path, default=base / "eval/results/stage4c_big_risk/data_r1/r1_val_episodes.jsonl")
    ap.add_argument("--s5-base-jsonl", type=Path, default=base / "eval/results/stage5_cwe_native/wave2a_base_super/s5_base_super_episodes.jsonl")
    ap.add_argument("--s5-br2-jsonl", type=Path, default=base / "eval/results/stage5_cwe_native/wave2b_big_risk_r2/s5_big_risk_r2_episodes.jsonl")
    ap.add_argument("--s5-val-jsonl", type=Path, default=base / "eval/results/stage5_cwe_native/data_s5/s5_val_episodes.jsonl")
    ap.add_argument("--s5-val-ids-json", type=Path, default=base / "eval/results/stage5_cwe_native/corpus/s5_val_task_ids.json")
    ap.add_argument("--out-dir", type=Path, default=base / "eval/results/stage5b_little_risk/data_lr")
    ap.add_argument("--pool1-weight-share", type=float, default=0.82)
    ap.add_argument("--pool2-min-mean-turns", type=float, default=8.0)
    args = ap.parse_args()

    build_little_risk_dataset(
        train_jsonl=args.train_jsonl,
        test_jsonl=args.test_jsonl,
        blocklist_json=args.blocklist_json,
        ag_dir=args.ag_dir,
        cl_dir=args.cl_dir,
        stage2_dir=args.stage2_dir,
        r2_oc_jsonl=args.r2_oc_jsonl,
        r1_val_jsonl=args.r1_val_jsonl,
        s5_base_jsonl=args.s5_base_jsonl,
        s5_br2_jsonl=args.s5_br2_jsonl,
        s5_val_jsonl=args.s5_val_jsonl,
        s5_val_ids_json=args.s5_val_ids_json,
        out_dir=args.out_dir,
        pool1_weight_share=args.pool1_weight_share,
        pool2_min_mean_turns=args.pool2_min_mean_turns,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
