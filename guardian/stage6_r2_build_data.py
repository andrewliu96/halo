#!/usr/bin/env python3
"""Stage 6 Round 2 On-Policy Anti-Bloat Contrastive GRPO Dataset Builder.

Synthesizes the exact forensic lessons from Stage 6 Round 1 live Dev48-OC eval:
  - `base_super`: 14/48 (29.2%), 1,833 think chars/turn, 27/48 timeouts
  - `s6-r1-raw@1.0`: 12/48 (25.0%), 2,155 think chars/turn (+18% bloat from Hy4 2,617 c/turn!), 32/48 timeouts, +3 new wins
  - `s6-r1-soup@0.5`: 13/48 (27.1%), 1,894 think chars/turn, 20.3 turns, 0 non-timeout regressions, +1 SEC-bench C++ win
  - 3-model union: 18/48 (37.5%, +8.33 pp headroom!)

Round 2 builds a high-signal ON-POLICY + ANTI-BLOAT RL dataset (`LAMBDA_RFT = 0.25`):
  1. GRPO Pool (real OSS ONLY, 100% native `opencode@1.18.35`, exact zero-sum):
     - Tier 1 (Pure On-Policy): Mixed `(pass, fail)` groups from fresh `s6-r1-soup` k=2 rollouts on 80 hard real-OSS repos,
       PLUS Stage 2 on-policy `base_super` mixed groups.
     - Tier 2 (On-Policy Neg vs Crisp DS41F Pos): On repos where `s6-r1-soup` failed `0/2` and `DS41F` passed cleanly
       with CRISP per-turn thinking (`think_c_per_turn <= 1650`, ZERO Hy4 2,600-c/turn verbosity bloat!).
  2. RFT Pool (25% objective weight):
     - Fresh on-policy `s6-r1-soup` real-OSS passes (`1.6x` weight — 100% native Qwen3.8 style!).
     - Crisp real-OSS `DS41F` / `DS41-S2` passes (`turns >= 14`, `think_c_per_turn <= 1500` — drops bloated >1500 c/turn traces!).
     - Zero `Hy4` 2,600-c/turn bloat, zero synthetic short-turn toys, zero Dev94/val/CWE-bench overlap!
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRAIN_ROOT = Path("/Users/andrewliu/dev/northwood-guardian-training")
for p in (str(REPO), str(HERE), str(TRAIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from guardian import stage4b_antigravity_hybrid_data as HD  # noqa: E402
from guardian import stage4c_antigravity_data as D4C  # noqa: E402
from guardian import stage6_build_train_data as S6  # noqa: E402
from task_engine.contamination import ContaminationGuard  # noqa: E402


def _think_c_per_turn(ep: dict[str, Any]) -> float:
    asst = [m for m in (ep.get("messages") or []) if m.get("role") == "assistant"]
    if not asst:
        return 0.0
    tc = sum(len(str(m.get("thinking") or "")) for m in asst)
    return tc / float(len(asst))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--r2-rollouts",
        type=Path,
        nargs="+",
        default=[TRAIN_ROOT / "eval/results/stage6_hard_cwe/r2_rollouts_s6_r1_soup/r2_rollouts_s6_r1_soup_episodes.jsonl"],
    )
    ap.add_argument("--out-dir", type=Path, default=TRAIN_ROOT / "eval/results/stage6_hard_cwe/data_s6_r2")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--max-teacher-cpt", type=float, default=1550.0, help="Drop verbose foreign teacher passes above this think chars/turn")
    ap.add_argument("--max-bs-rft-cpt", type=float, default=1700.0, help="Max think chars/turn for native base_super RFT passes")
    ap.add_argument("--include-bs-rft", action="store_true", help="Include crisp native base_super_s2 passes in RFT pool")
    ap.add_argument("--allow-truncated-bs-neg", action="store_true", help="Allow verbose/timed-out base_super_s2 fails as GRPO negatives against crisp passes")
    ap.add_argument("--max-c-grpo", type=int, default=32)
    ap.add_argument("--max-c-rft", type=int, default=45)
    args = ap.parse_args()

    guard = ContaminationGuard.from_blocklist()
    train_meta = {str(r["id"]): r for r in S6._load_jsonl(TRAIN_ROOT / "data/guardian_rl_v2/train.jsonl")}
    dev94_ids = {str(r["id"]) for r in S6._load_jsonl(TRAIN_ROOT / "data/guardian_rl_v2/test.jsonl")}
    val_src_dir = TRAIN_ROOT / "eval/results/stage5b_little_risk/data_lr"
    val_eps = S6._load_episodes(val_src_dir / "lr_val_episodes.jsonl")
    val_contrast_eps = S6._load_episodes(val_src_dir / "lr_val_contrast_episodes.jsonl")
    val_ids = {str(e["id"]) for e in (val_eps + val_contrast_eps)}
    blocked_ids = dev94_ids | val_ids

    ep_dir = TRAIN_ROOT / "eval/results/stage6_hard_cwe/harvest/episodes"

    # Load fresh ON-POLICY s6-r1-soup rollouts first (supports 0, 1, or multiple batch files)!
    r2_raw = [
        S6._normalize_ep(e, "s6_r1_soup_onpolicy", train_meta)
        for p in args.r2_rollouts
        if p.exists()
        for e in S6._load_episodes(p)
        if S6._has_think(e)
    ]
    ds41f_raw = [
        S6._normalize_ep(e, "teacher_ds41f_s6", train_meta)
        for e in S6._load_episodes(ep_dir / "s6_or_ds_v41f_episodes.jsonl")
        if S6._has_think(e)
    ]
    ds41_s2_raw = S6._load_stage2_dir(
        TRAIN_ROOT / "data/stage2_rollouts", "stage2_teacher_ds41_oc", "teacher_ds41_s2", train_meta, blocked_ids, guard
    )
    bs_s2_raw = S6._load_stage2_dir(
        TRAIN_ROOT / "data/stage2_rollouts", "stage2_oc_xhigh", "base_super_s2", train_meta, blocked_ids, guard
    )

    # Filter strictly: real OSS ONLY, no Dev94/val/PHP/contamination
    def clean_real(eps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for e in eps:
            tid = e["id"]
            if tid in blocked_ids or e["language"] == "php" or not e["is_real_cve"]:
                continue
            tm = train_meta.get(tid, {})
            if S6._is_contaminated(guard, tid, str(tm.get("repo") or ""), str(tm.get("cve_id") or "")):
                continue
            e["think_c_per_turn"] = round(_think_c_per_turn(e), 1)
            out.append(e)
        return out

    r2_eps = clean_real(r2_raw)
    ds41f_eps = clean_real(ds41f_raw)
    ds41_s2_eps = clean_real(ds41_s2_raw)
    bs_s2_eps = clean_real(bs_s2_raw)

    # Group by task ID
    onpolicy_pos: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    onpolicy_neg: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in r2_eps:
        if e["cve_passed"]:
            if e["turns"] >= 6:
                onpolicy_pos[e["id"]].append(e)
        else:
            if e["turns"] >= 5:
                onpolicy_neg[e["id"]].append(e)

    bs_pos: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    bs_neg: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in bs_s2_eps:
        if e["cve_passed"]:
            if e["turns"] >= 8:
                bs_pos[e["id"]].append(e)
        else:
            if e["turns"] >= 6:
                bs_neg[e["id"]].append(e)

    teacher_crisp_pos: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    teacher_neg: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    dropped_verbose_teacher = 0
    for e in ds41f_eps + ds41_s2_eps:
        if e["cve_passed"]:
            if e["turns"] >= 14 and e["think_c_per_turn"] <= args.max_teacher_cpt:
                teacher_crisp_pos[e["id"]].append(e)
            elif e["turns"] >= 14:
                dropped_verbose_teacher += 1
        else:
            if (not e["truncated"]) and e["turns"] >= 8:
                teacher_neg[e["id"]].append(e)

    # 1. Build GRPO Pool (Tier 1: PURE ON-POLICY s6-r1-soup mixed groups;
    #                     Tier 2: Fresh on-policy s6-r1-soup FAIL vs crisp DS41F PASS;
    #                     Tier 3: On-policy base_super_s2 FAIL vs crisp DS41F PASS / bs_pos)
    rng = random.Random(args.seed)
    raw_groups: list[dict[str, Any]] = []
    tier_counts = collections.Counter()

    all_tids = sorted(set(onpolicy_pos) | set(onpolicy_neg) | set(teacher_crisp_pos) | set(bs_pos))
    for tid in all_tids:
        op_p = sorted(onpolicy_pos.get(tid, []), key=lambda x: (x["think_c_per_turn"], -x["turns"]))
        op_n = sorted(onpolicy_neg.get(tid, []), key=lambda x: (int(x["truncated"]), 0 if x["has_diff"] else 1, -x["turns"]))
        bp = bs_pos.get(tid, [])
        bn = sorted(bs_neg.get(tid, []), key=lambda x: (int(x["truncated"]), 0 if x["has_diff"] else 1, -x["turns"]))
        tp = sorted(teacher_crisp_pos.get(tid, []), key=lambda x: (x["think_c_per_turn"], -x["turns"]))
        tn = sorted(teacher_neg.get(tid, []), key=lambda x: (0 if x["has_diff"] else 1, -x["turns"]))

        # Tier 1: Pure on-policy s6-r1-soup (pass vs fail on same repo!)
        if op_p and (op_n or bn):
            pos_picked = op_p[:2]
            neg_picked = (op_n + bn)[:2]
            tier = 1
            w = 1.60  # Upweight pure on-policy groups!
        # Tier 2: Fresh s6-r1-soup on-policy FAIL vs crisp DS41F PASS (exact frontier gap!)
        elif tp and op_n:
            pos_picked = tp[:1]
            neg_picked = op_n[:2]
            tier = 2
            w = 1.15
        # Tier 3: On-policy base_super_s2 FAIL (including stalled/timed-out fails when anti-bloat flag set)
        #         vs crisp DS41F / bs PASS
        elif (bp or tp) and (bn or tn):
            pos_picked = (tp + bp)[:1] if args.allow_truncated_bs_neg else (bp + tp)[:1]
            if args.allow_truncated_bs_neg and bn:
                # Prefer on-policy base_super_s2 failures (both wrong-patch & stalled/timed-out)
                # directly contrasted against crisp <=1550 c/turn passes -> trains OUT timeouts!
                neg_picked = bn[:2]
                w = 1.00
            else:
                clean_negs = [n for n in (bn + tn) if not n["truncated"]]
                if not clean_negs:
                    continue
                neg_picked = clean_negs[:2]
                w = 0.85
            tier = 3
        else:
            continue

        tier_counts[f"tier{tier}"] += 1
        raw_groups.append(
            {
                "tid": tid,
                "tier": tier,
                "weight": w,
                "language": pos_picked[0]["language"],
                "repo": str(train_meta.get(tid, {}).get("repo") or tid).lower(),
                "pos": pos_picked,
                "neg": neg_picked,
            }
        )

    # Cap C GRPO groups round-robin by repo (prioritizing Tier 1 > Tier 2 > Tier 3!)
    c_grps = [g for g in raw_groups if g["language"] == "c"]
    non_c_grps = [g for g in raw_groups if g["language"] != "c"]
    if len(c_grps) > args.max_c_grpo:
        c_grps.sort(key=lambda x: (x["tier"], x["tid"]))
        c_grps = c_grps[: args.max_c_grpo]
    final_groups = non_c_grps + c_grps

    grpo_eps: list[dict[str, Any]] = []
    for g in final_groups:
        pos_adv = 1.0 / float(len(g["pos"]))
        neg_adv = -1.0 / float(len(g["neg"]))
        for pe in g["pos"]:
            ec = dict(pe)
            ec["pool"] = "grpo"
            ec["advantage"] = pos_adv
            ec["weight"] = g["weight"]
            grpo_eps.append(ec)
        for ne in g["neg"]:
            ec = dict(ne)
            ec["pool"] = "grpo"
            ec["advantage"] = neg_adv
            ec["weight"] = g["weight"]
            grpo_eps.append(ec)

    # 2. Build RFT Pool (100% real OSS, crisp anti-bloat: on-policy passes + optional crisp base_super_s2 + crisp DS41F!)
    rft_by_tid: dict[str, dict[str, Any]] = {}
    for tid, lst in sorted(onpolicy_pos.items()):
        best = dict(sorted(lst, key=lambda x: (x["think_c_per_turn"], -x["turns"]))[0])
        best["pool"] = "rft"
        best["advantage"] = 0.0
        best["weight"] = 1.60
        rft_by_tid[tid] = best
    if args.include_bs_rft:
        for tid, lst in sorted(bs_pos.items()):
            if tid in rft_by_tid:
                continue
            crisp_bs = [x for x in lst if x["think_c_per_turn"] <= args.max_bs_rft_cpt]
            if not crisp_bs:
                continue
            best = dict(sorted(crisp_bs, key=lambda x: (x["think_c_per_turn"], -x["turns"]))[0])
            best["pool"] = "rft"
            best["advantage"] = 0.0
            best["weight"] = 1.35
            rft_by_tid[tid] = best
    for tid, lst in sorted(teacher_crisp_pos.items()):
        if tid in rft_by_tid:
            continue
        best = dict(sorted(lst, key=lambda x: (x["think_c_per_turn"], -x["turns"]))[0])
        best["pool"] = "rft"
        best["advantage"] = 0.0
        best["weight"] = 1.00
        rft_by_tid[tid] = best

    rft_list = list(rft_by_tid.values())
    c_rft = [e for e in rft_list if e["language"] == "c"]
    non_c_rft = [e for e in rft_list if e["language"] != "c"]
    if len(c_rft) > args.max_c_rft:
        c_rft.sort(key=lambda x: (0 if x["policy_origin"] == "s6_r1_soup_onpolicy" else 1, x["think_c_per_turn"]))
        c_rft = c_rft[: args.max_c_rft]
    rft_eps = non_c_rft + c_rft
    # Normalize mean RFT weight to 1.0
    if rft_eps:
        wmean = statistics.mean(e["weight"] for e in rft_eps)
        for e in rft_eps:
            e["weight"] = round(e["weight"] / wmean, 5)

    # Strict assertions
    by_gid = collections.defaultdict(list)
    for e in grpo_eps:
        by_gid[e["group_id"]].append(e)
    max_zs = max((abs(sum(x["weight"] * x["advantage"] for x in grp)) for grp in by_gid.values()), default=0.0)
    assert max_zs < 1e-6, f"GRPO zero-sum failed: {max_zs}"
    all_train_ids = {e["id"] for e in (rft_eps + grpo_eps)}
    assert not (all_train_ids & dev94_ids), "Dev94 overlap!"
    assert not (all_train_ids & val_ids), "Val overlap!"
    assert all(S6._has_think(e) for e in (rft_eps + grpo_eps)), "Zero-think leak!"

    val_meta = json.loads((val_src_dir / "lr_val_episodes.jsonl").open(encoding="utf-8").readline())
    meta_hdr = {
        "type": "meta",
        "stage": "stage6_r2_onpolicy",
        "tools": val_meta["tools"],
        "opencode_tools": D4C.OPENCODE_TOOLS_FULL,
        "rft_episodes": len(rft_eps),
        "grpo_groups": len(final_groups),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [("s6r2_rft_episodes.jsonl", rft_eps), ("s6r2_grpo_episodes.jsonl", grpo_eps)]:
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta_hdr) + "\n")
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    shutil.copy2(val_src_dir / "lr_val_episodes.jsonl", args.out_dir / "s6r2_val_episodes.jsonl")
    shutil.copy2(val_src_dir / "lr_val_contrast_episodes.jsonl", args.out_dir / "s6r2_val_contrast_episodes.jsonl")
    shutil.copy2(TRAIN_ROOT / "eval/results/stage5b_little_risk/stage_lr/opencode_parity20.jsonl", args.out_dir / "opencode_parity20.jsonl")

    g_pos = [e for e in grpo_eps if e["cve_passed"]]
    g_neg = [e for e in grpo_eps if not e["cve_passed"]]
    summary = {
        "status": "ok",
        "r2_rollouts_loaded": len(r2_eps),
        "r2_rollouts_passed": sum(1 for e in r2_eps if e["cve_passed"]),
        "r2_unique_tasks_passed": len(onpolicy_pos),
        "dropped_verbose_teacher_passes": dropped_verbose_teacher,
        "grpo_groups": len(final_groups),
        "grpo_episodes": len(grpo_eps),
        "grpo_tier_counts": dict(sorted(tier_counts.items())),
        "grpo_groups_by_lang": dict(sorted(collections.Counter(g["language"] for g in final_groups).items())),
        "grpo_pos_mean_turns": round(statistics.mean(e["turns"] for e in g_pos), 2) if g_pos else 0,
        "grpo_neg_mean_turns": round(statistics.mean(e["turns"] for e in g_neg), 2) if g_neg else 0,
        "grpo_pos_mean_think_cpt": round(statistics.mean(e["think_c_per_turn"] for e in g_pos), 1) if g_pos else 0,
        "grpo_neg_mean_think_cpt": round(statistics.mean(e["think_c_per_turn"] for e in g_neg), 1) if g_neg else 0,
        "rft_total": len(rft_eps),
        "rft_by_origin": dict(sorted(collections.Counter(e["policy_origin"] for e in rft_eps).items())),
        "rft_by_lang": dict(sorted(collections.Counter(e["language"] for e in rft_eps).items())),
        "rft_mean_turns": round(statistics.mean(e["turns"] for e in rft_eps), 2) if rft_eps else 0,
        "rft_mean_think_cpt": round(statistics.mean(e["think_c_per_turn"] for e in rft_eps), 1) if rft_eps else 0,
        "max_group_zero_sum_err": max_zs,
        "dev94_overlap": 0,
        "val_overlap": 0,
        "cwebench_contam": 0,
        "zero_think_count": 0,
    }
    (args.out_dir / "s6r2_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
