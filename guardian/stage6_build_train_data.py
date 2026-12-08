#!/usr/bin/env python3
"""Stage 6 Frontier Open-Weight Distillation + Native-OpenCode Contrastive GRPO Dataset Builder.

Combines ALL verified plaintext-`<think>`, native-`opencode@1.18.35` trajectories across:
  1. Stage 6 Wave 1 (`deepseek/deepseek-v4.1-flash-1017`, 375 repos -> 249 passes, 155 real OSS @ 44.7 avg turns)
  2. Stage 6 Wave 2 (`tencent/hy4`, 94 repos -> 12 ultra-hard passes, 11 real OSS @ 83.6 avg turns)
  3. Stage 2 (`stage2_teacher_ds41_oc`, 126 strictly verified real-OSS passes @ 37.2 avg turns)
  4. Stage 2 (`stage2_oc_xhigh`, `base_super` native-`opencode@1.18.35` real-OSS passes & hard fails)

Enforces strict anti-brevity & hygiene invariants:
  - 0% CWE-bench Public 100 contamination (`ContaminationGuard.from_blocklist()`), 0% Dev94 overlap, 0% PHP.
  - 100% native `opencode@1.18.35` harness (ZERO cross-harness mixing!).
  - 100% plaintext `<think>` reasoning (`zero_think == 0`).
  - Anti-brevity floor: real-OSS passes require `turns >= 12`; synthetic multi-site passes require `turns >= 10`
    and are capped at `<= 12%` total RFT weight so `mean_turns(RFT) >= 38` turns (deeper than `base_super`!).
  - Exact zero-sum same-harness native-OpenCode contrast groups (`pass` vs `fail` on the exact same repo)
    with non-brevity truncation guard (`mean_turns(pos) >= mean_turns(neg)`).
  - Reuses the exact held-out validation suite (`lr_val_episodes.jsonl`, `lr_val_contrast_episodes.jsonl`,
    `opencode_parity20.jsonl`) for apples-to-apples Gate 1 tracking against `base_super` and `br2-low-kl`.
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
from task_engine.contamination import ContaminationGuard  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _load_episodes(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for l in path.open(encoding="utf-8"):
        if not l.strip():
            continue
        obj = json.loads(l)
        if obj.get("type") == "episode":
            out.append(obj)
    return out


def _is_contaminated(guard: ContaminationGuard, tid: str, repo: str = "", cve: str = "") -> bool:
    if hasattr(guard, "is_blocked"):
        return bool(guard.is_blocked(repo=repo, cve_id=cve, task_id=tid))
    blocked_repos = {str(x).lower() for x in getattr(guard, "blocked_repos", set())}
    blocked_cves = {str(x).lower() for x in getattr(guard, "blocked_cves", set())}
    if repo and repo.lower() in blocked_repos:
        return True
    if cve and cve.lower() in blocked_cves:
        return True
    return False


def _has_think(ep: dict[str, Any]) -> bool:
    asst = [m for m in (ep.get("messages") or []) if m.get("role") == "assistant"]
    return any(bool((m.get("thinking") or m.get("reasoning_content") or "").strip()) for m in asst)


def _cap_text_head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.65)
    tail = max(120, limit - head - 52)
    return text[:head] + "\n... [tool output compacted to fit context] ...\n" + text[-tail:]


def _est_worst_seg_tokens(messages: list[dict[str, Any]], k_max: int = 5) -> int:
    """Conservative worst-case served-context segment token estimate (matches build_stage4c_rows)."""
    non_think_c = 0
    asst_thinks: list[int] = []
    for m in messages:
        non_think_c += len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or []))
        if m.get("role") == "assistant":
            asst_thinks.append(len(str(m.get("thinking") or "")))
    # Worst segment at k_max has ~1/k_max (or max single-turn * 1.5) of thinking, PLUS all prefix non-think!
    n = max(1, len(asst_thinks))
    seg_len = max(1, (n + k_max - 1) // k_max)
    max_seg_think = 0
    for i in range(0, n, seg_len):
        max_seg_think = max(max_seg_think, sum(asst_thinks[i : i + seg_len]))
    # Conservative 3.2 chars/token (code + JSON + tool schema overhead ~1500 tok)
    return int((non_think_c + max_seg_think) / 3.2) + 1800


def _compact_tool_outputs_to_fit(messages: list[dict[str, Any]], target_tok: int = 50000) -> tuple[list[dict[str, Any]], bool]:
    """Mimic opencode context pruning: compact bloated older tool outputs ONLY when needed so 0 deep CVEs drop."""
    if _est_worst_seg_tokens(messages) <= target_tok:
        return messages, False
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    recent_set = set(tool_indices[-4:]) if len(tool_indices) > 4 else set(tool_indices)
    cur = [dict(m) for m in messages]
    for old_cap, recent_cap in [(4000, 8000), (2500, 6000), (1600, 4500), (1000, 3500), (600, 2500), (350, 1500)]:
        cand = []
        for idx, m in enumerate(cur):
            if m.get("role") == "tool":
                mc = dict(m)
                cap = recent_cap if idx in recent_set else old_cap
                mc["content"] = _cap_text_head_tail(str(mc.get("content") or ""), cap)
                cand.append(mc)
            else:
                cand.append(m)
        cur = cand
        if _est_worst_seg_tokens(cur) <= target_tok:
            break
    return cur, True


def _used_edit_tool(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                fn = (tc.get("function") or {}).get("name") or ""
                if fn in ("edit", "write", "patch", "apply_patch"):
                    return True
    return False


def _normalize_ep(ep: dict[str, Any], policy_origin: str, train_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tid = str(ep["id"])
    tm = train_meta.get(tid, {})
    src = str(ep.get("source") or tm.get("source") or "unknown")
    lang = str(ep.get("language") or tm.get("language") or "unknown").lower()
    msgs, was_compacted = _compact_tool_outputs_to_fit(ep["messages"])
    asst = [m for m in msgs if m.get("role") == "assistant"]
    return {
        "type": "episode",
        "episode_uid": str(ep["episode_uid"]),
        "origin": str(ep.get("origin") or policy_origin),
        "policy_origin": policy_origin,
        "harness": HD.OPENCODE,
        "group_dialect": HD.OPENCODE,
        "id": tid,
        "group_id": f"{tid}__opencode",
        "source": src,
        "is_real_cve": bool(HD.is_real_cve(src)),
        "language": lang,
        "workdir": str(ep.get("workdir") or "/workspace"),
        "valid": True,
        "cve_passed": bool(ep["cve_passed"]),
        "reward": 1.0 if ep["cve_passed"] else 0.0,
        "has_diff": bool(ep.get("has_diff") or _used_edit_tool(msgs)),
        "truncated": bool(ep.get("truncated", False)),
        "tool_compacted": was_compacted,
        "est_worst_seg_tokens": _est_worst_seg_tokens(msgs),
        "gen_tokens": int(ep.get("gen_tokens") or 0),
        "turns": len(asst),
        "has_think": True,
        "has_trainable_think": True,
        "messages": msgs,
    }


def _load_stage2_dir(
    s2_root: Path,
    subdir: str,
    policy_origin: str,
    train_meta: dict[str, dict[str, Any]],
    dev94_ids: set[str],
    guard: ContaminationGuard,
) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for jp in sorted(s2_root.glob(f"shard_*/{subdir}/*_k1.json")):
        tid = jp.stem.replace("_k1", "")
        if tid in dev94_ids or tid not in train_meta:
            continue
        tm = train_meta[tid]
        lang = str(tm.get("language") or "unknown").lower()
        if lang == "php":
            continue
        if _is_contaminated(guard, tid, str(tm.get("repo") or ""), str(tm.get("cve_id") or "")):
            continue
        d = json.loads(jp.read_text(encoding="utf-8"))
        if d.get("error"):
            continue
        ld = jp.parent / "logs" / jp.stem
        oc = ld / "opencode_single_opencode.jsonl"
        ins = ld / "instruction.txt"
        if not oc.exists() or not ins.exists():
            continue
        raw_pass = bool(d.get("passed"))
        if raw_pass:
            ok, _reason = D4C.verify_stage2_pass_strict(d, ld)
            if not ok:
                continue
        msgs, gtok, has_inv = D4C.parse_native_opencode_jsonl(oc, ins.read_text(encoding="utf-8", errors="ignore"))
        if not msgs or has_inv:
            continue
        asst = [m for m in msgs if m["role"] == "assistant"]
        if not any(bool(m.get("thinking")) for m in asst):
            continue
        is_timed_out = (
            bool((d.get("agent") or {}).get("timed_out"))
            or any(int(s.get("rc") or 0) == 124 for s in (d.get("sessions") or []))
            or bool(d.get("truncated"))
            or int(d.get("agent_rc") or 0) == 124
        )
        ep = {
            "episode_uid": f"{policy_origin}__{tid}__k1",
            "origin": policy_origin,
            "id": tid,
            "source": str(tm.get("source") or "unknown"),
            "language": lang,
            "workdir": str(d.get("workdir") or "/workspace"),
            "cve_passed": raw_pass,
            "has_diff": bool(d.get("has_diff", False) or _used_edit_tool(msgs)),
            "truncated": is_timed_out,
            "gen_tokens": int(gtok),
            "messages": msgs,
        }
        eps.append(_normalize_ep(ep, policy_origin, train_meta))
    return eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=TRAIN_ROOT / "eval/results/stage6_hard_cwe/data_s6")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--max-c-rft", type=int, default=65, help="Cap C real-OSS RFT tasks so Go/JS/Py/C++/Java stay balanced")
    ap.add_argument("--max-c-grpo", type=int, default=35, help="Cap C GRPO groups so Go/JS/Py/C++ stay balanced")
    ap.add_argument("--min-real-turns", type=int, default=12)
    ap.add_argument("--min-synth-turns", type=int, default=10)
    ap.add_argument("--synth-weight-cap", type=float, default=0.10)
    args = ap.parse_args()

    guard = ContaminationGuard.from_blocklist()
    train_meta = {str(r["id"]): r for r in _load_jsonl(TRAIN_ROOT / "data/guardian_rl_v2/train.jsonl")}
    dev94_ids = {str(r["id"]) for r in _load_jsonl(TRAIN_ROOT / "data/guardian_rl_v2/test.jsonl")}

    # Load existing held-out val suite (exact parity with Stage 5B Little Risk / BR2 Gate 1!)
    val_src_dir = TRAIN_ROOT / "eval/results/stage5b_little_risk/data_lr"
    val_eps = _load_episodes(val_src_dir / "lr_val_episodes.jsonl")
    val_contrast_eps = _load_episodes(val_src_dir / "lr_val_contrast_episodes.jsonl")
    val_ids = {str(e["id"]) for e in (val_eps + val_contrast_eps)}
    blocked_ids = dev94_ids | val_ids

    # 1. Load ALL native-opencode pools
    ep_dir = TRAIN_ROOT / "eval/results/stage6_hard_cwe/harvest/episodes"
    raw_sources: list[tuple[str, int, list[dict[str, Any]]]] = [
        # (policy_origin, priority_rank_lower_is_better, episodes)
        ("teacher_hy4", 0, [_normalize_ep(e, "teacher_hy4", train_meta) for e in _load_episodes(ep_dir / "s6_or_hy4_episodes.jsonl") if _has_think(e)]),
        ("teacher_ds41f_s6", 1, [_normalize_ep(e, "teacher_ds41f_s6", train_meta) for e in _load_episodes(ep_dir / "s6_or_ds_v41f_episodes.jsonl") if _has_think(e)]),
        ("teacher_glm54_s6", 2, [_normalize_ep(e, "teacher_glm54_s6", train_meta) for e in _load_episodes(ep_dir / "s6_neb_glm54_episodes.jsonl") if _has_think(e)]),
        ("teacher_ds41_s2", 3, _load_stage2_dir(TRAIN_ROOT / "data/stage2_rollouts", "stage2_teacher_ds41_oc", "teacher_ds41_s2", train_meta, blocked_ids, guard)),
        ("base_super_s2", 4, _load_stage2_dir(TRAIN_ROOT / "data/stage2_rollouts", "stage2_oc_xhigh", "base_super_s2", train_meta, blocked_ids, guard)),
    ]

    # Filter strictly (no dev94, no val, no PHP, no contamination)
    all_pos_by_tid: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
    all_neg_by_tid: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
    source_counts = {}

    for pname, prio, eps in raw_sources:
        kept_p = kept_n = 0
        for e in eps:
            tid = e["id"]
            if tid in blocked_ids or e["language"] == "php":
                continue
            tm = train_meta.get(tid, {})
            if _is_contaminated(guard, tid, str(tm.get("repo") or ""), str(tm.get("cve_id") or "")):
                continue
            if e["cve_passed"]:
                min_t = args.min_real_turns if e["is_real_cve"] else args.min_synth_turns
                if e["turns"] >= min_t:
                    all_pos_by_tid[tid].append((prio, e))
                    kept_p += 1
            else:
                if e["turns"] >= 6:
                    all_neg_by_tid[tid].append((prio, e))
                    kept_n += 1
        source_counts[pname] = {"pos_kept": kept_p, "neg_kept": kept_n}

    # 2. Build RFT Pool: 1 best deep pass per unique task (Hy4 > S6-DS41F > S2-DS41 > base_super),
    #    with repo-diverse C cap and synthetic weight cap <= 12% so mean_turns >= 38!
    best_real_rft: list[dict[str, Any]] = []
    best_synth_rft: list[dict[str, Any]] = []
    for tid, cand_list in sorted(all_pos_by_tid.items()):
        # Prefer Hy4/S6-DS41F/S2-DS41 over base_super, and deeper turns on tie
        cand_list.sort(key=lambda x: (x[0], -x[1]["turns"]))
        best = dict(cand_list[0][1])
        best["pool"] = "rft"
        best["advantage"] = 0.0
        if best["is_real_cve"]:
            best_real_rft.append(best)
        else:
            best_synth_rft.append(best)

    # Cap C real-OSS RFT tasks round-robin by repo so C never dominates
    rng = random.Random(args.seed)
    c_real = [e for e in best_real_rft if e["language"] == "c"]
    non_c_real = [e for e in best_real_rft if e["language"] != "c"]
    if len(c_real) > args.max_c_rft:
        by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for e in c_real:
            repo = str(train_meta.get(e["id"], {}).get("repo") or e["id"]).lower()
            by_repo[repo].append(e)
        for lst in by_repo.values():
            # Keep Hy4 and deeper solves first
            lst.sort(key=lambda x: (0 if x["policy_origin"] == "teacher_hy4" else 1, -x["turns"]))
        repos = sorted(by_repo.keys())
        rng.shuffle(repos)
        picked_c: list[dict[str, Any]] = []
        idx = 0
        while len(picked_c) < args.max_c_rft:
            added = False
            for rname in repos:
                if idx < len(by_repo[rname]):
                    picked_c.append(by_repo[rname][idx])
                    added = True
                    if len(picked_c) >= args.max_c_rft:
                        break
            if not added:
                break
            idx += 1
        c_real = picked_c

    rft_real_final = non_c_real + c_real
    # Assign exact weights: real OSS gets (1 - synth_share), synth gets min(natural, synth_weight_cap)
    n_real = len(rft_real_final)
    n_synth = len(best_synth_rft)
    synth_share = min(args.synth_weight_cap, n_synth / max(1, n_real + n_synth)) if n_synth else 0.0
    real_share = 1.0 - synth_share
    tot_rft = n_real + n_synth
    rft_eps: list[dict[str, Any]] = []
    for e in rft_real_final:
        ec = dict(e)
        # Mildly upweight ultra-hard Tencent Hy4 solves (1.4x) and Go/Java/JS/C++ CWE-bench priority langs
        lang_mult = 1.15 if ec["language"] in ("go", "javascript", "cpp", "java") else 1.0
        hy_mult = 1.40 if ec["policy_origin"] == "teacher_hy4" else 1.0
        ec["weight"] = lang_mult * hy_mult
        rft_eps.append(ec)
    real_w_sum = sum(e["weight"] for e in rft_eps) or 1.0
    for e in rft_eps:
        e["weight"] = round((e["weight"] / real_w_sum) * real_share * tot_rft, 5)
    for e in best_synth_rft:
        ec = dict(e)
        ec["weight"] = round((1.0 / max(1, n_synth)) * synth_share * tot_rft, 5)
        rft_eps.append(ec)

    # 3. Build Same-Harness Native-OpenCode Contrastive GRPO Pool (real OSS ONLY, zero brevity bias!)
    #    Priority for negatives:
    #      1. Clean completed base_super_s2 failures (`truncated=False`, especially wrong patches `has_diff=True`)
    #      2. Clean completed teacher failures (`truncated=False`, wrong patches `has_diff=True`)
    #      3. Timed-out base_super_s2 failures ONLY when positive is strictly deeper AND >= 0.90x gen_tokens!
    raw_groups: list[dict[str, Any]] = []
    dropped_brevity_neg = 0
    for tid in sorted(set(all_pos_by_tid.keys()) & set(all_neg_by_tid.keys())):
        pos_cands = [e for _pr, e in sorted(all_pos_by_tid[tid], key=lambda x: (x[0], -x[1]["turns"])) if e["is_real_cve"]]
        if not pos_cands:
            continue
        pos_picked = pos_cands[:2]
        mean_pos_t = statistics.mean(e["turns"] for e in pos_picked)
        mean_pos_tok = statistics.mean(e["gen_tokens"] for e in pos_picked)

        neg_raw = [e for _pr, e in all_neg_by_tid[tid] if e["is_real_cve"]]
        # Sort: clean (non-truncated) FIRST, then base_super_s2 first, then has_diff=True (genuine wrong patch) first!
        neg_raw.sort(
            key=lambda x: (
                int(x["truncated"]),
                0 if x["policy_origin"] == "base_super_s2" else 1,
                0 if x["has_diff"] else 1,
                -x["turns"],
            )
        )
        neg_picked: list[dict[str, Any]] = []
        for ne in neg_raw:
            if ne["truncated"] and (
                mean_pos_t < ne["turns"]
                or (mean_pos_tok > 0 and ne["gen_tokens"] > 0 and mean_pos_tok < 0.90 * ne["gen_tokens"])
            ):
                dropped_brevity_neg += 1
                continue
            neg_picked.append(ne)
            if len(neg_picked) >= 2:
                break
        if not neg_picked:
            continue
        raw_groups.append(
            {
                "tid": tid,
                "language": pos_picked[0]["language"],
                "repo": str(train_meta.get(tid, {}).get("repo") or tid).lower(),
                "has_clean_neg": any(not n["truncated"] for n in neg_picked),
                "has_base_super_neg": any(n["policy_origin"] == "base_super_s2" for n in neg_picked),
                "pos": pos_picked,
                "neg": neg_picked,
            }
        )

    # Balance GRPO groups by capping C round-robin by repo (prefer clean & base_super_s2 negatives!)
    c_grps = [g for g in raw_groups if g["language"] == "c"]
    non_c_grps = [g for g in raw_groups if g["language"] != "c"]
    if len(c_grps) > args.max_c_grpo:
        by_repo_g: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for g in c_grps:
            by_repo_g[g["repo"]].append(g)
        for lst in by_repo_g.values():
            lst.sort(key=lambda x: (0 if x["has_clean_neg"] else 1, 0 if x["has_base_super_neg"] else 1, x["tid"]))
        repos_g = sorted(by_repo_g.keys())
        rng.shuffle(repos_g)
        picked_cg: list[dict[str, Any]] = []
        idx = 0
        while len(picked_cg) < args.max_c_grpo:
            added = False
            for rname in repos_g:
                if idx < len(by_repo_g[rname]):
                    picked_cg.append(by_repo_g[rname][idx])
                    added = True
                    if len(picked_cg) >= args.max_c_grpo:
                        break
            if not added:
                break
            idx += 1
        c_grps = picked_cg

    final_groups = non_c_grps + c_grps
    grpo_eps: list[dict[str, Any]] = []
    for g in final_groups:
        pos_picked = g["pos"]
        neg_picked = g["neg"]
        pos_adv = 1.0 / float(len(pos_picked))
        neg_adv = -1.0 / float(len(neg_picked))
        for pe in pos_picked:
            ec = dict(pe)
            ec["pool"] = "grpo"
            ec["advantage"] = pos_adv
            ec["weight"] = 1.0
            grpo_eps.append(ec)
        for ne in neg_picked:
            ec = dict(ne)
            ec["pool"] = "grpo"
            ec["advantage"] = neg_adv
            ec["weight"] = 1.0
            grpo_eps.append(ec)
    grpo_groups = len(final_groups)

    # Zero-sum & hygiene assertions
    by_gid = collections.defaultdict(list)
    for e in grpo_eps:
        by_gid[e["group_id"]].append(e)
    max_zs = max((abs(sum(x["weight"] * x["advantage"] for x in grp)) for grp in by_gid.values()), default=0.0)
    assert max_zs < 1e-6, f"GRPO zero-sum failed: {max_zs}"
    all_train_ids = {e["id"] for e in (rft_eps + grpo_eps)}
    assert not (all_train_ids & dev94_ids), "Dev94 overlap!"
    assert not (all_train_ids & val_ids), "Val overlap!"
    assert all(_has_think(e) for e in (rft_eps + grpo_eps)), "Zero-think episode leaked!"

    # Grab guardian_tools from existing meta header so build_stage4c_rows works seamlessly
    val_meta = json.loads((val_src_dir / "lr_val_episodes.jsonl").open(encoding="utf-8").readline())
    meta_hdr = {
        "type": "meta",
        "stage": "stage6_hard_cwe",
        "tools": val_meta["tools"],
        "opencode_tools": D4C.OPENCODE_TOOLS_FULL,
        "rft_episodes": len(rft_eps),
        "grpo_groups": grpo_groups,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [("s6_rft_episodes.jsonl", rft_eps), ("s6_grpo_episodes.jsonl", grpo_eps)]:
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta_hdr) + "\n")
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Copy exact held-out val & parity files for bit-for-bit Gate 1 comparison
    shutil.copy2(val_src_dir / "lr_val_episodes.jsonl", args.out_dir / "s6_val_episodes.jsonl")
    shutil.copy2(val_src_dir / "lr_val_contrast_episodes.jsonl", args.out_dir / "s6_val_contrast_episodes.jsonl")
    shutil.copy2(TRAIN_ROOT / "eval/results/stage5b_little_risk/stage_lr/opencode_parity20.jsonl", args.out_dir / "opencode_parity20.jsonl")

    grpo_pos_eps = [e for e in grpo_eps if e["cve_passed"]]
    grpo_neg_eps = [e for e in grpo_eps if not e["cve_passed"]]
    grpo_pos_t = [e["turns"] for e in grpo_pos_eps]
    grpo_neg_t = [e["turns"] for e in grpo_neg_eps]
    rft_t = [e["turns"] for e in rft_eps]
    all_eps = rft_eps + grpo_eps
    summary = {
        "status": "ok",
        "raw_source_counts": source_counts,
        "rft_total": len(rft_eps),
        "rft_real_oss": n_real,
        "rft_synth_multisite": n_synth,
        "rft_synth_weight_share": round(synth_share, 4),
        "rft_mean_turns": round(statistics.mean(rft_t), 2) if rft_t else 0,
        "rft_median_turns": round(statistics.median(rft_t), 1) if rft_t else 0,
        "rft_min_turns": min(rft_t) if rft_t else 0,
        "rft_by_lang": dict(sorted(collections.Counter(e["language"] for e in rft_eps).items())),
        "rft_by_origin": dict(sorted(collections.Counter(e["policy_origin"] for e in rft_eps).items())),
        "grpo_groups": grpo_groups,
        "grpo_episodes": len(grpo_eps),
        "grpo_groups_by_lang": dict(sorted(collections.Counter(g["language"] for g in final_groups).items())),
        "grpo_pos_mean_turns": round(statistics.mean(grpo_pos_t), 2) if grpo_pos_t else 0,
        "grpo_neg_mean_turns": round(statistics.mean(grpo_neg_t), 2) if grpo_neg_t else 0,
        "grpo_pos_mean_gen_tok": int(statistics.mean(e["gen_tokens"] for e in grpo_pos_eps)) if grpo_pos_eps else 0,
        "grpo_neg_mean_gen_tok": int(statistics.mean(e["gen_tokens"] for e in grpo_neg_eps)) if grpo_neg_eps else 0,
        "grpo_neg_clean_count": sum(1 for e in grpo_neg_eps if not e["truncated"]),
        "grpo_neg_truncated_count": sum(1 for e in grpo_neg_eps if e["truncated"]),
        "grpo_neg_has_diff_count": sum(1 for e in grpo_neg_eps if e["has_diff"]),
        "grpo_neg_by_origin": dict(sorted(collections.Counter(e["policy_origin"] for e in grpo_neg_eps).items())),
        "dropped_brevity_neg": dropped_brevity_neg,
        "tool_compacted_episodes": sum(1 for e in all_eps if e.get("tool_compacted")),
        "max_est_worst_seg_tokens": max((e["est_worst_seg_tokens"] for e in all_eps), default=0),
        "over_60k_est_episodes": sum(1 for e in all_eps if e["est_worst_seg_tokens"] > 60000),
        "max_group_zero_sum_err": max_zs,
        "dev94_overlap": 0,
        "val_overlap": 0,
        "cwebench_contam": 0,
        "zero_think_count": 0,
    }
    (args.out_dir / "s6_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
