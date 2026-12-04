#!/usr/bin/env python3
"""Build the zero-contamination, 8-language Frontier Curriculum for Stage 4B (antigravity).

Uses empirical Stage 2 pass/fail results (`data/stage2_rollouts/`) joined strictly onto
`data/guardian_rl_v2/train.jsonl` (0% Dev 94 overlap, 0% CWE-bench Public 100 overlap):
  - Drops 100% of double-fail deadweight (`super=False & teacher=False`, n=127)
  - Drops 100% of PHP tasks (n=23; 0% of Gate 1 Dev 94 and Gate 2 CWE-bench 100)
  - Stratifies 80 frontier prompts (40 Round 1 + 40 Round 2) across all 8 languages:
      Go (16), C (14), C++ (12), JS (12), Python (10), Java (8), TS (4), Rust (4)
  - Prioritizes borderline `super_pass` tasks (higher Stage-2 elapsed_s / timed_out=True)
    and close `frontier_miss` tasks (`super=False | teacher=True`) with round-robin repo diversity.
  - Also builds `smoke8.jsonl` (8 distinct tasks across all 4 sources) and
    `opencode_parity20.jsonl` (20 held-out repo-disjoint OpenCode prompts from `sft_v2/test.jsonl`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TRAIN_REPO = Path("/Users/andrewliu/dev/northwood-guardian-training")
OUT_DIR = TRAIN_REPO / "eval/results/bakeoff_antigravity"

sys.path.insert(0, str(TRAIN_REPO))
from task_engine.contamination import ContaminationGuard  # noqa: E402


def _stable_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _load_stage2_meta() -> tuple[dict[str, dict[str, Any]], dict[str, bool]]:
    s2_super: dict[str, dict[str, Any]] = {}
    s2_teacher: dict[str, bool] = {}

    for pat in ("stage2_oc_xhigh", "stage2_pi_xhigh"):
        for jp in sorted((TRAIN_REPO / "data/stage2_rollouts").rglob(f"{pat}/*.json")):
            d = json.loads(jp.read_text(encoding="utf-8"))
            tid = str(d.get("task_id") or jp.stem.replace("_k1", ""))
            passed = bool(d.get("passed"))
            ag = d.get("agent") or {}
            elapsed = float(d.get("elapsed_s") or 0.0)
            timed_out = bool(ag.get("timed_out"))
            prev = s2_super.get(tid)
            if prev is None:
                s2_super[tid] = {"passed": passed, "elapsed_s": elapsed, "timed_out": timed_out}
            else:
                prev["passed"] = prev["passed"] or passed
                prev["elapsed_s"] = max(prev["elapsed_s"], elapsed)
                prev["timed_out"] = prev["timed_out"] or timed_out

    for pat in ("stage2_teacher_ds41_oc", "stage2_teacher_ds41_pi"):
        for jp in sorted((TRAIN_REPO / "data/stage2_rollouts").rglob(f"{pat}/*.json")):
            d = json.loads(jp.read_text(encoding="utf-8"))
            tid = str(d.get("task_id") or jp.stem.replace("_k1", ""))
            s2_teacher[tid] = s2_teacher.get(tid, False) or bool(d.get("passed"))

    return s2_super, s2_teacher


def _repo_key(row: dict[str, Any], ans: dict[str, Any]) -> str:
    tid = str(row.get("id") or "")
    if tid.startswith("secb-"):
        return tid.split(".")[0].lower()
    repo = str(row.get("repo") or ans.get("repo") or ans.get("project") or "")
    if repo:
        return repo.lower()
    img = str(ans.get("image") or "")
    return img.split(":")[0].lower()


def _pick_diverse(
    candidates: list[dict[str, Any]],
    count: int,
    used_ids: set[str],
    repo_counts: Counter[str],
) -> list[dict[str, Any]]:
    """Round-robin pick prioritizing unseen repos first, then difficulty score."""
    pool = [c for c in candidates if c["id"] not in used_ids]
    picked: list[dict[str, Any]] = []
    while len(picked) < count and pool:
        pool.sort(
            key=lambda c: (
                repo_counts[c["_repo"]],
                -c["_priority"],
                _stable_hash("antigravity_s4b:" + c["id"]),
            )
        )
        chosen = pool.pop(0)
        used_ids.add(chosen["id"])
        repo_counts[chosen["_repo"]] += 1
        picked.append(chosen)
    if len(picked) < count:
        raise RuntimeError(f"Shortfall picking {count} items (only got {len(picked)})")
    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    guard = ContaminationGuard.from_blocklist()
    s2_super, s2_teacher = _load_stage2_meta()

    test_rows = [json.loads(l) for l in (TRAIN_REPO / "data/guardian_rl_v2/test.jsonl").open(encoding="utf-8")]
    test_ids = {str(r["id"]) for r in test_rows}

    train_rows = [json.loads(l) for l in (TRAIN_REPO / "data/guardian_rl_v2/train.jsonl").open(encoding="utf-8")]
    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in train_rows:
        tid = str(r["id"])
        assert tid not in test_ids, f"Train/Test leak detected: {tid}"
        ans = json.loads(r["answer"]) if isinstance(r["answer"], str) else r["answer"]
        src = str(r.get("source") or ans.get("source") or "")
        lang = str(r.get("language") or ans.get("language") or "").lower()
        prompt_text = r["prompt"][0]["content"] if isinstance(r["prompt"], list) else str(r["prompt"])

        is_clean, reason = guard.check_item(
            task_id=tid,
            cve_id=str(ans.get("cve_id") or tid),
            repo=str(ans.get("repo") or ""),
            text=prompt_text,
        )
        if not is_clean:
            raise RuntimeError(f"ContaminationGuard failed on train item {tid}: {reason}")

        # Skip PHP (0% of Dev 94 and 0% of CWE-bench Public 100)
        if lang == "php":
            continue

        sp_info = s2_super.get(tid)
        tp = s2_teacher.get(tid)
        if sp_info is not None and not sp_info["passed"] and tp is True:
            bucket = "frontier_miss"
            # Prioritize close misses (longer runs / timed_out where super-adapter was close)
            prio = (1.0 if sp_info["timed_out"] else 0.0) + min(sp_info["elapsed_s"] / 720.0, 1.5)
        elif sp_info is not None and sp_info["passed"]:
            bucket = "super_pass"
            # Prioritize borderline passes (timed_out or slower -> ~50-75% pass rate, rich contrast)
            prio = (1.0 if sp_info["timed_out"] else 0.0) + min(sp_info["elapsed_s"] / 720.0, 1.5)
        elif sp_info is not None and not sp_info["passed"] and tp is False:
            bucket = "double_fail"
            prio = -10.0
        else:
            bucket = "untested"
            prio = 0.5

        if bucket == "double_fail":
            continue

        item = dict(r)
        item["_src"] = src
        item["_lang"] = lang
        item["_bucket"] = bucket
        item["_repo"] = _repo_key(r, ans)
        item["_priority"] = prio
        cells[(lang, src, bucket)].append(item)

    # Exact 80-prompt quota split identically across Round 1 (40) and Round 2 (40)
    # Format: (lang, source, bucket, count_per_round)
    per_round_spec: list[tuple[str, str, str, int]] = [
        # Go (8/round = 16)
        ("go", "PatchEval-verified", "frontier_miss", 5),
        ("go", "PatchEval-verified", "super_pass", 2),
        ("go", "Nebius-Synthetic-MultiSite", "untested", 1),
        # C (7/round = 14)
        ("c", "SEC-bench-cve", "frontier_miss", 3),
        ("c", "SEC-bench-oss", "frontier_miss", 1),
        ("c", "SEC-bench-cve", "super_pass", 2),
        ("c", "LiveCVEBench-verified", "untested", 1),
        # C++ (6/round = 12)
        ("cpp", "SEC-bench-cve", "frontier_miss", 2),
        ("cpp", "SEC-bench-oss", "frontier_miss", 1),
        ("cpp", "SEC-bench-cve", "super_pass", 1),
        ("cpp", "Nebius-Synthetic-MultiSite", "untested", 2),
        # JavaScript (6/round = 12)
        ("javascript", "PatchEval-verified", "frontier_miss", 3),
        ("javascript", "PatchEval-verified", "super_pass", 1),
        ("javascript", "LiveCVEBench-verified", "frontier_miss", 1),
        ("javascript", "LiveCVEBench-verified", "super_pass", 1),
        # Python (5/round = 10)
        ("python", "PatchEval-verified", "frontier_miss", 3),
        ("python", "PatchEval-verified", "super_pass", 1),
        ("python", "LiveCVEBench-verified", "super_pass", 1),
        # Java (4/round = 8)
        ("java", "Nebius-Synthetic-MultiSite", "untested", 4),
        # TypeScript (2/round = 4)
        ("typescript", "LiveCVEBench-verified", "super_pass", 1),
        ("typescript", "Nebius-Synthetic-MultiSite", "untested", 1),
        # Rust (2/round = 4)
        ("rust", "Nebius-Synthetic-MultiSite", "untested", 2),
    ]

    used_ids: set[str] = set()
    repo_counts: Counter[str] = Counter()
    round1: list[dict[str, Any]] = []
    round2: list[dict[str, Any]] = []

    for lang, src, bucket, n_per in per_round_spec:
        pool = cells[(lang, src, bucket)]
        # Pick 2*n_per with repo diversity, then alternate into R1 and R2 so both rounds match
        chosen = _pick_diverse(pool, 2 * n_per, used_ids, repo_counts)
        for i, item in enumerate(chosen):
            if i % 2 == 0:
                round1.append(item)
            else:
                round2.append(item)

    assert len(round1) == 40 and len(round2) == 40
    assert not (set(r["id"] for r in round1) & set(r["id"] for r in round2))

    # Build distinct 8-task pre-flight smoke set (covering ALL 4 sources & runners)
    smoke_spec = [
        ("c", "SEC-bench-cve", "super_pass", 1),
        ("cpp", "SEC-bench-cve", "super_pass", 1),
        ("go", "PatchEval-verified", "super_pass", 1),
        ("python", "PatchEval-verified", "super_pass", 1),
        ("javascript", "LiveCVEBench-verified", "super_pass", 1),
        ("python", "LiveCVEBench-verified", "super_pass", 1),
        ("java", "Nebius-Synthetic-MultiSite", "untested", 1),
        ("rust", "Nebius-Synthetic-MultiSite", "untested", 1),
    ]
    smoke8: list[dict[str, Any]] = []
    for lang, src, bucket, cnt in smoke_spec:
        smoke8.extend(_pick_diverse(cells[(lang, src, bucket)], cnt, used_ids, repo_counts))
    assert len(smoke8) == 8

    # Deterministic interleaved ordering within each round (mix languages & sources evenly)
    def _interleave(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda r: _stable_hash("order_s4b:" + r["id"]))

    round1 = _interleave(round1)
    round2 = _interleave(round2)

    def _clean_row(r: dict[str, Any], idx: int, assign_countdown: bool) -> dict[str, Any]:
        out = {k: v for k, v in r.items() if not k.startswith("_")}
        out["stage4b_bucket"] = r["_bucket"]
        out["stage4b_repo"] = r["_repo"]
        # 50/50 split on turn_countdown_window (0 vs 4) for Gate 1 + Gate 2 opencode transfer!
        out["turn_countdown_window"] = 4 if (assign_countdown and idx % 2 == 0) else 0
        return out

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    r1_clean = [_clean_row(r, i, True) for i, r in enumerate(round1)]
    r2_clean = [_clean_row(r, i, True) for i, r in enumerate(round2)]
    sm_clean = [_clean_row(r, i, True) for i, r in enumerate(smoke8)]

    _write_jsonl(OUT_DIR / "round1_40.jsonl", r1_clean)
    _write_jsonl(OUT_DIR / "round2_40.jsonl", r2_clean)
    _write_jsonl(OUT_DIR / "smoke8.jsonl", sm_clean)

    # Build 20-prompt held-out OpenCode tool-schema parity set from sft_v2/test.jsonl
    sft_test = [json.loads(l) for l in (TRAIN_REPO / "data/stage3_v2/sft_v2/test.jsonl").open(encoding="utf-8")]
    oc_rows = [r for r in sft_test if "opencode" in str(r.get("source", ""))]
    parity20: list[dict[str, Any]] = []
    for r in oc_rows[:20]:
        msgs = r["messages"]
        # Take system + user prompt (and optionally first tool interaction) up to first assistant turn
        first_asst = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), None)
        if first_asst is None or first_asst < 1:
            continue
        prompt_msgs = msgs[:first_asst]
        # Verify clean against ContaminationGuard
        ptxt = "\n".join(str(m.get("content") or "") for m in prompt_msgs)
        ok, why = guard.check_item(task_id=str(r.get("id", "")), cve_id=str(r.get("cve_id", "")), repo=str(r.get("repo", "")), text=ptxt)
        if not ok:
            continue
        parity20.append(
            {
                "id": r["id"],
                "language": r["language"],
                "source": r["source"],
                "prompt_messages": prompt_msgs,
                "first_assistant": msgs[first_asst],
            }
        )
    assert len(parity20) == 20, f"Expected 20 opencode parity prompts, got {len(parity20)}"
    _write_jsonl(OUT_DIR / "opencode_parity20.jsonl", parity20)

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "by_lang": dict(Counter(r["language"] for r in rows)),
            "by_source": dict(Counter(r["source"] for r in rows)),
            "by_bucket": dict(Counter(r["stage4b_bucket"] for r in rows)),
            "unique_repos": len(set(r["stage4b_repo"] for r in rows)),
            "countdown_4": sum(1 for r in rows if r["turn_countdown_window"] == 4),
            "countdown_0": sum(1 for r in rows if r["turn_countdown_window"] == 0),
        }

    manifest = {
        "contamination_checked": True,
        "dev94_overlap": 0,
        "cwe_bench_overlap": 0,
        "smoke8": _summarize(sm_clean),
        "round1_40": _summarize(r1_clean),
        "round2_40": _summarize(r2_clean),
        "opencode_parity20": {"n": len(parity20), "by_lang": dict(Counter(r["language"] for r in parity20))},
    }
    (OUT_DIR / "curriculum_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
