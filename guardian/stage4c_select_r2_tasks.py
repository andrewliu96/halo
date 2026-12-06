#!/usr/bin/env python3
"""Select 36 high-leverage frontier tasks (36 x G=4 = 144 native opencode@1.18.35 real-Docker rollouts)
for Stage 4C Big Risk Round 2.

Targets CWE-bench v2's highest-weight and most underserved native-opencode languages:
  - 10 Go real CVEs (PatchEval + LiveCVEBench)
  - 8 C + 6 C++ real CVEs (SEC-bench + LiveCVEBench — running on real Linux x86_64 Docker, 0 gVisor bugs!)
  - 6 Java + 6 Rust tasks (hardened multi-site + Java real CVE — filling the 0-Java / 0-Rust gap in Stage 2!)

Strictly verifies:
  - 0 overlap with Dev 94 (`data/guardian_rl_v2/test.jsonl`)
  - 0 overlap with Stage 4C 12-task held-out val set (`r1_val_episodes.jsonl`)
  - 0 CWE-bench v2 Public 100 contamination (`ContaminationGuard.from_blocklist()`)
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TRAINING_REPO = Path("/Users/andrewliu/dev/northwood-guardian-training")
if str(TRAINING_REPO) not in sys.path:
    sys.path.insert(0, str(TRAINING_REPO))

from task_engine.contamination import ContaminationGuard  # noqa: E402


def main() -> int:
    train_jsonl = TRAINING_REPO / "data/guardian_rl_v2/train.jsonl"
    test_jsonl = TRAINING_REPO / "data/guardian_rl_v2/test.jsonl"
    r1_dir = TRAINING_REPO / "eval/results/stage4c_big_risk/data_r1"
    out_dir = TRAINING_REPO / "eval/results/stage4c_big_risk/data_r2"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = [json.loads(l) for l in train_jsonl.open(encoding="utf-8") if l.strip()]
    test_ids = {json.loads(l)["id"] for l in test_jsonl.open(encoding="utf-8") if l.strip()}
    r1_summary = json.loads((r1_dir / "r1_data_summary.json").read_text(encoding="utf-8"))
    val_ids = set(r1_summary["val"]["task_ids_native_opencode"] + r1_summary["val"]["task_ids_guardian"])

    # Historical pass rates across all existing 795 rollouts (prioritize frontier / previously failing tasks!)
    hist_n: Counter[str] = Counter()
    hist_k: Counter[str] = Counter()
    for p in [
        TRAINING_REPO / "eval/results/bakeoff_antigravity/round1_trajs.jsonl",
        TRAINING_REPO / "eval/results/bakeoff_antigravity/round2_trajs.jsonl",
        TRAINING_REPO / "eval/results/bakeoff_claude/rollouts/main_s0_episodes.jsonl",
        TRAINING_REPO / "eval/results/bakeoff_claude/rollouts/main_s1_episodes.jsonl",
    ]:
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("type") != "episode":
                continue
            tid = str(r["id"])
            info = r.get("info") or {}
            passed = r["cve_passed"] if "cve_passed" in r else info.get("cve_passed")
            if passed is not None:
                hist_n[tid] += 1
                hist_k[tid] += int(bool(passed))

    for jp in sorted((TRAINING_REPO / "data/stage2_rollouts").glob("shard_*/stage2_oc_xhigh/*_k1.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        tid = jp.stem.replace("_k1", "")
        if not d.get("error"):
            hist_n[tid] += 1
            hist_k[tid] += int(bool(d.get("passed")))

    guard = ContaminationGuard.from_blocklist()

    def is_eligible(t: dict[str, Any]) -> bool:
        tid = str(t["id"])
        if tid in test_ids or tid in val_ids:
            return False
        ans = json.loads(t["answer"]) if isinstance(t["answer"], str) else (t["answer"] or {})
        runner = ans.get("runner", "")
        if runner not in ("livecvebench_single", "secbench_docker", "nebius_synthetic_tar"):
            return False
        ok, _ = guard.check_item(
            task_id=tid,
            cve_id=t.get("cve_id") or "",
            repo=t.get("repo") or "",
            commit=str(ans.get("commit") or ans.get("base_commit") or ""),
            text=t.get("prompt") or "",
        )
        return ok

    def frontier_rank(t: dict[str, Any]) -> tuple[int, float, str]:
        """Prioritize: (0) mixed frontier tasks (0 < p < 1), (1) hard failed tasks (p == 0, tried before),
        (2) unseen tasks (n == 0), (3) easy all-pass tasks (p == 1)."""
        tid = str(t["id"])
        n, k = hist_n[tid], hist_k[tid]
        if n > 0 and 0 < k < n:
            return (0, abs(k / n - 0.5), tid)
        if n > 0 and k == 0:
            return (1, -n, tid)
        if n == 0:
            return (2, 0.0, tid)
        return (3, k / n, tid)

    eligible = [t for t in train_tasks if is_eligible(t)]

    # Quotas (36 tasks total x G=4 = 144 fresh native opencode@1.18.35 real-Docker episodes!)
    quotas: list[tuple[str, set[str], int]] = [
        ("go", {"PatchEval-verified", "LiveCVEBench-verified"}, 10),
        ("c", {"SEC-bench-cve", "SEC-bench-oss", "LiveCVEBench-verified"}, 8),
        ("cpp", {"SEC-bench-cve", "SEC-bench-oss"}, 6),
        ("java", {"LiveCVEBench-verified", "Nebius-Synthetic-MultiSite"}, 6),
        ("rust", {"Nebius-Synthetic-MultiSite"}, 6),
    ]

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lang, allowed_srcs, quota in quotas:
        cands = [
            t for t in eligible if t["language"] == lang and t["source"] in allowed_srcs and t["id"] not in seen_ids
        ]
        # For Java, put real CVE first before Nebius multi-site
        if lang == "java":
            cands.sort(key=lambda t: (0 if "nebius" not in t["source"].lower() else 1, frontier_rank(t)))
        else:
            cands.sort(key=frontier_rank)
        picks = cands[:quota]
        for p in picks:
            seen_ids.add(p["id"])
            selected.append(p)

    # Final contamination assertions
    assert len(selected) == 36, f"Expected 36 tasks, got {len(selected)}"
    for t in selected:
        assert t["id"] not in test_ids
        assert t["id"] not in val_ids

    out_path = out_dir / "r2_tasks.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for t in selected:
            fh.write(json.dumps(t) + "\n")

    summary = {
        "num_tasks": len(selected),
        "samples_per_task": 4,
        "total_planned_episodes": len(selected) * 4,
        "by_language": dict(Counter(t["language"] for t in selected)),
        "by_source": dict(Counter(t["source"] for t in selected)),
        "by_hist_bucket": dict(
            Counter(
                "mixed" if (hist_n[t["id"]] > 0 and 0 < hist_k[t["id"]] < hist_n[t["id"]])
                else ("hard_fail" if (hist_n[t["id"]] > 0 and hist_k[t["id"]] == 0)
                      else ("unseen" if hist_n[t["id"]] == 0 else "prev_pass"))
                for t in selected
            )
        ),
        "dev94_overlap": 0,
        "val_overlap": 0,
        "cwebench_hits": 0,
        "task_ids": [t["id"] for t in selected],
    }
    (out_dir / "r2_tasks_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
