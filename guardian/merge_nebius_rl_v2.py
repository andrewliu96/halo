#!/usr/bin/env python3
"""Merge verified Nebius multi-site synthetic RL tasks into `northwoodsystems/guardian-cve-rl-v2`.

Preserves the held-out `Dev 94` (`test.jsonl`) split 100% untouched, runs full
`ContaminationGuard.from_blocklist()` + `verify_disjoint_splits()` across the entire
merged train set, updates `summary.json`, and optionally uploads to private HF Hub.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/Users/andrewliu/dev/northwood-guardian-training")
from task_engine.contamination import ContaminationGuard, verify_disjoint_splits  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rl-v2-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2"),
    )
    ap.add_argument(
        "--nebius-jsonl",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/nebius_synthetic_rl/nebius_passed.jsonl"),
    )
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    train_path = args.rl_v2_dir / "train.jsonl"
    test_path = args.rl_v2_dir / "test.jsonl"
    backup_path = args.rl_v2_dir / "train_pre_nebius.jsonl"

    if not backup_path.exists():
        shutil.copy2(train_path, backup_path)
        print(f"[backup] Saved original train split -> {backup_path}")

    base_train = [r for r in _load_jsonl(backup_path) if r.get("source") != "Nebius-Synthetic-MultiSite"]
    test_rows = _load_jsonl(test_path)
    nebius_raw = _load_jsonl(args.nebius_jsonl)

    # Deduplicate Nebius rows by id (latest wins)
    nebius_by_id: dict[str, dict[str, Any]] = {}
    for r in nebius_raw:
        nebius_by_id[r["id"]] = r
    nebius_rows = sorted(nebius_by_id.values(), key=lambda r: r["id"])

    # Verify uniform column schema against base_train
    expected_cols = set(base_train[0].keys())
    for r in nebius_rows:
        missing = expected_cols - set(r.keys())
        extra = set(r.keys()) - expected_cols
        assert not missing and not extra, f"Schema mismatch on {r['id']}: missing={missing}, extra={extra}"
        ans = json.loads(r["answer"])
        assert ans.get("runner") == "nebius_synthetic_tar"
        assert ans.get("repo_tar_b64") and ans.get("test_tar_b64")

    combined = base_train + nebius_rows

    # Strict 0%-contamination and 0%-Dev-overlap enforcement
    guard = ContaminationGuard.from_blocklist()
    for r in combined:
        is_clean, reason = guard.check_item(
            task_id=r["id"],
            cve_id=r.get("cve_id", ""),
            repo=r.get("repo", ""),
            text=r["prompt"][0]["content"],
        )
        assert is_clean, f"Contamination detected on {r['id']}: {reason}"

    violations = verify_disjoint_splits(test_rows, combined)
    assert not violations, f"Dev/Train split overlap violations: {violations[:10]}"

    # Curriculum ordering: prioritize dagger_flipped & nebius_multisite_hardened first, non-C/C++ ahead of C/C++
    tier_map = {
        "dagger_flipped": 0,
        "nebius_multisite_hardened": 0,
        "livecve_2025_extra": 1,
        "hard_frontier": 2,
        "pass1_anchor": 3,
    }
    combined.sort(
        key=lambda r: (
            tier_map.get(r.get("difficulty_band", ""), 2),
            0 if r["language"] not in ("c", "cpp") else 1,
            r["id"],
        )
    )

    with train_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Preserve prior summary metadata & add Nebius stats
    summary_path = args.rl_v2_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update(
        {
            "train_count": len(combined),
            "test_count": len(test_rows),
            "base_real_cve_train_count": len(base_train),
            "nebius_synthetic_added": len(nebius_rows),
            "nebius_synthetic_langs": dict(Counter(r["language"] for r in nebius_rows)),
            "nebius_generator_models": dict(
                Counter(json.loads(r["answer"]).get("generator_model", "unknown") for r in nebius_rows)
            ),
            "train_langs": dict(Counter(r["language"] for r in combined)),
            "test_langs": dict(Counter(r["language"] for r in test_rows)),
            "train_sources": dict(Counter(r["source"] for r in combined)),
            "contamination_checked": True,
            "dev_train_disjoint_checked": True,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MERGED GUARDIAN-CVE-RL-V2 SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        repo_id = "northwoodsystems/guardian-cve-rl-v2"
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        for sp in ("train.jsonl", "test.jsonl", "summary.json"):
            api.upload_file(
                path_or_fileobj=str(args.rl_v2_dir / sp),
                path_in_repo=sp,
                repo_id=repo_id,
                repo_type="dataset",
            )
        print(f"[hf] Uploaded updated private dataset {repo_id} ({len(combined)} train / {len(test_rows)} test)")


if __name__ == "__main__":
    main()
