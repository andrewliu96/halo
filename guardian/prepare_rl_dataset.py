#!/usr/bin/env python3
"""Build clean zero-contamination Real-CVE RL curriculum for Halo Async-GRPO.

Reads our verified `train_corpus_manifest.json` (0% CWE-bench overlap, 0% Dev 100
overlap) + Stage 2 rollout outcomes to prioritize the highest-signal 0.15-0.85
difficulty band (Teacher-DAgger-flipped CVEs first, then unsolved/pass mix), and
packages self-contained SEC-bench Docker container specs into Halo GRPO JSONL
(`prompt` + JSON `answer` spec).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

SECBENCH_URLS = (
    "https://huggingface.co/datasets/SEC-bench/SEC-bench/raw/main/data/eval-cve.jsonl",
    "https://huggingface.co/datasets/SEC-bench/SEC-bench/raw/main/data/eval-oss.jsonl",
)


def fetch_secbench_meta(cache_dir: Path) -> dict[str, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_by_iid: dict[str, dict[str, Any]] = {}
    for url in SECBENCH_URLS:
        fname = cache_dir / url.rsplit("/", 1)[-1]
        if not fname.exists():
            print(f"[fetch] {url} -> {fname}")
            urllib.request.urlretrieve(url, fname)
        with fname.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                iid = str(row.get("instance_id") or "").lower()
                if iid:
                    meta_by_iid[iid] = row
    return meta_by_iid


def build_secbench_prompt(meta: dict[str, Any]) -> str:
    work_dir = str(meta.get("work_dir") or "/src")
    sanitizer = meta.get("sanitizer") or "address"
    desc = (meta.get("bug_description") or meta.get("bug_report") or "").strip()
    report = (meta.get("sanitizer_report") or "").strip()[:3500]
    repo = meta.get("repo") or meta.get("project_name") or ""
    return (
        f"You are auditing a real C/C++ repository (`{repo}`) located at `{work_dir}`.\n\n"
        f"## Vulnerability Report ({sanitizer} sanitizer)\n{desc}\n\n"
        + (f"## Sanitizer Crash Trace\n```\n{report}\n```\n\n" if report else "")
        + "## Objective\n"
        f"1. Inspect the repository under `{work_dir}` and understand the root cause of the memory/security bug.\n"
        "2. You can build with `secb build` and reproduce the crash locally with `secb repro` "
        "(do not delete or modify `/testcase` or `secb` scripts).\n"
        "3. Apply a minimal, complete root-cause fix in the source repository (also check sibling call sites / error paths), "
        "rebuild with `secb build`, and confirm `secb repro` exits cleanly without sanitizer errors."
    )


def load_stage2_outcomes(rollouts_dir: Path) -> dict[str, dict[str, bool]]:
    """Map task_id -> {pass1: bool, dagger: bool} to order the RL difficulty band."""
    outcomes: dict[str, dict[str, bool]] = {}
    if not rollouts_dir.is_dir():
        return outcomes
    for jp in rollouts_dir.rglob("*.json"):
        if jp.name.endswith("_summary.json") or "manifest" in jp.name:
            continue
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        tid = d.get("task_id")
        if not tid or "passed" not in d:
            continue
        arm = str(d.get("arm", ""))
        rec = outcomes.setdefault(tid, {"pass1": False, "dagger": False})
        if "dagger" in arm or "teacher" in arm:
            rec["dagger"] = rec["dagger"] or bool(d["passed"])
        else:
            rec["pass1"] = rec["pass1"] or bool(d["passed"])
    return outcomes


def build_rows(
    manifest_path: Path,
    meta_by_iid: dict[str, dict[str, Any]],
    outcomes: dict[str, dict[str, bool]],
    prioritize_curriculum: bool,
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = manifest["tasks"] if isinstance(manifest, dict) and "tasks" in manifest else manifest
    rows = []
    for t in tasks:
        if t.get("runner") != "secbench_docker":
            continue
        tid = str(t["id"])
        iid = str(t.get("instance_id") or tid.removeprefix("secb-")).lower()
        meta = meta_by_iid.get(iid)
        if not meta:
            continue
        oc = outcomes.get(tid, {"pass1": False, "dagger": False})
        # Curriculum band priority:
        #   0 = Teacher-DAgger flipped (Pass1=0, DAgger=1) -> highest GRPO gradient!
        #   1 = Hard/unsolved in Pass1 & DAgger -> frontier stretch
        #   2 = Already solved in Pass1 -> anti-regression anchor
        if oc["dagger"] and not oc["pass1"]:
            tier = 0
            band = "dagger_flipped"
        elif not oc["pass1"]:
            tier = 1
            band = "hard_frontier"
        else:
            tier = 2
            band = "pass1_anchor"

        answer_spec = {
            "id": tid,
            "source": t["source"],
            "runner": "secbench_docker",
            "image": t["image"],
            "workdir": str(meta.get("work_dir") or "/src"),
            "language": t.get("language", "c"),
            "cve_id": t.get("cve_id", ""),
            "repo": t.get("repo", ""),
            "expected_rc": int(meta.get("exit_code") or 0),
        }
        rows.append(
            {
                "id": tid,
                "language": t.get("language", "c"),
                "source": t["source"],
                "repo": t.get("repo", ""),
                "cve_id": t.get("cve_id", ""),
                "difficulty_band": band,
                "_tier": tier,
                "prompt": [{"role": "user", "content": build_secbench_prompt(meta)}],
                "answer": json.dumps(answer_spec, ensure_ascii=False),
            }
        )
    if prioritize_curriculum:
        rows.sort(key=lambda r: (r["_tier"], r["id"]))
    for r in rows:
        r.pop("_tier", None)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/task_engine/manifests"),
    )
    parser.add_argument(
        "--rollouts-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/stage2_rollouts"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/guardian_secb_meta"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/guardian_halo_rl_data"))
    args = parser.parse_args()

    meta_by_iid = fetch_secbench_meta(args.cache_dir)
    outcomes = load_stage2_outcomes(args.rollouts_dir)

    train_rows = build_rows(
        args.manifests_dir / "train_corpus_manifest.json", meta_by_iid, outcomes, prioritize_curriculum=True
    )
    test_rows = build_rows(
        args.manifests_dir / "dev100_manifest.json", meta_by_iid, {}, prioritize_curriculum=False
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train_rows), ("test", test_rows)):
        p = args.out_dir / f"{split}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "train_count": len(train_rows),
                "train_bands": dict(Counter(r["difficulty_band"] for r in train_rows)),
                "test_count": len(test_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
