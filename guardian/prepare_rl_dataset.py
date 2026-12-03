#!/usr/bin/env python3
"""Build clean zero-contamination 8-language Real-CVE RL curriculum for Halo Async-GRPO.

Combines ALL single-container tasks from our verified 0%-CWE-bench manifests:
  1. SEC-bench C/C++ (ASan/UBSan self-contained `secb build` + `secb repro` images)
  2. LiveCVEBench-verified & PatchEval-verified (Go, JS/TS, Python, Java, Rust)
     with post-episode held-out `tests/` + `run-tests.sh` packaged as `test_tar_b64`
     (zero `solution.sh` ever included; tests are never exposed to the agent until grading).

Orders the Train split by Stage 2 difficulty band (`dagger_flipped` first across
non-C/C++ + C/C++ languages to match CWE-bench v2's 8-language distribution).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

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


def _extract_workdir(task_dir: Path) -> str:
    df = task_dir / "Dockerfile"
    if df.is_file():
        workdirs = re.findall(r"^\s*WORKDIR\s+(\S+)", df.read_text(encoding="utf-8", errors="ignore"), re.MULTILINE)
        if workdirs:
            return workdirs[-1]
    return "/app"


def _pack_tests_tar_b64(task_dir: Path) -> str | None:
    """Pack ONLY `tests/` and `run-tests.sh` (never `solution.sh`) into gzipped tar base64."""
    run_tests = task_dir / "run-tests.sh"
    tests_dir = task_dir / "tests"
    if not run_tests.is_file() and not tests_dir.is_dir():
        return None
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        if run_tests.is_file():
            tf.add(run_tests, arcname="run-tests.sh")
        if tests_dir.is_dir():
            for p in sorted(tests_dir.rglob("*")):
                if p.is_file() and p.name != "solution.sh" and "__pycache__" not in p.parts:
                    rel = p.relative_to(task_dir)
                    tf.add(p, arcname=str(rel))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_stage2_outcomes(rollouts_dir: Path) -> dict[str, dict[str, bool]]:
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
    bench_root: Path,
    meta_by_iid: dict[str, dict[str, Any]],
    outcomes: dict[str, dict[str, bool]],
    prioritize_curriculum: bool,
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = manifest["tasks"] if isinstance(manifest, dict) and "tasks" in manifest else manifest
    rows = []
    skipped = Counter()

    for t in tasks:
        tid = str(t["id"])
        runner = str(t.get("runner") or "")
        lang = str(t.get("language") or "unknown")
        oc = outcomes.get(tid, {"pass1": False, "dagger": False})
        if oc["dagger"] and not oc["pass1"]:
            tier, band = 0, "dagger_flipped"
        elif not oc["pass1"]:
            tier, band = 1, "hard_frontier"
        else:
            tier, band = 2, "pass1_anchor"

        if runner == "secbench_docker":
            iid = str(t.get("instance_id") or tid.removeprefix("secb-")).lower()
            meta = meta_by_iid.get(iid)
            if not meta:
                skipped["missing_secb_meta"] += 1
                continue
            prompt_text = build_secbench_prompt(meta)
            answer_spec: dict[str, Any] = {
                "id": tid,
                "source": t["source"],
                "runner": "secbench_docker",
                "image": t["image"],
                "workdir": str(meta.get("work_dir") or "/src"),
                "language": lang,
                "cve_id": t.get("cve_id", ""),
                "repo": t.get("repo", ""),
                "expected_rc": int(meta.get("exit_code") or 0),
            }
        else:
            if not t.get("single_container", True):
                skipped["multi_container_compose"] += 1
                continue
            rel = t.get("task_relpath")
            if not rel:
                skipped["missing_relpath"] += 1
                continue
            task_dir = bench_root / rel
            tyaml = task_dir / str(t.get("task_yaml") or "task.yaml")
            if not tyaml.is_file():
                tyaml = task_dir / "task.yaml"
            if not tyaml.is_file():
                skipped["missing_task_yaml"] += 1
                continue
            tdata = yaml.safe_load(tyaml.read_text(encoding="utf-8")) or {}
            prompt_text = str(tdata.get("instruction") or t.get("instruction_preview") or "").strip()
            if not prompt_text:
                skipped["empty_instruction"] += 1
                continue
            tar_b64 = _pack_tests_tar_b64(task_dir)
            if not tar_b64:
                skipped["missing_tests"] += 1
                continue
            # Skip oversized binary test fixtures >512 KB base64 so Arrow rows stay lean
            if len(tar_b64) > 512_000:
                skipped["oversized_test_bundle"] += 1
                continue
            answer_spec = {
                "id": tid,
                "source": t["source"],
                "runner": "livecvebench_single",
                "image": t["image"],
                "workdir": _extract_workdir(task_dir),
                "language": lang,
                "cve_id": t.get("cve_id", ""),
                "repo": t.get("repo", ""),
                "test_tar_b64": tar_b64,
            }

        # Interleave non-C/C++ (Go/JS/TS/Python/Java/Rust — 78% of CWE-bench) ahead of C/C++ inside each tier
        lang_bucket = 0 if lang not in ("c", "cpp") else 1
        rows.append(
            {
                "id": tid,
                "language": lang,
                "source": t["source"],
                "repo": t.get("repo", ""),
                "cve_id": t.get("cve_id", ""),
                "difficulty_band": band,
                "_sort": (tier, lang_bucket, tid),
                "prompt": [{"role": "user", "content": prompt_text}],
                "answer": json.dumps(answer_spec, ensure_ascii=False),
            }
        )

    if prioritize_curriculum:
        rows.sort(key=lambda r: r["_sort"])
    for r in rows:
        r.pop("_sort", None)
    if skipped:
        print(f"[{manifest_path.name}] skipped: {dict(skipped)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/task_engine/manifests"),
    )
    parser.add_argument("--bench-root", type=Path, default=Path("/tmp/LiveCVEBench-Preview"))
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
        args.manifests_dir / "train_corpus_manifest.json",
        args.bench_root,
        meta_by_iid,
        outcomes,
        prioritize_curriculum=True,
    )
    test_rows = build_rows(
        args.manifests_dir / "dev100_manifest.json",
        args.bench_root,
        meta_by_iid,
        {},
        prioritize_curriculum=False,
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
                "train_langs": dict(Counter(r["language"] for r in train_rows)),
                "train_bands": dict(Counter(r["difficulty_band"] for r in train_rows)),
                "test_count": len(test_rows),
                "test_langs": dict(Counter(r["language"] for r in test_rows)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
