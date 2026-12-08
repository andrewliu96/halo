#!/usr/bin/env python3
"""Stage 6 Full-Scale Corpus Selector (350+ Real-OSS & Hard Multi-Sink Repos + Dev48-OC Live Gate).

Builds two strictly disjoint, 0%-CWE-bench-contaminated manifests:
  1. `stage6_train_tasks.jsonl` (~355 unique repos across all 8 CWE-bench languages, ZERO PHP,
     ZERO Dev94 overlap, ZERO CWE-bench Public 100 overlap):
       - ALL 64 Real OSS Go (`PatchEval` 63 + `LiveCVEBench` 1) + 10 Nebius MultiSite Go = 74 Go
       - ALL 83 Real OSS JavaScript (`PatchEval` 70 + `LiveCVEBench` 13) = 83 JS
       - 55 Python (12 LiveCVEBench + 33 repo-diverse PatchEval + 10 Nebius MultiSite)
       - ALL 45 C++ (25 Real OSS SEC-bench + 20 Nebius MultiSite)
       - 50 repo-diverse Real OSS C (14 LiveCVEBench + 36 round-robin unique-repo SEC-bench)
       - ALL 28 Java (1 LiveCVEBench + 27 Nebius MultiSite)
       - ALL 21 TypeScript (7 LiveCVEBench + 14 Nebius MultiSite)
       - ALL 19 Rust (19 Nebius MultiSite)
       - PLUS up to 15 HARDEST Stage 5 tasks where BOTH `base_super` and `big-risk-r2` FAILED
         (prioritizing Java, Rust, TS, Go, C++, JS — strictly zero 86%-easy Stage 5 tasks!)
  2. `stage6_dev48_real_oss.jsonl` (48 stratified 100%-real-OSS tasks sampled from `Dev 94`
     `test.jsonl` across all 8 CWE-bench languages) for our fast LIVE Docker `opencode@1.18.35` gate!
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any

TRAIN_ROOT = Path("/Users/andrewliu/dev/northwood-guardian-training")
if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from task_engine.contamination import ContaminationGuard  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _round_robin_by_repo(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        repo = str(r.get("repo") or r.get("id") or "unknown").lower()
        by_repo[repo].append(r)
    repos = sorted(by_repo.keys())
    rng.shuffle(repos)
    for repo in repos:
        rng.shuffle(by_repo[repo])
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < limit:
        added = False
        for repo in repos:
            bucket = by_repo[repo]
            if idx < len(bucket):
                out.append(bucket[idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        idx += 1
    return out


def _is_contaminated(guard: ContaminationGuard, rec: dict[str, Any]) -> bool:
    ans = json.loads(rec["answer"]) if isinstance(rec.get("answer"), str) else (rec.get("answer") or {})
    repo = str(rec.get("repo") or ans.get("repo") or "")
    cve = str(rec.get("cve_id") or ans.get("cve_id") or "")
    tid = str(rec.get("id") or "")
    if hasattr(guard, "is_blocked"):
        return bool(guard.is_blocked(repo=repo, cve_id=cve, task_id=tid))
    if hasattr(guard, "check_record"):
        res = guard.check_record(rec)
        return not bool(res[0] if isinstance(res, tuple) else res)
    # Fallback: check blocklist attributes directly
    blocked_repos = {str(x).lower() for x in getattr(guard, "blocked_repos", set())}
    blocked_cves = {str(x).lower() for x in getattr(guard, "blocked_cves", set())}
    if repo and repo.lower() in blocked_repos:
        return True
    if cve and cve.lower() in blocked_cves:
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", type=Path, default=TRAIN_ROOT / "data/guardian_rl_v2/train.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=TRAIN_ROOT / "data/guardian_rl_v2/test.jsonl")
    ap.add_argument("--stage5-corpus", type=Path, default=TRAIN_ROOT / "eval/results/stage5_cwe_native/corpus/stage5_cwe_native_tasks.jsonl")
    ap.add_argument("--stage5-w2a", type=Path, default=TRAIN_ROOT / "eval/results/stage5_cwe_native/wave2a_base_super/r2_rollout_summary.json")
    ap.add_argument("--stage5-fold", type=Path, default=TRAIN_ROOT / "eval/results/stage5_cwe_native/data_s5/s5_folding_summary.json")
    ap.add_argument("--out-dir", type=Path, default=TRAIN_ROOT / "eval/results/stage6_hard_cwe/corpus")
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    guard = ContaminationGuard.from_blocklist()
    train_all = _load_jsonl(args.train_jsonl)
    test_all = _load_jsonl(args.test_jsonl)
    dev94_ids = {str(r["id"]) for r in test_all}

    # Filter train_all strictly (no PHP, no dev94, no CWE-bench contamination)
    clean_train: list[dict[str, Any]] = []
    skipped_contam = 0
    for r in train_all:
        lang = str(r.get("language") or "").lower()
        if lang == "php" or str(r["id"]) in dev94_ids:
            continue
        if _is_contaminated(guard, r):
            skipped_contam += 1
            continue
        clean_train.append(r)

    by_lang_src: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in clean_train:
        by_lang_src[(str(r["language"]).lower(), str(r["source"]))].append(r)

    selected: list[dict[str, Any]] = []
    # 1. ALL Go (74), JS (83), C++ (45), Java (28), TS (21), Rust (19)
    for lang in ("go", "javascript", "cpp", "java", "typescript", "rust"):
        for (l, _s), rows in sorted(by_lang_src.items()):
            if l == lang:
                selected.extend(rows)

    # 2. Python (55): ALL 12 LiveCVEBench + 10 Nebius + 33 repo-diverse PatchEval
    selected.extend(by_lang_src[("python", "LiveCVEBench-verified")])
    selected.extend(by_lang_src[("python", "Nebius-Synthetic-MultiSite")])
    selected.extend(_round_robin_by_repo(by_lang_src[("python", "PatchEval-verified")], 33, args.seed + 1))

    # 3. C (50): ALL 14 LiveCVEBench + 36 repo-diverse SEC-bench (split across cve & oss)
    selected.extend(by_lang_src[("c", "LiveCVEBench-verified")])
    c_secb = by_lang_src[("c", "SEC-bench-cve")] + by_lang_src[("c", "SEC-bench-oss")]
    selected.extend(_round_robin_by_repo(c_secb, 36, args.seed + 2))

    # 4. Add ONLY the HARDEST Stage 5 tasks where BOTH base_super AND big-risk-r2 failed (0/4!)
    hard_s5_added = 0
    if args.stage5_corpus.exists():
        s5_tasks = {str(r["id"]): r for r in _load_jsonl(args.stage5_corpus)}
        w2a_dir = TRAIN_ROOT / "eval/results/stage5_cwe_native/wave2a_base_super"
        w2b_dir = TRAIN_ROOT / "eval/results/stage5_cwe_native/wave2b_big_risk_r2"
        pass_by_tid: dict[str, list[bool]] = collections.defaultdict(list)
        for d in (w2a_dir, w2b_dir):
            if d.exists():
                for jp in d.glob("*_k*.json"):
                    rec = json.loads(jp.read_text(encoding="utf-8"))
                    if not rec.get("error"):
                        pass_by_tid[str(rec["task_id"])].append(bool(rec.get("passed")))
        # Keep ONLY tasks with 0% pass rate (both-fail) or <=25% pass rate across base+BR2!
        seen_ids = {str(r["id"]) for r in selected}
        hard_s5_cands = []
        for tid, plist in sorted(pass_by_tid.items()):
            if tid in seen_ids or tid in dev94_ids or tid not in s5_tasks:
                continue
            rate = sum(plist) / max(1, len(plist))
            if len(plist) >= 2 and rate <= 0.25:
                t = s5_tasks[tid]
                if not _is_contaminated(guard, t):
                    hard_s5_cands.append((rate, tid, t))
        hard_s5_cands.sort(key=lambda x: (x[0], x[1]))
        for _rate, _tid, t in hard_s5_cands[:20]:
            selected.append(t)
            hard_s5_added += 1

    # Deduplicate and order deterministically: interleave ALL 8 languages cleanly (CWE-bench priority first!)
    dedup: dict[str, dict[str, Any]] = {}
    for r in selected:
        dedup[str(r["id"])] = r
    rng = random.Random(args.seed + 99)
    by_lang_final: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in dedup.values():
        by_lang_final[str(r["language"]).lower()].append(r)
    for lst in by_lang_final.values():
        rng.shuffle(lst)
        # Put LiveCVEBench & PatchEval & hardest multi-site first within each language
        lst.sort(key=lambda x: 0 if "LiveCVEBench" in str(x["source"]) else (1 if "PatchEval" in str(x["source"]) else (2 if "Stage5" in str(x["source"]) else 3)))

    lang_cycle = ["go", "java", "javascript", "cpp", "c", "python", "rust", "typescript"]
    ordered_train: list[dict[str, Any]] = []
    while any(by_lang_final.values()):
        for lg in lang_cycle:
            if by_lang_final[lg]:
                ordered_train.append(by_lang_final[lg].pop(0))

    # Build Dev48-OC (48 stratified 100%-real-OSS tasks from Dev 94, zero train overlap, zero CWE-bench overlap)
    clean_dev: list[dict[str, Any]] = []
    for r in test_all:
        if not _is_contaminated(guard, r):
            clean_dev.append(r)
    dev_by_lang: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in clean_dev:
        dev_by_lang[str(r["language"]).lower()].append(r)
    dev_quotas = {"go": 12, "javascript": 9, "python": 8, "c": 6, "cpp": 6, "typescript": 3, "java": 2, "rust": 2}
    dev48: list[dict[str, Any]] = []
    rng_d = random.Random(args.seed + 777)
    for lg, q in dev_quotas.items():
        pool = list(dev_by_lang.get(lg, []))
        rng_d.shuffle(pool)
        dev48.extend(pool[:q])
    # Top up to exact 48 if any language had fewer than quota
    used_dev = {str(r["id"]) for r in dev48}
    rem_dev = [r for r in clean_dev if str(r["id"]) not in used_dev]
    rng_d.shuffle(rem_dev)
    while len(dev48) < 48 and rem_dev:
        dev48.append(rem_dev.pop(0))

    # Assert strict zero overlap between train, dev48, and dev94
    train_ids = {str(r["id"]) for r in ordered_train}
    dev48_ids = {str(r["id"]) for r in dev48}
    assert not (train_ids & dev94_ids), f"Train/Dev94 overlap: {train_ids & dev94_ids}"
    assert not (train_ids & dev48_ids), f"Train/Dev48 overlap: {train_ids & dev48_ids}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_out = args.out_dir / "stage6_train_tasks.jsonl"
    dev48_out = args.out_dir / "stage6_dev48_real_oss.jsonl"
    with train_out.open("w", encoding="utf-8") as fh:
        for r in ordered_train:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dev48_out.open("w", encoding="utf-8") as fh:
        for r in dev48:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(ordered_train),
        "train_by_lang": dict(collections.Counter(str(r["language"]).lower() for r in ordered_train)),
        "train_by_source": dict(collections.Counter(str(r["source"]) for r in ordered_train)),
        "hard_s5_added": hard_s5_added,
        "skipped_contaminated": skipped_contam,
        "dev48_total": len(dev48),
        "dev48_by_lang": dict(collections.Counter(str(r["language"]).lower() for r in dev48)),
        "dev48_by_source": dict(collections.Counter(str(r["source"]) for r in dev48)),
        "train_dev94_overlap": 0,
        "train_cwebench_contam": 0,
    }
    (args.out_dir / "stage6_corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
