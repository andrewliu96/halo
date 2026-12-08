#!/usr/bin/env python3
"""Stage 6 Multi-Teacher Real-Docker Native `opencode@1.18.35` Harvest Worker (AWS x86_64).

Runs on an AWS Ubuntu x86_64 Docker host (`m7i.8xlarge`, 32 vCPU / 128 GB RAM):
  1. Creates air-gapped Docker network `guardian-internal` (`172.28.0.1`).
  2. Starts `stage6_teacher_proxy.py` on `172.28.0.1:8000` routing OpenAI `/v1/chat/completions`
     (with full plaintext `delta.reasoning_content` + `delta.tool_calls` + prompt caching) to:
       - AWS Bedrock (`global.moonshotai.kimi-k3.1`, `zai.glm-5`, `deepseek.v3.2`, `minimax.minimax-m2.5`)
       - Nebius (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `zai-org/GLM-5.4`, `deepseek-ai/DeepSeek-V4-Pro-0813`)
  3. Runs unmodified `opencode@1.18.35` (`--thinking`, `--dangerously-skip-permissions`) inside real
     CVE Docker containers (`PatchEval`, `LiveCVEBench`, `SEC-bench`, `Nebius-Synthetic-MultiSite`),
     with exact deterministic Phase-2 grading, SHA-256 anti-tamper, and periodic HF bucket backup.
  4. Exports lossless canonical Stage 6 episode JSONLs (strictly verifying plaintext `<think>`,
     non-empty diff, and zero invalid tool calls).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from guardian import stage4c_aws_opencode_worker as W4C  # noqa: E402
from guardian import stage6_teacher_proxy as P6  # noqa: E402


def _load_passed_ids(prev_dirs: list[Path]) -> set[str]:
    passed: set[str] = set()
    for d in prev_dirs:
        if not d.exists():
            continue
        for jp in d.glob("*_k*.json"):
            try:
                rec = json.loads(jp.read_text(encoding="utf-8"))
                if rec.get("passed") and not rec.get("error"):
                    passed.add(str(rec["task_id"]))
            except Exception:
                pass
    return passed


def _sync_bucket(local_path: Path, bucket_uri: str) -> None:
    if not bucket_uri:
        return
    cmd = ["hf", "buckets", "sync" if local_path.is_dir() else "cp", str(local_path), bucket_uri]
    rc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).returncode
    print(f"[stage6-sync] {local_path.name} -> {bucket_uri} (rc={rc})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out-episodes-jsonl", type=Path, required=True)
    ap.add_argument("--model-id", required=True, help="Teacher model ID (e.g. global.moonshotai.kimi-k3.1, deepseek-ai/DeepSeek-V4.1-Flash-1017, zai.glm-5, zai-org/GLM-5.4)")
    ap.add_argument("--origin-tag", required=True, help="Episode origin tag (e.g. s6_kimi_k31, s6_ds_v41f, s6_glm54)")
    ap.add_argument("--aws-region", default="us-east-1")
    ap.add_argument("--aws-profile", default="")
    ap.add_argument("--max-nebius-usd", type=float, default=62.0)
    ap.add_argument("--max-openrouter-usd", type=float, default=74.0)
    ap.add_argument("--max-aws-usd", type=float, default=350.0)
    ap.add_argument("--bucket-uri", default="", help="Optional HF bucket prefix for periodic backup")
    ap.add_argument("--skip-passed-in", type=Path, action="append", default=[], help="Skip task_ids that already passed in these results dirs")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--timeout-s", type=int, default=900)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    args.vllm_url = f"http://172.28.0.1:{args.port}/v1"
    args.reasoning_effort = "high"

    W4C.ensure_isolated_network()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.results_dir / "proxy_spend_stats.json"
    neb_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    or_key = (os.environ.get("OPENROUTER_HALO_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    srv, tracker = P6.start_teacher_proxy(
        listen_host="172.28.0.1",
        listen_port=args.port,
        aws_region=args.aws_region,
        aws_profile=args.aws_profile,
        nebius_api_key=neb_key,
        openrouter_api_key=or_key,
        max_nebius_usd=args.max_nebius_usd,
        max_openrouter_usd=args.max_openrouter_usd,
        max_aws_usd=args.max_aws_usd,
        stats_path=stats_path,
    )

    tasks = [json.loads(l) for l in args.tasks_jsonl.open(encoding="utf-8") if l.strip()]
    if args.start_idx > 0:
        tasks = tasks[args.start_idx :]
    if args.skip_passed_in:
        already_passed = _load_passed_ids(args.skip_passed_in)
        before = len(tasks)
        tasks = [t for t in tasks if str(t["id"]) not in already_passed]
        print(f"[stage6] skipped {before - len(tasks)} already-passed tasks -> {len(tasks)} remaining", flush=True)
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    jobs = [(t, a) for a in range(1, args.k + 1) for t in tasks]
    print(
        f"[stage6] starting {len(jobs)} trials | model={args.model_id} | origin={args.origin_tag} "
        f"| conc={args.concurrency} | timeout={args.timeout_s}s",
        flush=True,
    )

    t_start = time.time()
    done, passed, errs = 0, 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(W4C.run_one_trial, t, a, args) for t, a in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done += 1
            if r.get("passed"):
                passed += 1
            if r.get("error"):
                errs += 1
            st = "PASS" if r.get("passed") else ("ERR" if r.get("error") else "FAIL")
            snap = tracker.snapshot()
            print(
                f"  [{done:3d}/{len(jobs)}] [{st:4s}] {r['task_id'][:30]:30s} ({r['language']:4s}) "
                f"diff={int(bool(r['has_diff']))} {r['elapsed_s']:4.0f}s | "
                f"pass={passed}/{done} ({100.0*passed/done:4.1f}%) | "
                f"or=${snap['openrouter_est_usd']:.2f} neb=${snap['nebius_est_usd']:.2f} aws=${snap['aws_est_usd']:.2f}"
                + (f" err={str(r['error'])[:70]}" if r.get("error") else ""),
                flush=True,
            )
            if done % 12 == 0:
                W4C.maybe_prune_disk()
                tracker.flush()
            if done % 40 == 0:
                exp_mid = W4C.export_canonical_episodes(args.results_dir, args.out_episodes_jsonl, origin_tag=args.origin_tag)
                print(f"[stage6:checkpoint @{done}] {json.dumps(exp_mid)}", flush=True)
                if args.bucket_uri:
                    _sync_bucket(args.out_episodes_jsonl, f"{args.bucket_uri.rstrip('/')}/{args.out_episodes_jsonl.name}")

    tracker.flush()
    exp = W4C.export_canonical_episodes(args.results_dir, args.out_episodes_jsonl, origin_tag=args.origin_tag)
    summary = {
        "model_id": args.model_id,
        "origin_tag": args.origin_tag,
        "elapsed_s": round(time.time() - t_start, 1),
        "total_jobs": len(jobs),
        "completed": done,
        "passed": passed,
        "errors": errs,
        "spend": tracker.snapshot(),
        **exp,
    }
    sum_path = args.results_dir / f"{args.origin_tag}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.bucket_uri:
        _sync_bucket(args.out_episodes_jsonl, f"{args.bucket_uri.rstrip('/')}/{args.out_episodes_jsonl.name}")
        _sync_bucket(sum_path, f"{args.bucket_uri.rstrip('/')}/{sum_path.name}")
    print(f"[stage6] DONE: {json.dumps(summary, indent=2)}", flush=True)
    srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
