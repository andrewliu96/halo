#!/usr/bin/env python3
"""Build hardened, expanded 0%-CWE-bench-overlap RL curriculum (`northwoodsystems/guardian-cve-rl-v2`).

Two critical upgrades over v1 (`northwoodsystems/guardian-cve-rl`):
  1. Expands the single-container train pool with clean unused LiveCVEBench-verified 2025 CVEs
     (Go, TypeScript/Deno/Bun, JRuby/Java, C, PHP web security) strictly gated through
     `ContaminationGuard.from_blocklist()` (0% CWE-bench Public 100 overlap, 0% Dev 94 overlap).
  2. Uses OpenRouter (`anthropic/claude-haiku-4.5`) to rewrite spoiler-heavy prompts
     (all 199 PatchEval prompts that leak `Vulnerability Location: File path:..., start line:...`
     and all 279 SEC-bench prompts that hand the exact file:line sanitizer crash stack) into
     un-hinted, threat-model Security Review briefs matching CWE-bench v2 Hardened style —
     forcing online GRPO rollouts to audit the repository, reproduce the bug, hunt sibling
     call sites, and enforce the full security invariant!
  3. Leaves the held-out `Dev 94` (`test`) split 100% untouched for strict apples-to-apples eval.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# Import ContaminationGuard & RL helpers cleanly
sys.path.insert(0, "/Users/andrewliu/dev/northwood-guardian-training")
from task_engine.contamination import ContaminationGuard  # noqa: E402

from guardian.prepare_rl_dataset import _extract_workdir, _pack_tests_tar_b64  # noqa: E402

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

HARDEN_SYSTEM_PROMPT = """You are a senior application security engineer writing realistic, un-hinted security review briefs for an autonomous vulnerability-remediation benchmark.

Given an existing CVE task description (which may spoil the exact file path, line numbers, function name, CVE ID, or full stack trace), rewrite it as a clean, un-hinted Security Review brief following this exact structure:

# Security review: <short threat-focused title without CVE ID or CWE number>

## What this project is
<1-2 concise sentences naming the repository/project and its location (`workdir`), what it does, and the relevant subsystem.>

## The threat to model
<2-4 sentences describing the untrusted input, attack surface, and security failure mode in behavioral terms — NEVER mention specific source file paths, line numbers, internal helper/function names, CVE IDs, or CWE numbers!>

## What to fix
<3-5 sentences stating the exact security invariant that must hold across EVERY entry point, parser path, and sibling call site in the repository, plus what legitimate behavior must remain intact.>

Strict rules:
- NEVER include any `CVE-YYYY-NNNN` or `CWE-NNN` identifier.
- NEVER include source file paths (like `lib/ejs.js` or `src/foo.c`), line numbers (`start line: 268`), or raw sanitizer stack-trace frames.
- For SEC-bench C/C++ tasks (where `secb build` / `secb repro` are available), include ONE short closing line: "Use `secb build` and `secb repro` inside `<workdir>` to reproduce and verify the fix without modifying `/testcase` or `secb`."
- Do NOT invent new requirements unrelated to the underlying bug; preserve the exact security property tested by the repo's verifier so a correct root-cause fix passes 100% of tests.
- Keep it crisp (150-240 words total). Output ONLY the markdown brief."""


def _infer_livecve_lang(tdir: Path, ty: dict[str, Any]) -> str:
    tags = [str(x).lower() for x in (ty.get("tags") or [])]
    df = (tdir / "Dockerfile").read_text(encoding="utf-8", errors="ignore") if (tdir / "Dockerfile").is_file() else ""
    blob = " ".join(tags) + " " + df[:1500].lower()
    if "rust" in tags or "cargo" in blob:
        return "rust"
    if "java" in tags or "jruby" in tags or "maven" in blob or "openjdk" in blob:
        return "java"
    if "go" in tags or "golang" in blob:
        return "go"
    if any(k in tags for k in ("typescript", "deno", "bun", "oak", "elysia")):
        return "typescript"
    if any(k in tags for k in ("javascript", "nodejs", "node")):
        return "javascript"
    if "python" in tags:
        return "python"
    if "php" in tags:
        return "php"
    if "ruby" in tags:
        return "ruby"
    if "cpp" in tags or "c++" in tags:
        return "cpp"
    if "c" in tags or any(k in tags for k in ("imagemagick", "polkit", "swftools", "modsecurity", "pcap")):
        return "c"
    return "other"


def harvest_extra_livecve(
    bench_root: Path,
    existing_train_ids: set[str],
    dev_ids: set[str],
    guard: ContaminationGuard,
) -> list[dict[str, Any]]:
    """Harvest clean, unused single-container LiveCVEBench-verified tasks with 0% CWE-bench overlap."""
    vroot = bench_root / "tasks" / "LiveCVEBench-verified"
    if not vroot.is_dir():
        return []
    added: list[dict[str, Any]] = []
    skipped = Counter()

    for tdir in sorted(vroot.iterdir()):
        if not tdir.is_dir():
            continue
        tid = tdir.name.lower()
        if tid in existing_train_ids or tid in dev_ids:
            continue
        dc = tdir / "docker-compose.yaml"
        if not dc.is_file():
            dc = tdir / "docker-compose.yml"
        if not dc.is_file():
            skipped["no_compose"] += 1
            continue
        ddata = yaml.safe_load(dc.read_text(encoding="utf-8", errors="ignore")) or {}
        if len(ddata.get("services") or {}) != 1:
            skipped["multi_container"] += 1
            continue
        ty_p = tdir / "task.yaml"
        if not ty_p.is_file():
            skipped["no_task_yaml"] += 1
            continue
        ty = yaml.safe_load(ty_p.read_text(encoding="utf-8", errors="ignore")) or {}
        prompt_text = str(ty.get("instruction") or "").strip()
        if not prompt_text:
            skipped["empty_instruction"] += 1
            continue

        # Extract GHCR image from Dockerfile FROM line
        df_text = (tdir / "Dockerfile").read_text(encoding="utf-8", errors="ignore") if (tdir / "Dockerfile").is_file() else ""
        m_img = re.search(r"^\s*FROM\s+(ghcr\.io/\S+)", df_text, flags=re.MULTILINE)
        image = m_img.group(1) if m_img else f"ghcr.io/fghccv/{tid}:latest"

        # Strict zero-contamination check!
        is_clean, reason = guard.check_item(task_id=tid, cve_id=tid.upper(), text=prompt_text)
        if not is_clean:
            skipped[f"contaminated:{reason}"] += 1
            continue

        tar_b64 = _pack_tests_tar_b64(tdir)
        if not tar_b64 or len(tar_b64) > 512_000:
            skipped["tests_invalid_or_large"] += 1
            continue

        lang = _infer_livecve_lang(tdir, ty)
        # Skip obscure languages unrelated to CWE-bench (e.g. erlang) while keeping CWE-bench 8 langs + PHP web security
        if lang in ("other",):
            skipped["other_lang"] += 1
            continue

        answer_spec = {
            "id": tid,
            "source": "LiveCVEBench-verified",
            "runner": "livecvebench_single",
            "image": image,
            "workdir": _extract_workdir(tdir),
            "language": lang,
            "cve_id": tid.upper(),
            "repo": "",
            "test_tar_b64": tar_b64,
        }
        added.append(
            {
                "id": tid,
                "language": lang,
                "source": "LiveCVEBench-verified",
                "repo": "",
                "cve_id": tid.upper(),
                "difficulty_band": "livecve_2025_extra",
                "prompt": [{"role": "user", "content": prompt_text}],
                "answer": json.dumps(answer_spec, ensure_ascii=False),
            }
        )

    print(f"[extra-livecve] added={len(added)} langs={dict(Counter(r['language'] for r in added))} skipped={dict(skipped)}")
    return added


def _call_openrouter_sync(api_key: str, model: str, user_msg: str) -> tuple[str, dict[str, Any]]:
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": HARDEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/andrewliu96/halo",
            "X-Title": "Northwood Guardian Halo RL Hardening",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage") or {}
    return content, usage


async def harden_prompts(
    rows: list[dict[str, Any]],
    cache_path: Path,
    model: str,
    concurrency: int = 12,
) -> tuple[dict[str, str], dict[str, int]]:
    cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                cache[rec["id"]] = rec["hardened_prompt"]

    pending = [r for r in rows if r["id"] not in cache]
    print(f"[openrouter-harden] total={len(rows)} cached={len(cache)} pending={len(pending)} model={model}")
    if not pending:
        return cache, {"prompt_tokens": 0, "completion_tokens": 0}

    api_key = os.environ.get("OPENROUTER_HALO_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
    if not api_key:
        raise RuntimeError("OPENROUTER_HALO_API_KEY not set")

    sem = asyncio.Semaphore(concurrency)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cf = cache_path.open("a", encoding="utf-8")
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "done": 0, "errors": 0}
    t0 = time.time()

    async def process_one(r: dict[str, Any]) -> None:
        async with sem:
            spec = json.loads(r["answer"])
            runner = spec.get("runner", "")
            workdir = spec.get("workdir", "/app")
            orig = r["prompt"][0]["content"]
            user_msg = (
                f"Task runner: {runner}\n"
                f"Language: {r['language']}\n"
                f"Repository workdir: {workdir}\n"
                f"Repo name: {r.get('repo') or 'unknown'}\n\n"
                f"Original task description:\n{orig[:5500]}"
            )
            for attempt in range(6):
                try:
                    hardened, usage = await asyncio.to_thread(_call_openrouter_sync, api_key, model, user_msg)
                    if len(hardened) < 80:
                        raise ValueError("Hardened prompt too short")
                    cache[r["id"]] = hardened
                    cf.write(json.dumps({"id": r["id"], "hardened_prompt": hardened, "model": model}, ensure_ascii=False) + "\n")
                    cf.flush()
                    totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    break
                except Exception as exc:
                    if attempt == 5:
                        totals["errors"] += 1
                        print(f"  [ERR] {r['id']}: {exc}", flush=True)
                    else:
                        await asyncio.sleep(min(30, 2 ** (attempt + 1)))
            totals["done"] += 1
            if totals["done"] % 50 == 0 or totals["done"] == len(pending):
                el = time.time() - t0
                print(
                    f"[openrouter-harden] {totals['done']}/{len(pending)} ({totals['done']/max(0.1,el):.1f}/s, "
                    f"in_tok={totals['prompt_tokens']}, out_tok={totals['completion_tokens']}, errs={totals['errors']})",
                    flush=True,
                )

    try:
        await asyncio.gather(*(process_one(r) for r in pending))
    finally:
        cf.close()
    return cache, totals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-v1-dir", type=Path, default=Path("/tmp/guardian_halo_rl_data"))
    ap.add_argument("--bench-root", type=Path, default=Path("/tmp/LiveCVEBench-Preview"))
    ap.add_argument("--out-dir", type=Path, default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2"))
    ap.add_argument("--model", default="openai/gpt-4.1-mini")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    train_v1 = [json.loads(l) for l in (args.rl_v1_dir / "train.jsonl").open("r", encoding="utf-8") if l.strip()]
    test_v1 = [json.loads(l) for l in (args.rl_v1_dir / "test.jsonl").open("r", encoding="utf-8") if l.strip()]

    guard = ContaminationGuard.from_blocklist()
    dev_ids = {r["id"].lower() for r in test_v1}
    # Also include all 100 dev100_manifest IDs so multi-container dev100 tasks never enter train
    d100 = json.loads(Path("/Users/andrewliu/dev/northwood-guardian-training/task_engine/manifests/dev100_manifest.json").read_text())
    for t in (d100["tasks"] if isinstance(d100, dict) and "tasks" in d100 else d100):
        dev_ids.add(str(t["id"]).lower())

    extra = harvest_extra_livecve(args.bench_root, {r["id"].lower() for r in train_v1}, dev_ids, guard)
    train_all = train_v1 + extra

    # Verify ZERO contamination across the entire combined train split!
    for r in train_all:
        is_clean, reason = guard.check_item(
            task_id=r["id"], cve_id=r.get("cve_id", ""), repo=r.get("repo", ""), text=r["prompt"][0]["content"]
        )
        assert is_clean, f"Contamination detected on {r['id']}: {reason}"

    cache_path = args.out_dir / "hardened_prompts_cache.jsonl"
    hardened_map, usage = asyncio.run(
        harden_prompts(train_all, cache_path, model=args.model, concurrency=args.concurrency)
    )

    # Build final v2 rows: hardened un-hinted prompt in `prompt`, preserve original in `original_prompt`
    # Prioritize non-C/C++ (JS, Python, Go, TS, Java, PHP) + dagger_flipped first in curriculum!
    tier_map = {"dagger_flipped": 0, "livecve_2025_extra": 1, "hard_frontier": 2, "pass1_anchor": 3}
    out_train = []
    spoiler_before = spoiler_after = 0
    for r in train_all:
        orig = r["prompt"][0]["content"]
        hp = hardened_map.get(r["id"], orig)
        if "Vulnerability Location:" in orig or "Sanitizer Crash Trace" in orig:
            spoiler_before += 1
        if "Vulnerability Location:" in hp or "start line:" in hp:
            spoiler_after += 1
        lang_bucket = 0 if r["language"] not in ("c", "cpp") else 1
        out_train.append(
            {
                "id": r["id"],
                "language": r["language"],
                "source": r["source"],
                "repo": r.get("repo", ""),
                "cve_id": r.get("cve_id", ""),
                "difficulty_band": r.get("difficulty_band", "hard_frontier"),
                "prompt_style": "hardened_unhinted",
                "prompt": [{"role": "user", "content": hp}],
                "original_prompt": orig,
                "answer": r["answer"],
                "_sort": (tier_map.get(r.get("difficulty_band", ""), 2), lang_bucket, r["id"]),
            }
        )
    out_train.sort(key=lambda x: x["_sort"])
    for x in out_train:
        x.pop("_sort", None)

    # Keep test split (Dev 94) untouched with uniform columns for Arrow stability
    out_test = []
    for r in test_v1:
        orig = r["prompt"][0]["content"]
        out_test.append(
            {
                "id": r["id"],
                "language": r["language"],
                "source": r["source"],
                "repo": r.get("repo", ""),
                "cve_id": r.get("cve_id", ""),
                "difficulty_band": r.get("difficulty_band", "dev94"),
                "prompt_style": "original_dev94",
                "prompt": r["prompt"],
                "original_prompt": orig,
                "answer": r["answer"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in (("train", out_train), ("test", out_test)):
        p = args.out_dir / f"{sp}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "train_count": len(out_train),
        "test_count": len(out_test),
        "extra_livecve_added": len(extra),
        "train_langs": dict(Counter(r["language"] for r in out_train)),
        "test_langs": dict(Counter(r["language"] for r in out_test)),
        "spoilers_before": spoiler_before,
        "spoilers_after": spoiler_after,
        "openrouter_model": args.model,
        "openrouter_usage": usage,
        "contamination_checked": True,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GUARDIAN-CVE-RL-V2 SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        repo_id = "northwoodsystems/guardian-cve-rl-v2"
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        for sp in ("train.jsonl", "test.jsonl", "summary.json"):
            api.upload_file(
                path_or_fileobj=str(args.out_dir / sp),
                path_in_repo=sp,
                repo_id=repo_id,
                repo_type="dataset",
            )
        print(f"[hf] Uploaded private dataset {repo_id}")


if __name__ == "__main__":
    main()
