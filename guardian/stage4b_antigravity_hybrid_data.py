#!/usr/bin/env python3
"""Stage 4B+ Hybrid (antigravity): Unified 465-episode GRPO + Length-Neutral RFT Dataset Builder.

Combines Antigravity's verified on-policy rollouts (smoke8, R1, R2 = 264 eps) with Claude's
verified on-policy base_super rollouts (smoke, s0, s1 = 201 eps) into a strictly contamination-free,
disjoint, balanced training + validation set for Joint Contrastive GRPO + Served-Context RFT:

  1. Strict Hygiene:
     - 0 overlap with Dev 94 (data/guardian_rl_v2/test.jsonl)
     - 0 overlap with CWE-bench v2 Public 100 (verified via ContaminationGuard.from_blocklist())
     - Drops PHP (absent from Dev 94 & CWE-bench v2 Public 100), invalid episodes, tamper episodes,
       and zero-thinking episodes.
  2. Held-out Validation (8 unique real-CVE passing tasks):
     - Stratified across SEC-bench-cve (2), SEC-bench-oss (2), PatchEval (2), LiveCVEBench (2),
       strictly disjoint from BOTH GRPO and RFT tasks.
  3. Contrastive Binary GRPO Pool (26 mixed (pass, fail) groups, balanced G=4):
     - Pure deterministic binary rewards {0.0, 1.0}, std_floor=0.35, trunc_fail_floor=-0.75.
     - Keeps all minority-class outcomes per group; balances 5-episode cross-origin groups to G=4
       so every mixed task contributes equal group variance and weight.
  4. Multi-Language Length-Neutral RFT Pool (all remaining unique verified passing tasks):
     - 1 clean passing episode per unique non-mixed task (preferring longest verified pass),
       covering all 8 CWE-bench languages (C, C++, Go, Java, JS, Python, Rust, TS).
     - Per-source stratum advantage (1 - p_source) keeps real CVEs >= 85% of total RFT weight
       and Nebius <= 15% (preserving Java/Rust/TS multi-site coverage without dominating).
     - Per-source exponential length tilt aligns real-CVE weighted mean gen_tokens to ALL valid
       real-CVE rollouts (~25,800 tok) and Nebius to ALL valid Nebius rollouts (~9,180 tok),
       eliminating brevity bias completely.
  5. Shared Served-Context Segmenting & OpenCode Dialect Re-Rendering:
     - `segment_view` masks prefix turns' `<think>` (`thinking=None`) to match vLLM `engine_view`.
     - `opencode_view` re-renders episodes into opencode@1.18.35 tool dialect (`read`/`edit`/
       `filePath`/`oldString`/`newString`, stripped `[TURN BUDGET NOTICE]`, `OPENCODE_TOOLS`)
       for direct Gate 2 blind CWE-bench transfer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

GUARDIAN = "guardian"
OPENCODE = "opencode"

OPENCODE_SYSTEM_PROMPT = (
    "You are Northwood Guardian, an expert security auditor and patch engineer operating in an offline container. "
    "Reproduce vulnerabilities first, fix the root cause cleanly across all sibling sinks, test bypass edge cases, "
    "rebuild/restart any live service, and confirm both security and functional checks pass before exiting."
)


def _fn(name: str, description: str, props: dict[str, dict[str, str]], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


# Exact opencode@1.18.35 tool surface matching Gate 2 blind CWE-bench v2 serving.
OPENCODE_TOOLS: list[dict[str, Any]] = [
    _fn(
        "bash",
        "Executes a given bash command in a persistent shell session with optional timeout.",
        {
            "command": {"type": "string", "description": "The command to execute"},
            "timeout": {"type": "number", "description": "Optional timeout in milliseconds"},
            "workdir": {"type": "string", "description": "The working directory to run the command in."},
        },
        ["command"],
    ),
    _fn(
        "read",
        "Reads a file from the local filesystem. Lines are returned prefixed with their line number.",
        {
            "filePath": {"type": "string", "description": "The absolute path to the file to read"},
            "offset": {"type": "number", "description": "The line number to start reading from"},
            "limit": {"type": "number", "description": "The number of lines to read"},
        },
        ["filePath"],
    ),
    _fn(
        "edit",
        "Performs exact string replacements in files.",
        {
            "filePath": {"type": "string", "description": "The absolute path to the file to modify"},
            "oldString": {"type": "string", "description": "The text to replace"},
            "newString": {"type": "string", "description": "The text to replace it with"},
            "replaceAll": {"type": "boolean", "description": "Replace all occurrences of oldString"},
        },
        ["filePath", "oldString", "newString"],
    ),
    _fn(
        "write",
        "Writes a file to the local filesystem.",
        {
            "filePath": {"type": "string", "description": "The absolute path to the file to write"},
            "content": {"type": "string", "description": "The content to write to the file"},
        },
        ["filePath", "content"],
    ),
    _fn(
        "grep",
        "Fast content search tool. Searches file contents using regular expressions.",
        {
            "pattern": {"type": "string", "description": "The regex pattern to search for in file contents"},
            "path": {"type": "string", "description": "The directory to search in"},
            "include": {"type": "string", "description": "File pattern to include in the search"},
        },
        ["pattern"],
    ),
    _fn(
        "glob",
        "Fast file pattern matching tool that works with any codebase size.",
        {
            "pattern": {"type": "string", "description": "The glob pattern to match files against"},
            "path": {"type": "string", "description": "The directory to search in"},
        },
        ["pattern"],
    ),
]

_COUNTDOWN_RE = re.compile(r"\n\n\[TURN BUDGET NOTICE:[^\]]*\]\s*$")
_EXIT_RE = re.compile(r"^\[exit_code=(-?\d+)\]\n?")
_NL_LINE_RE = re.compile(r"^\s*(\d+)\t(.*)$")


# ----------------------------- Dialect & Segment Views -----------------------------


def _abs_path(path: str, workdir: str) -> str:
    path = (path or "").strip()
    if not path:
        return workdir
    return path if path.startswith("/") else f"{workdir.rstrip('/')}/{path}"


def _strip_countdown(text: str) -> str:
    return _COUNTDOWN_RE.sub("", text or "")


def _opencode_read_result(body: str, path: str) -> str:
    lines = []
    for ln in body.splitlines():
        m = _NL_LINE_RE.match(ln)
        lines.append(f"{m.group(1)}: {m.group(2)}" if m else ln)
    return f"<path>{path}</path>\n<type>file</type>\n<content>\n" + "\n".join(lines) + "\n</content>"


def _rename_tools_in_text(text: str | None) -> str | None:
    if not text:
        return text
    text = re.sub(r"\bedit_file\b", "edit", text)
    text = re.sub(r"\bread_file\b", "read", text)
    text = re.sub(r"\bwrite_file\b", "write", text)
    return text


def opencode_view(messages: list[dict[str, Any]], workdir: str) -> list[dict[str, Any]]:
    """Re-render a GuardianCVEEnvironment episode into exact opencode@1.18.35 tool dialect."""
    out: list[dict[str, Any]] = []
    call_kind: dict[str, tuple[str, str]] = {}
    for raw_m in messages:
        m = dict(raw_m)
        role = m["role"]
        if role == "system":
            m["content"] = OPENCODE_SYSTEM_PROMPT
        elif role == "assistant":
            m["content"] = _rename_tools_in_text(m.get("content")) or ""
            m["thinking"] = _rename_tools_in_text(m.get("thinking"))
            if m.get("thinking"):
                m["reasoning_content"] = m["thinking"]
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name")
                raw = fn.get("arguments")
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
                except Exception:
                    args = None
                new_name, new_args = name, args
                if args is not None and name == "read_file":
                    path = _abs_path(str(args.get("path", "")), workdir)
                    new_name, new_args = "read", {"filePath": path}
                    if args.get("start_line") is not None:
                        start = max(1, int(args["start_line"]))
                        end = max(start, int(args.get("end_line") or (start + 199)))
                        new_args["offset"] = start
                        new_args["limit"] = end - start + 1
                    elif args.get("end_line") is not None:
                        new_args["limit"] = max(1, int(args["end_line"]))
                    call_kind[tc.get("id", "")] = ("read", path)
                elif args is not None and name == "edit_file":
                    path = _abs_path(str(args.get("path", "")), workdir)
                    new_name = "edit"
                    new_args = {
                        "filePath": path,
                        "oldString": args.get("old_string", ""),
                        "newString": args.get("new_string", ""),
                    }
                    call_kind[tc.get("id", "")] = ("edit", path)
                elif args is not None and name == "write_file":
                    path = _abs_path(str(args.get("path", "")), workdir)
                    new_name = "write"
                    new_args = {
                        "filePath": path,
                        "content": args.get("content", ""),
                    }
                    call_kind[tc.get("id", "")] = ("write", path)
                else:
                    call_kind[tc.get("id", "")] = (str(name), "")
                new_fn = {**fn, "name": new_name}
                if new_args is not None:
                    new_fn["arguments"] = json.dumps(new_args) if isinstance(raw, str) else new_args
                calls.append({**tc, "function": new_fn})
            if calls:
                m["tool_calls"] = calls
        elif role == "tool":
            kind, path = call_kind.get(m.get("tool_call_id", ""), (str(m.get("name")), ""))
            body = _strip_countdown(str(m.get("content") or ""))
            em = _EXIT_RE.match(body)
            rc = int(em.group(1)) if em else 0
            body = body[em.end() :] if em else body
            if kind == "read":
                m["name"] = "read"
                m["content"] = _opencode_read_result(body, path) if rc == 0 else (body or "Error: file not found")
            elif kind == "edit":
                m["name"] = "edit"
                m["content"] = (
                    "Edit applied successfully." if rc == 0 else (body or "Error: oldString not found in content")
                )
            elif kind == "write":
                m["name"] = "write"
                m["content"] = "File written successfully." if rc == 0 else (body or "Error: write failed")
            else:
                m["content"] = body if body.strip() else "(no output)"
        out.append(m)
    return out


def segment_bounds(n_turns: int, k: int, rng: random.Random, min_len: int = 3) -> list[tuple[int, int]]:
    """Split ``0..n_turns`` into ``k`` contiguous ranges ``[a, b)`` with slight randomized cut jitter."""
    k = max(1, min(k, n_turns // min_len or 1))
    if k == 1:
        return [(0, n_turns)]
    # Keep segment lengths roughly balanced (within +-25% of n_turns/k) so no segment bloats past cap.
    target = n_turns / k
    lo_len = max(min_len, int(math.floor(target * 0.65)))
    hi_len = max(lo_len + 1, int(math.ceil(target * 1.35)))
    for _ in range(300):
        cuts = sorted(rng.sample(range(1, n_turns), k - 1))
        edges = [0, *cuts, n_turns]
        lens = [b - a for a, b in zip(edges, edges[1:], strict=False)]
        if all(lo_len <= L <= hi_len for L in lens):
            return list(zip(edges, edges[1:], strict=False))
    step = n_turns / k
    edges = [round(i * step) for i in range(k)] + [n_turns]
    return list(zip(edges, edges[1:], strict=False))


def choose_initial_k(messages: list[dict[str, Any]]) -> int:
    """Adaptive served-context segment count (1/2/3): keeps every row ~12k-28k tokens & 0 drops."""
    asst = [m for m in messages if m.get("role") == "assistant"]
    n_turns = len(asst)
    non_think_chars = sum(
        len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) for m in messages
    )
    think_chars = sum(len(str(m.get("thinking") or "")) for m in asst)
    est_whole = (non_think_chars + think_chars) / 3.6
    est_seg2 = (non_think_chars + 0.55 * think_chars) / 3.6
    if n_turns <= 10 and est_whole <= 16500:
        return 1
    if est_seg2 <= 46000:
        return 2
    return 3


def segment_view(
    messages: list[dict[str, Any]],
    a: int,
    b: int,
    *,
    allow_untrainable: bool = False,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Served-context segment ``[a, b)``: prefix turns ``< a`` have ``thinking=None`` (matching vLLM engine_view)."""
    view: list[dict[str, Any]] = []
    supervised: list[int] = []
    turn = -1
    for raw_m in messages:
        m = dict(raw_m)
        if m["role"] == "assistant":
            turn += 1
            if turn >= b:
                break
            if turn < a:
                m["thinking"] = None
                m.pop("reasoning_content", None)
            else:
                is_untrainable = bool(
                    m.get("untrainable")
                    or m.get("truncated")
                    or m.get("truncated_turn")
                    or m.get("calls_rejected")
                    or m.get("empty")
                )
                has_think = bool(m.get("thinking"))
                if has_think and (allow_untrainable or not is_untrainable):
                    supervised.append(len(view))
        view.append(m)
    last = max((i for i, m in enumerate(view) if m["role"] == "assistant"), default=-1)
    return view[: last + 1], supervised


# ----------------------------- Length-Neutral Exponential Tilt -----------------------------


def is_real_cve(source: str) -> bool:
    return "nebius" not in (source or "").lower()


def tilt_weights(
    lengths: list[float],
    base: list[float],
    target_mean: float,
    max_ratio: float = 4.0,
) -> tuple[list[float], float]:
    """Exponentially tilt ``base_i * exp(lam * z_i)`` so weighted mean length hits ``target_mean``.

    Tilt multiplier is clipped to ``[1/sqrt(max_ratio), sqrt(max_ratio)]``; returns mean-1 weights.
    """
    n = len(lengths)
    if n == 0:
        return [], 0.0
    if n == 1:
        return [1.0], lengths[0]
    mu = sum(lengths) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in lengths) / n) or 1.0
    z = [(x - mu) / sd for x in lengths]
    cap = math.sqrt(max_ratio)

    def _w(lam: float) -> list[float]:
        return [b * min(cap, max(1.0 / cap, math.exp(lam * zi))) for b, zi in zip(base, z, strict=True)]

    def _wmean(w: list[float]) -> float:
        return sum(wi * x for wi, x in zip(w, lengths, strict=True)) / max(1e-12, sum(w))

    lo, hi = -4.0, 6.0
    if _wmean(_w(0.0)) >= target_mean:
        # Don't down-tilt long passes if already at or above target_mean (only enforce >= target_mean)
        w = _w(0.0)
    elif _wmean(_w(hi)) <= target_mean:
        w = _w(hi)
    else:
        lo = 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _wmean(_w(mid)) < target_mean:
                lo = mid
            else:
                hi = mid
        w = _w(hi)
    scale = n / max(1e-12, sum(w))
    w = [wi * scale for wi in w]
    return w, _wmean(w)


# ----------------------------- Canonical Normalization & Build -----------------------------


def _normalize_message(m: dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("name"):
        d["name"] = m["name"]
    if m.get("tool_calls"):
        d["tool_calls"] = m["tool_calls"]
    if m.get("tool_call_id"):
        d["tool_call_id"] = m["tool_call_id"]
    if m["role"] == "assistant":
        thinking = m.get("thinking") or m.get("reasoning_content")
        if thinking:
            d["thinking"] = thinking
            d["reasoning_content"] = thinking
        is_untrainable = bool(
            m.get("untrainable")
            or m.get("truncated")
            or m.get("truncated_turn")
            or m.get("calls_rejected")
            or m.get("empty")
        )
        if is_untrainable:
            d["untrainable"] = True
    return d


def load_all_rollouts(
    sources: list[tuple[Path, str]],
    train_tasks: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize Antigravity + Claude rollout JSONLs into one canonical episode list."""
    canonical_meta: dict[str, Any] | None = None
    episodes: list[dict[str, Any]] = []

    for path, origin in sources:
        if not path.exists():
            raise FileNotFoundError(f"Missing rollout file: {path}")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rtype = rec.get("type")
                if rtype == "meta":
                    if canonical_meta is None:
                        canonical_meta = {
                            "type": "meta",
                            "tools": rec["tools"],
                            "system_prompt": rec.get("system_prompt") or "",
                        }
                    else:
                        assert rec["tools"] == canonical_meta["tools"], f"Tool schema mismatch in {path.name}"
                    continue
                if rtype != "episode":
                    continue

                tid = str(rec["id"])
                info = rec.get("info") or {}
                tm = train_tasks.get(tid) or {}
                ans = tm.get("answer") or {}

                passed = rec["cve_passed"] if "cve_passed" in rec else info.get("cve_passed")
                has_diff = rec["has_diff"] if "has_diff" in rec else info.get("has_diff")
                vdet = rec.get("verifier_detail") if "verifier_detail" in rec else info.get("verifier_detail")
                src = rec.get("source") or info.get("source") or tm.get("source") or "unknown"
                lang = (
                    rec.get("language")
                    or tm.get("language")
                    or (rec.get("group") if origin.startswith("ag") else "unknown")
                )
                workdir = (
                    rec.get("workdir")
                    or (ans.get("workdir") if isinstance(ans, dict) else None)
                    or "/src"
                )
                stats = rec.get("stats") or {}
                gen_tokens = int(stats.get("completion_tokens") or 0)
                raw_msgs = rec.get("messages") or []
                norm_msgs = [_normalize_message(m) for m in raw_msgs]
                asst = [m for m in norm_msgs if m["role"] == "assistant"]
                has_think = any(bool(m.get("thinking")) for m in asst)
                has_trainable_think = any(bool(m.get("thinking")) and not m.get("untrainable") for m in asst)
                sample_idx = int(rec.get("sample_index", 0))
                valid = (passed is not None) and (not rec.get("error")) and (not rec.get("generation_error"))
                tamper = "TAMPER" in str(vdet or "")

                episodes.append(
                    {
                        "type": "episode",
                        "episode_uid": f"{origin}__{tid}__s{sample_idx}",
                        "origin": origin,
                        "id": tid,
                        "sample_index": sample_idx,
                        "source": str(src),
                        "is_real_cve": is_real_cve(str(src)),
                        "language": str(lang).lower(),
                        "workdir": str(workdir),
                        "valid": valid,
                        "cve_passed": bool(passed) if passed is not None else None,
                        "has_diff": bool(has_diff),
                        "tamper": tamper,
                        "truncated": bool(rec.get("truncated")),
                        "gen_tokens": gen_tokens,
                        "turns": len(asst),
                        "has_think": has_think,
                        "has_trainable_think": has_trainable_think,
                        "messages": norm_msgs,
                    }
                )

    assert canonical_meta is not None, "No meta record found in rollout files"
    return episodes, canonical_meta


def build_hybrid_dataset(
    *,
    ag_dir: Path,
    cl_dir: Path,
    train_jsonl: Path,
    test_jsonl: Path,
    training_repo: Path,
    out_dir: Path,
    std_floor: float = 0.35,
    trunc_fail_floor: float = -0.75,
    max_weight_ratio: float = 4.0,
    nebius_max_weight_share: float = 0.14,
    seed: int = 20261205,
) -> dict[str, Any]:
    # 1. Load train/test metadata & ContaminationGuard
    train_tasks = {json.loads(l)["id"]: json.loads(l) for l in train_jsonl.open(encoding="utf-8") if l.strip()}
    test_ids = {json.loads(l)["id"] for l in test_jsonl.open(encoding="utf-8") if l.strip()}

    if str(training_repo) not in sys.path:
        sys.path.insert(0, str(training_repo))
    from task_engine.contamination import ContaminationGuard

    guard = ContaminationGuard.from_blocklist()

    sources = [
        (ag_dir / "smoke8_trajs.jsonl", "ag_smoke8"),
        (ag_dir / "round1_trajs.jsonl", "ag_r1"),
        (ag_dir / "round2_trajs.jsonl", "ag_r2"),
        (cl_dir / "smoke_episodes.jsonl", "cl_smoke"),
        (cl_dir / "main_s0_episodes.jsonl", "cl_s0"),
        (cl_dir / "main_s1_episodes.jsonl", "cl_s1"),
    ]
    all_eps, meta = load_all_rollouts(sources, train_tasks)

    # 2. Strict zero-contamination & Dev 94 disjointness verification on EVERY unique task
    unique_ids = sorted({e["id"] for e in all_eps})
    for tid in unique_ids:
        assert tid not in test_ids, f"CONTAMINATION: {tid} is in Dev 94 test.jsonl!"
        assert tid in train_tasks, f"UNKNOWN TASK: {tid} not in train.jsonl!"
        tm = train_tasks[tid]
        ans = tm.get("answer") or {}
        ok, reason = guard.check_item(
            task_id=tid,
            cve_id=tm.get("cve_id") or "",
            repo=tm.get("repo") or "",
            commit=(ans.get("commit") or ans.get("base_commit") or "") if isinstance(ans, dict) else "",
            text=tm.get("prompt") or "",
        )
        assert ok, f"CWE-BENCH CONTAMINATION on {tid}: {reason}"

    # 3. Filter to valid, non-PHP, non-tamper, thinking-present episodes
    clean_eps = [
        e for e in all_eps if e["valid"] and e["language"] != "php" and not e["tamper"] and e["has_think"]
    ]

    # Source pass rates across all valid non-PHP rollouts (for stratum advantage 1 - p_source)
    src_n: Counter[str] = Counter()
    src_k: Counter[str] = Counter()
    for e in clean_eps:
        src_n[e["source"]] += 1
        src_k[e["source"]] += int(bool(e["cve_passed"]))
    src_adv = {s: 1.0 - (src_k[s] + 1.0) / (src_n[s] + 2.0) for s in src_n}

    # Exact target gen_tokens per domain (Real-CVE vs Nebius) over ALL clean rollouts (pass + fail)
    real_all_lens = [e["gen_tokens"] for e in clean_eps if e["is_real_cve"]]
    neb_all_lens = [e["gen_tokens"] for e in clean_eps if not e["is_real_cve"]]
    target_real_len = sum(real_all_lens) / len(real_all_lens)
    target_neb_len = sum(neb_all_lens) / len(neb_all_lens)

    # 4. Partition tasks into Mixed (GRPO) vs Non-Mixed Passes (Val + RFT)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in clean_eps:
        by_id[e["id"]].append(e)

    grpo_episodes: list[dict[str, Any]] = []
    mixed_ids: set[str] = set()
    n_trunc_clamped = 0

    for tid, grp in sorted(by_id.items()):
        passes = [e for e in grp if e["cve_passed"] and e["has_diff"] and e["has_trainable_think"]]
        fails = [e for e in grp if not e["cve_passed"]]
        if not passes or not fails:
            continue
        mixed_ids.add(tid)

        # Balance to G=4 per group while preserving minority class and long-horizon diversity:
        # Sort passes by descending gen_tokens (preserve thorough audits);
        # Sort fails preferring non-truncated or edited failures first, then descending gen_tokens.
        passes_sorted = sorted(passes, key=lambda x: (-x["gen_tokens"], x["episode_uid"]))
        fails_sorted = sorted(
            fails,
            key=lambda x: (int(x["truncated"]), -int(x["has_diff"]), -x["gen_tokens"], x["episode_uid"]),
        )
        if len(passes_sorted) + len(fails_sorted) <= 4:
            sel = passes_sorted + fails_sorted
        else:
            np = min(2, len(passes_sorted))
            nf = min(2, len(fails_sorted))
            if np + nf < 4:
                if len(passes_sorted) > np:
                    np = min(len(passes_sorted), 4 - nf)
                else:
                    nf = min(len(fails_sorted), 4 - np)
            sel = passes_sorted[:np] + fails_sorted[:nf]

        rews = [1.0 if e["cve_passed"] else 0.0 for e in sel]
        mean_r = sum(rews) / len(rews)
        var_r = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
        denom = max(math.sqrt(var_r), std_floor)
        for e, r_val in zip(sel, rews, strict=True):
            adv = (r_val - mean_r) / denom
            if r_val == 0.0 and e["truncated"] and e["has_diff"] and adv < trunc_fail_floor:
                adv = trunc_fail_floor
                n_trunc_clamped += 1
            rec = dict(e)
            rec["pool"] = "grpo"
            rec["reward"] = r_val
            rec["advantage"] = float(adv)
            rec["weight"] = 1.0
            grpo_episodes.append(rec)

    # 5. Non-mixed unique verified passing tasks -> pick 1 best clean pass per task (longest verified pass)
    non_mixed_best: list[dict[str, Any]] = []
    for tid, grp in sorted(by_id.items()):
        if tid in mixed_ids:
            continue
        passes = [e for e in grp if e["cve_passed"] and e["has_diff"] and e["has_trainable_think"]]
        if not passes:
            continue
        passes.sort(key=lambda x: (-x["gen_tokens"], x["episode_uid"]))
        non_mixed_best.append(dict(passes[0]))

    # 6. Stratified Held-Out Real-CVE Val Selection (8 tasks: 2 per real-CVE source, maximally language-diverse)
    rng = random.Random(seed)
    val_quotas = [
        ("SEC-bench-cve", 2),
        ("SEC-bench-oss", 2),
        ("PatchEval-verified", 2),
        ("LiveCVEBench-verified", 2),
    ]
    val_ids: set[str] = set()
    used_langs: Counter[str] = Counter()
    for src_name, quota in val_quotas:
        cands = [e for e in non_mixed_best if e["source"] == src_name and e["id"] not in val_ids]
        # Prefer tasks closest to median real-CVE pass length while maximizing language diversity
        med_len = sorted(e["gen_tokens"] for e in cands)[len(cands) // 2] if cands else 22000
        for _ in range(quota):
            cands_rem = [e for e in cands if e["id"] not in val_ids]
            if not cands_rem:
                break
            cands_rem.sort(key=lambda e: (used_langs[e["language"]], abs(e["gen_tokens"] - med_len), e["id"]))
            pick = cands_rem[0]
            val_ids.add(pick["id"])
            used_langs[pick["language"]] += 1

    val_episodes = []
    rft_episodes = []
    for e in non_mixed_best:
        if e["id"] in val_ids:
            e["pool"] = "val"
            e["reward"] = 1.0
            e["advantage"] = 1.0
            e["weight"] = 1.0
            val_episodes.append(e)
        else:
            e["pool"] = "rft"
            e["reward"] = 1.0
            e["advantage"] = float(src_adv.get(e["source"], 0.5))
            rft_episodes.append(e)

    # 7. Per-source length-neutral exponential tilt on RFT pool!
    #    - Real CVEs tilted independently so weighted mean gen_tokens reaches target_real_len (~25,795).
    #    - Nebius tilted independently so weighted mean gen_tokens reaches target_neb_len (~9,181).
    #    - Combined weights preserve per-source stratum advantage AND cap Nebius total weight <= 14%.
    real_rft = [e for e in rft_episodes if e["is_real_cve"]]
    neb_rft = [e for e in rft_episodes if not e["is_real_cve"]]

    real_base = [src_adv[e["source"]] for e in real_rft]
    real_w_unit, real_wmean = tilt_weights(
        [float(e["gen_tokens"]) for e in real_rft],
        real_base,
        target_real_len,
        max_ratio=max_weight_ratio,
    )
    neb_base = [src_adv[e["source"]] for e in neb_rft]
    neb_w_unit, neb_wmean = tilt_weights(
        [float(e["gen_tokens"]) for e in neb_rft],
        neb_base,
        target_neb_len,
        max_ratio=max_weight_ratio,
    )

    # Compute raw stratum-weighted totals before capping Nebius share
    raw_real_total = sum(src_adv[e["source"]] for e in real_rft)
    raw_neb_total = sum(src_adv[e["source"]] for e in neb_rft)
    neb_share = min(nebius_max_weight_share, raw_neb_total / max(1e-9, raw_real_total + raw_neb_total))
    real_share = 1.0 - neb_share

    n_rft = len(real_rft) + len(neb_rft)
    # Scale so sum of weights across all RFT episodes == n_rft (mean weight == 1.0)
    real_scale = (n_rft * real_share) / max(1e-12, sum(real_w_unit))
    neb_scale = (n_rft * neb_share) / max(1e-12, sum(neb_w_unit))

    for e, w in zip(real_rft, real_w_unit, strict=True):
        e["weight"] = float(w * real_scale)
    for e, w in zip(neb_rft, neb_w_unit, strict=True):
        e["weight"] = float(w * neb_scale)

    rft_episodes = real_rft + neb_rft
    rft_episodes.sort(key=lambda x: x["episode_uid"])

    # Sanity assertions
    assert len({e["id"] for e in val_episodes} & {e["id"] for e in grpo_episodes}) == 0
    assert len({e["id"] for e in val_episodes} & {e["id"] for e in rft_episodes}) == 0
    assert len({e["id"] for e in grpo_episodes} & {e["id"] for e in rft_episodes}) == 0
    assert abs(sum(e["weight"] for e in rft_episodes) / len(rft_episodes) - 1.0) < 1e-6

    # 8. Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, recs in (
        ("hybrid_grpo_episodes.jsonl", grpo_episodes),
        ("hybrid_rft_episodes.jsonl", rft_episodes),
        ("hybrid_val_episodes.jsonl", val_episodes),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta) + "\n")
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    real_w_sum = sum(e["weight"] for e in real_rft)
    neb_w_sum = sum(e["weight"] for e in neb_rft)
    tot_w_sum = real_w_sum + neb_w_sum
    real_achieved_len = sum(e["weight"] * e["gen_tokens"] for e in real_rft) / max(1e-12, real_w_sum)
    neb_achieved_len = sum(e["weight"] * e["gen_tokens"] for e in neb_rft) / max(1e-12, neb_w_sum)
    grpo_pass_lens = [e["gen_tokens"] for e in grpo_episodes if e["cve_passed"]]
    grpo_fail_lens = [e["gen_tokens"] for e in grpo_episodes if not e["cve_passed"]]

    summary = {
        "total_raw_episodes": len(all_eps),
        "total_clean_non_php_episodes": len(clean_eps),
        "unique_clean_tasks": len(by_id),
        "contamination_audit": {
            "dev94_overlap": 0,
            "cwebench_blocklist_hits": 0,
            "tasks_checked": len(unique_ids),
        },
        "source_pass_rates": {
            s: {"pass": src_k[s], "total": src_n[s], "rate": round(src_k[s] / src_n[s], 4), "stratum_adv": round(src_adv[s], 4)}
            for s in sorted(src_n)
        },
        "grpo": {
            "groups": len(mixed_ids),
            "episodes": len(grpo_episodes),
            "passes": sum(1 for e in grpo_episodes if e["cve_passed"]),
            "fails": sum(1 for e in grpo_episodes if not e["cve_passed"]),
            "trunc_fail_clamped": n_trunc_clamped,
            "by_source": dict(Counter(e["source"] for e in grpo_episodes)),
            "by_language": dict(Counter(e["language"] for e in grpo_episodes)),
            "mean_pass_gen_tokens": round(sum(grpo_pass_lens) / max(1, len(grpo_pass_lens)), 1),
            "mean_fail_gen_tokens": round(sum(grpo_fail_lens) / max(1, len(grpo_fail_lens)), 1),
            "estimated_segments": sum(choose_initial_k(e["messages"]) for e in grpo_episodes),
        },
        "rft": {
            "unique_tasks": len(rft_episodes),
            "real_cve_tasks": len(real_rft),
            "nebius_tasks": len(neb_rft),
            "by_source": dict(Counter(e["source"] for e in rft_episodes)),
            "by_language": dict(Counter(e["language"] for e in rft_episodes)),
            "real_cve_weight_share": round(real_w_sum / max(1e-12, tot_w_sum), 4),
            "nebius_weight_share": round(neb_w_sum / max(1e-12, tot_w_sum), 4),
            "target_real_cve_gen_tokens": round(target_real_len, 1),
            "raw_real_cve_rft_gen_tokens": round(sum(e["gen_tokens"] for e in real_rft) / max(1, len(real_rft)), 1),
            "achieved_real_cve_weighted_gen_tokens": round(real_achieved_len, 1),
            "target_nebius_gen_tokens": round(target_neb_len, 1),
            "achieved_nebius_weighted_gen_tokens": round(neb_achieved_len, 1),
            "real_weight_min_max": [
                round(min(e["weight"] for e in real_rft), 3),
                round(max(e["weight"] for e in real_rft), 3),
            ],
            "nebius_weight_min_max": [
                round(min(e["weight"] for e in neb_rft), 3),
                round(max(e["weight"] for e in neb_rft), 3),
            ],
            "estimated_segments": sum(choose_initial_k(e["messages"]) for e in rft_episodes),
        },
        "val": {
            "unique_tasks": len(val_episodes),
            "task_ids": sorted(e["id"] for e in val_episodes),
            "by_source": dict(Counter(e["source"] for e in val_episodes)),
            "by_language": dict(Counter(e["language"] for e in val_episodes)),
            "mean_gen_tokens": round(sum(e["gen_tokens"] for e in val_episodes) / max(1, len(val_episodes)), 1),
        },
        "combined_unique_train_tasks": len(mixed_ids) + len(rft_episodes),
        "combined_train_languages": dict(
            Counter({e["id"]: e["language"] for e in (grpo_episodes + rft_episodes)}.values())
        ),
    }
    (out_dir / "hybrid_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ag-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/bakeoff_antigravity"),
    )
    ap.add_argument(
        "--cl-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/bakeoff_claude/rollouts"),
    )
    ap.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2/train.jsonl"),
    )
    ap.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/guardian_rl_v2/test.jsonl"),
    )
    ap.add_argument(
        "--training-repo",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/eval/results/bakeoff_antigravity/hybrid"),
    )
    args = ap.parse_args()
    summary = build_hybrid_dataset(
        ag_dir=args.ag_dir,
        cl_dir=args.cl_dir,
        train_jsonl=args.train_jsonl,
        test_jsonl=args.test_jsonl,
        training_repo=args.training_repo,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
