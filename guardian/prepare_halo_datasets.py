#!/usr/bin/env python3
"""Prepare Halo-native SFT and DPO Parquet/JSONL datasets from Stage 3 Guardian mix.

Normalizes every tool_call's ``function.arguments`` to a canonical JSON string
(Halo's OpenAI wire form, parsed cleanly into dicts by Halo's chat_render.py)
so PyArrow / HuggingFace Datasets infer a single uniform schema across all 8
languages and all tool types.

Also splits DPO into repo-disjoint ``train`` and ``test`` splits so Halo DPO
evaluates held-out preference margin/accuracy cleanly without touching CWE-bench.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _normalize_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Return a clean uniform-schema message dict compatible with Halo & Qwen3.8."""
    role = str(msg.get("role", ""))
    content = msg.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)

    out: dict[str, Any] = {
        "role": role,
        "content": content,
    }
    if "reasoning_content" in msg and msg["reasoning_content"] is not None:
        out["reasoning_content"] = str(msg["reasoning_content"])
    if role == "tool" and msg.get("name"):
        out["name"] = str(msg["name"])
    if role == "assistant" and msg.get("tool_calls"):
        norm_tcs = []
        for tc in msg["tool_calls"]:
            fn = tc.get("function", tc)
            name = str(fn.get("name", ""))
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args_str = args
            else:
                args_str = json.dumps(args or {}, ensure_ascii=False, sort_keys=True)
            norm_tcs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args_str,
                    },
                }
            )
        if norm_tcs:
            out["tool_calls"] = norm_tcs
    return out


def _normalize_convo(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every message in a conversation has clean fields and valid structure."""
    cleaned = [_normalize_message(m) for m in msgs]
    # Halo's Qwen3.8 template requires at least one non-tool-response user turn.
    has_user = any(
        m["role"] == "user"
        and not (
            m["content"].strip().startswith("<tool_response>")
            and m["content"].strip().endswith("</tool_response>")
        )
        for m in cleaned
    )
    if not has_user:
        raise ValueError("Conversation missing non-tool user query")
    return cleaned


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _pad_uniform_message_keys(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every message the exact same keys (None where unused) for Arrow stability."""
    uniform = []
    for m in msgs:
        uniform.append(
            {
                "role": m["role"],
                "content": m["content"],
                "reasoning_content": m.get("reasoning_content"),
                "name": m.get("name"),
                "tool_calls": m.get("tool_calls"),
            }
        )
    return uniform


def build_sft(src_dir: Path, out_dir: Path) -> dict[str, int]:
    stats: dict[str, int] = {}
    for src_name, split_name in (("sft_train.jsonl", "train"), ("sft_val.jsonl", "test")):
        rows = _load_jsonl(src_dir / src_name)
        out_rows = []
        for idx, r in enumerate(rows):
            msgs = _pad_uniform_message_keys(_normalize_convo(r["messages"]))
            out_rows.append(
                {
                    "id": str(r.get("id", f"{split_name}-{idx}")),
                    "source": str(r.get("source") or ("real_cve" if r.get("task_id") else "drill")),
                    "language": str(r.get("language", "unknown")),
                    "repo": str(r.get("repo", "")),
                    "cve_id": str(r.get("cve_id", "")),
                    "messages": msgs,
                }
            )
        _write_jsonl(out_dir / "sft" / f"{split_name}.jsonl", out_rows)
        stats[f"sft_{split_name}"] = len(out_rows)
    return stats


def build_dpo(src_dir: Path, out_dir: Path, val_frac: float = 0.05) -> dict[str, int]:
    rows = _load_jsonl(src_dir / "dpo_train.jsonl")
    # Deterministic repo-grouped split so train/test never leak the same repository.
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        repo_key = str(r.get("repo") or r.get("cve_id") or r.get("id") or f"row-{idx}")
        by_repo[repo_key].append(r)

    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for repo_key in sorted(by_repo.keys()):
        bucket = int(hashlib.sha256(repo_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        target = test_rows if bucket < val_frac else train_rows
        for idx, r in enumerate(by_repo[repo_key]):
            prompt = _pad_uniform_message_keys([_normalize_message(m) for m in r["prompt"]])
            chosen = _pad_uniform_message_keys([_normalize_message(m) for m in r["chosen"]])
            rejected = _pad_uniform_message_keys([_normalize_message(m) for m in r["rejected"]])
            # Validate prompt has a user turn
            _normalize_convo(r["prompt"])
            target.append(
                {
                    "id": str(r.get("id", f"dpo-{repo_key}-{idx}")),
                    "source": str(r.get("source", "unknown")),
                    "language": str(r.get("language", "unknown")),
                    "repo": str(r.get("repo", "")),
                    "cve_id": str(r.get("cve_id", "")),
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )

    _write_jsonl(out_dir / "dpo" / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "dpo" / "test.jsonl", test_rows)
    return {"dpo_train": len(train_rows), "dpo_test": len(test_rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/stage3_mix"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/halo-guardian/guardian/data"),
    )
    args = parser.parse_args()
    sft_stats = build_sft(args.src_dir, args.out_dir)
    dpo_stats = build_dpo(args.src_dir, args.out_dir)
    print(json.dumps({**sft_stats, **dpo_stats}, indent=2))


if __name__ == "__main__":
    main()
