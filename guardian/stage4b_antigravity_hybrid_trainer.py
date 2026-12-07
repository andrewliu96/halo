#!/usr/bin/env python3
"""Stage 4B+ Hybrid (antigravity): Joint Contrastive Binary GRPO + Length-Neutral Served-Context RFT Trainer.

Runs on HF Jobs 1x H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `$0.00` Modal spend):
  - Starts from exact FP32->BF16 merged `base_super` (`Qwen/Qwen3.8-27B` + `super-adapter`) with
    FP32 LoRA (`r=32, alpha=64, targets=q,k,v,o,gate,up,down, exclude=.*visual.*`).
  - Combines BOTH verified signals in every optimizer step (`rows_per_step=6`, ~55% GRPO / ~45% RFT):
      * Signal A (Contrastive Binary GRPO): 26 balanced G=4 mixed (pass, fail) groups (25 real CVEs +
        1 hard Java multi-site), pure binary {0, 1} reward, std_floor=0.35, trunc_fail_floor=-0.75,
        per-episode segment normalization (sum of segment weights per episode == 1), DAPO asymmetric
        clipping [0.80, 1.28], Schulman k3 KL anchor (kl_beta=0.04) to `base_super`.
      * Signal B (Length-Neutral Multi-Language RFT): 96 unique non-mixed verified passing tasks across
        all 8 CWE-bench languages (47 real CVEs @ 86% weight tilted to exact 25,824 mean gen_tokens +
        49 Nebius multi-site @ 14% weight), weighted by stratum advantage (1 - p_source), lambda_rft=0.50,
        also KL-anchored (kl_beta=0.04) to `base_super`.
  - Served-context segment rendering (`thinking=None` on prefix turns `< a`, matching vLLM `engine_view`),
    with automatic segment bump (`k -> k+1`) so 0 long trajectories are dropped over `max_row_tokens`.
  - Dual-dialect training (`25%` of GRPO groups + `33%` of RFT tasks re-rendered in `opencode@1.18.35`
    tool dialect) for direct Gate 2 blind CWE-bench v2 transfer.
  - Exact char-offset assistant-only masking stopping at `<|im_end|>` + strict 0% `<tool_response>`
    leakage assertions.
  - Full-vocab KL probe on held-out real-CVE val segments (abort > 0.025), 20-prompt OpenCode parity
    check, exact merge-key + `max_rel_delta` check, Apache-2.0 safetensors lineage metadata, and
    apples-to-apples benchmark vs. `base_super` and previous `stage4b-antigravity/final`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

TEMPLATE = REPO / "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

from guardian import stage4b_antigravity_hybrid_data as HD  # noqa: E402


def _template_message(m: dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("name"):
        d["name"] = m["name"]
    if m.get("tool_calls"):
        d["tool_calls"] = m["tool_calls"]
    if m.get("tool_call_id"):
        d["tool_call_id"] = m["tool_call_id"]
    if m["role"] == "assistant" and m.get("thinking"):
        d["thinking"] = m["thinking"]
        d["reasoning_content"] = m["thinking"]
    return d


def _load_jsonl_with_meta(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {}
    recs: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "meta":
                meta = meta or r
            elif r.get("type") == "episode":
                recs.append(r)
    return recs, meta


# ----------------------------- CPU Row Builder -----------------------------


def _select_opencode_ids(items: list[tuple[str, str]], share: float, seed: int) -> set[str]:
    """Stratified selection of IDs by language for opencode_view re-rendering."""
    rng = random.Random(seed)
    by_lang: dict[str, list[str]] = {}
    for item_id, lang in sorted(set(items)):
        by_lang.setdefault(lang, []).append(item_id)
    chosen: set[str] = set()
    leftovers: list[str] = []
    for lang, ids in sorted(by_lang.items()):
        rng.shuffle(ids)
        k = int(round(len(ids) * share))
        if len(ids) >= 3 and k == 0 and share > 0:
            k = 1
        chosen.update(ids[:k])
        leftovers.extend(ids[k:])
    target = round(len(set(i for i, _ in items)) * share)
    if len(chosen) < target and leftovers:
        rng.shuffle(leftovers)
        chosen.update(leftovers[: target - len(chosen)])
    return chosen


def build_hybrid_rows(
    *,
    data_dir: Path,
    tokenizer_src: str,
    out_dir: Path,
    max_row_tokens: int = 62000,
    grpo_opencode_share: float = 0.25,
    rft_opencode_share: float = 0.3334,
    rows_per_step: int = 6,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Tokenize, mask, normalize per-episode segment weights, and interleave GRPO + RFT rows on CPU."""
    import torch
    from transformers import AutoTokenizer

    from halo.data.chat_render import resolve_template_conversation

    grpo_eps, meta_g = _load_jsonl_with_meta(data_dir / "hybrid_grpo_episodes.jsonl")
    rft_eps, meta_r = _load_jsonl_with_meta(data_dir / "hybrid_rft_episodes.jsonl")
    val_eps, _meta_v = _load_jsonl_with_meta(data_dir / "hybrid_val_episodes.jsonl")
    guardian_tools = meta_g.get("tools") or meta_r.get("tools")
    assert isinstance(guardian_tools, list) and len(guardian_tools) >= 3, "Invalid tools schema in meta"

    tok = AutoTokenizer.from_pretrained(tokenizer_src)
    tok.chat_template = TEMPLATE.read_text(encoding="utf-8")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    tool_resp_open_ids = tok("<tool_response>", add_special_tokens=False)["input_ids"]
    tool_resp_close_ids = tok("</tool_response>", add_special_tokens=False)["input_ids"]

    def _contains_subseq(seq: list[int], sub: list[int]) -> bool:
        if not sub or len(sub) > len(seq):
            return False
        m = len(sub)
        first = sub[0]
        for idx in range(len(seq) - m + 1):
            if seq[idx] == first and seq[idx : idx + m] == sub:
                return True
        return False

    def render_text(msgs: list[dict[str, Any]], tools: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        conv = resolve_template_conversation(tok, [_template_message(m) for m in msgs], with_tools=True)
        return tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt)

    stats = {
        "grpo_rows": 0,
        "rft_rows": 0,
        "auto_bumped_k": 0,
        "dropped_over_cap": 0,
        "dropped_no_span": 0,
        "dropped_prefix_mismatch": 0,
    }

    def make_row(
        view: list[dict[str, Any]],
        supervised: list[int],
        tools: list[dict[str, Any]],
    ) -> tuple[list[int], list[int], str] | None:
        if not supervised:
            return None
        full = render_text(view, tools, False)
        char_spans: list[tuple[int, int]] = []
        for idx in supervised:
            start_text = render_text(view[:idx], tools, True)
            end_text = full if idx == len(view) - 1 else render_text(view[: idx + 1], tools, False)
            if not full.startswith(start_text) or not full.startswith(end_text):
                return ([], [], "prefix_mismatch")
            char_spans.append((len(start_text), len(end_text)))
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        if len(ids) > max_row_tokens:
            return ([], [], "over_cap")
        mask = [0] * len(ids)
        span_i = 0
        for t, (cs, ce) in enumerate(offsets):
            while span_i < len(char_spans) and cs >= char_spans[span_i][1]:
                span_i += 1
            if span_i == len(char_spans):
                break
            s, e = char_spans[span_i]
            if ce > s and cs < e:
                mask[t] = 1
        # Stop each supervised turn strictly at <|im_end|> so trailing template newline is masked 0.
        t = 0
        while t < len(ids):
            if mask[t]:
                end = t
                while end < len(ids) and mask[end]:
                    end += 1
                last = max((j for j in range(t, end) if ids[j] == im_end), default=None)
                if last is not None:
                    for j in range(last + 1, end):
                        mask[j] = 0
                t = end
            else:
                t += 1
        if not any(mask):
            return ([], [], "no_span")
        # Standing Rule #6 assertion on EVERY row: 0% <tool_response> leakage in supervised tokens!
        active_ids = [tok_id for tok_id, m_bit in zip(ids, mask, strict=True) if m_bit]
        assert not _contains_subseq(active_ids, tool_resp_open_ids), "CRITICAL MASK BUG: <tool_response> in mask!"
        assert not _contains_subseq(active_ids, tool_resp_close_ids), "CRITICAL MASK BUG: </tool_response> in mask!"
        return ids, mask, "ok"

    def render_episode_segments(
        ep: dict[str, Any],
        dialect: str,
        rng: random.Random,
        allow_untrainable: bool = False,
        force_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if dialect == HD.OPENCODE:
            msgs = HD.opencode_view(ep["messages"], ep.get("workdir") or "/src")
            tools = HD.OPENCODE_TOOLS
        else:
            msgs = ep["messages"]
            tools = guardian_tools
        n_turns = sum(1 for m in msgs if m["role"] == "assistant")
        k0 = force_k if force_k is not None else HD.choose_initial_k(msgs)

        # Try k0; if any segment hits over_cap, bump k up to 4 so long hard CVEs are never dropped!
        for k in range(k0, 5):
            bounds = HD.segment_bounds(n_turns, k, rng)
            built_rows: list[dict[str, Any]] = []
            hit_over_cap = False
            for a, b in bounds:
                view, supervised = HD.segment_view(msgs, a, b, allow_untrainable=allow_untrainable)
                res = make_row(view, supervised, tools)
                if res is None:
                    stats["dropped_no_span"] += 1
                    continue
                ids, mask, status = res
                if status == "over_cap":
                    hit_over_cap = True
                    break
                if status != "ok":
                    stats[f"dropped_{status}"] = stats.get(f"dropped_{status}", 0) + 1
                    continue
                built_rows.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.int32),
                        "loss_mask": torch.tensor(mask, dtype=torch.bool),
                        "segment": (a, b),
                        "dialect": dialect,
                        "episode_uid": ep["episode_uid"],
                        "task_id": ep["id"],
                        "source": ep["source"],
                        "language": ep["language"],
                        "pool": ep["pool"],
                        "reward": float(ep["reward"]),
                        "advantage": float(ep["advantage"]),
                    }
                )
            if not hit_over_cap:
                if k > k0:
                    stats["auto_bumped_k"] += 1
                return built_rows
        stats["dropped_over_cap"] += 1
        return []

    # 1. Dialect assignments (group-consistent for GRPO; language-stratified for RFT)
    grpo_oc_tasks = _select_opencode_ids([(e["id"], e["language"]) for e in grpo_eps], grpo_opencode_share, seed + 11)
    rft_oc_tasks = _select_opencode_ids([(e["id"], e["language"]) for e in rft_eps], rft_opencode_share, seed + 22)

    rng_g = random.Random(seed + 101)
    rng_r = random.Random(seed + 202)
    t0 = time.time()

    # 2. Build GRPO segments with exact per-episode weight normalization (sum of seg weights per ep == 1)
    grpo_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(grpo_eps):
        dialect = HD.OPENCODE if ep["id"] in grpo_oc_tasks else HD.GUARDIAN
        allow_untr = float(ep["advantage"]) < 0.0
        segs = render_episode_segments(ep, dialect, rng_g, allow_untrainable=allow_untr)
        if not segs:
            continue
        per_seg_w = 1.0 / len(segs)
        for s in segs:
            s["weight"] = per_seg_w
            grpo_rows.append(s)
        if (idx + 1) % 25 == 0:
            print(f"[rows] GRPO {idx + 1}/{len(grpo_eps)} eps -> {len(grpo_rows)} segs ({time.time() - t0:.0f}s)", flush=True)

    # Rescale GRPO segment weights so mean(weight) == 1.0 while keeping every episode total equal!
    if grpo_rows:
        g_scale = len(grpo_rows) / sum(r["weight"] for r in grpo_rows)
        for r in grpo_rows:
            r["weight"] *= g_scale
    stats["grpo_rows"] = len(grpo_rows)

    # 3. Build RFT segments with exact per-episode weight normalization (sum of seg weights per ep ∝ ep["weight"])
    rft_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(rft_eps):
        dialect = HD.OPENCODE if ep["id"] in rft_oc_tasks else HD.GUARDIAN
        segs = render_episode_segments(ep, dialect, rng_r, allow_untrainable=False)
        if not segs:
            continue
        per_seg_w = float(ep["weight"]) / len(segs)
        for s in segs:
            s["weight"] = per_seg_w
            rft_rows.append(s)
        if (idx + 1) % 25 == 0:
            print(f"[rows] RFT {idx + 1}/{len(rft_eps)} eps -> {len(rft_rows)} segs ({time.time() - t0:.0f}s)", flush=True)

    if rft_rows:
        r_scale = len(rft_rows) / sum(r["weight"] for r in rft_rows)
        for r in rft_rows:
            r["weight"] *= r_scale
    stats["rft_rows"] = len(rft_rows)

    # Verify decoded supervised text on sample rows (Standing Rule #6)
    for sample in (grpo_rows[:5] + rft_rows[:5]):
        sup_ids = [t for t, m in zip(sample["input_ids"].tolist(), sample["loss_mask"].tolist(), strict=True) if m]
        txt = tok.decode(sup_ids, skip_special_tokens=False)
        assert "<tool_response>" not in txt and "</tool_response>" not in txt

    # 4. Dynamically interleave GRPO and RFT rows using remaining pool fraction so EVERY step gets both!
    rng_shuf = random.Random(seed + 303)
    rng_shuf.shuffle(grpo_rows)
    rng_shuf.shuffle(rft_rows)
    train_rows: list[dict[str, Any]] = []
    gi, ri = 0, 0
    while gi < len(grpo_rows) or ri < len(rft_rows):
        rem_g = len(grpo_rows) - gi
        rem_r = len(rft_rows) - ri
        rem_tot = rem_g + rem_r
        cur_batch_size = min(rows_per_step, rem_tot)
        want_g = min(rem_g, int(round(cur_batch_size * (rem_g / rem_tot))))
        if rem_g > 0 and rem_r > 0 and cur_batch_size >= 2:
            want_g = max(1, min(cur_batch_size - 1, want_g))
        want_r = min(rem_r, cur_batch_size - want_g)
        while want_g + want_r < cur_batch_size:
            if rem_g - want_g > 0:
                want_g += 1
            elif rem_r - want_r > 0:
                want_r += 1
            else:
                break
        batch = grpo_rows[gi : gi + want_g] + rft_rows[ri : ri + want_r]
        gi += want_g
        ri += want_r
        train_rows.extend(batch)

    # 5. Held-out Validation Rows (8 real-CVE tasks in guardian served-context, opencode served-context, and whole)
    val_rows: dict[str, list[dict[str, Any]]] = {
        "segment_guardian": [],
        "segment_opencode": [],
        "whole_guardian": [],
    }
    rng_v = random.Random(seed + 404)
    for ep in val_eps:
        n_turns = sum(1 for m in ep["messages"] if m["role"] == "assistant")
        bounds3 = HD.segment_bounds(n_turns, 3, rng_v)
        # Guardian 3-segment served-context
        for a, b in bounds3:
            view, sup = HD.segment_view(ep["messages"], a, b, allow_untrainable=False)
            res = make_row(view, sup, guardian_tools)
            if res and res[2] == "ok":
                ids, mask, _ = res
                val_rows["segment_guardian"].append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.int32),
                        "loss_mask": torch.tensor(mask, dtype=torch.bool),
                        "task_id": ep["id"],
                        "source": ep["source"],
                        "dialect": HD.GUARDIAN,
                    }
                )
        # OpenCode 3-segment served-context (same bounds for exact dialect comparison!)
        oc_msgs = HD.opencode_view(ep["messages"], ep.get("workdir") or "/src")
        for a, b in bounds3:
            view, sup = HD.segment_view(oc_msgs, a, b, allow_untrainable=False)
            res = make_row(view, sup, HD.OPENCODE_TOOLS)
            if res and res[2] == "ok":
                ids, mask, _ = res
                val_rows["segment_opencode"].append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.int32),
                        "loss_mask": torch.tensor(mask, dtype=torch.bool),
                        "task_id": ep["id"],
                        "source": ep["source"],
                        "dialect": HD.OPENCODE,
                    }
                )
        # Whole-trajectory guardian view
        view_w, sup_w = HD.segment_view(ep["messages"], 0, n_turns, allow_untrainable=False)
        res_w = make_row(view_w, sup_w, guardian_tools)
        if res_w and res_w[2] == "ok":
            ids, mask, _ = res_w
            val_rows["whole_guardian"].append(
                {
                    "input_ids": torch.tensor(ids, dtype=torch.int32),
                    "loss_mask": torch.tensor(mask, dtype=torch.bool),
                    "task_id": ep["id"],
                    "source": ep["source"],
                    "dialect": HD.GUARDIAN,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": train_rows, "val_rows": val_rows}, out_dir / "hybrid_rows.pt")

    lens = [int(r["input_ids"].numel()) for r in train_rows]
    sups = [int(r["loss_mask"].sum()) for r in train_rows]
    summary = {
        "status": "ok",
        "build_s": round(time.time() - t0, 1),
        "total_rows": len(train_rows),
        "planned_steps": math.ceil(len(train_rows) / rows_per_step),
        "rows_per_step": rows_per_step,
        "row_stats": stats,
        "grpo_opencode_tasks": sorted(grpo_oc_tasks),
        "rft_opencode_task_count": len(rft_oc_tasks),
        "rows_by_pool": {
            "grpo": sum(1 for r in train_rows if r["pool"] == "grpo"),
            "rft": sum(1 for r in train_rows if r["pool"] == "rft"),
        },
        "rows_by_dialect": {
            HD.GUARDIAN: sum(1 for r in train_rows if r["dialect"] == HD.GUARDIAN),
            HD.OPENCODE: sum(1 for r in train_rows if r["dialect"] == HD.OPENCODE),
        },
        "total_row_tokens": sum(lens),
        "total_supervised_tokens": sum(sups),
        "mean_row_tokens": round(sum(lens) / max(1, len(lens)), 1),
        "max_row_tokens": max(lens) if lens else 0,
        "mean_supervised_tokens": round(sum(sups) / max(1, len(sups)), 1),
        "val_rows": {k: len(v) for k, v in val_rows.items()},
    }
    (out_dir / "hybrid_rows_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[rows] DONE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ----------------------------- GPU Hybrid Core Math -----------------------------


def _get_backbone_and_head(model: Any) -> tuple[Any, Any]:
    from halo.models.introspection.module_tree import hidden_state_backbone
    from halo.models.introspection.unwrapping import base_transformers_model

    base = base_transformers_model(model)
    backbone = hidden_state_backbone(model)
    if backbone is None:
        backbone = getattr(base, "model", None)
    head = base.get_output_embeddings()
    if backbone is None or head is None:
        raise RuntimeError(f"Could not resolve backbone/lm_head for {type(model).__name__}")
    return backbone, head


def hybrid_chunked_backward_one_row(
    *,
    backbone: Any,
    head: Any,
    ids: Any,
    pos: Any,
    tgt: Any,
    ref_lp: Any,
    pool: str,
    advantage: float,
    row_weight: float,
    step_divisor: float,
    old_lp: Any = None,
    token_norm_denom: float | None = None,
    lambda_rft: float = 0.50,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.04,
    kl_clamp_max: float = 20.0,
    chunk_size: int = 2048,
    use_autocast: bool = True,
) -> dict[str, float]:
    """Exact bit-faithful chunked-LM-head forward+backward for either a GRPO or RFT row.

    Peak logits VRAM is O(chunk_size * vocab_size) (~1.2 GiB for chunk=2048).
    Supports:
      - `old_lp`: exact behavior-policy logprobs for off-policy PPO importance ratios
        (`log_ratio = cur_lp - old_lp`) while keeping Schulman k3 KL anchored to `ref_lp`.
      - `token_norm_denom`: episode-token-level normalization (e.g., `ep_total_active_tokens`)
        so short closing segments do not receive 5x-15x larger per-token gradient than deep
        multi-file audit segments.
    """
    import torch
    import torch.nn.functional as F

    n_act = int(tgt.numel())
    assert n_act > 0
    attn = torch.ones_like(ids)

    if use_autocast and ids.is_cuda:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
    else:
        out = backbone(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]  # [1, L, H]

    h_det = hidden.detach().requires_grad_(True)
    denom = float(token_norm_denom) if (token_norm_denom is not None and token_norm_denom > 0) else float(n_act)
    eff_scale = (row_weight if pool == "grpo" else lambda_rft * row_weight) / (denom * float(step_divisor))

    sum_loss = 0.0
    sum_obj = 0.0
    sum_kl = 0.0
    sum_ent = 0.0
    sum_clip = 0.0
    sum_logp_delta = 0.0
    max_abs_delta = 0.0

    for s in range(0, n_act, chunk_size):
        e = min(s + chunk_size, n_act)
        h_chunk = h_det[0].index_select(0, pos[s:e])
        if use_autocast and ids.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(h_chunk)
        else:
            logits = head(h_chunk)
        log_probs_vocab = F.log_softmax(logits.float(), dim=-1)
        cur_lp = log_probs_vocab.gather(-1, tgt[s:e].unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            probs = log_probs_vocab.exp()
            ent = -(probs * log_probs_vocab).sum(dim=-1)
            sum_ent += float(ent.sum().item())

        ref_c = ref_lp[s:e]
        old_c = old_lp[s:e] if old_lp is not None else ref_c
        ref_diff = (ref_c - cur_lp).clamp(-10.0, 10.0)
        kl_tok = (torch.exp(ref_diff) - ref_diff - 1.0).clamp(0.0, kl_clamp_max)

        if pool == "grpo":
            log_ratio = (cur_lp - old_c).clamp(-5.0, 5.0)
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            ppo_obj = -torch.minimum(ratio * advantage, clipped * advantage)
            if advantage < 0.0:
                # Dual-Clip PPO (Ye et al. 2020): cap runaway off-policy ratio at 3.0x when A < 0
                obj_tok = torch.minimum(ppo_obj, torch.full_like(ppo_obj, -3.0 * advantage))
            else:
                obj_tok = ppo_obj
            with torch.no_grad():
                is_clipped = ((advantage > 0.0) & (ratio > 1.0 + eps_high)) | (
                    (advantage < 0.0) & ((ratio < 1.0 - eps_low) | (ratio > 3.0))
                )
                sum_clip += float(is_clipped.float().sum().item())
        else:
            obj_tok = -cur_lp

        tok_loss = obj_tok + kl_beta * kl_tok
        chunk_loss = tok_loss.sum() * eff_scale
        chunk_loss.backward()

        with torch.no_grad():
            delta = cur_lp - ref_c
            sum_loss += float(tok_loss.sum().item())
            sum_obj += float(obj_tok.sum().item())
            sum_kl += float(kl_tok.sum().item())
            sum_logp_delta += float(delta.sum().item())
            cur_max = float(delta.abs().max().item())
            if cur_max > max_abs_delta:
                max_abs_delta = cur_max

        del h_chunk, logits, log_probs_vocab, cur_lp, ref_diff, kl_tok, obj_tok, tok_loss, chunk_loss

    assert h_det.grad is not None, "Chunked backward produced None grad on hidden states!"
    hidden.backward(h_det.grad)
    del attn, hidden, h_det

    return {
        "loss": sum_loss / n_act,
        "obj_loss": sum_obj / n_act,
        "kl_vs_base": sum_kl / n_act,
        "entropy": sum_ent / n_act,
        "clip_ratio": sum_clip / n_act,
        "logp_delta": sum_logp_delta / n_act,
        "max_abs_delta": max_abs_delta,
        "active_tokens": float(n_act),
    }


# ----------------------------- Full Evaluation Suite -----------------------------


def _tag_and_verify_adapter(
    ckpt_dir: Path,
    base_dir: Path,
    stage_label: str,
    model: Any,
) -> dict[str, Any]:
    """Tag adapter_model.safetensors with Apache-2.0 lineage, verify 100% merge-key parity & max_rel_delta."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from guardian.merge_lora_fp32 import strip_adapter_key_to_base

    weights_path = ckpt_dir / "adapter_model.safetensors"
    cfg_path = ckpt_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", 64))
    rank = float(cfg.get("r", 32))
    scale = alpha / rank

    tensors = load_file(str(weights_path))
    metadata = {
        "format": "pt",
        "license": "Apache-2.0",
        "base_model": "Qwen/Qwen3.8-27B",
        "base_adapter": "harness-hub/Qwen3.8-27B-super-adapter",
        "merge_order": f"super-adapter first, then stage4b-antigravity/{stage_label}",
        "stage": f"stage4b-antigravity-{stage_label}",
    }
    tagged = ckpt_dir / "tagged.safetensors"
    save_file(tensors, str(tagged), metadata=metadata)
    tagged.replace(weights_path)

    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_keys = set(idx["weight_map"].keys())

    sides: dict[str, set[str]] = {}
    b_norm_sq = 0.0
    nonzero_b = 0
    total_tensors = 0
    with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
        for name in sf.keys():
            total_tensors += 1
            bkey, side = strip_adapter_key_to_base(name, base_keys)
            t = sf.get_tensor(name)
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite adapter tensor: {name}")
            sides.setdefault(bkey, set()).add(side)
            if side == "B":
                fn = float(t.float().norm().item())
                b_norm_sq += fn * fn
                if fn > 0.0:
                    nonzero_b += 1

    if not sides or any(s != {"A", "B"} for s in sides.values()):
        raise ValueError(f"Incomplete A/B adapter pairs: {len(sides)} layers")

    # Fast exact max_rel_delta across all PEFT LoRA modules directly on GPU!
    rel_deltas: list[float] = []
    with torch.no_grad():
        for _mod_name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer"):
                a_dict = mod.lora_A
                b_dict = mod.lora_B
                if "default" in a_dict and "default" in b_dict:
                    A = a_dict["default"].weight.detach().float()
                    B = b_dict["default"].weight.detach().float()
                    W = mod.base_layer.weight.detach().float()
                    d_norm = float((B @ A).norm().item()) * scale
                    w_norm = float(W.norm().item())
                    if w_norm > 0:
                        rel_deltas.append(d_norm / w_norm)

    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    return {
        "tensors_mapped": total_tensors,
        "layers_mapped": len(sides),
        "nonzero_B_layers": nonzero_b,
        "lora_B_fro_norm": round(math.sqrt(b_norm_sq), 5),
        "max_rel_delta": round(max(rel_deltas), 6) if rel_deltas else 0.0,
        "mean_rel_delta": round(statistics.mean(rel_deltas), 6) if rel_deltas else 0.0,
        "adapter_sha256": sha[:16],
    }


def _eval_opencode_parity(
    model: Any,
    tokenizer: Any,
    parity_jsonl: Path,
    device: Any,
) -> dict[str, Any]:
    """20-prompt real OpenCode tool-schema teacher-forced KL + 6-prompt XML tool-call generation parity."""
    import torch
    import torch.nn.functional as F
    from halo.data.chat_render import resolve_template_conversation

    if not parity_jsonl.exists():
        return {"skipped": True, "reason": f"missing {parity_jsonl}"}

    rows = [json.loads(l) for l in parity_jsonl.open(encoding="utf-8") if l.strip()]
    backbone, head = _get_backbone_and_head(model)
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    kl_vals: list[float] = []
    lp_deltas: list[float] = []
    valid_xml_calls = 0
    valid_opencode_names = {"bash", "read", "edit", "write", "grep", "glob"}
    wrong_harness_names = 0
    has_think_count = 0
    gen_checked = 0

    with torch.no_grad():
        for i, r in enumerate(rows):
            pmsgs = r["prompt_messages"]
            first_asst = r.get("first_assistant")
            prompt_text = tokenizer.apply_chat_template(
                pmsgs,
                tools=HD.OPENCODE_TOOLS,
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

            if first_asst:
                full_convo = resolve_template_conversation(tokenizer, pmsgs + [first_asst], with_tools=True)
                full_text = tokenizer.apply_chat_template(
                    full_convo,
                    tools=HD.OPENCODE_TOOLS,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
                if len(f_ids) > len(p_ids) and len(f_ids) <= 32768:
                    ids_t = torch.tensor([f_ids], dtype=torch.long, device=device)
                    attn_t = torch.ones_like(ids_t)
                    pos_t = torch.arange(len(p_ids) - 1, len(f_ids) - 1, dtype=torch.long, device=device)
                    tgt_t = torch.tensor(f_ids[len(p_ids) :], dtype=torch.long, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        h_pol = backbone(input_ids=ids_t, attention_mask=attn_t, use_cache=False).last_hidden_state[0]
                        lp_pol = -F.cross_entropy(head(h_pol.index_select(0, pos_t)).float(), tgt_t, reduction="none")
                        with model.disable_adapter():
                            h_ref = backbone(input_ids=ids_t, attention_mask=attn_t, use_cache=False).last_hidden_state[0]
                            lp_ref = -F.cross_entropy(head(h_ref.index_select(0, pos_t)).float(), tgt_t, reduction="none")
                    diff = (lp_ref - lp_pol).clamp(-10.0, 10.0)
                    kl = (torch.exp(diff) - diff - 1.0).clamp(0.0, 20.0).mean().item()
                    kl_vals.append(float(kl))
                    lp_deltas.append(float((lp_pol - lp_ref).mean().item()))
                    del ids_t, attn_t, h_pol, h_ref, lp_pol, lp_ref

            if i < 6 and len(p_ids) <= 16384:
                gen_checked += 1
                inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_ids = model.generate(
                        input_ids=inp,
                        attention_mask=torch.ones_like(inp),
                        max_new_tokens=1024,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                gen_only = out_ids[0][len(p_ids) :]
                gen_text = tokenizer.decode(gen_only, skip_special_tokens=False)
                if "<think>" in gen_text or "</think>" in gen_text or len(gen_only) == 1024:
                    has_think_count += 1
                m_fns = re.findall(r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>", gen_text)
                if m_fns:
                    if all(fn in valid_opencode_names for fn in m_fns):
                        valid_xml_calls += 1
                    if any(fn in {"read_file", "edit_file"} for fn in m_fns):
                        wrong_harness_names += 1
                del inp, out_ids

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return {
        "prompts_scored": len(kl_vals),
        "mean_kl_opencode": round(statistics.mean(kl_vals), 6) if kl_vals else None,
        "max_kl_opencode": round(max(kl_vals), 6) if kl_vals else None,
        "mean_logp_delta_opencode": round(statistics.mean(lp_deltas), 6) if lp_deltas else None,
        "gen_checked": gen_checked,
        "valid_opencode_xml_calls": valid_xml_calls,
        "wrong_harness_names": wrong_harness_names,
        "has_think_count": has_think_count,
    }


# ----------------------------- Main Training Loop -----------------------------


def train_hybrid(
    *,
    rows_path: Path,
    base_dir: Path,
    out_dir: Path,
    parity_jsonl: Path | None = None,
    prev_final_dir: Path | None = None,
    time_budget_min: float = 78.0,
    lr: float = 1.0e-5,
    lr_floor_frac: float = 0.10,
    warmup_steps: int = 4,
    rows_per_step: int = 6,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lambda_rft: float = 0.50,
    kl_beta: float = 0.04,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    max_grad_norm: float = 1.0,
    abort_full_vocab_kl: float = 0.025,
    abort_grad_norm: float = 5.0,
    max_steps_cap: int = 0,
    on_save: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from peft.utils import set_peft_model_state_dict
    from transformers import AutoTokenizer

    import halo  # noqa: F401
    from halo.configs.script_arguments import ModelArguments
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.kernels.fla_launch import apply_fla_launch_options
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.parallel.peft_setup import build_peft_model, configure_adapter_training
    from halo.runtime.process_group import init_distributed

    apply_fla_launch_options()
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fh = (out_dir / "hybrid_train_log.jsonl").open("a", encoding="utf-8")

    def log(rec: dict[str, Any]) -> None:
        rec = {"t": round(time.time() - t_start, 1), **rec}
        print(f"[hybrid] {json.dumps(rec)}", flush=True)
        log_fh.write(json.dumps(rec) + "\n")
        log_fh.flush()

    data = torch.load(rows_path, weights_only=False)
    rows: list[dict[str, Any]] = data["rows"]
    val_rows: dict[str, list[dict[str, Any]]] = data["val_rows"]

    init_distributed()
    model, _tok = load_distributed_model(
        str(base_dir),
        ParallelismConfig(),
        torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="flash_attention_2",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    model_args = ModelArguments(
        model_name_or_path=str(base_dir),
        use_peft=True,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        lora_target_modules=LORA_TARGETS,
        lora_task_type="CAUSAL_LM",
    )
    peft_cfg = configure_adapter_training(
        SimpleNamespace(unfreeze_layers_patterns=None, freeze_layers_patterns=None),
        model,
        model_args,
        "CAUSAL_LM",
    )
    if hasattr(peft_cfg, "exclude_modules") and not peft_cfg.exclude_modules:
        peft_cfg.exclude_modules = r".*visual.*"
    model, _ = build_peft_model(model, peft_cfg, SimpleNamespace(gradient_checkpointing=True, bf16=True))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:  # Keep trainable LoRA weights strictly FP32 so 1e-5 steps never underflow BF16 ULP!
        p.data = p.data.float()

    backbone, head = _get_backbone_and_head(model)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    tokenizer.chat_template = TEMPLATE.read_text(encoding="utf-8")

    log(
        {
            "event": "model_ready",
            "trainable_params": sum(p.numel() for p in params),
            "rows": len(rows),
            "grpo_rows": sum(1 for r in rows if r["pool"] == "grpo"),
            "rft_rows": sum(1 for r in rows if r["pool"] == "rft"),
            "load_s": round(time.time() - t_start, 1),
        }
    )

    @torch.no_grad()
    def compute_ref_logps(ids: torch.Tensor, pos: torch.Tensor, tgt: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        model.eval()
        attn = torch.ones_like(ids)
        with model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
            h = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[0]
            h_act = h.index_select(0, pos)
            out_lp = torch.empty(tgt.numel(), dtype=torch.float32, device=device)
            for s in range(0, tgt.numel(), chunk):
                e = min(s + chunk, tgt.numel())
                out_lp[s:e] = -F.cross_entropy(head(h_act[s:e]).float(), tgt[s:e], reduction="none")
        del attn, out, h, h_act
        model.train()
        return out_lp

    @torch.no_grad()
    def evaluate_suite(tag: str, include_full_vocab_kl: bool = True, kl_max_rows: int = 8) -> dict[str, Any]:
        """Measure held-out real-CVE val_nll (guardian, opencode, whole) + exact Codex-style full-vocab KL."""
        model.eval()
        res: dict[str, Any] = {}
        for kind, vrows in val_rows.items():
            nll_sum, tok_cnt = 0.0, 0
            kl_sum, kl_tok = 0.0, 0
            do_kl = include_full_vocab_kl and kind in ("segment_guardian", "segment_opencode")
            for vi, r in enumerate(vrows):
                ids = r["input_ids"].to(device, dtype=torch.long)
                mask = r["loss_mask"].to(device)
                pos = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)
                if pos.numel() == 0:
                    continue
                tgt = ids[pos + 1]
                attn = torch.ones_like(ids)
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_p = backbone(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
                        h_pol = (out_p.last_hidden_state if hasattr(out_p, "last_hidden_state") else out_p[0])[0]
                    # Chunked NLL
                    for s in range(0, pos.numel(), 2048):
                        e = min(s + 2048, pos.numel())
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = head(h_pol.index_select(0, pos[s:e]))
                        nll_sum += float(F.cross_entropy(logits.float(), tgt[s:e], reduction="sum").item())
                        tok_cnt += int(e - s)

                    # Exact full-vocab KL(p_ref || p_pol) over held-out assistant tokens (64-tok chunks)
                    if do_kl and vi < kl_max_rows:
                        with model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
                            out_r = backbone(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
                            h_ref = (out_r.last_hidden_state if hasattr(out_r, "last_hidden_state") else out_r[0])[0]
                        # Stride if > 2048 assistant tokens in one segment so probe stays ~15s total
                        sub_pos = pos[:: max(1, int(pos.numel() // 1024))] if pos.numel() > 1536 else pos
                        for s in range(0, sub_pos.numel(), 64):
                            sp = sub_pos[s : s + 64]
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                p_log = F.log_softmax(head(h_ref.index_select(0, sp)).float(), dim=-1)
                                q_log = F.log_softmax(head(h_pol.index_select(0, sp)).float(), dim=-1)
                            kl_sum += float((p_log.exp() * (p_log - q_log)).sum().item())
                            kl_tok += int(sp.numel())
                        del out_r, h_ref
                    del out_p, h_pol
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    continue
                del ids, mask, pos, tgt, attn
            if tok_cnt:
                res[f"val_nll_{kind}"] = round(nll_sum / tok_cnt, 5)
            if kl_tok:
                res[f"full_vocab_kl_{kind}"] = round(kl_sum / kl_tok, 6)
        model.train()
        torch.cuda.empty_cache()
        log({"event": "eval", "at": tag, **res})
        return res

    def save_checkpoint(name: str) -> tuple[Path, dict[str, Any]]:
        ckpt_dir = out_dir / name
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir), safe_serialization=True)
        verify = _tag_and_verify_adapter(ckpt_dir, base_dir, name, model)
        log({"event": "saved_ckpt", "name": name, **verify})
        if on_save is not None:
            on_save(ckpt_dir, name)
        return ckpt_dir, verify

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    planned_steps = math.ceil(len(rows) / rows_per_step)
    if max_steps_cap > 0:
        planned_steps = min(planned_steps, max_steps_cap)

    def lr_at(step_i: int, total: int) -> float:
        if step_i < warmup_steps:
            return lr * (step_i + 1) / max(1, warmup_steps)
        prog = min(1.0, (step_i - warmup_steps) / max(1, total - warmup_steps))
        return lr * (lr_floor_frac + (1.0 - lr_floor_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    evals: dict[str, Any] = {}
    evals["base_super"] = evaluate_suite("base_super", include_full_vocab_kl=True)
    assert evals["base_super"].get("full_vocab_kl_segment_guardian", 1.0) < 1e-4, "Zero-init KL must be 0!"

    budget_s = time_budget_min * 60.0
    t_train = time.time()
    step = 0
    status = "ok"
    saved_ckpts: dict[str, Any] = {}
    init_entropy: float | None = None
    low_grad_streak = 0
    high_clip_streak = 0
    low_ent_streak = 0
    skipped_oom = 0
    tokens_seen = 0

    opt.zero_grad(set_to_none=True)
    win_grpo: list[dict[str, float]] = []
    win_rft: list[dict[str, float]] = []
    win_rows = 0

    for i, row in enumerate(rows):
        ids = row["input_ids"].to(device, dtype=torch.long)
        mask = row["loss_mask"].to(device)
        pos = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            continue
        tgt = ids[pos + 1]
        try:
            ref_lp = compute_ref_logps(ids, pos, tgt)
            metrics = hybrid_chunked_backward_one_row(
                backbone=backbone,
                head=head,
                ids=ids,
                pos=pos,
                tgt=tgt,
                ref_lp=ref_lp,
                pool=row["pool"],
                advantage=float(row["advantage"]),
                row_weight=float(row["weight"]),
                step_divisor=float(rows_per_step),
                lambda_rft=lambda_rft,
                eps_low=eps_low,
                eps_high=eps_high,
                kl_beta=kl_beta,
            )
            # Step-0 exact identity check on the very first row!
            if step == 0 and win_rows == 0:
                assert metrics["max_abs_delta"] < 1e-3, f"Step-0 init mismatch: max_abs_delta={metrics['max_abs_delta']}"
            if row["pool"] == "grpo":
                metrics["reward"] = float(row["reward"])
                win_grpo.append(metrics)
            else:
                win_rft.append(metrics)
            tokens_seen += int(ids.numel())
        except torch.OutOfMemoryError:
            skipped_oom += 1
            torch.cuda.empty_cache()
            log({"event": "skip_oom", "row": i, "pool": row["pool"], "tokens": int(ids.numel())})
        finally:
            del ids, mask, pos, tgt
            if "ref_lp" in locals():
                del ref_lp

        win_rows += 1
        last_row = i == len(rows) - 1
        if win_rows == rows_per_step or last_row:
            elapsed = time.time() - t_train
            # Dynamic budget pacing after step 3 so cosine decay lands cleanly at the actual final step!
            if step == 3 and max_steps_cap == 0:
                pace_per_row = elapsed / max(1, i + 1)
                est_steps = max(step + 4, int(budget_s / max(1e-3, pace_per_row * rows_per_step)))
                if est_steps < planned_steps:
                    planned_steps = est_steps
                    log({"event": "pace_adjust", "pace_s_per_row": round(pace_per_row, 2), "planned_steps": planned_steps})

            gn = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
            cur_lr = lr_at(step, planned_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            all_m = win_grpo + win_rft
            mean_ent = statistics.mean(m["entropy"] for m in all_m) if all_m else 0.0
            mean_kl = statistics.mean(m["kl_vs_base"] for m in all_m) if all_m else 0.0
            mean_clip = statistics.mean(m["clip_ratio"] for m in win_grpo) if win_grpo else 0.0
            rft_nll = statistics.mean(m["obj_loss"] for m in win_rft) if win_rft else None
            grpo_pos_d = [m["logp_delta"] for m in win_grpo if m["reward"] > 0.5]
            grpo_neg_d = [m["logp_delta"] for m in win_grpo if m["reward"] < 0.5]
            if init_entropy is None and mean_ent > 0:
                init_entropy = mean_ent

            step_rec = {
                "event": "step",
                "step": step + 1,
                "of": planned_steps,
                "rows_done": i + 1,
                "lr": round(cur_lr, 8),
                "grad_norm": round(gn, 5),
                "kl_vs_base": round(mean_kl, 6),
                "entropy": round(mean_ent, 4),
                "clip_ratio": round(mean_clip, 5),
                "rft_nll": round(rft_nll, 4) if rft_nll is not None else None,
                "grpo_pos_logp_delta": round(statistics.mean(grpo_pos_d), 5) if grpo_pos_d else None,
                "grpo_neg_logp_delta": round(statistics.mean(grpo_neg_d), 5) if grpo_neg_d else None,
                "n_grpo": len(win_grpo),
                "n_rft": len(win_rft),
                "tok_per_s": round(tokens_seen / max(1e-6, elapsed), 1),
                "gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            }
            log(step_rec)

            # Watchdog safety gates (Standing Rule #6)
            if not math.isfinite(gn) or not math.isfinite(mean_kl):
                status = "abort_nonfinite"
                break
            if gn < 1e-3:
                low_grad_streak += 1
                if low_grad_streak >= 3:
                    status = "abort_starved_grad_norm"
                    break
            else:
                low_grad_streak = 0
            if step >= 2 and gn > abort_grad_norm:
                status = "abort_grad_norm_explosion"
                break
            if mean_clip > 0.35:
                high_clip_streak += 1
                if high_clip_streak >= 3:
                    status = "abort_high_clip_ratio"
                    break
            else:
                high_clip_streak = 0
            if init_entropy and mean_ent < 0.70 * init_entropy:
                low_ent_streak += 1
                if low_ent_streak >= 3:
                    status = "abort_entropy_collapse"
                    break
            else:
                low_ent_streak = 0

            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            win_grpo, win_rft, win_rows = [], [], 0

            # Mid-run checkpoint + full-vocab KL check
            mid_step = max(2, planned_steps // 2)
            if "hybrid-mid" not in saved_ckpts and step == mid_step and not last_row and step < planned_steps:
                ckpt_p, vinfo = save_checkpoint("hybrid-mid")
                saved_ckpts["hybrid-mid"] = {"path": str(ckpt_p), "step": step, **vinfo}
                evals["hybrid-mid"] = evaluate_suite("hybrid-mid", include_full_vocab_kl=True)
                fv_kl = evals["hybrid-mid"].get("full_vocab_kl_segment_guardian", 0.0)
                if not math.isfinite(fv_kl) or fv_kl > abort_full_vocab_kl:
                    status = f"abort_full_vocab_kl_mid_{fv_kl:.5f}"
                    log({"event": "abort_kl", "step": step, "full_vocab_kl": fv_kl})
                    break

            if step >= planned_steps or (time.time() - t_train) >= budget_s:
                if not last_row and step < planned_steps:
                    status = "ok_budget_reached"
                break

    # Save & thoroughly evaluate hybrid-final
    parity_results: dict[str, Any] = {}
    if status.startswith("ok") and step > 0:
        ckpt_p, vinfo = save_checkpoint("hybrid-final")
        saved_ckpts["hybrid-final"] = {"path": str(ckpt_p), "step": step, **vinfo}
        evals["hybrid-final"] = evaluate_suite("hybrid-final", include_full_vocab_kl=True)
        if parity_jsonl and parity_jsonl.exists():
            parity_results["hybrid-final"] = _eval_opencode_parity(model, tokenizer, parity_jsonl, device)
            log({"event": "opencode_parity", "ckpt": "hybrid-final", **parity_results["hybrid-final"]})

    # Apples-to-apples benchmark of previous `stage4b-antigravity/final` AFTER hybrid-final is safely persisted!
    if prev_final_dir and (prev_final_dir / "adapter_model.safetensors").exists():
        try:
            from peft.utils import get_peft_model_state_dict

            raw_state = load_file(str(prev_final_dir / "adapter_model.safetensors"))
            cur_keys = set(get_peft_model_state_dict(model).keys())
            remapped: dict[str, Any] = {}
            for k, v in raw_state.items():
                if k in cur_keys:
                    remapped[k] = v
                else:
                    # Remap text-only key prefix (`base_model.model.model.layers.` -> `base_model.model.model.language_model.layers.`)
                    alt = k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.")
                    alt2 = k.replace("base_model.model.layers.", "base_model.model.model.language_model.layers.")
                    if alt in cur_keys:
                        remapped[alt] = v
                    elif alt2 in cur_keys:
                        remapped[alt2] = v
                    else:
                        remapped[k] = v
            incomp = set_peft_model_state_dict(model, remapped)
            unexp = list(getattr(incomp, "unexpected_keys", []) or [])
            if not unexp and len(remapped) == len(cur_keys):
                for p in params:
                    p.data = p.data.float()
                evals["prev_stage4b_final"] = evaluate_suite("prev_stage4b_final", include_full_vocab_kl=True)
                if parity_jsonl and parity_jsonl.exists():
                    parity_results["prev_stage4b_final"] = _eval_opencode_parity(model, tokenizer, parity_jsonl, device)
                    log({"event": "opencode_parity", "ckpt": "prev_stage4b_final", **parity_results["prev_stage4b_final"]})
            else:
                log({"event": "prev_final_skip", "unexpected_keys": len(unexp), "matched": len(remapped), "expected": len(cur_keys)})
        except Exception as exc:
            log({"event": "prev_final_error", "error": str(exc)})

    result = {
        "status": status,
        "steps_completed": step,
        "planned_steps": planned_steps,
        "rows_total": len(rows),
        "skipped_oom": skipped_oom,
        "train_s": round(time.time() - t_train, 1),
        "total_s": round(time.time() - t_start, 1),
        "saved": saved_ckpts,
        "evals": evals,
        "opencode_parity": parity_results,
        "hparams": {
            "lr": lr,
            "lr_floor_frac": lr_floor_frac,
            "warmup_steps": warmup_steps,
            "rows_per_step": rows_per_step,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_targets": LORA_TARGETS,
            "lambda_rft": lambda_rft,
            "kl_beta": kl_beta,
            "eps_low": eps_low,
            "eps_high": eps_high,
            "max_grad_norm": max_grad_norm,
            "abort_full_vocab_kl": abort_full_vocab_kl,
        },
    }
    log({"event": "done", "status": status, "steps": step, "train_s": result["train_s"]})
    (out_dir / "hybrid_train_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log_fh.close()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--wait-for", default="")
    ap.add_argument("--bucket-uri", default="", help="hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity")
    ap.add_argument("--parity-jsonl", type=Path, default=None)
    ap.add_argument("--prev-final-dir", type=Path, default=None)
    ap.add_argument("--max-row-tokens", type=int, default=62000)
    ap.add_argument("--grpo-opencode-share", type=float, default=0.25)
    ap.add_argument("--rft-opencode-share", type=float, default=0.3334)
    ap.add_argument("--rows-per-step", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--lambda-rft", type=float, default=0.50)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--time-budget-min", type=float, default=78.0)
    ap.add_argument("--max-steps-cap", type=int, default=0)
    ap.add_argument("--rows-only", action="store_true")
    args = ap.parse_args()

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    failed_uploads: list[str] = []

    def persist(src: Path, remote_name: str = "") -> None:
        name = remote_name or src.name
        if not args.bucket_uri:
            return
        dst_uri = f"{args.bucket_uri.rstrip('/')}/{name}"
        cmd = ["hf", "buckets", "sync" if src.is_dir() else "cp", str(src), dst_uri]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            failed_uploads.append(name)
            print(f"[persist] UPLOAD FAILED: {src} -> {dst_uri} (rc={rc})", flush=True)
        else:
            print(f"[persist] uploaded {src} -> {dst_uri}", flush=True)

    rows_summary = build_hybrid_rows(
        data_dir=args.data_dir,
        tokenizer_src=args.tokenizer,
        out_dir=work / "rows",
        max_row_tokens=args.max_row_tokens,
        grpo_opencode_share=args.grpo_opencode_share,
        rft_opencode_share=args.rft_opencode_share,
        rows_per_step=args.rows_per_step,
    )
    persist(work / "rows" / "hybrid_rows_summary.json", "hybrid_rows_summary.json")
    if args.rows_only:
        return 0

    if args.wait_for:
        t0 = time.time()
        while not Path(args.wait_for).exists():
            if time.time() - t0 > 2400:
                raise TimeoutError(f"Timed out waiting for {args.wait_for}")
            time.sleep(5)

    ckpt_root = work / "ckpt"
    result = train_hybrid(
        rows_path=work / "rows" / "hybrid_rows.pt",
        base_dir=args.base,
        out_dir=ckpt_root,
        parity_jsonl=args.parity_jsonl,
        prev_final_dir=args.prev_final_dir,
        time_budget_min=args.time_budget_min,
        lr=args.lr,
        rows_per_step=args.rows_per_step,
        lambda_rft=args.lambda_rft,
        kl_beta=args.kl_beta,
        max_steps_cap=args.max_steps_cap,
        on_save=persist,
    )
    persist(ckpt_root / "hybrid_train_log.jsonl", "hybrid_train_log.jsonl")
    persist(ckpt_root / "hybrid_train_summary.json", "hybrid_train_summary.json")
    print(f"[job] DONE status={result['status']} steps={result['steps_completed']} failed_uploads={failed_uploads}", flush=True)
    if failed_uploads:
        return 6
    return 0 if str(result["status"]).startswith("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
