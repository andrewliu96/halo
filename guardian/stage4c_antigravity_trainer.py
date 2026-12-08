#!/usr/bin/env python3
"""Stage 4C Big Risk (antigravity): Native-OpenCode + Guardian Hybrid GRPO+RFT Trainer with Weight-Space Souping.

Reusable cleanly for BOTH Big Risk Round 1 (fresh LoRA on base_super) and Round 2 (resumed LoRA on
base_super, preserving exact base_super KL anchor via disable_adapter() and single-LoRA weight souping).

Features:
  - Native `opencode@1.18.35` episode rendering using `OPENCODE_TOOLS_FULL` (without double-converting
    already-native opencode trajectories) + dialect-aligned `opencode_view` for cross-harness GRPO groups
    and 33% of Guardian RFT episodes.
  - Served-context segment rendering (`thinking=None` on prefix turns `< a`), auto-bump `k -> k+1` up to 4
    to avoid dropping long CVEs, exact char-offset masking stopping at `<|im_end|>`, and strict 0%
    `<tool_response>` leakage assertion on EVERY row.
  - Joint Hybrid GRPO + RFT per-step interleaving (`rows_per_step=6`), DAPO asymmetric clipping [0.80, 1.28],
    Schulman `k3` KL anchor directly to `base_super` (`disable_adapter()`) on BOTH GRPO and RFT rows.
  - Built-in `$0` Weight-Space Souping Sweep (`alpha in {0.35, 0.50, 0.65, 0.80, 1.00}`): scales `lora_B`
    directly (`W_base + alpha * DeltaW`), scores every alpha on held-out native-opencode & Guardian
    `val_nll` + exact full-vocab KL, selects Pareto-optimal `alpha*`, runs 20-prompt real OpenCode parity
    on both raw (`alpha=1.0`) and souped (`alpha*`), embeds Apache-2.0 lineage metadata, verifies 512/512
    merge keys, and uploads explicitly via `hf buckets sync`.
  - Apples-to-apples benchmark of `base_super` AND `stage4b-antigravity/hybrid-final` on the exact same
    12-task held-out suite + 20-prompt OpenCode parity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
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
from guardian import stage4b_antigravity_hybrid_trainer as HT  # noqa: E402
from guardian import stage4c_antigravity_data as D4C  # noqa: E402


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


def build_stage4c_rows(
    *,
    data_dir: Path,
    file_prefix: str,
    tokenizer_src: str,
    out_dir: Path,
    max_row_tokens: int = 62000,
    pure_guardian_grpo_oc_share: float = 0.25,
    guardian_rft_oc_share: float = 0.3334,
    rows_per_step: int = 6,
    group_packed_steps: bool = False,
    episode_token_norm: bool = False,
    allow_untrainable_neg: bool = True,
    epochs: int = 1,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Build served-context segments supporting BOTH native opencode and Guardian episodes cleanly.

    Stage 5B v2 enhancements (opt-in via flags, 100% backward compatible):
      - `group_packed_steps=True`: pack all segments of each complete task group into one atomic
        optimizer step so `sum(w * A) == 0` holds per step (critical at `lambda_rft=0.0`).
      - `episode_token_norm=True`: store `ep_total_active_tokens` and keep `weight = ep_weight`
        so every supervised token in an episode gets identical gradient weight (no 10x stop-turn bias).
      - `allow_untrainable_neg=False`: mask out truncated/malformed turns even on negative episodes.
      - Loads optional `{file_prefix}_val_contrast_episodes.jsonl` for held-out pass-vs-fail margin.
    """
    import torch
    from transformers import AutoTokenizer

    from halo.data.chat_render import resolve_template_conversation

    grpo_eps, meta_g = _load_jsonl_with_meta(data_dir / f"{file_prefix}_grpo_episodes.jsonl")
    rft_eps, meta_r = _load_jsonl_with_meta(data_dir / f"{file_prefix}_rft_episodes.jsonl")
    val_eps, _meta_v = _load_jsonl_with_meta(data_dir / f"{file_prefix}_val_episodes.jsonl")
    val_contrast_path = data_dir / f"{file_prefix}_val_contrast_episodes.jsonl"
    val_contrast_eps, _meta_vc = _load_jsonl_with_meta(val_contrast_path) if val_contrast_path.exists() else ([], {})

    guardian_tools = meta_g.get("tools") or meta_r.get("tools")
    opencode_tools = meta_g.get("opencode_tools") or meta_r.get("opencode_tools") or D4C.OPENCODE_TOOLS_FULL
    assert isinstance(guardian_tools, list) and len(guardian_tools) >= 3

    tok = AutoTokenizer.from_pretrained(tokenizer_src)
    tok.chat_template = TEMPLATE.read_text(encoding="utf-8")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    tr_open = tok("<tool_response>", add_special_tokens=False)["input_ids"]
    tr_close = tok("</tool_response>", add_special_tokens=False)["input_ids"]

    def _contains_subseq(seq: list[int], sub: list[int]) -> bool:
        if not sub or len(sub) > len(seq):
            return False
        m, first = len(sub), sub[0]
        for idx in range(len(seq) - m + 1):
            if seq[idx] == first and seq[idx : idx + m] == sub:
                return True
        return False

    def render_text(msgs: list[dict[str, Any]], tools: list[dict[str, Any]], add_gen: bool) -> str:
        conv = resolve_template_conversation(tok, [HT._template_message(m) for m in msgs], with_tools=True)
        return tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=add_gen)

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
        active_ids = [tok_id for tok_id, m_bit in zip(ids, mask, strict=True) if m_bit]
        assert not _contains_subseq(active_ids, tr_open), "CRITICAL MASK BUG: <tool_response> in mask!"
        assert not _contains_subseq(active_ids, tr_close), "CRITICAL MASK BUG: </tool_response> in mask!"
        return ids, mask, "ok"

    def resolve_messages_and_tools(ep: dict[str, Any], target_dialect: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        native_har = ep.get("harness") or HD.GUARDIAN
        if native_har == HD.OPENCODE:
            # Already genuine native opencode@1.18.35 — NEVER double-convert!
            return ep["messages"], opencode_tools
        if target_dialect == HD.OPENCODE:
            return HD.opencode_view(ep["messages"], ep.get("workdir") or "/src"), opencode_tools
        return ep["messages"], guardian_tools

    def render_episode_segments(
        ep: dict[str, Any],
        target_dialect: str,
        rng: random.Random,
        allow_untrainable: bool = False,
        force_k: int | None = None,
    ) -> list[dict[str, Any]]:
        msgs, tools = resolve_messages_and_tools(ep, target_dialect)
        n_turns = sum(1 for m in msgs if m["role"] == "assistant")
        k0 = force_k if force_k is not None else HD.choose_initial_k(msgs)
        for k in range(k0, 9):
            bounds = HD.segment_bounds(n_turns, k, rng)
            built: list[dict[str, Any]] = []
            hit_over_cap = False
            for a, b in bounds:
                view, sup = HD.segment_view(msgs, a, b, allow_untrainable=allow_untrainable)
                res = make_row(view, sup, tools)
                if res is None:
                    stats["dropped_no_span"] += 1
                    continue
                ids, mask, st = res
                if st == "over_cap":
                    hit_over_cap = True
                    break
                if st != "ok":
                    stats[f"dropped_{st}"] = stats.get(f"dropped_{st}", 0) + 1
                    continue
                built.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.int32),
                        "loss_mask": torch.tensor(mask, dtype=torch.bool),
                        "segment": (a, b),
                        "total_turns": n_turns,
                        "dialect": target_dialect,
                        "native_harness": ep.get("harness") or HD.GUARDIAN,
                        "policy_origin": ep.get("policy_origin") or "base_super",
                        "group_id": ep.get("group_id") or ep["id"],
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
                return built
        stats["dropped_over_cap"] += 1
        return []

    # Dialect selection for pure-Guardian groups/RFT (cross-harness GRPO groups already have group_dialect="opencode")
    pure_gd_grpo_items = [(e["id"], e["language"]) for e in grpo_eps if e.get("group_dialect") == HD.GUARDIAN]
    flip_grpo_tasks = (
        HT._select_opencode_ids(pure_gd_grpo_items, pure_guardian_grpo_oc_share, seed + 11)
        if pure_guardian_grpo_oc_share > 0.0
        else set()
    )
    gd_rft_items = [(e["id"], e["language"]) for e in rft_eps if (e.get("harness") or HD.GUARDIAN) == HD.GUARDIAN]
    flip_rft_tasks = (
        HT._select_opencode_ids(gd_rft_items, guardian_rft_oc_share, seed + 22)
        if guardian_rft_oc_share > 0.0
        else set()
    )

    rng_g = random.Random(seed + 101)
    rng_r = random.Random(seed + 202)
    t0 = time.time()

    grpo_rows: list[dict[str, Any]] = []
    grpo_eps_built_by_group: dict[str, list[list[dict[str, Any]]]] = {}
    for idx, ep in enumerate(grpo_eps):
        gd = ep.get("group_dialect") or HD.GUARDIAN
        dialect = HD.OPENCODE if (gd == HD.OPENCODE or ep["id"] in flip_grpo_tasks) else HD.GUARDIAN
        allow_untr = allow_untrainable_neg and (float(ep["advantage"]) < 0.0)
        segs = render_episode_segments(ep, dialect, rng_g, allow_untrainable=allow_untr)
        if not segs:
            continue
        ep_act_toks = sum(int(s["loss_mask"][1:].sum().item()) for s in segs)
        if ep_act_toks <= 0:
            continue
        ep_w = float(ep.get("weight", 1.0))
        for s in segs:
            s["ep_total_active_tokens"] = ep_act_toks
            s["weight"] = ep_w if episode_token_norm else (ep_w / len(segs))
            grpo_rows.append(s)
        gid = str(ep.get("group_id") or ep["id"])
        grpo_eps_built_by_group.setdefault(gid, []).append(segs)
        if (idx + 1) % 30 == 0:
            print(f"[rows] GRPO {idx + 1}/{len(grpo_eps)} eps -> {len(grpo_rows)} segs ({time.time() - t0:.0f}s)", flush=True)

    if grpo_rows and not group_packed_steps:
        g_scale = len(grpo_rows) / sum(r["weight"] for r in grpo_rows)
        for r in grpo_rows:
            r["weight"] *= g_scale
    stats["grpo_rows"] = len(grpo_rows)

    rft_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(rft_eps):
        har = ep.get("harness") or HD.GUARDIAN
        dialect = HD.OPENCODE if (har == HD.OPENCODE or ep["id"] in flip_rft_tasks) else HD.GUARDIAN
        segs = render_episode_segments(ep, dialect, rng_r, allow_untrainable=False)
        if not segs:
            continue
        ep_act_toks = sum(int(s["loss_mask"][1:].sum().item()) for s in segs)
        if ep_act_toks <= 0:
            continue
        ep_w = float(ep["weight"])
        for s in segs:
            s["ep_total_active_tokens"] = ep_act_toks
            s["weight"] = ep_w if episode_token_norm else (ep_w / len(segs))
            rft_rows.append(s)
        if (idx + 1) % 30 == 0:
            print(f"[rows] RFT {idx + 1}/{len(rft_eps)} eps -> {len(rft_rows)} segs ({time.time() - t0:.0f}s)", flush=True)

    if rft_rows and not group_packed_steps:
        r_scale = len(rft_rows) / sum(r["weight"] for r in rft_rows)
        for r in rft_rows:
            r["weight"] *= r_scale
    stats["rft_rows"] = len(rft_rows)

    # Standing Rule #6 decoded text verification
    for sample in (grpo_rows[:6] + rft_rows[:6]):
        sup_ids = [t for t, m in zip(sample["input_ids"].tolist(), sample["loss_mask"].tolist(), strict=True) if m]
        txt = tok.decode(sup_ids, skip_special_tokens=False)
        assert "<tool_response>" not in txt and "</tool_response>" not in txt

    train_rows: list[dict[str, Any]] = []
    planned_steps_built = 0
    if group_packed_steps:
        assert not rft_rows, "group_packed_steps expects 0 RFT rows (pure contrastive GRPO)"
        # Re-verify every built group has >=1 built pos AND >=1 built neg, recompute exact zero-sum advantages
        clean_groups: list[tuple[str, list[dict[str, Any]]]] = []
        dropped_unbalanced = 0
        for gid, ep_seg_lists in sorted(grpo_eps_built_by_group.items()):
            pos_eps = [sl for sl in ep_seg_lists if sl[0]["reward"] > 0.5]
            neg_eps = [sl for sl in ep_seg_lists if sl[0]["reward"] < 0.5]
            if not pos_eps or not neg_eps:
                dropped_unbalanced += 1
                continue
            w_g = float(ep_seg_lists[0][0]["weight"])
            pos_adv = 1.0 / float(len(pos_eps))
            neg_adv = -1.0 / float(len(neg_eps))
            g_rows: list[dict[str, Any]] = []
            for sl in pos_eps:
                for s in sl:
                    s["advantage"] = pos_adv
                    s["weight"] = w_g if episode_token_norm else (w_g / len(sl))
                    g_rows.append(s)
            for sl in neg_eps:
                for s in sl:
                    s["advantage"] = neg_adv
                    s["weight"] = w_g if episode_token_norm else (w_g / len(sl))
                    g_rows.append(s)
            # Mathematical zero-sum verification on exact built token weights
            adv_sum = sum(
                (r["weight"] * (int(r["loss_mask"][1:].sum().item()) / float(r["ep_total_active_tokens"])) * r["advantage"])
                if episode_token_norm
                else (r["weight"] * r["advantage"])
                for r in g_rows
            )
            assert abs(adv_sum) < 1e-6, f"Group {gid} failed zero-sum after build: {adv_sum}"
            clean_groups.append((gid, g_rows))
        stats["dropped_unbalanced_groups"] = dropped_unbalanced
        stats["clean_packed_groups"] = len(clean_groups)

        step_idx = 0
        for ep_i in range(max(1, int(epochs))):
            rng_ep = random.Random(seed + 303 + ep_i * 97)
            order = list(clean_groups)
            rng_ep.shuffle(order)
            for gid, g_rows in order:
                for r in g_rows:
                    row_copy = dict(r)
                    row_copy["step_group_idx"] = step_idx
                    row_copy["epoch"] = ep_i + 1
                    train_rows.append(row_copy)
                step_idx += 1
        planned_steps_built = step_idx
    else:
        # Dynamic proportional interleaving so EVERY step has BOTH GRPO and RFT rows
        rng_shuf = random.Random(seed + 303)
        rng_shuf.shuffle(grpo_rows)
        rng_shuf.shuffle(rft_rows)
        gi, ri = 0, 0
        while gi < len(grpo_rows) or ri < len(rft_rows):
            rem_g, rem_r = len(grpo_rows) - gi, len(rft_rows) - ri
            rem_tot = rem_g + rem_r
            cur_bs = min(rows_per_step, rem_tot)
            want_g = min(rem_g, int(round(cur_bs * (rem_g / rem_tot))))
            if rem_g > 0 and rem_r > 0 and cur_bs >= 2:
                want_g = max(1, min(cur_bs - 1, want_g))
            want_r = min(rem_r, cur_bs - want_g)
            while want_g + want_r < cur_bs:
                if rem_g - want_g > 0:
                    want_g += 1
                elif rem_r - want_r > 0:
                    want_r += 1
                else:
                    break
            train_rows.extend(grpo_rows[gi : gi + want_g] + rft_rows[ri : ri + want_r])
            gi += want_g
            ri += want_r
        planned_steps_built = math.ceil(len(train_rows) / rows_per_step)

    # Held-out Validation Rows:
    #   1. native_opencode (genuine real-Docker opencode@1.18.35 tasks)
    #   2. guardian_served (8 Guardian real-CVE tasks, 3-segment served-context)
    #   3. guardian_opencode_view (same 8 Guardian tasks in opencode_view)
    #   4. val_contrast (optional held-out paired pass+fail native OpenCode groups for contrastive margin)
    val_rows: dict[str, list[dict[str, Any]]] = {
        "native_opencode": [],
        "guardian_served": [],
        "guardian_opencode_view": [],
        "val_contrast": [],
    }
    rng_v = random.Random(seed + 404)
    for ep in val_eps:
        har = ep.get("harness") or HD.GUARDIAN
        n_turns = sum(1 for m in ep["messages"] if m["role"] == "assistant")
        k_val = 2 if n_turns <= 12 else 3
        bounds = HD.segment_bounds(n_turns, k_val, rng_v)
        if har == HD.OPENCODE:
            for a, b in bounds:
                view, sup = HD.segment_view(ep["messages"], a, b, allow_untrainable=False)
                res = make_row(view, sup, opencode_tools)
                if res and res[2] == "ok":
                    ids, mask, _ = res
                    val_rows["native_opencode"].append(
                        {
                            "input_ids": torch.tensor(ids, dtype=torch.int32),
                            "loss_mask": torch.tensor(mask, dtype=torch.bool),
                            "task_id": ep["id"],
                            "segment": (a, b),
                            "total_turns": n_turns,
                        }
                    )
        else:
            for a, b in bounds:
                view, sup = HD.segment_view(ep["messages"], a, b, allow_untrainable=False)
                res = make_row(view, sup, guardian_tools)
                if res and res[2] == "ok":
                    ids, mask, _ = res
                    val_rows["guardian_served"].append(
                        {
                            "input_ids": torch.tensor(ids, dtype=torch.int32),
                            "loss_mask": torch.tensor(mask, dtype=torch.bool),
                            "task_id": ep["id"],
                            "segment": (a, b),
                            "total_turns": n_turns,
                        }
                    )
            oc_msgs = HD.opencode_view(ep["messages"], ep.get("workdir") or "/src")
            for a, b in bounds:
                view, sup = HD.segment_view(oc_msgs, a, b, allow_untrainable=False)
                res = make_row(view, sup, opencode_tools)
                if res and res[2] == "ok":
                    ids, mask, _ = res
                    val_rows["guardian_opencode_view"].append(
                        {
                            "input_ids": torch.tensor(ids, dtype=torch.int32),
                            "loss_mask": torch.tensor(mask, dtype=torch.bool),
                            "task_id": ep["id"],
                            "segment": (a, b),
                            "total_turns": n_turns,
                        }
                    )

    for ep in val_contrast_eps:
        har = ep.get("harness") or HD.OPENCODE
        segs = render_episode_segments(ep, har, rng_v, allow_untrainable=False)
        for s in segs:
            val_rows["val_contrast"].append(
                {
                    "input_ids": s["input_ids"],
                    "loss_mask": s["loss_mask"],
                    "task_id": ep["id"],
                    "group_id": ep.get("group_id") or ep["id"],
                    "episode_uid": ep["episode_uid"],
                    "reward": float(ep["reward"]),
                    "segment": s["segment"],
                    "total_turns": s["total_turns"],
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": train_rows, "val_rows": val_rows}, out_dir / "stage4c_rows.pt")

    lens = [int(r["input_ids"].numel()) for r in train_rows]
    sups = [int(r["loss_mask"].sum()) for r in train_rows]
    summary = {
        "status": "ok",
        "build_s": round(time.time() - t0, 1),
        "total_rows": len(train_rows),
        "planned_steps": planned_steps_built,
        "rows_per_step": rows_per_step,
        "group_packed_steps": group_packed_steps,
        "episode_token_norm": episode_token_norm,
        "epochs": epochs,
        "row_stats": stats,
        "rows_by_pool": {
            "grpo": sum(1 for r in train_rows if r["pool"] == "grpo"),
            "rft": sum(1 for r in train_rows if r["pool"] == "rft"),
        },
        "rows_by_dialect": {
            HD.GUARDIAN: sum(1 for r in train_rows if r["dialect"] == HD.GUARDIAN),
            HD.OPENCODE: sum(1 for r in train_rows if r["dialect"] == HD.OPENCODE),
        },
        "rows_by_native_harness": {
            HD.GUARDIAN: sum(1 for r in train_rows if r["native_harness"] == HD.GUARDIAN),
            HD.OPENCODE: sum(1 for r in train_rows if r["native_harness"] == HD.OPENCODE),
        },
        "total_row_tokens": sum(lens),
        "total_supervised_tokens": sum(sups),
        "mean_row_tokens": round(sum(lens) / max(1, len(lens)), 1),
        "max_row_tokens": max(lens) if lens else 0,
        "val_rows": {k: len(v) for k, v in val_rows.items()},
    }
    (out_dir / "stage4c_rows_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[rows] DONE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ----------------------------- Weight-Space Souping Helpers -----------------------------


def scale_lora_b_from_snapshot(model: Any, b_snapshot: dict[str, Any], alpha: float) -> None:
    """Set LoRA weights to exact `W_base + alpha * DeltaW` by scaling lora_B from its alpha=1.0 snapshot."""
    import torch

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in b_snapshot:
                param.copy_(b_snapshot[name].to(device=param.device, dtype=param.dtype) * float(alpha))


def score_gate1_candidate(
    metrics: dict[str, Any],
    base_eval: dict[str, Any],
    *,
    max_safe_kl: float = 0.006,
    max_nll_regression: float = 0.005,
    max_eos_prob_increase: float = 0.002,
    min_tc_logp_delta: float = -0.05,
    oc_weight: float = 0.85,
) -> dict[str, Any]:
    """Evaluate a single Gate 1 candidate against base_super on KL, contrastive margin, NLL, and mid-turn EOS."""
    kl_oc = float(metrics.get("full_vocab_kl_native_opencode", 0.0))
    kl_gd = float(metrics.get("full_vocab_kl_guardian_served", 0.0))
    max_kl = max(kl_oc, kl_gd)

    has_oc = "val_nll_native_opencode" in base_eval and "val_nll_native_opencode" in metrics
    has_gd = "val_nll_guardian_served" in base_eval and "val_nll_guardian_served" in metrics
    delta_nll_oc = (float(metrics["val_nll_native_opencode"]) - float(base_eval["val_nll_native_opencode"])) if has_oc else 0.0
    delta_nll_gd = (float(metrics["val_nll_guardian_served"]) - float(base_eval["val_nll_guardian_served"])) if has_gd else 0.0

    has_cm = "val_contrast_margin" in base_eval and "val_contrast_margin" in metrics
    cm_delta = (float(metrics["val_contrast_margin"]) - float(base_eval["val_contrast_margin"])) if has_cm else 0.0
    base_pg = base_eval.get("val_contrast_per_group") or {}
    cand_pg = metrics.get("val_contrast_per_group") or {}
    group_wins = sum(1 for gid, bm in base_pg.items() if gid in cand_pg and float(cand_pg[gid]) > float(bm))
    group_total = len(base_pg)

    tc_delta = (
        float(metrics["mid_turn_tool_call_logp"]) - float(base_eval["mid_turn_tool_call_logp"])
        if ("mid_turn_tool_call_logp" in base_eval and "mid_turn_tool_call_logp" in metrics)
        else 0.0
    )
    eos_delta = (
        float(metrics["mid_turn_im_end_prob"]) - float(base_eval["mid_turn_im_end_prob"])
        if ("mid_turn_im_end_prob" in base_eval and "mid_turn_im_end_prob" in metrics)
        else 0.0
    )

    kl_ok = max_kl <= max_safe_kl
    nll_ok = (delta_nll_oc <= max_nll_regression) and (delta_nll_gd <= max_nll_regression)
    eos_ok = (eos_delta <= max_eos_prob_increase) and (tc_delta >= min_tc_logp_delta)
    margin_ok = (cm_delta > 0.0) if has_cm else True
    passes_all = kl_ok and nll_ok and eos_ok and margin_ok

    # Higher composite_score is better
    w_oc = 1.0 if (has_oc and not has_gd) else (0.0 if (has_gd and not has_oc) else float(oc_weight))
    w_gd = 1.0 - w_oc
    nll_gain = -(w_oc * delta_nll_oc + w_gd * delta_nll_gd)
    if has_cm:
        composite = cm_delta - 0.5 * max(0.0, delta_nll_oc) - 0.5 * max(0.0, delta_nll_gd) - 0.25 * max_kl
    else:
        composite = nll_gain - 0.15 * max_kl

    return {
        "passes_all": passes_all,
        "kl_ok": kl_ok,
        "nll_ok": nll_ok,
        "eos_ok": eos_ok,
        "margin_ok": margin_ok,
        "max_kl": round(max_kl, 6),
        "delta_nll_oc": round(delta_nll_oc, 5),
        "delta_nll_gd": round(delta_nll_gd, 5),
        "val_contrast_margin_delta": round(cm_delta, 5),
        "val_contrast_group_wins": f"{group_wins}/{group_total}" if group_total else "n/a",
        "mid_turn_tool_call_logp_delta": round(tc_delta, 5),
        "mid_turn_im_end_prob_delta": round(eos_delta, 6),
        "composite_score": round(composite, 6),
    }


def pick_best_soup_alpha(
    soup_table: dict[str, dict[str, Any]],
    base_eval: dict[str, Any],
    *,
    max_safe_kl: float = 0.015,
    oc_weight: float = 0.60,
    contrastive_soup: bool = False,
) -> float:
    """Select Pareto-optimal soup alpha (contrastive-margin-first in Little Risk mode, val_nll otherwise)."""
    if contrastive_soup and "val_contrast_margin" in base_eval:
        scored = [
            (float(a_str), score_gate1_candidate(metrics, base_eval, max_safe_kl=max_safe_kl, oc_weight=oc_weight))
            for a_str, metrics in sorted(soup_table.items(), key=lambda kv: float(kv[0]))
        ]
        passing = [x for x in scored if x[1]["passes_all"]]
        if passing:
            return max(passing, key=lambda x: x[1]["composite_score"])[0]
        kl_nll_ok = [x for x in scored if x[1]["kl_ok"] and x[1]["nll_ok"] and x[1]["eos_ok"]]
        if kl_nll_ok:
            return max(kl_nll_ok, key=lambda x: x[1]["composite_score"])[0]
        kl_ok = [x for x in scored if x[1]["kl_ok"]]
        if kl_ok:
            return max(kl_ok, key=lambda x: x[1]["composite_score"])[0]
        return min(scored, key=lambda x: x[1]["max_kl"])[0]

    has_oc = "val_nll_native_opencode" in base_eval
    has_gd = "val_nll_guardian_served" in base_eval
    b_oc = float(base_eval.get("val_nll_native_opencode", 9.0))
    b_gd = float(base_eval.get("val_nll_guardian_served", 9.0))
    w_oc = 1.0 if (has_oc and not has_gd) else (0.0 if (has_gd and not has_oc) else float(oc_weight))
    w_gd = 1.0 - w_oc

    best_alpha: float | None = None
    best_score = float("inf")
    for a_str, metrics in sorted(soup_table.items(), key=lambda kv: float(kv[0])):
        a = float(a_str)
        kl_oc = float(metrics.get("full_vocab_kl_native_opencode", 0.0))
        kl_gd = float(metrics.get("full_vocab_kl_guardian_served", 0.0))
        max_kl = max(kl_oc, kl_gd)
        if max_kl > max_safe_kl:
            continue
        delta_oc = float(metrics.get("val_nll_native_opencode", 9.0)) - b_oc if has_oc else 0.0
        delta_gd = float(metrics.get("val_nll_guardian_served", 9.0)) - b_gd if has_gd else 0.0
        score = w_oc * delta_oc + w_gd * delta_gd + 0.15 * max_kl
        if score < best_score:
            best_score = score
            best_alpha = a
    if best_alpha is None:
        best_alpha = float(
            min(
                soup_table.items(),
                key=lambda kv: max(
                    float(kv[1].get("full_vocab_kl_native_opencode", 0.0)),
                    float(kv[1].get("full_vocab_kl_guardian_served", 0.0)),
                ),
            )[0]
        )
    return best_alpha


def build_concat_r64_state(
    lr_state: dict[str, Any],
    br2_state: dict[str, Any],
    w1: float,
    w2: float,
) -> dict[str, Any]:
    """Exact lossless r=64 (alpha=128) LoRA concatenation for W_base + w1*Delta_LR + w2*Delta_BR2.

    Both input adapters must share scale = alpha/r (e.g. 64/32 == 2.0 == 128/64).
    """
    import torch

    out: dict[str, Any] = {}
    for k, v1 in lr_state.items():
        if k not in br2_state:
            raise KeyError(f"Key mismatch in concat soup: {k}")
        v2 = br2_state[k]
        if "lora_A" in k:
            out[k] = torch.cat([v1.float(), v2.float()], dim=0)
        elif "lora_B" in k:
            out[k] = torch.cat([v1.float() * float(w1), v2.float() * float(w2)], dim=1)
        else:
            out[k] = v1.clone()
    return out


# ----------------------------- Main Stage 4C Training Loop -----------------------------


def train_stage4c(
    *,
    rows_path: Path,
    base_dir: Path,
    out_dir: Path,
    run_name: str,
    parity_jsonl: Path | None = None,
    resume_adapter: Path | None = None,
    prev_champion_dir: Path | None = None,
    behavior_adapters: dict[str, Path] | None = None,
    br2_soup_dir: Path | None = None,
    group_packed_steps: bool = False,
    episode_token_norm: bool = False,
    contrastive_soup: bool = False,
    time_budget_min: float = 190.0,
    lr: float = 2.5e-5,
    lr_floor_frac: float = 0.10,
    warmup_steps: int = 5,
    rows_per_step: int = 6,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lambda_rft: float = 0.50,
    kl_beta: float = 0.02,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    max_grad_norm: float = 1.0,
    abort_full_vocab_kl: float = 0.028,
    abort_grad_norm: float = 5.0,
    max_safe_kl: float = 0.015,
    oc_soup_weight: float = 0.60,
    soup_alphas: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80, 0.90, 1.00),
    attn_impl: str = "flash_attention_2",
    load_in_4bit: bool = False,
    on_save: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, BitsAndBytesConfig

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
    log_fh = (out_dir / f"{run_name}_train_log.jsonl").open("a", encoding="utf-8")

    def log(rec: dict[str, Any]) -> None:
        rec = {"t": round(time.time() - t_start, 1), **rec}
        print(f"[stage4c:{run_name}] {json.dumps(rec)}", flush=True)
        log_fh.write(json.dumps(rec) + "\n")
        log_fh.flush()

    data = torch.load(rows_path, weights_only=False)
    rows: list[dict[str, Any]] = data["rows"]
    val_rows: dict[str, list[dict[str, Any]]] = data["val_rows"]

    qcfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if load_in_4bit
        else None
    )
    init_distributed()
    model, _tok = load_distributed_model(
        str(base_dir),
        ParallelismConfig(),
        torch.bfloat16,
        trust_remote_code=False,
        attn_implementation=attn_impl,
        quantization_config=qcfg,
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
    for p in params:
        p.data = p.data.float()

    def _load_adapter_into_model(adap_dir: Path) -> bool:
        raw_state = load_file(str(adap_dir / "adapter_model.safetensors"))
        cur_keys = set(get_peft_model_state_dict(model).keys())
        remapped: dict[str, Any] = {}
        for k, v in raw_state.items():
            if k in cur_keys:
                remapped[k] = v
            else:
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
        if unexp or len(remapped) != len(cur_keys):
            log({"event": "adapter_load_mismatch", "dir": str(adap_dir), "unexp": len(unexp), "matched": len(remapped), "expected": len(cur_keys)})
            return False
        for p in params:
            p.data = p.data.float()
        return True

    if resume_adapter and (resume_adapter / "adapter_model.safetensors").exists():
        assert _load_adapter_into_model(resume_adapter), f"Failed to resume adapter from {resume_adapter}"
        log({"event": "resumed_adapter", "adapter": str(resume_adapter)})

    backbone, head = HT._get_backbone_and_head(model)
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
    def compute_active_logps(ids: torch.Tensor, pos: torch.Tensor, tgt: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        model.eval()
        attn = torch.ones_like(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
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

    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    tc_toks = tokenizer("<tool_call>", add_special_tokens=False)["input_ids"]
    tool_call_id: int | None = int(tc_toks[0]) if len(tc_toks) == 1 else None
    ref_h_cache: dict[tuple[str, int], torch.Tensor] = {}

    # Pre-cache ref_hidden on CPU (~160 MB) for fast repeated full-vocab KL, contrastive margin & mid-turn EOS evals!
    @torch.no_grad()
    def evaluate_suite(
        tag: str,
        include_full_vocab_kl: bool = True,
        kl_max_rows: int = 8,
        cur_model: Any = None,
        skip_oc_view: bool = False,
    ) -> dict[str, Any]:
        eval_m = cur_model if cur_model is not None else model
        eval_bb, eval_hd = HT._get_backbone_and_head(eval_m)
        eval_m.eval()
        res: dict[str, Any] = {}
        mid_tc_logp_sum, mid_tc_cnt = 0.0, 0
        mid_eos_prob_sum, mid_eos_cnt = 0.0, 0

        for kind, vrows in val_rows.items():
            if not vrows:
                continue
            if skip_oc_view and kind == "guardian_opencode_view":
                continue
            if kind == "val_contrast":
                ep_nll: dict[str, float] = {}
                ep_tok: dict[str, int] = {}
                ep_meta: dict[str, tuple[str, float]] = {}
                for r in vrows:
                    ids = r["input_ids"].to(device, dtype=torch.long)
                    mask = r["loss_mask"].to(device)
                    pos = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)
                    if pos.numel() == 0:
                        continue
                    tgt = ids[pos + 1]
                    attn = torch.ones_like(ids)
                    try:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out_p = eval_bb(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
                            h_pol = (out_p.last_hidden_state if hasattr(out_p, "last_hidden_state") else out_p[0])[0]
                        uid = str(r["episode_uid"])
                        ep_meta[uid] = (str(r["group_id"]), float(r["reward"]))
                        for s in range(0, pos.numel(), 2048):
                            e = min(s + 2048, pos.numel())
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                logits = eval_hd(h_pol.index_select(0, pos[s:e]))
                            ep_nll[uid] = ep_nll.get(uid, 0.0) + float(
                                F.cross_entropy(logits.float(), tgt[s:e], reduction="sum").item()
                            )
                            ep_tok[uid] = ep_tok.get(uid, 0) + int(e - s)
                        del out_p, h_pol
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                    del ids, mask, pos, tgt, attn
                by_gid_p: dict[str, list[float]] = {}
                by_gid_n: dict[str, list[float]] = {}
                for uid, (gid, rw) in ep_meta.items():
                    if ep_tok.get(uid, 0) <= 0:
                        continue
                    mean_lp = -ep_nll[uid] / float(ep_tok[uid])
                    if rw > 0.5:
                        by_gid_p.setdefault(gid, []).append(mean_lp)
                    else:
                        by_gid_n.setdefault(gid, []).append(mean_lp)
                per_group_margin: dict[str, float] = {}
                all_p, all_n = [], []
                for gid in sorted(set(by_gid_p) & set(by_gid_n)):
                    mp = statistics.mean(by_gid_p[gid])
                    mn = statistics.mean(by_gid_n[gid])
                    per_group_margin[gid] = round(mp - mn, 5)
                    all_p.append(mp)
                    all_n.append(mn)
                if per_group_margin:
                    res["val_contrast_margin"] = round(statistics.mean(per_group_margin.values()), 5)
                    res["val_contrast_pass_logp"] = round(statistics.mean(all_p), 5)
                    res["val_contrast_fail_logp"] = round(statistics.mean(all_n), 5)
                    res["val_contrast_per_group"] = per_group_margin
                continue

            nll_sum, tok_cnt = 0.0, 0
            kl_sum, kl_tok = 0.0, 0
            do_kl = include_full_vocab_kl and kind in ("native_opencode", "guardian_served")
            for vi, r in enumerate(vrows):
                ids = r["input_ids"].to(device, dtype=torch.long)
                mask = r["loss_mask"].to(device)
                pos = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)
                if pos.numel() == 0:
                    continue
                tgt = ids[pos + 1]
                attn = torch.ones_like(ids)
                seg_b = int((r.get("segment") or (0, 1))[1])
                tot_t = int(r.get("total_turns") or 1)
                is_mid_seg = kind in ("native_opencode", "guardian_served") and seg_b < tot_t
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_p = eval_bb(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
                        h_pol = (out_p.last_hidden_state if hasattr(out_p, "last_hidden_state") else out_p[0])[0]
                    for s in range(0, pos.numel(), 2048):
                        e = min(s + 2048, pos.numel())
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = eval_hd(h_pol.index_select(0, pos[s:e]))
                        lf = logits.float()
                        tgt_c = tgt[s:e]
                        nll_sum += float(F.cross_entropy(lf, tgt_c, reduction="sum").item())
                        tok_cnt += int(e - s)
                        if is_mid_seg:
                            lp_v = F.log_softmax(lf, dim=-1)
                            if tool_call_id is not None:
                                tc_mask = tgt_c == tool_call_id
                                if bool(tc_mask.any().item()):
                                    mid_tc_logp_sum += float(lp_v[tc_mask, tool_call_id].sum().item())
                                    mid_tc_cnt += int(tc_mask.sum().item())
                            non_eos = tgt_c != im_end_id
                            if bool(non_eos.any().item()):
                                mid_eos_prob_sum += float(lp_v[non_eos, im_end_id].exp().sum().item())
                                mid_eos_cnt += int(non_eos.sum().item())
                            del lp_v
                        del lf
                    if do_kl and vi < kl_max_rows:
                        sub_pos = pos[:: max(1, int(pos.numel() // 1024))] if pos.numel() > 1536 else pos
                        ckey = (kind, vi)
                        if ckey in ref_h_cache:
                            h_ref_sub = ref_h_cache[ckey].to(device=device, dtype=torch.bfloat16)
                        else:
                            with eval_m.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
                                out_r = eval_bb(input_ids=ids[None], attention_mask=attn[None], use_cache=False)
                                h_ref = (out_r.last_hidden_state if hasattr(out_r, "last_hidden_state") else out_r[0])[0]
                                h_ref_sub = h_ref.index_select(0, sub_pos).detach().clone()
                                ref_h_cache[ckey] = h_ref_sub.cpu()
                            del out_r, h_ref
                        h_pol_sub = h_pol.index_select(0, sub_pos)
                        for s in range(0, sub_pos.numel(), 64):
                            e_s = min(s + 64, sub_pos.numel())
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                p_log = F.log_softmax(eval_hd(h_ref_sub[s:e_s]).float(), dim=-1)
                                q_log = F.log_softmax(eval_hd(h_pol_sub[s:e_s]).float(), dim=-1)
                            kl_sum += float((p_log.exp() * (p_log - q_log)).sum().item())
                            kl_tok += int(e_s - s)
                        del h_ref_sub, h_pol_sub
                    del out_p, h_pol
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    continue
                del ids, mask, pos, tgt, attn
            if tok_cnt:
                res[f"val_nll_{kind}"] = round(nll_sum / tok_cnt, 5)
            if kl_tok:
                res[f"full_vocab_kl_{kind}"] = round(kl_sum / kl_tok, 6)
        if mid_tc_cnt:
            res["mid_turn_tool_call_logp"] = round(mid_tc_logp_sum / mid_tc_cnt, 5)
        if mid_eos_cnt:
            res["mid_turn_im_end_prob"] = round(mid_eos_prob_sum / mid_eos_cnt, 6)
        eval_m.train()
        torch.cuda.empty_cache()
        log({"event": "eval", "at": tag, **res})
        return res

    def save_checkpoint(name: str, cur_model: Any = None) -> tuple[Path, dict[str, Any]]:
        save_m = cur_model if cur_model is not None else model
        ckpt_dir = out_dir / name
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        save_m.save_pretrained(str(ckpt_dir), safe_serialization=True)
        verify = HT._tag_and_verify_adapter(ckpt_dir, base_dir, name, save_m)
        log({"event": "saved_ckpt", "name": name, **verify})
        if on_save is not None:
            on_save(ckpt_dir, name)
        return ckpt_dir, verify

    # Pre-Step-0: Cache exact off-policy behavior logprobs (`old_lp`) for non-base_super episodes!
    old_lp_cache: dict[tuple[str, tuple[int, int]], torch.Tensor] = {}
    if behavior_adapters:
        needed_by_pol: dict[str, dict[tuple[str, tuple[int, int]], dict[str, Any]]] = {}
        for r in rows:
            pol = str(r.get("policy_origin") or "base_super")
            if pol != "base_super" and pol in behavior_adapters:
                key = (str(r["episode_uid"]), tuple(r["segment"]))
                needed_by_pol.setdefault(pol, {})[key] = r
        if needed_by_pol:
            init_lora_snap = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            for pol, key_to_row in sorted(needed_by_pol.items()):
                adap_dir = behavior_adapters[pol]
                if not (adap_dir / "adapter_model.safetensors").exists():
                    log({"event": "behavior_adapter_missing", "policy": pol, "dir": str(adap_dir)})
                    continue
                t_b = time.time()
                assert _load_adapter_into_model(adap_dir), f"Failed to load behavior adapter {pol} from {adap_dir}"
                for key, r in key_to_row.items():
                    ids = r["input_ids"].to(device, dtype=torch.long)
                    mask = r["loss_mask"].to(device)
                    pos = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)
                    if pos.numel() == 0:
                        continue
                    tgt = ids[pos + 1]
                    lp = compute_active_logps(ids, pos, tgt)
                    old_lp_cache[key] = lp.detach().cpu().to(torch.float16)
                    del ids, mask, pos, tgt, lp
                torch.cuda.empty_cache()
                log({"event": "cached_behavior_old_lp", "policy": pol, "segments": len(key_to_row), "s": round(time.time() - t_b, 1)})
            # Restore exact fresh LoRA initialization before training
            set_peft_model_state_dict(model, init_lora_snap)
            for p in params:
                p.data = p.data.float()
            del init_lora_snap
            torch.cuda.empty_cache()

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    if group_packed_steps:
        planned_steps = len({int(r["step_group_idx"]) for r in rows})
    else:
        planned_steps = math.ceil(len(rows) / rows_per_step)

    def lr_at(step_i: int, total: int) -> float:
        if step_i < warmup_steps:
            return lr * (step_i + 1) / max(1, warmup_steps)
        prog = min(1.0, (step_i - warmup_steps) / max(1, total - warmup_steps))
        return lr * (lr_floor_frac + (1.0 - lr_floor_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    evals: dict[str, Any] = {}
    # Measure true base_super baseline (using disable_adapter() if resumed!)
    if resume_adapter:
        with model.disable_adapter():
            evals["base_super"] = evaluate_suite("base_super", include_full_vocab_kl=False)
        evals["resume_start"] = evaluate_suite("resume_start", include_full_vocab_kl=True)
    else:
        evals["base_super"] = evaluate_suite("base_super", include_full_vocab_kl=True)
        assert evals["base_super"].get("full_vocab_kl_guardian_served", 1.0) < 1e-4

    budget_s = time_budget_min * 60.0
    t_train = time.time()
    step = 0
    status = "ok"
    saved_ckpts: dict[str, Any] = {}
    init_entropy: float | None = None
    init_ent_by_group: dict[str, float] = {}
    low_grad_streak = 0
    high_grad_streak = 0
    high_clip_streak = 0
    low_ent_streak = 0
    skipped_oom = 0
    tokens_seen = 0

    opt.zero_grad(set_to_none=True)
    win_grpo: list[dict[str, float]] = []
    win_rft: list[dict[str, float]] = []
    win_rows = 0
    win_adv_sum = 0.0
    win_group_id = ""
    win_epoch = 1

    for i, row in enumerate(rows):
        ids = row["input_ids"].to(device, dtype=torch.long)
        mask = row["loss_mask"].to(device)
        pos = torch.nonzero(mask[1:], as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            continue
        tgt = ids[pos + 1]
        step_div = 1.0 if group_packed_steps else float(rows_per_step)
        tok_denom = float(row["ep_total_active_tokens"]) if (episode_token_norm and row.get("ep_total_active_tokens")) else None
        old_key = (str(row["episode_uid"]), tuple(row["segment"]))
        old_lp_t = old_lp_cache[old_key].to(device=device, dtype=torch.float32) if old_key in old_lp_cache else None
        try:
            ref_lp = compute_ref_logps(ids, pos, tgt)
            metrics = HT.hybrid_chunked_backward_one_row(
                backbone=backbone,
                head=head,
                ids=ids,
                pos=pos,
                tgt=tgt,
                ref_lp=ref_lp,
                old_lp=old_lp_t,
                token_norm_denom=tok_denom,
                pool=row["pool"],
                advantage=float(row["advantage"]),
                row_weight=float(row["weight"]),
                step_divisor=step_div,
                lambda_rft=lambda_rft,
                eps_low=eps_low,
                eps_high=eps_high,
                kl_beta=kl_beta,
            )
            if not resume_adapter and step == 0 and win_rows == 0:
                assert metrics["max_abs_delta"] < 1e-3, f"Step-0 init mismatch: {metrics['max_abs_delta']}"
            if row["pool"] == "grpo":
                metrics["reward"] = float(row["reward"])
                win_grpo.append(metrics)
                if episode_token_norm and tok_denom:
                    win_adv_sum += float(row["weight"]) * (float(tgt.numel()) / tok_denom) * float(row["advantage"])
                else:
                    win_adv_sum += float(row["weight"]) * float(row["advantage"])
            else:
                win_rft.append(metrics)
            win_group_id = str(row.get("group_id") or row.get("task_id") or "")
            win_epoch = int(row.get("epoch") or 1)
            tokens_seen += int(ids.numel())
        except torch.OutOfMemoryError:
            skipped_oom += 1
            torch.cuda.empty_cache()
            log({"event": "skip_oom", "row": i, "pool": row["pool"], "tokens": int(ids.numel())})
        finally:
            del ids, mask, pos, tgt
            if "ref_lp" in locals():
                del ref_lp
            if old_lp_t is not None:
                del old_lp_t

        win_rows += 1
        last_row = i == len(rows) - 1
        if group_packed_steps:
            end_of_step = last_row or (int(rows[i + 1]["step_group_idx"]) != int(row["step_group_idx"]))
        else:
            end_of_step = (win_rows == rows_per_step) or last_row

        if end_of_step:
            if group_packed_steps and skipped_oom == 0:
                assert abs(win_adv_sum) < 1e-5, f"Step {step + 1} ({win_group_id}) violated zero-sum: {win_adv_sum}"
            elapsed = time.time() - t_train
            if step == 4:
                pace_per_step = elapsed / max(1, step + 1)
                est_steps = max(step + 6, int(budget_s / max(1e-3, pace_per_step)))
                if est_steps < planned_steps:
                    planned_steps = est_steps
                    log({"event": "pace_adjust", "pace_s_per_step": round(pace_per_step, 2), "planned_steps": planned_steps})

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

            log(
                {
                    "event": "step",
                    "step": step + 1,
                    "of": planned_steps,
                    "epoch": win_epoch,
                    "group_id": win_group_id if group_packed_steps else None,
                    "step_adv_sum": round(win_adv_sum, 7) if group_packed_steps else None,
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
            )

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
                high_grad_streak += 1
                if high_grad_streak >= 3:
                    status = "abort_grad_norm_explosion"
                    break
            else:
                high_grad_streak = 0
            if mean_clip > 0.35:
                high_clip_streak += 1
                if high_clip_streak >= 3:
                    status = "abort_high_clip_ratio"
                    break
            else:
                high_clip_streak = 0
            if group_packed_steps:
                if win_group_id and mean_ent > 0 and win_group_id not in init_ent_by_group:
                    init_ent_by_group[win_group_id] = mean_ent
                g_ent_ref = init_ent_by_group.get(win_group_id)
                ent_collapsed = (mean_ent < 0.12) or (g_ent_ref is not None and mean_ent < 0.65 * g_ent_ref)
            else:
                ent_collapsed = bool(init_entropy and mean_ent < 0.70 * init_entropy)
            if ent_collapsed:
                low_ent_streak += 1
                if low_ent_streak >= 3:
                    status = "abort_entropy_collapse"
                    break
            else:
                low_ent_streak = 0

            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            win_grpo, win_rft, win_rows, win_adv_sum = [], [], 0, 0.0

            mid_step = max(2, planned_steps // 2)
            mid_name = f"{run_name}-mid"
            do_mid_save = not (resume_adapter and planned_steps <= 30)
            if do_mid_save and mid_name not in saved_ckpts and step == mid_step and not last_row and step < planned_steps:
                ckpt_p, vinfo = save_checkpoint(mid_name)
                saved_ckpts[mid_name] = {"path": str(ckpt_p), "step": step, **vinfo}
                evals[mid_name] = evaluate_suite(mid_name, include_full_vocab_kl=True)
                fv_kl = max(
                    evals[mid_name].get("full_vocab_kl_guardian_served", 0.0),
                    evals[mid_name].get("full_vocab_kl_native_opencode", 0.0),
                )
                if not math.isfinite(fv_kl) or fv_kl > abort_full_vocab_kl:
                    status = f"abort_full_vocab_kl_mid_{fv_kl:.5f}"
                    log({"event": "abort_kl", "step": step, "full_vocab_kl": fv_kl})
                    break

            if step >= planned_steps or (time.time() - t_train) >= budget_s:
                if not last_row and step < planned_steps:
                    status = "ok_budget_reached"
                break

    # Save raw final (alpha=1.0) AND run built-in `$0` Weight-Space Souping Sweep + Multi-Ckpt Gate 1 Shootout!
    soup_table: dict[str, Any] = {}
    best_soup_alpha = 1.0
    parity_results: dict[str, Any] = {}
    gate1_shootout: dict[str, Any] = {}
    gate1_winner_name = ""

    if status.startswith("ok") and step > 0:
        raw_name = f"{run_name}-raw"
        ckpt_p, vinfo = save_checkpoint(raw_name)
        saved_ckpts[raw_name] = {"path": str(ckpt_p), "step": step, **vinfo}

        # Snapshot full r=32 state on CPU before scaling/shootout
        lr_full_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        b_snapshot = {
            name: p.detach().cpu().clone()
            for name, p in model.named_parameters()
            if p.requires_grad and "lora_B" in name
        }

        for a in soup_alphas:
            scale_lora_b_from_snapshot(model, b_snapshot, a)
            a_key = f"{a:.2f}"
            soup_table[a_key] = evaluate_suite(f"{run_name}_soup_{a_key}", include_full_vocab_kl=True, skip_oc_view=True)
            if abs(a - 1.0) < 1e-6:
                evals[raw_name] = soup_table[a_key]

        best_soup_alpha = pick_best_soup_alpha(
            soup_table,
            evals["base_super"],
            max_safe_kl=max_safe_kl,
            oc_weight=oc_soup_weight,
            contrastive_soup=contrastive_soup,
        )
        log({"event": "soup_selected", "best_alpha": best_soup_alpha, "soup_table": soup_table})

        # Save Pareto-optimal Little Risk souped adapter cleanly!
        scale_lora_b_from_snapshot(model, b_snapshot, best_soup_alpha)
        soup_name = f"{run_name}-soup"
        ckpt_s, vinfo_s = save_checkpoint(soup_name)
        saved_ckpts[soup_name] = {"path": str(ckpt_s), "step": step, "alpha": best_soup_alpha, **vinfo_s}
        evals[soup_name] = soup_table[f"{best_soup_alpha:.2f}"]

        if parity_jsonl and parity_jsonl.exists():
            parity_results[soup_name] = HT._eval_opencode_parity(model, tokenizer, parity_jsonl, device)
            log({"event": "opencode_parity", "ckpt": soup_name, **parity_results[soup_name]})
            if abs(best_soup_alpha - 1.0) > 1e-6:
                scale_lora_b_from_snapshot(model, b_snapshot, 1.0)
                parity_results[raw_name] = HT._eval_opencode_parity(model, tokenizer, parity_jsonl, device)
                log({"event": "opencode_parity", "ckpt": raw_name, **parity_results[raw_name]})

        # Build Gate 1 candidate scoreboard
        def _record_g1(cname: str, metrics: dict[str, Any], meta_info: dict[str, Any]) -> None:
            sc = score_gate1_candidate(metrics, evals["base_super"], max_safe_kl=max_safe_kl, oc_weight=oc_soup_weight)
            gate1_shootout[cname] = {**meta_info, **sc}

        for a_key, metrics in soup_table.items():
            _record_g1(f"{run_name}-soup@{a_key}", metrics, {"family": "little_risk", "alpha": float(a_key)})
        mid_name = f"{run_name}-mid"
        if mid_name in evals:
            _record_g1(mid_name, evals[mid_name], {"family": "little_risk_mid", "alpha": 1.0})
        if "resume_start" in evals:
            _record_g1("resume_start_mid", evals["resume_start"], {"family": "little_risk_mid", "alpha": 1.0})

        # `$0` Multi-Checkpoint Gate 1 Shootout vs big-risk-r2-low-kl and lossless r=64 blended soup!
        if br2_soup_dir and (br2_soup_dir / "adapter_model.safetensors").exists():
            try:
                assert _load_adapter_into_model(br2_soup_dir), f"Failed to load br2_soup from {br2_soup_dir}"
                br2_full_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                br2_b_snap = {
                    name: p.detach().cpu().clone()
                    for name, p in model.named_parameters()
                    if p.requires_grad and "lora_B" in name
                }
                br2_alphas = (0.35, 0.50, 0.65)
                best_br2_a = 0.50
                best_br2_sc = -1e9
                for ba in br2_alphas:
                    scale_lora_b_from_snapshot(model, br2_b_snap, ba)
                    ev = evaluate_suite(f"br2_low_kl_{ba:.2f}", include_full_vocab_kl=True, skip_oc_view=True)
                    evals[f"br2-low-kl@{ba:.2f}"] = ev
                    _record_g1(f"br2-low-kl@{ba:.2f}", ev, {"family": "br2_low_kl", "alpha": ba})
                    sc_val = gate1_shootout[f"br2-low-kl@{ba:.2f}"]["composite_score"]
                    if gate1_shootout[f"br2-low-kl@{ba:.2f}"]["kl_ok"] and sc_val > best_br2_sc:
                        best_br2_sc = sc_val
                        best_br2_a = ba

                # Lossless r=64 (alpha=128) exact weight-space blend: W_base + w1*Delta_LR + w2*Delta_BR2
                blend_grid = ((0.75, 0.35), (1.00, 0.35), (0.50, 0.50), (0.75, 0.50))
                base_unloaded = model.unload()
                model_args_64 = ModelArguments(
                    model_name_or_path=str(base_dir),
                    use_peft=True,
                    lora_r=lora_r * 2,
                    lora_alpha=lora_alpha * 2,
                    lora_dropout=0.0,
                    lora_target_modules=LORA_TARGETS,
                    lora_task_type="CAUSAL_LM",
                )
                peft_cfg_64 = configure_adapter_training(
                    SimpleNamespace(unfreeze_layers_patterns=None, freeze_layers_patterns=None),
                    base_unloaded,
                    model_args_64,
                    "CAUSAL_LM",
                )
                if hasattr(peft_cfg_64, "exclude_modules") and not peft_cfg_64.exclude_modules:
                    peft_cfg_64.exclude_modules = r".*visual.*"
                blend_model, _ = build_peft_model(
                    base_unloaded, peft_cfg_64, SimpleNamespace(gradient_checkpointing=False, bf16=True)
                )
                for p in blend_model.parameters():
                    if p.requires_grad:
                        p.data = p.data.to(device=device, dtype=torch.float32)
                for w1, w2 in blend_grid:
                    cat_state = build_concat_r64_state(lr_full_state, br2_full_state, w1, w2)
                    set_peft_model_state_dict(blend_model, cat_state)
                    for p in blend_model.parameters():
                        if p.requires_grad:
                            p.data = p.data.to(device=device, dtype=torch.float32)
                    btag = f"blend-lr{w1:.2f}-br2_{w2:.2f}"
                    ev = evaluate_suite(btag, include_full_vocab_kl=True, cur_model=blend_model, skip_oc_view=True)
                    evals[btag] = ev
                    _record_g1(btag, ev, {"family": "blended_r64", "w1_lr": w1, "w2_br2": w2})

                # Select overall Gate 1 winner across all families
                all_cands = list(gate1_shootout.items())
                passing_cands = [x for x in all_cands if x[1]["passes_all"]]
                pool_cands = passing_cands or [x for x in all_cands if x[1]["kl_ok"] and x[1]["nll_ok"] and x[1]["eos_ok"]] or [x for x in all_cands if x[1]["kl_ok"]] or all_cands
                gate1_winner_name, winner_info = max(pool_cands, key=lambda x: x[1]["composite_score"])
                log({"event": "gate1_shootout_winner", "winner": gate1_winner_name, "info": winner_info})

                # Materialize & parity-check winner if it is br2_low_kl or blended_r64
                if winner_info["family"] == "blended_r64":
                    w1, w2 = float(winner_info["w1_lr"]), float(winner_info["w2_br2"])
                    cat_state = build_concat_r64_state(lr_full_state, br2_full_state, w1, w2)
                    set_peft_model_state_dict(blend_model, cat_state)
                    for p in blend_model.parameters():
                        if p.requires_grad:
                            p.data = p.data.float()
                    wname = f"{run_name}-gate1-winner"
                    ckpt_w, vinfo_w = save_checkpoint(wname, cur_model=blend_model)
                    saved_ckpts[wname] = {"path": str(ckpt_w), "winner_tag": gate1_winner_name, **vinfo_w}
                    if parity_jsonl and parity_jsonl.exists():
                        parity_results[wname] = HT._eval_opencode_parity(blend_model, tokenizer, parity_jsonl, device)
                        log({"event": "opencode_parity", "ckpt": wname, **parity_results[wname]})
                elif winner_info["family"] == "br2_low_kl":
                    # Save exact r=32 scaled BR2 adapter via blend_model? Wait: blend_model is r=64; use w1=0, w2=ba cleanly!
                    ba = float(winner_info["alpha"])
                    cat_state = build_concat_r64_state(lr_full_state, br2_full_state, 0.0, ba)
                    set_peft_model_state_dict(blend_model, cat_state)
                    for p in blend_model.parameters():
                        if p.requires_grad:
                            p.data = p.data.float()
                    wname = f"{run_name}-gate1-winner"
                    ckpt_w, vinfo_w = save_checkpoint(wname, cur_model=blend_model)
                    saved_ckpts[wname] = {"path": str(ckpt_w), "winner_tag": gate1_winner_name, **vinfo_w}
                    if parity_jsonl and parity_jsonl.exists():
                        parity_results[wname] = HT._eval_opencode_parity(blend_model, tokenizer, parity_jsonl, device)
                        log({"event": "opencode_parity", "ckpt": wname, **parity_results[wname]})
                model = blend_model
            except Exception as exc:
                log({"event": "multi_ckpt_shootout_error", "error": repr(exc)})
        else:
            all_cands = list(gate1_shootout.items())
            if all_cands:
                passing_cands = [x for x in all_cands if x[1]["passes_all"]]
                pool_cands = passing_cands or [x for x in all_cands if x[1]["kl_ok"]] or all_cands
                gate1_winner_name = max(pool_cands, key=lambda x: x[1]["composite_score"])[0]

    # Apples-to-apples benchmark of previous Stage 4B+ Hybrid champion AFTER all new checkpoints are saved!
    if prev_champion_dir and (prev_champion_dir / "adapter_model.safetensors").exists() and not (br2_soup_dir and (br2_soup_dir / "adapter_model.safetensors").exists()):
        try:
            if _load_adapter_into_model(prev_champion_dir):
                evals["prev_stage4b_hybrid_final"] = evaluate_suite("prev_stage4b_hybrid_final", include_full_vocab_kl=True)
                if parity_jsonl and parity_jsonl.exists():
                    parity_results["prev_stage4b_hybrid_final"] = HT._eval_opencode_parity(model, tokenizer, parity_jsonl, device)
                    log({"event": "opencode_parity", "ckpt": "prev_stage4b_hybrid_final", **parity_results["prev_stage4b_hybrid_final"]})
        except Exception as exc:
            log({"event": "prev_champ_error", "error": str(exc)})

    result = {
        "run_name": run_name,
        "status": status,
        "steps_completed": step,
        "planned_steps": planned_steps,
        "rows_total": len(rows),
        "skipped_oom": skipped_oom,
        "train_s": round(time.time() - t_train, 1),
        "total_s": round(time.time() - t_start, 1),
        "best_soup_alpha": best_soup_alpha,
        "gate1_winner": gate1_winner_name,
        "gate1_shootout": gate1_shootout,
        "soup_sweep": soup_table,
        "saved": saved_ckpts,
        "evals": evals,
        "opencode_parity": parity_results,
        "hparams": {
            "lr": lr,
            "lr_floor_frac": lr_floor_frac,
            "warmup_steps": warmup_steps,
            "rows_per_step": rows_per_step,
            "group_packed_steps": group_packed_steps,
            "episode_token_norm": episode_token_norm,
            "contrastive_soup": contrastive_soup,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lambda_rft": lambda_rft,
            "kl_beta": kl_beta,
            "eps_low": eps_low,
            "eps_high": eps_high,
            "max_grad_norm": max_grad_norm,
            "abort_full_vocab_kl": abort_full_vocab_kl,
            "max_safe_kl": max_safe_kl,
            "oc_soup_weight": oc_soup_weight,
            "soup_alphas": list(soup_alphas),
            "behavior_adapters": {k: str(v) for k, v in (behavior_adapters or {}).items()},
            "br2_soup_dir": str(br2_soup_dir) if br2_soup_dir else None,
            "resume_adapter": str(resume_adapter) if resume_adapter else None,
        },
    }
    log({"event": "done", "status": status, "steps": step, "best_soup_alpha": best_soup_alpha, "gate1_winner": gate1_winner_name, "train_s": result["train_s"]})
    (out_dir / f"{run_name}_train_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log_fh.close()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--file-prefix", default="r1")
    ap.add_argument("--run-name", default="big-risk-r1")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--wait-for", default="")
    ap.add_argument("--bucket-uri", default="")
    ap.add_argument("--parity-jsonl", type=Path, default=None)
    ap.add_argument("--resume-adapter", type=Path, default=None)
    ap.add_argument("--prev-champion-dir", type=Path, default=None)
    ap.add_argument("--br2-soup-dir", type=Path, default=None)
    ap.add_argument("--behavior-adapters", default="", help="Comma-separated name=path pairs for exact off-policy old_lp caching")
    ap.add_argument("--max-row-tokens", type=int, default=62000)
    ap.add_argument("--rows-per-step", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--group-packed-steps", action="store_true")
    ap.add_argument("--episode-token-norm", action="store_true")
    ap.add_argument("--no-allow-untrainable", action="store_true")
    ap.add_argument("--contrastive-soup", action="store_true")
    ap.add_argument("--pure-guardian-grpo-oc-share", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--attn-impl", default="flash_attention_2")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--lambda-rft", type=float, default=0.50)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--abort-full-vocab-kl", type=float, default=0.028)
    ap.add_argument("--max-safe-kl", type=float, default=0.015)
    ap.add_argument("--oc-soup-weight", type=float, default=0.60)
    ap.add_argument("--soup-alphas", default="0.35,0.50,0.65,0.80,0.90,1.00")
    ap.add_argument("--time-budget-min", type=float, default=190.0)
    ap.add_argument("--rows-only", action="store_true")
    args = ap.parse_args()

    beh_map: dict[str, Path] = {}
    if args.behavior_adapters.strip():
        for item in args.behavior_adapters.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                beh_map[k.strip()] = Path(v.strip())
    soup_alphas_t = tuple(float(x.strip()) for x in args.soup_alphas.split(",") if x.strip())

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

    if not (work / "rows" / "stage4c_rows.pt").exists():
        build_stage4c_rows(
            data_dir=args.data_dir,
            file_prefix=args.file_prefix,
            tokenizer_src=args.tokenizer,
            out_dir=work / "rows",
            max_row_tokens=args.max_row_tokens,
            pure_guardian_grpo_oc_share=args.pure_guardian_grpo_oc_share,
            rows_per_step=args.rows_per_step,
            group_packed_steps=args.group_packed_steps,
            episode_token_norm=args.episode_token_norm,
            allow_untrainable_neg=not args.no_allow_untrainable,
            epochs=args.epochs,
        )
        persist(work / "rows" / "stage4c_rows_summary.json", f"{args.run_name}_rows_summary.json")
    else:
        print(f"[rows] reusing cached {work / 'rows' / 'stage4c_rows.pt'}", flush=True)
    if args.rows_only:
        return 0

    if args.wait_for:
        t0 = time.time()
        while not Path(args.wait_for).exists():
            if time.time() - t0 > 2400:
                raise TimeoutError(f"Timed out waiting for {args.wait_for}")
            time.sleep(5)

    ckpt_root = work / "ckpt"
    result = train_stage4c(
        rows_path=work / "rows" / "stage4c_rows.pt",
        base_dir=args.base,
        out_dir=ckpt_root,
        run_name=args.run_name,
        parity_jsonl=args.parity_jsonl,
        resume_adapter=args.resume_adapter,
        prev_champion_dir=args.prev_champion_dir,
        behavior_adapters=beh_map or None,
        br2_soup_dir=args.br2_soup_dir,
        group_packed_steps=args.group_packed_steps,
        episode_token_norm=args.episode_token_norm,
        contrastive_soup=args.contrastive_soup,
        time_budget_min=args.time_budget_min,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        rows_per_step=args.rows_per_step,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lambda_rft=args.lambda_rft,
        kl_beta=args.kl_beta,
        abort_full_vocab_kl=args.abort_full_vocab_kl,
        max_safe_kl=args.max_safe_kl,
        oc_soup_weight=args.oc_soup_weight,
        soup_alphas=soup_alphas_t,
        attn_impl=args.attn_impl,
        load_in_4bit=args.load_in_4bit,
        on_save=persist,
    )
    persist(ckpt_root / f"{args.run_name}_train_log.jsonl", f"{args.run_name}_train_log.jsonl")
    persist(ckpt_root / f"{args.run_name}_train_summary.json", f"{args.run_name}_train_summary.json")
    print(f"[job] DONE run={args.run_name} status={result['status']} steps={result['steps_completed']} best_alpha={result['best_soup_alpha']} gate1_winner={result.get('gate1_winner')} failed_uploads={failed_uploads}", flush=True)
    if failed_uploads:
        return 6
    return 0 if str(result["status"]).startswith("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
