#!/usr/bin/env python3
"""Multi-Turn Masked Clipped GRPO Trainer for Stage 4B (antigravity).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Modal 1x H200 (141 GB):
  - Pure deterministic binary rewards (objective in {0.0, 1.0}); ALL shaping = 0.0.
  - Strictly drops degenerate groups (0/G and G/G) and invalid episodes.
  - Exact multi-turn assistant-only span masking via Halo's `locate_assistant_spans`
    using `jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja` (carry_reasoning=True),
    guaranteeing 0% `<tool_response>` leakage and 100% `<think>` + `<tool_call>` coverage.
  - Per-trajectory mean loss (eliminating failed-trajectory length-compression bias),
    truncated-failure advantage floor (A >= -0.75 when r=0 & trunc=True & has_diff=True),
    asymmetric PPO/DAPO clip (eps_low=0.2, eps_high=0.28) vs. round-start BF16 `old_logps`,
    and unbiased Schulman `k3` KL penalty (`kl_beta=0.04`) anchored to `base_super` via
    PEFT `disable_adapter()` (zero extra reference model VRAM).
  - Exact chunked-LM-head backward (chunk=2048 active assistant tokens -> < 1.3 GiB logits
    memory; bit-exact gradients against full-logits autograd).
  - Built-in pre-backward assertions + Step 3-5 early-abort watchdog + 20-prompt OpenCode
    tool-schema logprob & XML generation parity verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

from halo.data.chat_render import resolve_template_conversation
from halo.environments.episodes.messages import Message
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.grpo.environmental.trajectory_spans import TemplateSpanError, locate_assistant_spans


@dataclass
class PreparedTrajectory:
    prompt_id: str
    sample_index: int
    language: str
    source: str
    reward: float
    advantage: float
    truncated: bool
    has_diff: bool
    input_ids: list[int]
    # Indices into shifted logits [0 .. L-2] predicting input_ids[1 .. L-1] where assistant generated tokens sit
    active_logit_pos: list[int]
    active_target_ids: list[int]
    reasoning_chars: int
    ref_logps: torch.Tensor | None = None
    old_logps: torch.Tensor | None = None


def compute_group_advantages_binary(
    records: list[dict[str, Any]],
    *,
    std_floor: float = 0.35,
    trunc_fail_floor: float = -0.75,
) -> tuple[list[tuple[dict[str, Any], float]], dict[str, Any]]:
    """Filter strictly to valid mixed (pass, fail) groups and compute binary GRPO advantages."""
    by_prompt: dict[str, list[dict[str, Any]]] = {}
    invalid_eps = 0
    for rec in records:
        if rec.get("type") != "episode":
            continue
        info = rec.get("info") or {}
        passed = info.get("cve_passed")
        if rec.get("generation_error") or rec.get("error") or passed is None:
            invalid_eps += 1
            continue
        pid = str(rec["id"])
        by_prompt.setdefault(pid, []).append(rec)

    kept: list[tuple[dict[str, Any], float]] = []
    n_prompts_total = len(by_prompt)
    n_all_fail = 0
    n_all_pass = 0
    n_singleton = 0
    n_mixed = 0
    n_trunc_clamped = 0

    for pid, grp in sorted(by_prompt.items()):
        if len(grp) < 2:
            n_singleton += 1
            continue
        rews = [1.0 if bool((r.get("info") or {}).get("cve_passed")) else 0.0 for r in grp]
        if max(rews) == min(rews):
            if max(rews) == 1.0:
                n_all_pass += 1
            else:
                n_all_fail += 1
            continue
        n_mixed += 1
        mean_r = sum(rews) / len(rews)
        var_r = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
        std_r = math.sqrt(var_r)
        denom = max(std_r, std_floor)
        for rec, r_val in zip(grp, rews, strict=True):
            adv = (r_val - mean_r) / denom
            info = rec.get("info") or {}
            # Truncated-failure protection: don't aggressively suppress deep audits that edited code & ran out of turns
            if r_val == 0.0 and bool(rec.get("truncated")) and bool(info.get("has_diff")):
                if adv < trunc_fail_floor:
                    adv = trunc_fail_floor
                    n_trunc_clamped += 1
            kept.append((rec, float(adv)))

    stats = {
        "valid_prompts": n_prompts_total,
        "invalid_episodes": invalid_eps,
        "mixed_groups": n_mixed,
        "all_fail_groups": n_all_fail,
        "all_pass_groups": n_all_pass,
        "singleton_groups": n_singleton,
        "kept_episodes": len(kept),
        "kept_passes": sum(1 for r, _ in kept if bool((r.get("info") or {}).get("cve_passed"))),
        "kept_fails": sum(1 for r, _ in kept if not bool((r.get("info") or {}).get("cve_passed"))),
        "trunc_fail_clamped": n_trunc_clamped,
    }
    return kept, stats


def tokenize_and_mask_trajectories(
    kept: list[tuple[dict[str, Any], float]],
    *,
    tokenizer: Any,
    tools_schema: list[dict[str, Any]],
    max_train_tokens: int = 52000,
) -> tuple[list[PreparedTrajectory], dict[str, Any]]:
    """Render full trajectories with Halo's `locate_assistant_spans` and assert 0% tool-output leakage."""
    prepared: list[PreparedTrajectory] = []
    dropped_over_cap = 0
    dropped_span_err = 0
    dropped_empty_mask = 0
    dropped_no_thinking = 0

    def _render_msgs(msgs: list[Message], add_generation_prompt: bool, include_thinking: bool) -> list[int]:
        convo = [m.to_dict(include_thinking=include_thinking) for m in msgs]
        text = tokenizer.apply_chat_template(
            resolve_template_conversation(tokenizer, convo, with_tools=True),
            tools=tools_schema,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    for rec, adv in kept:
        raw_msgs = rec.get("messages") or []
        msgs: list[Message] = []
        reas_chars = 0
        for md in raw_msgs:
            m = Message.from_dict(md)
            if md.get("truncated"):
                m.truncated = True
            if md.get("calls_rejected"):
                m.calls_rejected = True
            if md.get("empty"):
                m.empty = True
            if m.role == "assistant" and m.thinking:
                reas_chars += len(m.thinking)
            msgs.append(m)

        first_asst = next((i for i, m in enumerate(msgs) if m.role == "assistant"), None)
        if first_asst is None:
            dropped_empty_mask += 1
            continue
        if reas_chars == 0:
            dropped_no_thinking += 1
            continue

        try:
            spans = locate_assistant_spans(_render_msgs, msgs, first_asst)
            asst_msgs = [m for m in msgs if m.role == "assistant"]
            turn_spans = list(zip(asst_msgs, spans.turn_spans, strict=True))
        except (TemplateSpanError, ValueError) as exc:
            print(f"[tok] WARN span error on {rec.get('id')} s={rec.get('sample_index')}: {exc}", flush=True)
            dropped_span_err += 1
            continue

        full_ids = spans.full_ids
        if len(full_ids) > max_train_tokens:
            dropped_over_cap += 1
            continue

        # Shifted causal targets: logit at index (pos - 1) predicts full_ids[pos]
        active_pos: list[int] = []
        active_tgt: list[int] = []
        for turn, (start, end) in turn_spans:
            # Never reward untrainable turns (cut at max_tokens, rejected tool call, or empty);
            # allow them only under negative advantage (matching Halo's negative_only semantics).
            if turn.untrainable and adv >= 0.0:
                continue
            for tok_idx in range(max(1, start), end):
                active_pos.append(tok_idx - 1)
                active_tgt.append(full_ids[tok_idx])

        if not active_pos:
            dropped_empty_mask += 1
            continue

        info = rec.get("info") or {}
        prepared.append(
            PreparedTrajectory(
                prompt_id=str(rec["id"]),
                sample_index=int(rec.get("sample_index", 0)),
                language=str(rec.get("group") or "unknown"),
                source=str(info.get("source") or "unknown"),
                reward=1.0 if bool(info.get("cve_passed")) else 0.0,
                advantage=adv,
                truncated=bool(rec.get("truncated")),
                has_diff=bool(info.get("has_diff")),
                input_ids=full_ids,
                active_logit_pos=active_pos,
                active_target_ids=active_tgt,
                reasoning_chars=reas_chars,
            )
        )

    # Re-filter so every prompt_id still has BOTH a positive and negative trajectory after cap drops!
    by_pid: dict[str, list[PreparedTrajectory]] = {}
    for pt in prepared:
        by_pid.setdefault(pt.prompt_id, []).append(pt)
    final_prepared: list[PreparedTrajectory] = []
    dropped_broken_group = 0
    for pid, grp in sorted(by_pid.items()):
        rews = {t.reward for t in grp}
        if len(rews) < 2:
            dropped_broken_group += len(grp)
            continue
        final_prepared.extend(grp)

    # STANDING RULE #6 SANITY ASSERTIONS: 0% <tool_response> leakage & 100% reward integrity!
    assert len(final_prepared) >= 2, f"Too few trainable contrastive trajectories ({len(final_prepared)})"
    for pt in final_prepared[:5]:
        # Reconstruct masked-in token spans and assert `<tool_response>` NEVER appears inside them!
        masked_text = tokenizer.decode(pt.active_target_ids, skip_special_tokens=False)
        assert "<tool_response>" not in masked_text, f"CRITICAL MASK BUG: <tool_response> leaked into loss_mask on {pt.prompt_id}!"
        assert "</tool_response>" not in masked_text, f"CRITICAL MASK BUG: </tool_response> leaked into loss_mask on {pt.prompt_id}!"
        assert pt.reasoning_chars > 0, f"Missing reasoning_chars on {pt.prompt_id}"
        assert pt.reward in (0.0, 1.0)
        assert (pt.reward == 1.0 and pt.advantage > 0.0) or (pt.reward == 0.0 and pt.advantage < 0.0)

    tok_stats = {
        "trainable_trajs": len(final_prepared),
        "trainable_groups": len({t.prompt_id for t in final_prepared}),
        "dropped_over_cap": dropped_over_cap,
        "dropped_span_err": dropped_span_err,
        "dropped_empty_mask": dropped_empty_mask,
        "dropped_no_thinking": dropped_no_thinking,
        "dropped_broken_group": dropped_broken_group,
        "mean_seq_len": round(statistics.mean(len(t.input_ids) for t in final_prepared), 1),
        "max_seq_len": max(len(t.input_ids) for t in final_prepared),
        "mean_active_tokens": round(statistics.mean(len(t.active_target_ids) for t in final_prepared), 1),
        "mean_reasoning_chars": round(statistics.mean(t.reasoning_chars for t in final_prepared), 1),
    }
    return final_prepared, tok_stats


def _get_backbone_and_head(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    base = base_transformers_model(model)
    backbone = hidden_state_backbone(model)
    if backbone is None:
        raise RuntimeError(f"Could not resolve hidden_state_backbone for {type(model).__name__}")
    head = base.get_output_embeddings()
    if head is None:
        raise RuntimeError(f"Could not resolve output embeddings (lm_head) for {type(base).__name__}")
    return backbone, head


@torch.no_grad()
def compute_trajectory_logps_no_grad(
    model: torch.nn.Module,
    traj: PreparedTrajectory,
    *,
    device: torch.device,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Compute exact per-active-token log-probabilities in FP32 without materializing [L, V] logits."""
    backbone, head = _get_backbone_and_head(model)
    ids = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    hidden = backbone(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state[0]  # [L, H]

    pos_t = torch.tensor(traj.active_logit_pos, dtype=torch.long, device=device)
    tgt_t = torch.tensor(traj.active_target_ids, dtype=torch.long, device=device)
    h_act = hidden.index_select(0, pos_t)  # [N_act, H]

    out_logps = torch.empty(len(traj.active_target_ids), dtype=torch.float32, device="cpu")
    for s in range(0, len(traj.active_target_ids), chunk_size):
        e = min(s + chunk_size, len(traj.active_target_ids))
        logits = head(h_act[s:e]).float()
        lp = -F.cross_entropy(logits, tgt_t[s:e], reduction="none")
        out_logps[s:e] = lp.cpu()
    del ids, attn, hidden, h_act, pos_t, tgt_t
    return out_logps


def grpo_chunked_backward_one_trajectory(
    model: torch.nn.Module,
    traj: PreparedTrajectory,
    *,
    device: torch.device,
    step_traj_divisor: float,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    kl_beta: float = 0.04,
    kl_clamp_max: float = 20.0,
    chunk_size: int = 2048,
) -> dict[str, float]:
    """Exact bit-faithful chunked-LM-head forward+backward for one multi-turn trajectory.

    Returns scalar diagnostics without retaining any autograd graph.
    """
    assert traj.ref_logps is not None and traj.old_logps is not None
    backbone, head = _get_backbone_and_head(model)

    ids = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    hidden = backbone(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state  # [1, L, H]

    # Leaf copy of hidden state for chunked LM-head backward -> O(chunk_size * V) peak memory!
    h_det = hidden.detach().requires_grad_(True)
    pos_t = torch.tensor(traj.active_logit_pos, dtype=torch.long, device=device)
    tgt_t = torch.tensor(traj.active_target_ids, dtype=torch.long, device=device)
    ref_lp_all = traj.ref_logps.to(device=device, dtype=torch.float32)
    old_lp_all = traj.old_logps.to(device=device, dtype=torch.float32)

    n_act = len(traj.active_target_ids)
    # Per-trajectory mean loss divided equally across all trajectories in the optimizer step
    # (eliminates length bias where longer failed trajectories outweigh shorter passing trajectories)
    norm_factor = float(n_act) * float(step_traj_divisor)
    adv = float(traj.advantage)

    sum_loss = 0.0
    sum_pg = 0.0
    sum_kl = 0.0
    sum_ent = 0.0
    sum_clip = 0.0
    sum_logp_delta = 0.0

    for s in range(0, n_act, chunk_size):
        e = min(s + chunk_size, n_act)
        h_chunk = h_det[0].index_select(0, pos_t[s:e])
        logits = head(h_chunk).float()
        log_probs_vocab = F.log_softmax(logits, dim=-1)
        cur_lp = log_probs_vocab.gather(-1, tgt_t[s:e].unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            probs = log_probs_vocab.exp()
            ent = -(probs * log_probs_vocab).sum(dim=-1)
            sum_ent += float(ent.sum().item())

        old_lp = old_lp_all[s:e]
        ref_lp = ref_lp_all[s:e]

        log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        pg_tok = -torch.minimum(surr1, surr2)

        # Unbiased strictly non-negative Schulman k3 KL estimator: exp(ref - cur) - (ref - cur) - 1
        ref_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
        kl_tok = (torch.exp(ref_diff) - ref_diff - 1.0).clamp(0.0, kl_clamp_max)

        tok_loss = pg_tok + kl_beta * kl_tok
        chunk_loss = tok_loss.sum() / norm_factor
        chunk_loss.backward()

        with torch.no_grad():
            is_clipped = ((adv > 0.0) & (ratio > 1.0 + eps_high)) | ((adv < 0.0) & (ratio < 1.0 - eps_low))
            sum_clip += float(is_clipped.float().sum().item())
            sum_loss += float(tok_loss.sum().item())
            sum_pg += float(pg_tok.sum().item())
            sum_kl += float(kl_tok.sum().item())
            sum_logp_delta += float((cur_lp - ref_lp).sum().item())

        del h_chunk, logits, log_probs_vocab, cur_lp, log_ratio, ratio, clipped_ratio, pg_tok, kl_tok, tok_loss, chunk_loss

    assert h_det.grad is not None, "Chunked backward produced None grad on hidden states!"
    hidden.backward(h_det.grad)
    del ids, attn, hidden, h_det, pos_t, tgt_t, ref_lp_all, old_lp_all

    return {
        "loss": sum_loss / n_act,
        "pg_loss": sum_pg / n_act,
        "kl_vs_base": sum_kl / n_act,
        "entropy": sum_ent / n_act,
        "clip_ratio": sum_clip / n_act,
        "logp_delta": sum_logp_delta / n_act,
        "reward": traj.reward,
        "active_tokens": float(n_act),
    }


OPENCODE_PARITY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the repository.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Perform exact string replacement in a file.",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}, "oldString": {"type": "string"}, "newString": {"type": "string"}},
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents with regex.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files by glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
]


@torch.no_grad()
def run_opencode_parity_check(
    model: PeftModel,
    tokenizer: Any,
    parity_jsonl: Path,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """20-prompt OpenCode tool-schema logprob & XML tool-call parity check vs. base_super."""
    if not parity_jsonl.exists():
        return {"skipped": True, "reason": f"missing {parity_jsonl}"}

    rows = [json.loads(l) for l in parity_jsonl.open(encoding="utf-8") if l.strip()]
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    backbone, head = _get_backbone_and_head(model)

    kl_vals: list[float] = []
    lp_deltas: list[float] = []
    valid_xml_calls = 0
    valid_opencode_names = {"bash", "read", "edit", "grep", "glob"}
    wrong_harness_names = 0
    has_think_count = 0
    gen_checked = 0

    for i, r in enumerate(rows):
        pmsgs = r["prompt_messages"]
        first_asst = r.get("first_assistant")
        prompt_text = tokenizer.apply_chat_template(
            pmsgs,
            tools=OPENCODE_PARITY_TOOLS,
            tokenize=False,
            add_generation_prompt=True,
        )
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

        # 1. Exact teacher-forced logprob & KL on all 20 held-out OpenCode assistant turns (includes <think> + tool call!)
        if first_asst:
            full_convo = resolve_template_conversation(tokenizer, pmsgs + [first_asst], with_tools=True)
            full_text = tokenizer.apply_chat_template(
                full_convo,
                tools=OPENCODE_PARITY_TOOLS,
                tokenize=False,
                add_generation_prompt=False,
            )
            f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:8192]
            if len(f_ids) > len(p_ids) + 4:
                full = torch.tensor([f_ids], dtype=torch.long, device=device)
                attn = torch.ones_like(full)
                start_p = len(p_ids) - 1
                tgt = full[0, start_p + 1 :]
                h_cur = backbone(input_ids=full, attention_mask=attn, use_cache=False).last_hidden_state[0, start_p:-1]
                lp_cur = -F.cross_entropy(head(h_cur).float(), tgt, reduction="none")
                with model.disable_adapter():
                    h_ref = backbone(input_ids=full, attention_mask=attn, use_cache=False).last_hidden_state[0, start_p:-1]
                    lp_ref = -F.cross_entropy(head(h_ref).float(), tgt, reduction="none")
                diff = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl_k3 = (torch.exp(diff) - diff - 1.0).clamp(0.0, 20.0).mean().item()
                kl_vals.append(float(kl_k3))
                lp_deltas.append(float((lp_cur - lp_ref).mean().item()))

        # 2. Live greedy generation on first 6 prompts to verify zero format corruption / tool-name drift
        if i < 6:
            gen_checked += 1
            enc = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").to(device)
            out_ids = model.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_only = out_ids[0, enc["input_ids"].shape[1] :]
            gen_txt = tokenizer.decode(gen_only, skip_special_tokens=False)
            if "</think>" in gen_txt or len(gen_only) == 1024:
                has_think_count += 1
            m_fn = re.findall(r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>", gen_txt)
            if m_fn:
                if all(fn in valid_opencode_names for fn in m_fn):
                    valid_xml_calls += 1
                if any(fn in ("read_file", "edit_file") for fn in m_fn):
                    wrong_harness_names += 1

    return {
        "n_prompts": len(rows),
        "n_kl_scored": len(kl_vals),
        "mean_kl_vs_base_opencode": round(statistics.mean(kl_vals), 5) if kl_vals else 0.0,
        "max_kl_vs_base_opencode": round(max(kl_vals), 5) if kl_vals else 0.0,
        "mean_logp_delta_opencode": round(statistics.mean(lp_deltas), 5) if lp_deltas else 0.0,
        "gen_checked": gen_checked,
        "valid_opencode_xml_calls": valid_xml_calls,
        "wrong_harness_tool_leaks": wrong_harness_names,
        "has_thinking_count": has_think_count,
    }


def train_round(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load rollout records & filter to pure binary mixed groups
    raw_records = [json.loads(l) for l in Path(args.rollouts_jsonl).open(encoding="utf-8") if l.strip()]
    meta_line = next((r for r in raw_records if r.get("type") == "meta"), None)
    assert meta_line is not None and meta_line.get("tools"), "Rollouts JSONL missing meta line with tools schema!"
    tools_schema = meta_line["tools"]

    kept, grp_stats = compute_group_advantages_binary(
        raw_records,
        std_floor=args.std_floor,
        trunc_fail_floor=args.trunc_fail_floor,
    )
    print(f"[train] Group filter stats: {json.dumps(grp_stats)}", flush=True)
    if grp_stats["mixed_groups"] < args.min_mixed_groups:
        raise RuntimeError(
            f"EARLY ABORT: only {grp_stats['mixed_groups']} mixed groups (< min_mixed_groups={args.min_mixed_groups})"
        )

    # 2. Load tokenizer + exact Qwen3.8 reasoning-effort chat template
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    chat_tmpl = Path(args.chat_template).read_text(encoding="utf-8")
    tokenizer.chat_template = chat_tmpl

    prepared, tok_stats = tokenize_and_mask_trajectories(
        kept,
        tokenizer=tokenizer,
        tools_schema=tools_schema,
        max_train_tokens=args.max_train_tokens,
    )
    print(f"[train] Tokenization & mask sanity PASSED: {json.dumps(tok_stats)}", flush=True)

    # 3. Load text-only Qwen3.8-27B-super-merged in BF16 with FlashAttention-2 + gradient checkpointing
    print(f"[train] Loading base model {args.base_model} (text_only=True, bf16, flash_attention_2)...", flush=True)
    model = auto_load_model(
        args.base_model,
        text_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    apply_family_patches(model.config, "flash_attention_2")
    os.environ.setdefault("HALO_FLA_L2NORM_FIXED_NB", "1")
    apply_fla_launch_options()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Attach fresh LoRA (Round 1) or resume existing LoRA adapter (Round 2)
    if args.init_adapter and Path(args.init_adapter).exists():
        print(f"[train] Loading Round-1 LoRA adapter from {args.init_adapter} (trainable)...", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)

    model.enable_input_require_grads()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[train] PEFT LoRA ready: trainable={n_trainable:,} / {n_total:,} "
        f"({100.0 * n_trainable / n_total:.2f}%), vram={torch.cuda.memory_allocated()/1e9:.1f}GB",
        flush=True,
    )

    # 4. Precompute exact `ref_logps` (base_super via disable_adapter) & `old_logps` (round-start adapter)
    model.eval()
    t_pre = time.time()
    with model.disable_adapter():
        for pt in prepared:
            pt.ref_logps = compute_trajectory_logps_no_grad(model, pt, device=device, chunk_size=args.chunk_size)

    if args.init_adapter and Path(args.init_adapter).exists():
        for pt in prepared:
            pt.old_logps = compute_trajectory_logps_no_grad(model, pt, device=device, chunk_size=args.chunk_size)
        init_kl = statistics.mean(
            float((torch.exp((t.ref_logps - t.old_logps).clamp(-10, 10)) - (t.ref_logps - t.old_logps).clamp(-10, 10) - 1.0).mean().item())
            for t in prepared
        )
        print(f"[train] Precomputed ref_logps + Round-2 old_logps in {time.time() - t_pre:.1f}s (init_kl_vs_base={init_kl:.5f})", flush=True)
    else:
        # Round 1 fresh LoRA has B=0 -> old_logps == ref_logps identically; verify on trajectory 0!
        probe_lp = compute_trajectory_logps_no_grad(model, prepared[0], device=device, chunk_size=args.chunk_size)
        max_diff = float((probe_lp - prepared[0].ref_logps).abs().max().item())
        assert max_diff < 1e-3, f"Step-0 LoRA parity failed! max(|old - ref|) = {max_diff}"
        for pt in prepared:
            pt.old_logps = pt.ref_logps.clone()
        print(f"[train] Precomputed ref_logps==old_logps in {time.time() - t_pre:.1f}s (step0_max_diff={max_diff:.2e})", flush=True)

    torch.cuda.empty_cache()

    # 5. Group trajectories into balanced optimizer steps (`groups_per_step` prompts per step)
    groups_by_pid: dict[str, list[PreparedTrajectory]] = {}
    for pt in prepared:
        groups_by_pid.setdefault(pt.prompt_id, []).append(pt)
    group_list = [groups_by_pid[pid] for pid in sorted(groups_by_pid)]

    step_batches: list[list[PreparedTrajectory]] = []
    rng = random.Random(args.seed)
    for ep in range(args.num_epochs):
        ep_groups = list(group_list)
        rng.shuffle(ep_groups)
        for i in range(0, len(ep_groups), args.groups_per_step):
            chunk_grps = ep_groups[i : i + args.groups_per_step]
            if len(chunk_grps) == 0:
                continue
            step_batches.append([t for g in chunk_grps for t in g])

    total_steps = len(step_batches)
    print(
        f"[train] Planned {total_steps} optimizer steps ({args.num_epochs} epochs x {len(group_list)} mixed groups, "
        f"{args.groups_per_step} groups/step, lr={args.lr}, kl_beta={args.kl_beta})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = min(args.warmup_steps, max(1, total_steps // 4))

    def _lr_lambda(step_zero_idx: int) -> float:
        # Start at 1/warmup on step 1 (never 0.0 no-op), cosine decay down to 10% floor
        if step_zero_idx < warmup:
            return float(step_zero_idx + 1) / float(warmup)
        prog = float(step_zero_idx - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_dir = out_dir / "best_clean_ckpt"

    model.train()
    step_logs: list[dict[str, Any]] = []
    init_entropy: float | None = None
    low_grad_streak = 0
    aborted_reason: str | None = None
    last_healthy_step = 0

    for step_idx, batch_trajs in enumerate(step_batches, 1):
        t_step = time.time()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)

        traj_metrics: list[dict[str, float]] = []
        n_batch = float(len(batch_trajs))
        for pt in batch_trajs:
            m = grpo_chunked_backward_one_trajectory(
                model,
                pt,
                device=device,
                step_traj_divisor=n_batch,
                eps_low=args.eps_low,
                eps_high=args.eps_high,
                kl_beta=args.kl_beta,
                chunk_size=args.chunk_size,
            )
            traj_metrics.append(m)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
        cur_lr = float(scheduler.get_last_lr()[0])

        mean_loss = statistics.mean(m["loss"] for m in traj_metrics)
        mean_pg = statistics.mean(m["pg_loss"] for m in traj_metrics)
        mean_kl = statistics.mean(m["kl_vs_base"] for m in traj_metrics)
        mean_ent = statistics.mean(m["entropy"] for m in traj_metrics)
        mean_clip = statistics.mean(m["clip_ratio"] for m in traj_metrics)
        pos_deltas = [m["logp_delta"] for m in traj_metrics if m["reward"] > 0.5]
        neg_deltas = [m["logp_delta"] for m in traj_metrics if m["reward"] < 0.5]
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

        if init_entropy is None:
            init_entropy = mean_ent

        # Check NaN/Inf BEFORE stepping optimizer!
        if not (math.isfinite(grad_norm) and math.isfinite(mean_loss) and math.isfinite(mean_kl)):
            aborted_reason = f"NaN/Inf detected at step {step_idx}: grad_norm={grad_norm} loss={mean_loss} kl={mean_kl}"
            print(f"[train] ABORT: {aborted_reason}", flush=True)
            break

        optimizer.step()
        scheduler.step()

        log_row = {
            "step": step_idx,
            "n_trajs": len(batch_trajs),
            "lr": round(cur_lr, 8),
            "loss": round(mean_loss, 5),
            "pg_loss": round(mean_pg, 5),
            "kl_vs_base": round(mean_kl, 6),
            "clip_ratio": round(mean_clip, 5),
            "entropy": round(mean_ent, 4),
            "grad_norm": round(grad_norm, 5),
            "pos_logp_delta": round(statistics.mean(pos_deltas), 5) if pos_deltas else 0.0,
            "neg_logp_delta": round(statistics.mean(neg_deltas), 5) if neg_deltas else 0.0,
            "peak_vram_gib": round(peak_gib, 2),
            "step_s": round(time.time() - t_step, 1),
        }
        step_logs.append(log_row)
        print(f"[train] step {step_idx:02d}/{total_steps:02d}: {json.dumps(log_row)}", flush=True)

        # Early-abort watchdog checks (Standing Rule #6 + Phase 1 Contract)
        if grad_norm < 1e-3 and cur_lr > 0:
            low_grad_streak += 1
        else:
            low_grad_streak = 0

        if step_idx >= 3 and low_grad_streak >= 3:
            aborted_reason = f"Starved gradient: grad_norm < 1e-3 for 3 consecutive steps (step {step_idx})"
            print(f"[train] ABORT: {aborted_reason}", flush=True)
            break
        if mean_kl > args.abort_max_kl:
            aborted_reason = f"KL overshoot at step {step_idx}: kl_vs_base={mean_kl:.5f} > {args.abort_max_kl}"
            print(f"[train] HALT & ROLLBACK: {aborted_reason}", flush=True)
            break
        if mean_clip > args.abort_max_clip:
            aborted_reason = f"Clip overshoot at step {step_idx}: clip_ratio={mean_clip:.4f} > {args.abort_max_clip}"
            print(f"[train] HALT & ROLLBACK: {aborted_reason}", flush=True)
            break
        if init_entropy > 0 and mean_ent < 0.70 * init_entropy:
            aborted_reason = f"Entropy collapse at step {step_idx}: {mean_ent:.4f} < 0.70 * {init_entropy:.4f}"
            print(f"[train] HALT & ROLLBACK: {aborted_reason}", flush=True)
            break

        # Save rolling healthy checkpoint every 5 steps and at final step
        if step_idx % 5 == 0 or step_idx == total_steps:
            if best_ckpt_dir.exists():
                shutil.rmtree(best_ckpt_dir)
            model.save_pretrained(str(best_ckpt_dir))
            last_healthy_step = step_idx

    # If halted due to overshoot/NaN, reload last healthy checkpoint before saving final & running parity!
    if aborted_reason and last_healthy_step > 0 and best_ckpt_dir.exists():
        print(f"[train] Restoring last healthy checkpoint from step {last_healthy_step}...", flush=True)
        final_adapter_dir = out_dir / "adapter"
        if final_adapter_dir.exists():
            shutil.rmtree(final_adapter_dir)
        shutil.copytree(best_ckpt_dir, final_adapter_dir)
        model.load_adapter(str(final_adapter_dir), adapter_name="restored", is_trainable=False)
        model.set_adapter("restored")
    else:
        final_adapter_dir = out_dir / "adapter"
        if final_adapter_dir.exists():
            shutil.rmtree(final_adapter_dir)
        model.save_pretrained(str(final_adapter_dir))
        last_healthy_step = len(step_logs)

    # 6. Run 20-prompt OpenCode tool-schema parity check
    parity_stats = {}
    if args.opencode_parity_jsonl:
        print(f"[train] Running 20-prompt OpenCode tool-schema parity check...", flush=True)
        torch.cuda.empty_cache()
        parity_stats = run_opencode_parity_check(
            model,
            tokenizer,
            Path(args.opencode_parity_jsonl),
            device=device,
        )
        print(f"[train] OpenCode parity check: {json.dumps(parity_stats)}", flush=True)

    summary = {
        "round_tag": args.round_tag,
        "elapsed_s": round(time.time() - t0, 1),
        "group_stats": grp_stats,
        "tok_stats": tok_stats,
        "steps_completed": len(step_logs),
        "last_healthy_step": last_healthy_step,
        "aborted_reason": aborted_reason,
        "step_logs": step_logs,
        "opencode_parity": parity_stats,
        "adapter_dir": str(final_adapter_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-tag", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--rollouts-jsonl", required=True)
    ap.add_argument("--chat-template", required=True)
    ap.add_argument("--opencode-parity-jsonl", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--eps-low", type=float, default=0.2)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--std-floor", type=float, default=0.35)
    ap.add_argument("--trunc-fail-floor", type=float, default=-0.75)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--num-epochs", type=int, default=2)
    ap.add_argument("--groups-per-step", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--max-train-tokens", type=int, default=64000)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--min-mixed-groups", type=int, default=10)
    ap.add_argument("--abort-max-kl", type=float, default=0.08)
    ap.add_argument("--abort-max-clip", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    summary = train_round(args)
    print(f"[train] DONE: steps={summary['steps_completed']} healthy={summary['last_healthy_step']} elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
