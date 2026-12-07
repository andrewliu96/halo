#!/usr/bin/env python3
"""Stage 5B Little Risk v2 — Eval-Only Gate 1 Multi-Checkpoint Shootout on Modal 1x H200 ($4.99/hr).

Scores all Gate 1 candidates apples-to-apples against `base_super` on the exact Stage 5B validation suite
(`native_opencode` 56 segs, `guardian_served` 24 segs, `val_contrast` 27 segs / 6 held-out groups,
mid-turn `<tool_call>` logp + `<|im_end|>` prob drift, and 20-prompt + 6/6 XML OpenCode parity):
  1. `base_super` (reference anchor; populates CPU `ref_h_cache` for zero-overhead exact full-vocab KL)
  2. `little-risk-mid@1.00` (Step 25 — cross-cloud parity check vs HF v2b)
  3. `little-risk-v2c` (Step 50) @ alpha in {0.50, 0.75, 0.85, 1.00}
  4. `br2-low-kl` (`big-risk-r2-soup`) @ alpha in {0.25, 0.35, 0.50, 0.65}
  5. Exact lossless `r=64, lora_alpha=128` weight-space blends `W_base + w1*Delta_LR + w2*Delta_BR2`
     over (w1, w2) in {(1.00, 0.25), (0.75, 0.35), (1.00, 0.35), (0.50, 0.50), (0.75, 0.50)}

Syncs `little-risk-v2c-soup/`, `little-risk-v2c-gate1-winner/` (if distinct from pure LR soup), and
`little-risk-v2c_gate1_shootout.json` directly back to `hf://buckets/northwoodsystems/halo-runs/checkpoints/stage5b-little-risk/`.
"""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal

APP_NAME = "northwood-guardian-stage5b-shootout"
VOLUME_NAME = "northwood-guardian-eval-cache"
SECRET_NAME = "northwood-eval-secrets"
HF_BUCKET = "northwoodsystems/halo-runs"
STAGE5B_BUCKET_URI = f"hf://buckets/{HF_BUCKET}/checkpoints/stage5b-little-risk"
BR2_BUCKET_URI = f"hf://buckets/{HF_BUCKET}/checkpoints/stage4c-antigravity/big-risk-r2-soup"

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

_LOCAL_IGNORE = [
    ".git",
    "__pycache__",
    "*.pyc",
    ".venv",
    "outputs",
    "checkpoints",
    "wandb",
    "*.parquet",
    "*.safetensors",
    "*.pt",
    "*.bin",
    "*.tar.gz",
]

# Reuse identical base layers as stage4b_antigravity_modal.py's train_image for instant cached builds!
shootout_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade-strategy only-if-needed 'typing_extensions>=4.14' 'aiohttp>=3.12'",
    )
    .add_local_dir(str(REPO_ROOT), remote_path="/workspace", ignore=_LOCAL_IGNORE, copy=True)
    .run_commands(
        'PYTHONPATH=/workspace python3 -c "import torch, flash_attn, peft, transformers, halo; import guardian.stage4c_antigravity_trainer; print(\'STAGE5B SHOOTOUT IMAGE OK:\', torch.__version__, transformers.__version__)"'
    )
)


def _run(cmd: list[str], desc: str) -> None:
    print(f"[shootout] {desc}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _build_val_rows_only(
    *,
    data_dir: Path,
    tokenizer_src: str,
    max_row_tokens: int = 62000,
    seed: int = 20261206,
) -> dict[str, list[dict[str, Any]]]:
    """Build exact Stage 5B validation rows bit-for-bit identically to stage4c_antigravity_trainer.build_stage4c_rows."""
    import torch
    from transformers import AutoTokenizer

    from guardian import stage4b_antigravity_hybrid_data as HD
    from guardian import stage4b_antigravity_hybrid_trainer as HT
    from guardian import stage4c_antigravity_data as D4C
    from guardian import stage4c_antigravity_trainer as T4C
    from halo.data.chat_render import resolve_template_conversation

    val_eps, meta_v = T4C._load_jsonl_with_meta(data_dir / "lr_val_episodes.jsonl")
    val_contrast_eps, meta_vc = T4C._load_jsonl_with_meta(data_dir / "lr_val_contrast_episodes.jsonl")

    guardian_tools = meta_v.get("tools") or meta_vc.get("tools")
    opencode_tools = meta_v.get("opencode_tools") or meta_vc.get("opencode_tools") or D4C.OPENCODE_TOOLS_FULL
    assert isinstance(guardian_tools, list) and len(guardian_tools) >= 3

    tok = AutoTokenizer.from_pretrained(tokenizer_src)
    tok.chat_template = T4C.TEMPLATE.read_text(encoding="utf-8")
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
            return ep["messages"], opencode_tools
        if target_dialect == HD.OPENCODE:
            return HD.opencode_view(ep["messages"], ep.get("workdir") or "/src"), opencode_tools
        return ep["messages"], guardian_tools

    def render_episode_segments(
        ep: dict[str, Any],
        target_dialect: str,
        rng: random.Random,
        allow_untrainable: bool = False,
    ) -> list[dict[str, Any]]:
        msgs, tools = resolve_messages_and_tools(ep, target_dialect)
        n_turns = sum(1 for m in msgs if m["role"] == "assistant")
        k0 = HD.choose_initial_k(msgs)
        for k in range(k0, 6):
            bounds = HD.segment_bounds(n_turns, k, rng)
            built: list[dict[str, Any]] = []
            hit_over_cap = False
            for a, b in bounds:
                view, sup = HD.segment_view(msgs, a, b, allow_untrainable=allow_untrainable)
                res = make_row(view, sup, tools)
                if res is None:
                    continue
                ids, mask, st = res
                if st == "over_cap":
                    hit_over_cap = True
                    break
                if st != "ok":
                    continue
                built.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.int32),
                        "loss_mask": torch.tensor(mask, dtype=torch.bool),
                        "segment": (a, b),
                        "total_turns": n_turns,
                    }
                )
            if not hit_over_cap:
                return built
        return []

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
    return val_rows


@app.function(
    image=shootout_image,
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=2700,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
def run_gate1_shootout_remote(
    max_safe_kl: float = 0.006,
    oc_soup_weight: float = 0.85,
    lr_alphas: tuple[float, ...] = (0.50, 0.75, 0.85, 1.00),
    br2_alphas: tuple[float, ...] = (0.25, 0.35, 0.50, 0.65),
    blend_grid: tuple[tuple[float, float], ...] = (
        (1.00, 0.25),
        (0.75, 0.35),
        (1.00, 0.35),
        (0.50, 0.50),
        (0.75, 0.50),
    ),
) -> dict[str, Any]:
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    os.environ["HF_HOME"] = "/vol/hf"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HALO_FLA_L2NORM_FIXED_NB"] = "1"
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONPATH"] = "/workspace"
    os.environ.pop("FLA_DISABLE_BACKEND_DISPATCH", None)

    import torch
    import torch.nn.functional as F
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    import halo  # noqa: F401
    from guardian import stage4b_antigravity_hybrid_trainer as HT
    from guardian import stage4c_antigravity_trainer as T4C
    from halo.configs.script_arguments import ModelArguments
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.kernels.fla_launch import apply_fla_launch_options
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.parallel.peft_setup import build_peft_model, configure_adapter_training
    from halo.runtime.process_group import init_distributed

    apply_fla_launch_options()
    t0 = time.time()
    vol.reload()

    base_dir = Path("/vol/models/qwen3.8-27b-super-merged")
    assert (base_dir / "config.json").exists(), f"Missing cached base at {base_dir}"

    work = Path("/tmp/shootout")
    if work.exists():
        shutil.rmtree(work)
    data_dir = work / "data"
    adap_dir = work / "adapters"
    out_dir = work / "out"
    for d in (data_dir, adap_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Pull validation JSONLs + the 3 adapters directly from HF Bucket
    for fname in ("lr_val_episodes.jsonl", "lr_val_contrast_episodes.jsonl", "opencode_parity20.jsonl"):
        _run(
            ["hf", "buckets", "cp", f"{STAGE5B_BUCKET_URI}/stage_lr/{fname}", str(data_dir / fname)],
            f"download {fname}",
        )
    mid_dir = adap_dir / "little-risk-mid"
    lr_dir = adap_dir / "little-risk-v2c-raw"
    br2_dir = adap_dir / "big-risk-r2-soup"
    _run(["hf", "buckets", "sync", f"{STAGE5B_BUCKET_URI}/little-risk-mid", str(mid_dir)], "sync little-risk-mid")
    _run(["hf", "buckets", "sync", f"{STAGE5B_BUCKET_URI}/little-risk-v2c-raw", str(lr_dir)], "sync little-risk-v2c-raw")
    _run(["hf", "buckets", "sync", BR2_BUCKET_URI, str(br2_dir)], "sync big-risk-r2-soup")
    dl_s = round(time.time() - t0, 1)
    print(f"[shootout] Downloads done in {dl_s}s", flush=True)

    # 2. Build exact Stage 5B validation rows on CPU (~5s)
    t_rows = time.time()
    val_rows = _build_val_rows_only(data_dir=data_dir, tokenizer_src=str(base_dir), max_row_tokens=62000, seed=20261206)
    val_counts = {k: len(v) for k, v in val_rows.items()}
    print(f"[shootout] Val rows built in {time.time() - t_rows:.1f}s: {val_counts}", flush=True)

    # 3. Load cached BF16 base_super on H200 and wrap in r=32, lora_alpha=64 PEFT
    t_load = time.time()
    init_distributed()
    model, _tok = load_distributed_model(
        str(base_dir),
        ParallelismConfig(),
        torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="flash_attention_2",
    )
    model.config.use_cache = False

    def _wrap_peft(base_m: Any, r: int, alpha: int) -> Any:
        margs = ModelArguments(
            model_name_or_path=str(base_dir),
            use_peft=True,
            lora_r=r,
            lora_alpha=alpha,
            lora_dropout=0.0,
            lora_target_modules=T4C.LORA_TARGETS,
            lora_task_type="CAUSAL_LM",
        )
        pcfg = configure_adapter_training(
            SimpleNamespace(unfreeze_layers_patterns=None, freeze_layers_patterns=None),
            base_m,
            margs,
            "CAUSAL_LM",
        )
        if hasattr(pcfg, "exclude_modules") and not pcfg.exclude_modules:
            pcfg.exclude_modules = r".*visual.*"
        pm, _ = build_peft_model(base_m, pcfg, SimpleNamespace(gradient_checkpointing=False, bf16=True))
        for p in pm.parameters():
            if p.requires_grad:
                p.data = p.data.to(device=torch.device("cuda:0"), dtype=torch.float32)
        return pm

    model = _wrap_peft(model, r=32, alpha=64)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    tokenizer.chat_template = T4C.TEMPLATE.read_text(encoding="utf-8")
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    tc_toks = tokenizer("<tool_call>", add_special_tokens=False)["input_ids"]
    tool_call_id: int | None = int(tc_toks[0]) if len(tc_toks) == 1 else None
    print(f"[shootout] Model ready in {time.time() - t_load:.1f}s (GPU: {torch.cuda.get_device_name(0)})", flush=True)

    def _load_adapter(pm: Any, src_dir: Path) -> None:
        raw_state = load_file(str(src_dir / "adapter_model.safetensors"))
        cur_keys = set(get_peft_model_state_dict(pm).keys())
        remapped: dict[str, Any] = {}
        for k, v in raw_state.items():
            if k in cur_keys:
                remapped[k] = v
            else:
                alt = k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.")
                alt2 = k.replace("base_model.model.layers.", "base_model.model.model.language_model.layers.")
                remapped[alt if alt in cur_keys else (alt2 if alt2 in cur_keys else k)] = v
        incomp = set_peft_model_state_dict(pm, remapped)
        unexp = list(getattr(incomp, "unexpected_keys", []) or [])
        assert not unexp and len(remapped) == len(cur_keys), (
            f"Adapter key mismatch for {src_dir}: unexp={len(unexp)} matched={len(remapped)} expected={len(cur_keys)}"
        )
        for p in pm.parameters():
            if p.requires_grad:
                p.data = p.data.to(device=device, dtype=torch.float32)

    ref_h_cache: dict[tuple[str, int], torch.Tensor] = {}

    @torch.no_grad()
    def evaluate_suite(
        tag: str,
        *,
        eval_m: Any,
        include_full_vocab_kl: bool = True,
        populate_ref_cache: bool = False,
        kl_max_rows: int = 8,
        skip_oc_view: bool = True,
    ) -> dict[str, Any]:
        t_ev = time.time()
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
                    del out_p, h_pol, ids, mask, pos, tgt, attn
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
            do_cache_ref = populate_ref_cache and kind in ("native_opencode", "guardian_served")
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
                if (do_kl or do_cache_ref) and vi < kl_max_rows:
                    sub_pos = pos[:: max(1, int(pos.numel() // 1024))] if pos.numel() > 1536 else pos
                    ckey = (kind, vi)
                    if do_cache_ref and ckey not in ref_h_cache:
                        ref_h_cache[ckey] = h_pol.index_select(0, sub_pos).detach().cpu().clone()
                    if do_kl:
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
                del out_p, h_pol, ids, mask, pos, tgt, attn
            if tok_cnt:
                res[f"val_nll_{kind}"] = round(nll_sum / tok_cnt, 5)
            if kl_tok:
                res[f"full_vocab_kl_{kind}"] = round(kl_sum / kl_tok, 6)
        if mid_tc_cnt:
            res["mid_turn_tool_call_logp"] = round(mid_tc_logp_sum / mid_tc_cnt, 5)
        if mid_eos_cnt:
            res["mid_turn_im_end_prob"] = round(mid_eos_prob_sum / mid_eos_cnt, 6)
        torch.cuda.empty_cache()
        print(f"[eval:{tag}] ({time.time() - t_ev:.1f}s) {json.dumps(res)}", flush=True)
        return res

    def _save_adapter_verified(pm: Any, name: str, upload: bool = True) -> tuple[Path, dict[str, Any]]:
        ckpt_dir = out_dir / name
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        pm.save_pretrained(str(ckpt_dir), safe_serialization=True)
        verify = HT._tag_and_verify_adapter(ckpt_dir, base_dir, f"stage5b-{name}", pm)
        print(f"[save:{name}] verified: {json.dumps(verify)}", flush=True)
        if upload:
            _run(["hf", "buckets", "sync", str(ckpt_dir), f"{STAGE5B_BUCKET_URI}/{name}"], f"upload {name}")
        return ckpt_dir, verify

    evals: dict[str, Any] = {}
    gate1_shootout: dict[str, Any] = {}
    parity_results: dict[str, Any] = {}
    saved_ckpts: dict[str, Any] = {}
    parity_jsonl = data_dir / "opencode_parity20.jsonl"

    # A. base_super anchor (populates CPU ref_h_cache for ALL subsequent candidates!)
    with model.disable_adapter():
        evals["base_super"] = evaluate_suite(
            "base_super",
            eval_m=model,
            include_full_vocab_kl=False,
            populate_ref_cache=True,
            skip_oc_view=False,
        )
    print(f"[shootout] Populated ref_h_cache with {len(ref_h_cache)} tensors", flush=True)

    def _record_g1(cname: str, metrics: dict[str, Any], meta_info: dict[str, Any]) -> dict[str, Any]:
        sc = T4C.score_gate1_candidate(
            metrics,
            evals["base_super"],
            max_safe_kl=max_safe_kl,
            oc_weight=oc_soup_weight,
        )
        gate1_shootout[cname] = {**meta_info, **sc}
        print(f"[score:{cname}] {json.dumps(gate1_shootout[cname])}", flush=True)
        return gate1_shootout[cname]

    # B. Step 25 parity check (little-risk-mid@1.00)
    _load_adapter(model, mid_dir)
    evals["little-risk-mid@1.00"] = evaluate_suite("little-risk-mid@1.00", eval_m=model, include_full_vocab_kl=True, skip_oc_view=True)
    _record_g1("little-risk-mid@1.00", evals["little-risk-mid@1.00"], {"family": "little_risk_mid", "alpha": 1.0})

    # C. Step 50 Little Risk v2c alpha sweep
    _load_adapter(model, lr_dir)
    lr_full_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    lr_b_snap = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and "lora_B" in name
    }
    lr_soup_table: dict[str, dict[str, Any]] = {}
    for a in lr_alphas:
        T4C.scale_lora_b_from_snapshot(model, lr_b_snap, a)
        a_key = f"{a:.2f}"
        ev = evaluate_suite(f"little-risk-v2c@{a_key}", eval_m=model, include_full_vocab_kl=True, skip_oc_view=True)
        lr_soup_table[a_key] = ev
        evals[f"little-risk-v2c@{a_key}"] = ev
        _record_g1(f"little-risk-v2c@{a_key}", ev, {"family": "little_risk", "alpha": float(a)})

    best_lr_alpha = T4C.pick_best_soup_alpha(
        lr_soup_table,
        evals["base_super"],
        max_safe_kl=max_safe_kl,
        oc_weight=oc_soup_weight,
        contrastive_soup=True,
    )
    print(f"[shootout] Best pure Little Risk alpha = {best_lr_alpha:.2f}", flush=True)

    # Save & parity-check little-risk-v2c-soup (and raw@1.00 if distinct)
    T4C.scale_lora_b_from_snapshot(model, lr_b_snap, best_lr_alpha)
    ckpt_s, vinfo_s = _save_adapter_verified(model, "little-risk-v2c-soup", upload=True)
    saved_ckpts["little-risk-v2c-soup"] = {"alpha": best_lr_alpha, "bucket_uri": f"{STAGE5B_BUCKET_URI}/little-risk-v2c-soup", **vinfo_s}
    parity_results["little-risk-v2c-soup"] = HT._eval_opencode_parity(model, tokenizer, parity_jsonl, device)
    print(f"[parity:little-risk-v2c-soup] {json.dumps(parity_results['little-risk-v2c-soup'])}", flush=True)
    if abs(best_lr_alpha - 1.0) > 1e-6:
        T4C.scale_lora_b_from_snapshot(model, lr_b_snap, 1.0)
        parity_results["little-risk-v2c-raw"] = HT._eval_opencode_parity(model, tokenizer, parity_jsonl, device)
        print(f"[parity:little-risk-v2c-raw] {json.dumps(parity_results['little-risk-v2c-raw'])}", flush=True)

    # D. BR2 low-KL sweep (big-risk-r2-soup scaled down to <= 0.006 KL)
    _load_adapter(model, br2_dir)
    br2_full_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    br2_b_snap = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and "lora_B" in name
    }
    br2_cands: list[tuple[float, dict[str, Any]]] = []
    for ba in br2_alphas:
        T4C.scale_lora_b_from_snapshot(model, br2_b_snap, ba)
        ev = evaluate_suite(f"br2-low-kl@{ba:.2f}", eval_m=model, include_full_vocab_kl=True, skip_oc_view=True)
        evals[f"br2-low-kl@{ba:.2f}"] = ev
        sc = _record_g1(f"br2-low-kl@{ba:.2f}", ev, {"family": "br2_low_kl", "alpha": float(ba)})
        br2_cands.append((ba, sc))

    # Pre-stage best clean r=32 BR2 candidate locally (and parity-check it!) BEFORE unloading r=32 -> r=64
    br2_pool = [x for x in br2_cands if x[1]["passes_all"]] or [x for x in br2_cands if x[1]["kl_ok"] and x[1]["nll_ok"] and x[1]["eos_ok"]] or [x for x in br2_cands if x[1]["kl_ok"]] or br2_cands
    best_br2_alpha = max(br2_pool, key=lambda x: x[1]["composite_score"])[0]
    T4C.scale_lora_b_from_snapshot(model, br2_b_snap, best_br2_alpha)
    br2_best_local_dir, br2_best_vinfo = _save_adapter_verified(model, "br2-low-kl-best-r32", upload=False)
    parity_results[f"br2-low-kl@{best_br2_alpha:.2f}"] = HT._eval_opencode_parity(model, tokenizer, parity_jsonl, device)
    print(f"[parity:br2-low-kl@{best_br2_alpha:.2f}] {json.dumps(parity_results[f'br2-low-kl@{best_br2_alpha:.2f}'])}", flush=True)

    # E. Exact lossless r=64, lora_alpha=128 weight-space blends: W_base + w1*Delta_LR + w2*Delta_BR2
    base_unloaded = model.unload()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    blend_model = _wrap_peft(base_unloaded, r=64, alpha=128)
    for w1, w2 in blend_grid:
        cat_state = T4C.build_concat_r64_state(lr_full_state, br2_full_state, w1, w2)
        set_peft_model_state_dict(blend_model, cat_state)
        for p in blend_model.parameters():
            if p.requires_grad:
                p.data = p.data.to(device=device, dtype=torch.float32)
        btag = f"blend-lr{w1:.2f}-br2_{w2:.2f}"
        ev = evaluate_suite(btag, eval_m=blend_model, include_full_vocab_kl=True, skip_oc_view=True)
        evals[btag] = ev
        _record_g1(btag, ev, {"family": "blended_r64", "w1_lr": float(w1), "w2_br2": float(w2)})

    # F. Select overall Gate 1 winner across all 3 families (passing all gates first)
    all_cands = list(gate1_shootout.items())
    passing_cands = [x for x in all_cands if x[1]["passes_all"]]
    pool_cands = (
        passing_cands
        or [x for x in all_cands if x[1]["kl_ok"] and x[1]["nll_ok"] and x[1]["eos_ok"]]
        or [x for x in all_cands if x[1]["kl_ok"]]
        or all_cands
    )
    gate1_winner_name, winner_info = max(pool_cands, key=lambda x: x[1]["composite_score"])
    print(f"[shootout] OVERALL GATE 1 WINNER: {gate1_winner_name} -> {json.dumps(winner_info)}", flush=True)

    # Materialize & upload overall winner if distinct from pure little-risk-v2c-soup
    if winner_info["family"] == "blended_r64":
        w1, w2 = float(winner_info["w1_lr"]), float(winner_info["w2_br2"])
        cat_state = T4C.build_concat_r64_state(lr_full_state, br2_full_state, w1, w2)
        set_peft_model_state_dict(blend_model, cat_state)
        for p in blend_model.parameters():
            if p.requires_grad:
                p.data = p.data.to(device=device, dtype=torch.float32)
        _ckpt_w, vinfo_w = _save_adapter_verified(blend_model, "little-risk-v2c-gate1-winner", upload=True)
        saved_ckpts["little-risk-v2c-gate1-winner"] = {
            "winner_tag": gate1_winner_name,
            "bucket_uri": f"{STAGE5B_BUCKET_URI}/little-risk-v2c-gate1-winner",
            **vinfo_w,
        }
        parity_results["little-risk-v2c-gate1-winner"] = HT._eval_opencode_parity(blend_model, tokenizer, parity_jsonl, device)
        print(f"[parity:little-risk-v2c-gate1-winner] {json.dumps(parity_results['little-risk-v2c-gate1-winner'])}", flush=True)
    elif winner_info["family"] == "br2_low_kl":
        # Upload clean r=32 br2-low-kl adapter directly!
        assert abs(float(winner_info["alpha"]) - best_br2_alpha) < 1e-6, "Winner BR2 alpha mismatch"
        _run(
            ["hf", "buckets", "sync", str(br2_best_local_dir), f"{STAGE5B_BUCKET_URI}/little-risk-v2c-gate1-winner"],
            "upload br2-low-kl winner",
        )
        saved_ckpts["little-risk-v2c-gate1-winner"] = {
            "winner_tag": gate1_winner_name,
            "bucket_uri": f"{STAGE5B_BUCKET_URI}/little-risk-v2c-gate1-winner",
            **br2_best_vinfo,
        }
        parity_results["little-risk-v2c-gate1-winner"] = parity_results[f"br2-low-kl@{best_br2_alpha:.2f}"]
    else:
        # Also run parity on top blended candidate if one passed all gates (informative for comparison!)
        blended_passing = [x for x in all_cands if x[1]["family"] == "blended_r64" and x[1]["passes_all"]]
        if blended_passing:
            top_b_name, top_b_info = max(blended_passing, key=lambda x: x[1]["composite_score"])
            w1, w2 = float(top_b_info["w1_lr"]), float(top_b_info["w2_br2"])
            cat_state = T4C.build_concat_r64_state(lr_full_state, br2_full_state, w1, w2)
            set_peft_model_state_dict(blend_model, cat_state)
            for p in blend_model.parameters():
                if p.requires_grad:
                    p.data = p.data.to(device=device, dtype=torch.float32)
            parity_results[top_b_name] = HT._eval_opencode_parity(blend_model, tokenizer, parity_jsonl, device)
            print(f"[parity:{top_b_name}] {json.dumps(parity_results[top_b_name])}", flush=True)

    result = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "dl_s": dl_s,
        "val_counts": val_counts,
        "max_safe_kl": max_safe_kl,
        "oc_soup_weight": oc_soup_weight,
        "best_lr_alpha": best_lr_alpha,
        "best_br2_alpha": best_br2_alpha,
        "gate1_winner": gate1_winner_name,
        "gate1_winner_info": winner_info,
        "passing_count": len(passing_cands),
        "total_candidates": len(all_cands),
        "gate1_shootout": gate1_shootout,
        "evals": evals,
        "opencode_parity": parity_results,
        "saved": saved_ckpts,
    }
    summary_path = out_dir / "little-risk-v2c_gate1_shootout.json"
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _run(
        ["hf", "buckets", "cp", str(summary_path), f"{STAGE5B_BUCKET_URI}/little-risk-v2c_gate1_shootout.json"],
        "upload shootout JSON",
    )
    print(f"[shootout] COMPLETE in {result['elapsed_s']}s | winner={gate1_winner_name}", flush=True)
    return result


@app.local_entrypoint()
def main(
    out_json: str = "/Users/andrewliu/dev/northwood-guardian-training/eval/results/stage5b_little_risk/run_v2c/little-risk-v2c_gate1_shootout.json",
) -> None:
    result = run_gate1_shootout_remote.remote()
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== GATE 1 SHOOTOUT SAVED TO {out_p} ===")
    print(f"Elapsed: {result['elapsed_s']}s | Passing: {result['passing_count']}/{result['total_candidates']} | Winner: {result['gate1_winner']}")
    for cname, sc in result["gate1_shootout"].items():
        flag = "PASS" if sc["passes_all"] else "FAIL"
        print(
            f"  {cname:26s} | {flag} | kl={sc['max_kl']:.5f} | cm_d={sc['val_contrast_margin_delta']:+.5f} ({sc['val_contrast_group_wins']}) "
            f"| d_oc={sc['delta_nll_oc']:+.5f} | d_gd={sc['delta_nll_gd']:+.5f} "
            f"| tc_d={sc['mid_turn_tool_call_logp_delta']:+.5f} | eos_d={sc['mid_turn_im_end_prob_delta']:+.6f} | comp={sc['composite_score']:+.5f}"
        )
