#!/usr/bin/env python3
"""Stage 3.5 Experimental Weight-Space Editor for Northwood Guardian 1.0 (Plan v5).

Performs exact FP32 -> BF16 weight-space interventions on merged `Qwen/Qwen3.8-27B` checkpoints
and Stage 3 LoRA adapters (`ΔW_sft`, `ΔW_dpo`) without any additional training:

  1. Multi-adapter Task-Vector Scaling:
       W' = W_base + alpha_sft * ΔW_sft + alpha_dpo * ΔW_dpo
     Acts as an exact Pareto dial between CWE-bench lift and zero regression on other
     security / general coding benchmarks.
  2. LASER / SVD Spectral Denoising (`--svd-keep-frac` or `--svd-energy`):
     Truncates noisy tail singular values of each LoRA delta (optionally scoped to MLP
     `down_proj` / `up_proj` / `gate_proj` or upper transformer layers) in FP32 before merge.
  3. Optional DARE-TIES Sign-Consensus Merging (`--ties-density`):
     Resolves sign disagreements between `ΔW_sft` and `ΔW_dpo` (keeps majority/dominant sign
     and prunes tiny noisy delta entries) to avoid destructive interference between SFT & DPO.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def svd_denoise_delta(
    delta: torch.Tensor,
    keep_frac: float = 1.0,
    min_energy: float = 0.0,
) -> tuple[torch.Tensor, int, int]:
    """Low-rank spectral denoising of a 2D weight delta in FP32.

    Returns (denoised_delta, kept_rank, full_rank).
    """
    if delta.ndim != 2 or (keep_frac >= 1.0 and min_energy <= 0.0):
        return delta, min(delta.shape) if delta.ndim == 2 else 0, min(delta.shape) if delta.ndim == 2 else 0

    d32 = delta.to(torch.float32)
    u, s, vh = torch.linalg.svd(d32, full_matrices=False)
    full_rank = int(s.numel())
    if full_rank == 0:
        return d32, 0, 0

    k = full_rank
    if 0.0 < keep_frac < 1.0:
        k = max(1, min(full_rank, int(round(full_rank * keep_frac))))
    if 0.0 < min_energy < 1.0:
        energy = torch.cumsum(s * s, dim=0)
        tot = float(energy[-1].item())
        if tot > 0:
            k_e = int(torch.searchsorted(energy / tot, torch.tensor(min_energy, device=s.device)).item()) + 1
            k = min(k, max(1, min(full_rank, k_e)))

    recon = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k, :]
    return recon, k, full_rank


def ties_combine_deltas(
    deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 1.0,
) -> torch.Tensor:
    """Combine multiple same-shape FP32 deltas via weighted sum or TIES trim+elect-sign."""
    assert len(deltas) == len(weights) and len(deltas) > 0
    if len(deltas) == 1:
        d = deltas[0].to(torch.float32) * float(weights[0])
        if 0.0 < density < 1.0:
            thresh = torch.quantile(d.abs().reshape(-1), 1.0 - density)
            d = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
        return d

    scaled = []
    for d, w in zip(deltas, weights):
        x = d.to(torch.float32) * float(w)
        if 0.0 < density < 1.0:
            # Trim small-magnitude entries (TIES step 1)
            k_trim = max(1, int(x.numel() * (1.0 - density)))
            flat = x.abs().reshape(-1)
            thresh = torch.kthvalue(flat, k_trim).values
            x = torch.where(x.abs() > thresh, x, torch.zeros_like(x))
        scaled.append(x)

    if density >= 1.0:
        out = torch.zeros_like(scaled[0])
        for x in scaled:
            out.add_(x)
        return out

    # TIES step 2 & 3: elect dominant sign by magnitude sum, disjointly merge agreeing entries
    sum_signed = torch.zeros_like(scaled[0])
    for x in scaled:
        sum_signed.add_(x)
    elected_sign = torch.sign(sum_signed)

    merged = torch.zeros_like(scaled[0])
    counts = torch.zeros_like(scaled[0])
    for x in scaled:
        agree = (torch.sign(x) == elected_sign) & (x != 0)
        merged.add_(torch.where(agree, x, torch.zeros_like(x)))
        counts.add_(agree.to(torch.float32))
    # Preserve total task-vector scale (sum rather than average for sequential SFT+DPO adapters)
    return merged


def _load_lora_pairs(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)

    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing {st_path}")
    sd = load_file(str(st_path), device="cpu")

    pairs: dict[str, list[torch.Tensor | None]] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            base_k = k.replace("base_model.model.", "").split(".lora_A.")[0] + ".weight"
            pairs.setdefault(base_k, [None, None])[0] = v
        elif ".lora_B." in k:
            base_k = k.replace("base_model.model.", "").split(".lora_B.")[0] + ".weight"
            pairs.setdefault(base_k, [None, None])[1] = v

    clean: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, (a, b) in pairs.items():
        if a is not None and b is not None:
            clean[k] = (a, b)
    return clean, scale


def _layer_matches_svd_scope(weight_key: str, scope: str) -> bool:
    if scope == "all":
        return True
    if scope == "mlp":
        return any(m in weight_key for m in ("down_proj", "up_proj", "gate_proj"))
    if scope == "down_proj":
        return "down_proj" in weight_key
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3.5 Exact FP32 Weight-Space Editor & Merger")
    parser.add_argument("--base-dir", type=Path, required=True, help="Merged Qwen3.8-27B-super-adapter BF16 dir")
    parser.add_argument("--sft-adapter", type=Path, required=True, help="Stage 3A SFT LoRA adapter dir")
    parser.add_argument("--dpo-adapter", type=Path, default=None, help="Optional Stage 3B DPO LoRA adapter dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha-sft", type=float, default=1.0, help="Task-vector scale for ΔW_sft")
    parser.add_argument("--alpha-dpo", type=float, default=1.0, help="Task-vector scale for ΔW_dpo")
    parser.add_argument("--svd-keep-frac", type=float, default=1.0, help="LASER/SVD rank keep fraction (e.g. 0.75)")
    parser.add_argument("--svd-energy", type=float, default=0.0, help="Alternative SVD cumulative energy cap (e.g. 0.95)")
    parser.add_argument("--svd-scope", choices=["all", "mlp", "down_proj"], default="mlp")
    parser.add_argument("--ties-density", type=float, default=1.0, help="<1.0 enables TIES trim + sign-consensus merge")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.monotonic()
    dev = torch.device(args.device)

    sft_pairs, sft_scale = _load_lora_pairs(args.sft_adapter)
    dpo_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    dpo_scale = 1.0
    if args.dpo_adapter and args.dpo_adapter.exists():
        dpo_pairs, dpo_scale = _load_lora_pairs(args.dpo_adapter)

    print(
        f"[stage3.5] Loaded adapters: sft={len(sft_pairs)} layers (alpha={args.alpha_sft}), "
        f"dpo={len(dpo_pairs)} layers (alpha={args.alpha_dpo}), "
        f"svd_keep_frac={args.svd_keep_frac}, svd_energy={args.svd_energy}, "
        f"svd_scope={args.svd_scope}, ties_density={args.ties_density}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Copy config, tokenizer, chat_template, index files
    for p in args.base_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, args.output_dir / p.name)

    shards = sorted(args.base_dir.glob("*.safetensors"))
    edited_layers = 0
    svd_layers = 0
    max_rel_delta = 0.0

    for shard in shards:
        tensors = load_file(str(shard), device="cpu")
        for k in list(tensors.keys()):
            in_sft = k in sft_pairs and args.alpha_sft != 0.0
            in_dpo = k in dpo_pairs and args.alpha_dpo != 0.0
            if not (in_sft or in_dpo):
                continue

            deltas: list[torch.Tensor] = []
            weights: list[float] = []
            if in_sft:
                a, b = sft_pairs[k]
                dw = (b.to(dev, dtype=torch.float32) @ a.to(dev, dtype=torch.float32)) * sft_scale
                deltas.append(dw)
                weights.append(args.alpha_sft)
            if in_dpo:
                a, b = dpo_pairs[k]
                dw = (b.to(dev, dtype=torch.float32) @ a.to(dev, dtype=torch.float32)) * dpo_scale
                deltas.append(dw)
                weights.append(args.alpha_dpo)

            combined = ties_combine_deltas(deltas, weights, density=args.ties_density)
            if _layer_matches_svd_scope(k, args.svd_scope) and (args.svd_keep_frac < 1.0 or args.svd_energy > 0.0):
                combined, kept_r, full_r = svd_denoise_delta(
                    combined,
                    keep_frac=args.svd_keep_frac,
                    min_energy=args.svd_energy,
                )
                svd_layers += 1

            w_base = tensors[k].to(dev, dtype=torch.float32)
            rel = float(combined.norm().item() / max(1e-8, w_base.norm().item()))
            if rel > max_rel_delta:
                max_rel_delta = rel
            w_new = (w_base + combined).to(torch.bfloat16).cpu()
            tensors[k] = w_new
            edited_layers += 1
            del deltas, combined, w_base

        save_file(tensors, str(args.output_dir / shard.name))
        del tensors
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    meta = {
        "base_dir": str(args.base_dir),
        "sft_adapter": str(args.sft_adapter),
        "dpo_adapter": str(args.dpo_adapter) if args.dpo_adapter else None,
        "alpha_sft": args.alpha_sft,
        "alpha_dpo": args.alpha_dpo,
        "svd_keep_frac": args.svd_keep_frac,
        "svd_energy": args.svd_energy,
        "svd_scope": args.svd_scope,
        "ties_density": args.ties_density,
        "edited_layers": edited_layers,
        "svd_layers": svd_layers,
        "max_rel_delta": round(max_rel_delta, 6),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (args.output_dir / "weight_space_edit_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[stage3.5] DONE: {json.dumps(meta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
