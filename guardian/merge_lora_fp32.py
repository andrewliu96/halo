#!/usr/bin/env python3
"""Exact FP32->BF16 shard-by-shard LoRA merge on GPU (zero quantization drift).

Merges any PEFT LoRA adapter (`adapter_model.safetensors` + `adapter_config.json`)
into a base model (`Qwen/Qwen3.8-27B` or local merged checkpoint) in exact FP32
(`W + (alpha / r) * (B @ A)`) before casting back to the base tensor's dtype.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def resolve_model_dir(path_or_repo: str, local_only: bool = False) -> Path:
    p = Path(path_or_repo)
    if p.is_dir():
        return p
    return Path(snapshot_download(path_or_repo, local_files_only=local_only))


def strip_adapter_key_to_base(key: str, base_keys: set[str]) -> tuple[str, str]:
    """Map PEFT adapter key -> (target_weight_key, 'A'|'B'), handling common PEFT prefixes."""
    if key.endswith(".lora_A.weight"):
        side = "A"
        stem = key[: -len(".lora_A.weight")]
    elif key.endswith(".lora_B.weight"):
        side = "B"
        stem = key[: -len(".lora_B.weight")]
    else:
        raise ValueError(f"Unhandled adapter key: {key}")

    candidates = [stem + ".weight"]
    for prefix in ("base_model.model.", "base_model.model.model."):
        if stem.startswith(prefix):
            stripped = stem[len(prefix) :]
            candidates.append(stripped + ".weight")
            if not stripped.startswith("model."):
                candidates.append("model." + stripped + ".weight")
            if not stripped.startswith("model.language_model."):
                candidates.append("model.language_model." + stripped + ".weight")
    for cand in candidates:
        if cand in base_keys:
            return cand, side
    raise KeyError(
        f"Could not match adapter key '{key}' to any base weight key (tried {candidates[:4]})"
    )


def merge_lora_exact(
    base_model: str,
    adapter: str,
    out_dir: Path,
    device: str = "cuda",
    local_only: bool = False,
) -> dict[str, object]:
    t0 = time.time()
    base_dir = resolve_model_dir(base_model, local_only=local_only)
    adap_dir = resolve_model_dir(adapter, local_only=local_only)
    if not (adap_dir / "adapter_config.json").exists():
        ckpts = sorted(
            [p for p in adap_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            adap_dir = ckpts[-1]
            print(f"[merge] Auto-resolved latest checkpoint subdir: {adap_dir}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((adap_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)
    print(f"[merge] base={base_dir} adapter={adap_dir} r={r} alpha={alpha} scale={scale:.4f}", flush=True)

    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap: dict[str, str] = idx["weight_map"]
    else:
        single = base_dir / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}

    base_keys = set(wmap.keys())
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(adap_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")):
                continue
            target, side = strip_adapter_key_to_base(k, base_keys)
            pairs.setdefault(target, {})[side] = f.get_tensor(k)

    incomplete = [k for k, v in pairs.items() if "A" not in v or "B" not in v]
    if incomplete:
        raise RuntimeError(f"Incomplete LoRA A/B pairs: {incomplete[:5]}")
    print(f"[merge] Loaded {len(pairs)} complete LoRA (A, B) pairs.", flush=True)

    shards: dict[str, list[str]] = {}
    for k, sf in wmap.items():
        shards.setdefault(sf, []).append(k)

    merged_count = 0
    max_rel_delta = 0.0
    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    for si, (sf, keys) in enumerate(sorted(shards.items()), 1):
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(base_dir / sf), framework="pt", device="cpu") as f:
            for k in keys:
                w = f.get_tensor(k)
                if k in pairs:
                    A = pairs[k]["A"].to(use_dev, dtype=torch.float32)
                    B = pairs[k]["B"].to(use_dev, dtype=torch.float32)
                    W = w.to(use_dev, dtype=torch.float32)
                    delta = (B @ A) * scale
                    rel = float(delta.norm() / (W.norm() + 1e-8))
                    if rel > max_rel_delta:
                        max_rel_delta = rel
                    tensors[k] = (W + delta).to(dtype=w.dtype).cpu()
                    merged_count += 1
                    del A, B, W, delta
                else:
                    tensors[k] = w
        save_file(tensors, str(out_dir / sf))
        del tensors
        if use_dev == "cuda":
            torch.cuda.empty_cache()
        print(f"[merge] shard {si}/{len(shards)} ({sf}) done ({time.time() - t0:.1f}s)", flush=True)

    if merged_count != len(pairs):
        raise RuntimeError(f"Expected {len(pairs)} merged tensors, got {merged_count}")

    # Copy all non-weight metadata/tokenizer files from base_dir
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    meta = {
        "base_model": base_model,
        "adapter": adapter,
        "merged_tensors": merged_count,
        "r": r,
        "lora_alpha": alpha,
        "max_rel_delta": round(max_rel_delta, 6),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "merge_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[merge] COMPLETE: {json.dumps(meta)}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--skip-if-exists", action="store_true")
    args = parser.parse_args()

    if args.skip_if_exists and (args.out / "merge_receipt.json").exists() and (args.out / "config.json").exists():
        print(f"[merge] Skipping existing merged checkpoint at {args.out}", flush=True)
        return

    merge_lora_exact(
        base_model=args.base,
        adapter=args.adapter,
        out_dir=args.out,
        device=args.device,
        local_only=args.local_only,
    )


if __name__ == "__main__":
    main()
