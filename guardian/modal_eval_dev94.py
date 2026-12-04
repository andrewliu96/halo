#!/usr/bin/env python3
"""Modal 1x H200 ($4.99/hr) Dev 94 Milestone Evaluator for Northwood Guardian.

Evaluates:
  1) Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter (merged FP8 baseline)
  2) Stage 4A Online Async-GRPO LoRA checkpoints from HF bucket
     (e.g. checkpoints/r2-grpo/checkpoint-5, checkpoint-10, checkpoint-15)
  3) Zero-shot Qwen/Qwen4-35B-A3B-FP8 (vllm/vllm-openai:qwen4 + MTP-3 + NVFP4 KV)

All models are evaluated apples-to-apples via Halo's `guardian/eval_cve_env.py`
against real upstream CVE Docker images running in isolated Modal Sandboxes
(`northwoodsystems/guardian-cve-rl-v2`, split `test`, 94 tasks across 8 languages,
0% CWE-bench overlap, 0% train overlap).

Usage:
  uv run --no-project --python 3.12 --with modal modal run guardian/modal_eval_dev94.py \
      --target qwen38 --model-tag base_super

  uv run --no-project --python 3.12 --with modal modal run guardian/modal_eval_dev94.py \
      --target qwen38 --model-tag r2_grpo_ckpt15 --adapter-subpath checkpoints/r2-grpo/checkpoint-15

  uv run --no-project --python 3.12 --with modal modal run guardian/modal_eval_dev94.py \
      --target qwen4 --model-tag qwen4_35b_a3b_fp8
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "northwood-guardian-eval-h200"
VOLUME_NAME = "northwood-guardian-eval-cache"
SECRET_NAME = "northwood-eval-secrets"
HF_BUCKET = "northwoodsystems/halo-runs"

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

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

qwen38_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade-strategy only-if-needed modal datasets ruamel.yaml ray backoff",
        "pip install --no-cache-dir --no-deps trl accelerate peft",
    )
    .run_commands(
        "pip install --no-cache-dir --upgrade-strategy only-if-needed ddgs mcp boto3 s3fs tabulate",
    )
    .add_local_dir(str(REPO_ROOT), remote_path="/workspace", ignore=_LOCAL_IGNORE, copy=True)
    .run_commands(
        'PYTHONPATH=/workspace python3 -c "import guardian.cve_env; from halo.environments.rollouts.eval_runner import collect_results, report, write_trajectories_jsonl; from halo.environments.rollout_config import RolloutConfig; from halo.inference.openai_client import build_openai_client; print(\'HALO EVAL IMPORTS OK\')"'
    )
)

qwen4_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:qwen4",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade-strategy only-if-needed modal datasets ruamel.yaml ray backoff",
        "pip install --no-cache-dir --no-deps trl accelerate peft",
    )
    .run_commands(
        "pip install --no-cache-dir --upgrade-strategy only-if-needed ddgs mcp boto3 s3fs tabulate",
    )
    .add_local_dir(str(REPO_ROOT), remote_path="/workspace", ignore=_LOCAL_IGNORE, copy=True)
    .run_commands(
        'PYTHONPATH=/workspace python3 -c "import guardian.cve_env; from halo.environments.rollouts.eval_runner import collect_results, report, write_trajectories_jsonl; from halo.environments.rollout_config import RolloutConfig; from halo.inference.openai_client import build_openai_client; print(\'HALO EVAL IMPORTS OK\')"'
    )
)


def _wait_for_vllm(proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 900) -> None:
    t0 = time.time()
    url = "http://127.0.0.1:8000/v1/models"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[eval] vLLM healthy after {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s:\n{tail}")


def _summarize_eval(results_path: Path, traj_path: Path, model_tag: str, elapsed_s: float) -> dict[str, Any]:
    rows = json.loads(results_path.read_text(encoding="utf-8"))
    total = len(rows)
    solved = 0
    errors = 0
    invalid = 0
    has_diff_count = 0
    post_edit_verify_count = 0
    truncated_count = 0
    infra_dns_count = 0
    by_lang: dict[str, dict[str, int]] = {}
    turns_list: list[float] = []
    tool_calls_list: list[float] = []
    gen_tok_list: list[float] = []
    reas_char_list: list[int] = []
    premature_stops = 0

    traj_by_id: dict[str, dict[str, Any]] = {}
    if traj_path.exists():
        with traj_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("type") == "episode" and rec.get("id") is not None:
                    traj_by_id[str(rec["id"])] = rec

    for r in rows:
        lang = str(r.get("group") or "unknown")
        rid = str(r.get("id") or "")
        bucket = by_lang.setdefault(lang, {"n": 0, "solved": 0, "has_diff": 0, "errors": 0, "invalid": 0})
        bucket["n"] += 1
        samples = r.get("samples") or []
        if not samples:
            continue
        s = samples[0]
        rec = traj_by_id.get(rid, {})
        info = rec.get("info") or {}
        cve_passed = info.get("cve_passed")
        passed = bool(cve_passed) if cve_passed is not None else bool(s.get("success"))
        diff = bool(info.get("has_diff"))
        detail = str(info.get("verifier_detail") or "")
        if "Could not resolve host" in detail or "Could not resolve proxy" in detail:
            infra_dns_count += 1
        if s.get("generation_error"):
            errors += 1
            bucket["errors"] += 1
        if s.get("error") or (cve_passed is None and not s.get("generation_error")):
            invalid += 1
            bucket["invalid"] += 1
        if passed:
            solved += 1
            bucket["solved"] += 1
        if diff:
            has_diff_count += 1
            bucket["has_diff"] += 1
        if info.get("post_edit_verify"):
            post_edit_verify_count += 1
        if rec.get("truncated"):
            truncated_count += 1
        stats = s.get("stats") or {}
        t = float(stats.get("generations", 0))
        if "generations" in stats:
            turns_list.append(t)
        if "tool_calls" in stats:
            tool_calls_list.append(float(stats["tool_calls"]))
        if "completion_tokens" in stats:
            gen_tok_list.append(float(stats["completion_tokens"]))

        msgs = rec.get("messages") or []
        reas_chars = 0
        for m in msgs:
            if m.get("role") == "assistant":
                rc = m.get("reasoning_content") or m.get("reasoning") or ""
                if isinstance(rc, str):
                    reas_chars += len(rc)
        reas_char_list.append(reas_chars)
        if not passed and t > 0 and t <= 8 and not diff:
            premature_stops += 1

    def _mean(xs: list[float] | list[int]) -> float:
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    valid_n = max(0, total - errors - invalid)
    summary = {
        "model_tag": model_tag,
        "total": total,
        "valid_n": valid_n,
        "solved": solved,
        "pass_rate_pct": round(100.0 * solved / total, 2) if total else 0.0,
        "valid_pass_rate_pct": round(100.0 * solved / valid_n, 2) if valid_n else 0.0,
        "errors": errors,
        "invalid": invalid,
        "infra_dns_errors": infra_dns_count,
        "has_diff_count": has_diff_count,
        "post_edit_verify_count": post_edit_verify_count,
        "truncated_count": truncated_count,
        "elapsed_s": round(elapsed_s, 1),
        "mean_turns": _mean(turns_list),
        "mean_tool_calls": _mean(tool_calls_list),
        "mean_gen_tokens": _mean(gen_tok_list),
        "est_mean_reas_tokens": round(_mean(reas_char_list) / 3.8, 1),
        "premature_stops_le8_no_edit": premature_stops,
        "by_lang": {
            k: {
                **v,
                "pass_pct": round(100.0 * v["solved"] / v["n"], 1) if v["n"] else 0.0,
            }
            for k, v in sorted(by_lang.items())
        },
        "results_path": str(results_path),
        "traj_path": str(traj_path),
    }
    return summary


def _run_eval_cli(
    *,
    model_tag: str,
    served_model_name: str,
    dataset: str,
    split: str,
    num_examples: int,
    max_turns: int,
    max_tokens: int,
    max_workers: int,
    temperature: float,
    top_p: float,
    out_dir: Path,
) -> dict[str, Any]:
    import asyncio
    import logging
    import sys
    from dataclasses import asdict

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    from datasets import load_dataset
    import guardian.cve_env  # noqa: F401 — registers 'guardian_cve'
    from halo.environments.episodes.episode_keys import ANSWER_KEY
    from halo.environments.registry import build_environment
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.eval_runner import collect_results, report, write_trajectories_jsonl
    from halo.inference.openai_client import build_openai_client

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    traj_path = out_dir / "trajectories.jsonl"

    env_cfg = {
        "sandbox_backend": "modal",
        "modal_app_name": "northwood-guardian-cve-rl",
        "sandbox_timeout_s": 3600,
        "command_timeout_s": 90,
        "verify_timeout_s": 300,
        "max_output_chars": 3000,
        "max_turns": max_turns,
        "turn_countdown_window": 4,
        "tool_success_reward": 0.0,
        "carry_reasoning": True,
    }
    env = build_environment("guardian_cve", env_cfg)
    rollout = RolloutConfig(
        model_name=served_model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        request_timeout=600.0,
        episode_timeout=2400.0,
        max_retries=2,
    )

    t0 = time.time()
    try:
        ds = load_dataset(dataset, split=split)
        examples: list[dict[str, Any]] = []
        for row in ds:
            prompt = row.get("prompt")
            if prompt is None:
                continue
            examples.append(
                {
                    "prompt": prompt,
                    "context": {ANSWER_KEY: row["answer"]},
                    "group": row.get("language"),
                    "id": row.get("id"),
                }
            )
            if num_examples and len(examples) >= num_examples:
                break
        print(f"[eval] Loaded {len(examples)} examples from {dataset} ({split})", flush=True)
        client = build_openai_client(base_url="http://127.0.0.1:8000/v1", api_key_override="EMPTY")
        results = asyncio.run(
            collect_results(
                env,
                examples,
                client,
                rollout=rollout,
                num_samples=1,
                success_threshold=1.0,
                max_workers=max_workers,
                collect_trajectories=True,
            )
        )
    finally:
        env.close()

    elapsed_s = time.time() - t0
    report(results, num_samples=1, title=f"guardian_cve ({model_tag}) on {dataset}", group_label="language")
    results_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    meta = {
        "model": served_model_name,
        "model_tag": model_tag,
        "env_type": "guardian_cve",
        "dataset": dataset,
        "split": split,
        "max_turns": env.max_turns,
        "rollout": asdict(rollout),
        "num_samples": 1,
        "system_prompt": env.system_prompt,
        "tools": env.get_tools_schema(),
    }
    write_trajectories_jsonl(str(traj_path), meta, results)

    summary = _summarize_eval(results_path, traj_path, model_tag, elapsed_s)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[eval] SUMMARY ({model_tag}):\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.function(
    image=qwen38_image,
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=10800,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
def eval_qwen38_checkpoint(
    model_tag: str,
    adapter_subpath: str = "",
    dataset: str = "northwoodsystems/guardian-cve-rl-v2",
    split: str = "test",
    num_examples: int = 94,
    max_turns: int = 32,
    max_tokens: int = 10240,
    max_workers: int = 16,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> dict[str, Any]:
    os.environ["HF_HOME"] = "/vol/hf"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONUNBUFFERED"] = "1"
    Path("/vol/hf").mkdir(parents=True, exist_ok=True)
    Path("/vol/models").mkdir(parents=True, exist_ok=True)

    super_merged_dir = Path("/vol/models/qwen3.8-27b-super-merged")
    if not (super_merged_dir / "merge_receipt.json").exists():
        print("[eval] Building cached Qwen3.8-27B + super-adapter FP32->BF16 base on /vol...", flush=True)
        subprocess.run(
            [
                "python3",
                "/workspace/guardian/merge_lora_fp32.py",
                "--base",
                "Qwen/Qwen3.8-27B",
                "--adapter",
                "harness-hub/Qwen3.8-27B-super-adapter",
                "--out",
                str(super_merged_dir),
                "--device",
                "cuda",
            ],
            check=True,
        )
        vol.commit()

    serve_dir = super_merged_dir
    tmp_merge_dir = Path(f"/tmp/merged_{model_tag}")
    tmp_adapter_dir = Path(f"/tmp/adapter_{model_tag}")

    if adapter_subpath:
        if tmp_adapter_dir.exists():
            shutil.rmtree(tmp_adapter_dir)
        tmp_adapter_dir.mkdir(parents=True, exist_ok=True)
        src_uri = f"hf://buckets/{HF_BUCKET}/{adapter_subpath.lstrip('/')}"
        print(f"[eval] Syncing LoRA adapter {src_uri} -> {tmp_adapter_dir}", flush=True)
        subprocess.run(["hf", "buckets", "sync", src_uri, str(tmp_adapter_dir)], check=True)
        if tmp_merge_dir.exists():
            shutil.rmtree(tmp_merge_dir)
        print(f"[eval] Merging Stage 4A adapter onto super-merged base -> {tmp_merge_dir}", flush=True)
        subprocess.run(
            [
                "python3",
                "/workspace/guardian/merge_lora_fp32.py",
                "--base",
                str(super_merged_dir),
                "--adapter",
                str(tmp_adapter_dir),
                "--out",
                str(tmp_merge_dir),
                "--device",
                "cuda",
            ],
            check=True,
        )
        serve_dir = tmp_merge_dir

    vllm_log = Path(f"/tmp/vllm_{model_tag}.log")
    vllm_cmd = [
        "vllm",
        "serve",
        str(serve_dir),
        "--served-model-name",
        model_tag,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--quantization",
        "fp8",
        "--language-model-only",
        "--max-model-len",
        "131072",
        "--gpu-memory-utilization",
        "0.92",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_xml",
        "--reasoning-parser",
        "qwen3",
        "--chat-template",
        "/workspace/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja",
    ]
    print(f"[eval] Launching vLLM FP8: {' '.join(vllm_cmd)}", flush=True)
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm(proc, vllm_log, timeout_s=900)
        out_dir = Path(f"/vol/eval_results/{model_tag}")
        summary = _run_eval_cli(
            model_tag=model_tag,
            served_model_name=model_tag,
            dataset=dataset,
            split=split,
            num_examples=num_examples,
            max_turns=max_turns,
            max_tokens=max_tokens,
            max_workers=max_workers,
            temperature=temperature,
            top_p=top_p,
            out_dir=out_dir,
        )
        vol.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
        if tmp_merge_dir.exists():
            shutil.rmtree(tmp_merge_dir, ignore_errors=True)
        if tmp_adapter_dir.exists():
            shutil.rmtree(tmp_adapter_dir, ignore_errors=True)


@app.function(
    image=qwen4_image,
    gpu="H200",
    cpu=12,
    memory=98304,
    timeout=10800,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
def eval_qwen4_zeroshot(
    model_tag: str = "qwen4_35b_a3b_fp8",
    dataset: str = "northwoodsystems/guardian-cve-rl-v2",
    split: str = "test",
    num_examples: int = 94,
    max_turns: int = 32,
    max_tokens: int = 10240,
    max_workers: int = 16,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> dict[str, Any]:
    os.environ["HF_HOME"] = "/vol/hf"
    os.environ["VLLM_USE_RUST_FRONTEND"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONUNBUFFERED"] = "1"
    Path("/vol/hf").mkdir(parents=True, exist_ok=True)

    vllm_log = Path(f"/tmp/vllm_{model_tag}.log")
    vllm_cmd = [
        "vllm",
        "serve",
        "Qwen/Qwen4-35B-A3B-FP8",
        "--served-model-name",
        model_tag,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "131072",
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype",
        "nvfp4",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
    ]
    print(f"[eval] Launching Qwen4-35B-A3B-FP8 vLLM: {' '.join(vllm_cmd)}", flush=True)
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm(proc, vllm_log, timeout_s=1200)
        vol.commit()
        out_dir = Path(f"/vol/eval_results/{model_tag}")
        summary = _run_eval_cli(
            model_tag=model_tag,
            served_model_name=model_tag,
            dataset=dataset,
            split=split,
            num_examples=num_examples,
            max_turns=max_turns,
            max_tokens=max_tokens,
            max_workers=max_workers,
            temperature=temperature,
            top_p=top_p,
            out_dir=out_dir,
        )
        vol.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()


@app.local_entrypoint()
def main(
    target: str = "qwen38",
    model_tag: str = "base_super",
    adapter_subpath: str = "",
    dataset: str = "northwoodsystems/guardian-cve-rl-v2",
    split: str = "test",
    num_examples: int = 94,
    max_turns: int = 32,
    max_tokens: int = 10240,
    max_workers: int = 16,
    out_json: str = "",
) -> None:
    if target == "qwen38":
        summary = eval_qwen38_checkpoint.remote(
            model_tag=model_tag,
            adapter_subpath=adapter_subpath,
            dataset=dataset,
            split=split,
            num_examples=num_examples,
            max_turns=max_turns,
            max_tokens=max_tokens,
            max_workers=max_workers,
        )
    elif target == "qwen4":
        summary = eval_qwen4_zeroshot.remote(
            model_tag=model_tag,
            dataset=dataset,
            split=split,
            num_examples=num_examples,
            max_turns=max_turns,
            max_tokens=max_tokens,
            max_workers=max_workers,
        )
    else:
        raise ValueError(f"Unknown target: {target} (expected 'qwen38' or 'qwen4')")

    print("\n=== FINAL EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved local summary to {p}")
