#!/usr/bin/env python3
"""Modal 1x H200 ($4.99/hr) Iterative On-Policy Multi-Turn GRPO Pipeline — Stage 4B (antigravity).

Completely isolated from other agents and from unmodified `guardian/modal_eval_dev94.py`:
  - Modal App:          `northwood-guardian-stage4b-antigravity`
  - Modal Sandbox App:  `northwood-guardian-cve-rl-antigravity`
  - Modal Volume root:  `/vol/stage4b_antigravity/` (reads shared `/vol/models/qwen3.8-27b-super-merged`)
  - HF Bucket root:     `hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity/`

Key invariants:
  1. Preserves 100% of assistant `<think>` reasoning (`m.to_dict(include_thinking=True)`) and
     `m.truncated / m.calls_rejected / m.empty` flags — fixing `eval_runner.serialize_trajectory`'s
     default `include_thinking=False` stripping!
  2. Pure binary verified rewards (`objective in {0, 1}`), ALL shaping/penalties = 0.0.
  3. 50/50 split on `turn_countdown_window` (4 vs 0) using two `GuardianCVEEnvironment` instances
     without touching `guardian/cve_env.py` or `guardian/modal_eval_dev94.py`.
  4. Strict cleanup of vLLM and all `northwood-guardian-cve-rl-antigravity` sandboxes in `finally`.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "northwood-guardian-stage4b-antigravity"
SANDBOX_APP_NAME = "northwood-guardian-cve-rl-antigravity"
VOLUME_NAME = "northwood-guardian-eval-cache"
SECRET_NAME = "northwood-eval-secrets"
HF_BUCKET = "northwoodsystems/halo-runs"
VOL_ROOT = Path("/vol/stage4b_antigravity")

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

# Reuse identical base layers as modal_eval_dev94.py's qwen38_image for instant cached builds
rollout_image = (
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
        'PYTHONPATH=/workspace python3 -c "import guardian.cve_env; from halo.environments.rollouts.eval_runner import run_episode; print(\'STAGE4B ROLLOUT IMAGE OK\')"'
    )
)

train_image = (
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
        'PYTHONPATH=/workspace python3 -c "import torch, flash_attn, peft, transformers; import guardian.stage4b_antigravity_trainer; print(\'STAGE4B TRAIN IMAGE OK:\', torch.__version__, transformers.__version__)"'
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
                    print(f"[rollout] vLLM FP8 healthy after {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s:\n{tail}")


def _terminate_own_sandboxes() -> int:
    """Explicitly terminate any lingering sandboxes in our isolated Sandbox App."""
    try:
        sb_app = modal.App.lookup(SANDBOX_APP_NAME, create_if_missing=False)
    except Exception:
        return 0
    sbs = list(modal.Sandbox.list(app_id=sb_app.app_id))
    for sb in sbs:
        try:
            sb.terminate()
        except Exception:
            pass
    return len(sbs)


@app.function(
    image=rollout_image,
    gpu="H200",
    cpu=12,
    memory=65536,
    timeout=6900,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
def collect_rollouts_remote(
    run_tag: str,
    tasks_jsonl_text: str,
    num_samples: int = 4,
    max_turns: int = 36,
    max_tokens: int = 10240,
    max_episode_tokens: int = 38000,
    max_workers: int = 24,
    temperature: float = 1.0,
    top_p: float = 0.95,
    adapter_vol_relpath: str = "",
) -> dict[str, Any]:
    import asyncio
    import logging
    import sys

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    os.environ["HF_HOME"] = "/vol/hf"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONUNBUFFERED"] = "1"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import guardian.cve_env  # noqa: F401
    from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, EPISODE_INVALID_REASON_KEY
    from halo.environments.episodes.messages import task_prompt
    from halo.environments.registry import build_environment
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.eval_runner import (
        EVAL_STATS_KEY,
        GENERATION_ERROR_KEY,
        _DRIVER_FAULT_KEY,
        resolve_eval_extra_body,
        run_episode,
    )
    from halo.environments.rollouts.episode_loop import describe_exception
    from halo.inference.openai_client import build_openai_client

    t0 = time.time()
    vol.reload()
    super_merged_dir = Path("/vol/models/qwen3.8-27b-super-merged")
    assert (super_merged_dir / "config.json").exists(), f"Missing cached base at {super_merged_dir}"

    serve_dir = super_merged_dir
    tmp_merge_dir = Path(f"/tmp/merged_{run_tag}")
    if adapter_vol_relpath:
        adapter_dir = VOL_ROOT / adapter_vol_relpath.lstrip("/")
        assert (adapter_dir / "adapter_config.json").exists(), f"Missing adapter at {adapter_dir}"
        if tmp_merge_dir.exists():
            shutil.rmtree(tmp_merge_dir)
        print(f"[rollout] Merging {adapter_dir} onto {super_merged_dir} in exact FP32->BF16...", flush=True)
        subprocess.run(
            [
                "python3",
                "/workspace/guardian/merge_lora_fp32.py",
                "--base",
                str(super_merged_dir),
                "--adapter",
                str(adapter_dir),
                "--out",
                str(tmp_merge_dir),
                "--device",
                "cuda",
            ],
            check=True,
        )
        serve_dir = tmp_merge_dir

    vllm_log = Path(f"/tmp/vllm_{run_tag}.log")
    vllm_cmd = [
        "vllm",
        "serve",
        str(serve_dir),
        "--served-model-name",
        run_tag,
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
    print(f"[rollout] Launching vLLM FP8 ({run_tag}): {' '.join(vllm_cmd)}", flush=True)
    log_fh = vllm_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    env_cd4 = None
    env_cd0 = None
    try:
        _wait_for_vllm(proc, vllm_log, timeout_s=900)
        tasks = [json.loads(l) for l in tasks_jsonl_text.splitlines() if l.strip()]

        common_env_cfg = {
            "sandbox_backend": "modal",
            "modal_app_name": SANDBOX_APP_NAME,
            "sandbox_timeout_s": 3600,
            "command_timeout_s": 90,
            "verify_timeout_s": 300,
            "max_output_chars": 3000,
            "max_turns": max_turns,
            # STRICTLY PURE BINARY REWARD (ALL SHAPING = 0.0!)
            "has_diff_shaping": 0.0,
            "post_edit_verify_shaping": 0.0,
            "tool_success_reward": 0.0,
            "no_tool_use_penalty": 0.0,
            "turn_overflow_penalty": 0.0,
            "tool_error_penalty": 0.0,
            "carry_reasoning": True,
        }
        env_cd4 = build_environment("guardian_cve", {**common_env_cfg, "turn_countdown_window": 4})
        env_cd0 = build_environment("guardian_cve", {**common_env_cfg, "turn_countdown_window": 0})
        # Pre-resolve Modal App handle once synchronously so 24 concurrent workers never burst AppGetOrCreate
        env_cd4.backend._get_modal()
        env_cd0.backend._get_modal()

        rollout_cfg = RolloutConfig(
            model_name=run_tag,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            max_episode_tokens=max_episode_tokens,
            request_timeout=600.0,
            episode_timeout=2400.0,
            max_retries=2,
        )
        extra_body = resolve_eval_extra_body(env_cd4, rollout_cfg)
        client = build_openai_client(base_url="http://127.0.0.1:8000/v1", api_key_override="EMPTY")

        out_dir = VOL_ROOT / "rollouts" / run_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = out_dir / "trajectories_with_thinking.jsonl"

        meta = {
            "type": "meta",
            "run_tag": run_tag,
            "model_dir": str(serve_dir),
            "adapter_vol_relpath": adapter_vol_relpath,
            "num_tasks": len(tasks),
            "num_samples": num_samples,
            "max_turns": max_turns,
            "max_episode_tokens": max_episode_tokens,
            "system_prompt": env_cd4.system_prompt,
            "tools": env_cd4.get_tools_schema(),
        }

        def _serialize_msg_with_thinking(m: Any) -> dict[str, Any]:
            rec = m.to_dict(include_thinking=True)
            if getattr(m, "truncated", False):
                rec["truncated"] = True
            if getattr(m, "calls_rejected", False):
                rec["calls_rejected"] = True
            if getattr(m, "empty", False):
                rec["empty"] = True
            return rec

        async def _run_all() -> list[dict[str, Any]]:
            sem = asyncio.Semaphore(max_workers)
            write_lock = asyncio.Lock()
            completed_records: list[dict[str, Any]] = []
            by_pid_passes: dict[str, list[bool]] = {}
            total_eps = len(tasks) * num_samples

            with out_jsonl.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(meta, ensure_ascii=False, default=str) + "\n")
                fh.flush()

                async def _one(t_idx: int, row: dict[str, Any], s_idx: int) -> dict[str, Any]:
                    tid = str(row["id"])
                    lang = str(row.get("language") or "unknown")
                    src = str(row.get("source") or "unknown")
                    bucket = str(row.get("stage4b_bucket") or "unknown")
                    cd_win = int(row.get("turn_countdown_window", 4))
                    env = env_cd4 if cd_win > 0 else env_cd0
                    prompt = task_prompt(row["prompt"])
                    ctx = {ANSWER_KEY: row["answer"]}

                    t_ep = time.time()
                    try:
                        async with sem:
                            traj = await run_episode(
                                env, prompt, ctx, client, rollout=rollout_cfg, extra_body=extra_body
                            )
                        stats = traj.info.get(EVAL_STATS_KEY) or {}
                        info_clean = {
                            k: v for k, v in traj.info.items() if not k.startswith("_") and k != CONTEXT_KEY
                        }
                        info_clean["source"] = src
                        info_clean["stage4b_bucket"] = bucket
                        info_clean["turn_countdown_window"] = cd_win

                        gen_err = traj.info.get(_DRIVER_FAULT_KEY)
                        inv_err = (
                            str(traj.info.get(EPISODE_INVALID_REASON_KEY, "episode invalid"))
                            if traj.episode_invalid
                            else None
                        )
                        cve_passed = info_clean.get("cve_passed")
                        msgs_out = [_serialize_msg_with_thinking(m) for m in traj.messages]
                        reas_chars = sum(
                            len(str(m.get("reasoning_content") or ""))
                            for m in msgs_out
                            if m.get("role") == "assistant"
                        )
                        rec = {
                            "type": "episode",
                            "index": t_idx,
                            "id": tid,
                            "group": lang,
                            "sample_index": s_idx,
                            "reward": 1.0 if bool(cve_passed) else 0.0,
                            "success": bool(cve_passed) if cve_passed is not None else False,
                            GENERATION_ERROR_KEY: gen_err,
                            "error": inv_err,
                            "stats": stats,
                            "elapsed_s": round(time.time() - t_ep, 1),
                            "reasoning_chars": reas_chars,
                            "messages": msgs_out,
                            "total_reward": 1.0 if bool(cve_passed) else 0.0,
                            "done": bool(traj.done),
                            "truncated": bool(traj.truncated),
                            "reasoning_effort": traj.reasoning_effort,
                            "info": info_clean,
                        }
                    except Exception as exc:
                        rec = {
                            "type": "episode",
                            "index": t_idx,
                            "id": tid,
                            "group": lang,
                            "sample_index": s_idx,
                            "reward": 0.0,
                            "success": False,
                            GENERATION_ERROR_KEY: None,
                            "error": describe_exception(exc),
                            "stats": {},
                            "elapsed_s": round(time.time() - t_ep, 1),
                            "reasoning_chars": 0,
                            "messages": [],
                            "done": False,
                            "truncated": False,
                            "info": {"source": src, "stage4b_bucket": bucket},
                        }

                    async with write_lock:
                        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                        fh.flush()
                        completed_records.append(rec)
                        if not rec.get("error") and not rec.get(GENERATION_ERROR_KEY) and rec["info"].get("cve_passed") is not None:
                            by_pid_passes.setdefault(tid, []).append(bool(rec["info"]["cve_passed"]))
                        n_done = len(completed_records)
                        if n_done % 10 == 0 or n_done == total_eps:
                            valids = [
                                r
                                for r in completed_records
                                if not r.get("error")
                                and not r.get(GENERATION_ERROR_KEY)
                                and r["info"].get("cve_passed") is not None
                            ]
                            passes = sum(1 for r in valids if r["info"]["cve_passed"])
                            invs = n_done - len(valids)
                            mixed = sum(
                                1 for ps in by_pid_passes.values() if len(ps) >= 2 and any(ps) and not all(ps)
                            )
                            avg_tok = (
                                statistics.mean(float((r.get("stats") or {}).get("completion_tokens", 0)) for r in valids)
                                if valids
                                else 0.0
                            )
                            avg_rc = statistics.mean(r.get("reasoning_chars", 0) for r in valids) if valids else 0.0
                            print(
                                f"[rollout] {n_done}/{total_eps} | valid={len(valids)} inv={invs} "
                                f"pass={passes}/{len(valids)} ({100*passes/max(1,len(valids)):.1f}%) "
                                f"mixed_grps={mixed} avg_tok={avg_tok:.0f} avg_reas_ch={avg_rc:.0f} "
                                f"elapsed={time.time()-t0:.0f}s",
                                flush=True,
                            )
                        if n_done % 24 == 0:
                            vol.commit()
                    return rec

                jobs = [_one(ti, row, si) for ti, row in enumerate(tasks) for si in range(num_samples)]
                await asyncio.gather(*jobs)
            return completed_records

        records = asyncio.run(_run_all())

        # Compute full summary stats
        valids = [
            r
            for r in records
            if not r.get("error")
            and not r.get(GENERATION_ERROR_KEY)
            and (r.get("info") or {}).get("cve_passed") is not None
        ]
        by_pid: dict[str, list[bool]] = {}
        by_src: dict[str, dict[str, int]] = {}
        by_lang: dict[str, dict[str, int]] = {}
        dns_errs = 0
        premature = 0
        for r in records:
            info = r.get("info") or {}
            src = str(info.get("source") or "unknown")
            lang = str(r.get("group") or "unknown")
            sb = by_src.setdefault(src, {"n": 0, "valid": 0, "pass": 0, "inv": 0})
            lb = by_lang.setdefault(lang, {"n": 0, "valid": 0, "pass": 0, "inv": 0})
            sb["n"] += 1
            lb["n"] += 1
            det = str(info.get("verifier_detail") or "")
            if "Could not resolve host" in det or "Could not resolve proxy" in det:
                dns_errs += 1
            passed = info.get("cve_passed")
            if r.get("error") or r.get(GENERATION_ERROR_KEY) or passed is None:
                sb["inv"] += 1
                lb["inv"] += 1
            else:
                sb["valid"] += 1
                lb["valid"] += 1
                by_pid.setdefault(str(r["id"]), []).append(bool(passed))
                if passed:
                    sb["pass"] += 1
                    lb["pass"] += 1
                turns = int((r.get("stats") or {}).get("generations", 0))
                if not passed and 0 < turns <= 8 and not info.get("has_diff"):
                    premature += 1

        mixed_groups = sum(1 for ps in by_pid.values() if len(ps) >= 2 and any(ps) and not all(ps))
        all_pass_groups = sum(1 for ps in by_pid.values() if len(ps) >= 2 and all(ps))
        all_fail_groups = sum(1 for ps in by_pid.values() if len(ps) >= 2 and not any(ps))

        summary = {
            "run_tag": run_tag,
            "total_episodes": len(records),
            "valid_episodes": len(valids),
            "invalid_episodes": len(records) - len(valids),
            "passed_episodes": sum(1 for r in valids if r["info"]["cve_passed"]),
            "valid_pass_rate_pct": round(100.0 * sum(1 for r in valids if r["info"]["cve_passed"]) / max(1, len(valids)), 2),
            "mixed_groups": mixed_groups,
            "all_pass_groups": all_pass_groups,
            "all_fail_groups": all_fail_groups,
            "dns_errors": dns_errs,
            "premature_stops": premature,
            "truncated_count": sum(1 for r in valids if r.get("truncated")),
            "mean_gen_tokens": round(statistics.mean(float((r.get("stats") or {}).get("completion_tokens", 0)) for r in valids), 1) if valids else 0.0,
            "mean_reasoning_chars": round(statistics.mean(r.get("reasoning_chars", 0) for r in valids), 1) if valids else 0.0,
            "zero_thinking_episodes": sum(1 for r in valids if r.get("reasoning_chars", 0) == 0),
            "mean_turns": round(statistics.mean(float((r.get("stats") or {}).get("generations", 0)) for r in valids), 2) if valids else 0.0,
            "elapsed_s": round(time.time() - t0, 1),
            "by_source": by_src,
            "by_lang": by_lang,
            "rollouts_vol_relpath": f"rollouts/{run_tag}/trajectories_with_thinking.jsonl",
        }
        (out_dir / "rollout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        vol.commit()
        print(f"[rollout] COMPLETE ({run_tag}):\n{json.dumps(summary, indent=2)}", flush=True)
        return summary
    finally:
        if env_cd4 is not None:
            env_cd4.close()
        if env_cd0 is not None:
            env_cd0.close()
        cleaned = _terminate_own_sandboxes()
        print(f"[rollout] Cleaned up {cleaned} lingering sandboxes in {SANDBOX_APP_NAME}", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
        if tmp_merge_dir.exists():
            shutil.rmtree(tmp_merge_dir, ignore_errors=True)


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
def train_grpo_round_remote(
    round_tag: str,
    rollouts_vol_relpath: str,
    parity_jsonl_text: str,
    init_adapter_vol_relpath: str = "",
    hf_dest_subpath: str = "",
    lr: float = 5e-6,
    kl_beta: float = 0.04,
    num_epochs: int = 2,
    groups_per_step: int = 2,
    min_mixed_groups: int = 10,
    seed: int = 101,
) -> dict[str, Any]:
    os.environ["HF_HOME"] = "/vol/hf"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONPATH"] = "/workspace"

    vol.reload()
    rollouts_path = VOL_ROOT / rollouts_vol_relpath.lstrip("/")
    assert rollouts_path.exists(), f"Missing rollouts JSONL at {rollouts_path}"

    out_dir = VOL_ROOT / "checkpoints" / round_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    parity_path = Path(f"/tmp/opencode_parity20_{round_tag}.jsonl")
    parity_path.write_text(parity_jsonl_text, encoding="utf-8")

    init_adapter = str(VOL_ROOT / init_adapter_vol_relpath.lstrip("/")) if init_adapter_vol_relpath else ""
    cmd = [
        "python3",
        "/workspace/guardian/stage4b_antigravity_trainer.py",
        "--round-tag",
        round_tag,
        "--base-model",
        "/vol/models/qwen3.8-27b-super-merged",
        "--rollouts-jsonl",
        str(rollouts_path),
        "--chat-template",
        "/workspace/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja",
        "--opencode-parity-jsonl",
        str(parity_path),
        "--output-dir",
        str(out_dir),
        "--lr",
        str(lr),
        "--kl-beta",
        str(kl_beta),
        "--num-epochs",
        str(num_epochs),
        "--groups-per-step",
        str(groups_per_step),
        "--min-mixed-groups",
        str(min_mixed_groups),
        "--seed",
        str(seed),
    ]
    if init_adapter:
        cmd.extend(["--init-adapter", init_adapter])

    print(f"[train_remote] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    adapter_dir = Path(summary["adapter_dir"])
    assert (adapter_dir / "adapter_config.json").exists(), f"Missing trained adapter at {adapter_dir}"

    # Verify exact FP32->BF16 merge works cleanly (256/256 LoRA layers) right now!
    tmp_verify_merge = Path(f"/tmp/verify_merge_{round_tag}")
    try:
        if tmp_verify_merge.exists():
            shutil.rmtree(tmp_verify_merge)
        subprocess.run(
            [
                "python3",
                "/workspace/guardian/merge_lora_fp32.py",
                "--base",
                "/vol/models/qwen3.8-27b-super-merged",
                "--adapter",
                str(adapter_dir),
                "--out",
                str(tmp_verify_merge),
                "--device",
                "cuda",
            ],
            check=True,
        )
        receipt = json.loads((tmp_verify_merge / "merge_receipt.json").read_text(encoding="utf-8"))
        summary["merge_receipt"] = receipt
        (adapter_dir / "merge_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[train_remote] Exact FP32->BF16 merge VERIFIED: {json.dumps(receipt)}", flush=True)
    finally:
        if tmp_verify_merge.exists():
            shutil.rmtree(tmp_verify_merge, ignore_errors=True)

    # Sync clean adapter to HF bucket under checkpoints/stage4b-antigravity/<hf_dest_subpath>
    if hf_dest_subpath:
        dest_uri = f"hf://buckets/{HF_BUCKET}/checkpoints/stage4b-antigravity/{hf_dest_subpath.strip('/')}"
        print(f"[train_remote] Syncing {adapter_dir} -> {dest_uri}", flush=True)
        subprocess.run(["hf", "buckets", "sync", str(adapter_dir), dest_uri], check=True)
        summary["hf_checkpoint_uri"] = dest_uri
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["adapter_vol_relpath"] = f"checkpoints/{round_tag}/adapter"
    vol.commit()
    return summary


@app.local_entrypoint()
def main(
    action: str = "rollout",
    run_tag: str = "smoke8",
    tasks_jsonl: str = "",
    rollouts_relpath: str = "",
    parity_jsonl: str = "",
    adapter_relpath: str = "",
    hf_dest: str = "",
    num_samples: int = 4,
    max_turns: int = 36,
    max_workers: int = 24,
    lr: float = 5e-6,
    kl_beta: float = 0.04,
    num_epochs: int = 2,
    groups_per_step: int = 2,
    min_mixed_groups: int = 10,
    seed: int = 101,
    out_json: str = "",
) -> None:
    if action == "rollout":
        assert tasks_jsonl, "--tasks-jsonl is required for action=rollout"
        tasks_text = Path(tasks_jsonl).read_text(encoding="utf-8")
        summary = collect_rollouts_remote.remote(
            run_tag=run_tag,
            tasks_jsonl_text=tasks_text,
            num_samples=num_samples,
            max_turns=max_turns,
            max_workers=max_workers,
            adapter_vol_relpath=adapter_relpath,
        )
    elif action == "train":
        assert rollouts_relpath, "--rollouts-relpath is required for action=train"
        parity_text = Path(parity_jsonl).read_text(encoding="utf-8") if parity_jsonl else ""
        summary = train_grpo_round_remote.remote(
            round_tag=run_tag,
            rollouts_vol_relpath=rollouts_relpath,
            parity_jsonl_text=parity_text,
            init_adapter_vol_relpath=adapter_relpath,
            hf_dest_subpath=hf_dest,
            lr=lr,
            kl_beta=kl_beta,
            num_epochs=num_epochs,
            groups_per_step=groups_per_step,
            min_mixed_groups=min_mixed_groups,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown action: {action!r} (expected 'rollout' or 'train')")

    print("\n=== STAGE 4B ACTION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary to {p}")
