#!/usr/bin/env python3
"""SageMaker TrainingJob entry script: hot-swappable vLLM FP8 server over encrypted reverse SSH tunnel.

Supports serving multiple models within a SINGLE SageMaker job (zero repeated cold starts or quota churn):
  - `mode="adapter"`: exact FP32->BF16 merge of `base_super` + HF bucket LoRA adapter
  - `mode="base_super"`: merged `Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter`
  - `mode="vanilla_base"`: raw unmodified `Qwen/Qwen3.8-27B` (for Halo ft-hf vanilla submission baseline!)
  - `mode="shutdown"`: cleanly exits with code 0 to stop billing immediately

Polls `ubuntu@<aws_ip>:~/work/sm_target.json` over SSH every 15s for hot-swap or shutdown requests,
keeping raw `Qwen/Qwen3.8-27B` + `base_super` cached on NVMe scratch when >= 250 GiB is available.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: str, check: bool = True) -> int:
    print(f"[sm-serve] $ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def _get_hp(name: str, default: str | None = None) -> str:
    env_key = f"SM_HP_{name.upper()}"
    if env_key in os.environ and os.environ[env_key] != "":
        return os.environ[env_key]
    hp_path = Path("/opt/ml/input/config/hyperparameters.json")
    if hp_path.exists():
        try:
            hps = json.loads(hp_path.read_text())
            if name in hps and str(hps[name]) != "":
                return str(hps[name]).strip('"')
        except Exception:
            pass
    if default is not None:
        return default
    raise KeyError(f"Missing required SageMaker hyperparameter: {name}")


def _pick_scratch_root() -> tuple[Path, float]:
    candidates = [Path("/opt/dlami/nvme"), Path("/tmp"), Path("/opt/ml/temp")]
    best = Path("/tmp")
    best_free = -1.0
    for c in candidates:
        if c.exists():
            free_gib = shutil.disk_usage(c).free / (1024**3)
            print(f"[sm-serve] scratch candidate {c}: {free_gib:.1f} GiB free", flush=True)
            if free_gib > best_free:
                best_free = free_gib
                best = c
    return best / "sm_work", best_free


def _read_remote_target(aws_ip: str, key_dst: Path) -> dict | None:
    try:
        out = subprocess.check_output(
            [
                "ssh",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ConnectTimeout=8",
                "-o", "BatchMode=yes",
                "-i", str(key_dst),
                f"ubuntu@{aws_ip}",
                "cat ~/work/sm_target.json 2>/dev/null || true",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        ).strip()
        if out:
            return json.loads(out)
    except Exception:
        return None
    return None


def _ensure_base_super(venv: Path, overlay: Path, base_dir: Path, work: Path, env: dict[str, str], keep_raw_cache: bool) -> None:
    if (base_dir / "merge_receipt.json").exists() and (base_dir / "config.json").exists():
        return
    subprocess.check_call(
        [
            str(venv / "bin/python"),
            str(overlay / "guardian/merge_lora_fp32.py"),
            "--base", "Qwen/Qwen3.8-27B",
            "--adapter", "harness-hub/Qwen3.8-27B-super-adapter",
            "--out", str(base_dir),
            "--device", "cuda",
            "--skip-if-exists",
        ],
        env=env,
    )
    if not keep_raw_cache:
        subprocess.run(f"rm -rf {work / 'hf/hub/models--Qwen--Qwen3.8-27B'}", shell=True)


def _prepare_model_path(
    target: dict,
    *,
    venv: Path,
    overlay: Path,
    base_dir: Path,
    merged_dir: Path,
    adap_dir: Path,
    work: Path,
    bucket_root: str,
    env: dict[str, str],
    keep_raw_cache: bool,
) -> Path:
    mode = str(target.get("mode", "adapter"))
    if mode == "vanilla_base":
        print("[sm-serve] preparing raw vanilla Qwen/Qwen3.8-27B (NO adapter)", flush=True)
        out = subprocess.check_output(
            [
                str(venv / "bin/python"),
                "-c",
                "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.8-27B'))",
            ],
            env=env,
            text=True,
        ).strip().splitlines()[-1]
        return Path(out)

    _ensure_base_super(venv, overlay, base_dir, work, env, keep_raw_cache=keep_raw_cache)
    if mode == "base_super" or not target.get("adapter_subpath") or target.get("adapter_subpath") == "NONE":
        return base_dir

    adapter_subpath = str(target["adapter_subpath"])
    shutil.rmtree(adap_dir, ignore_errors=True)
    shutil.rmtree(merged_dir, ignore_errors=True)
    adap_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sm-serve] syncing & merging adapter {adapter_subpath} onto base_super", flush=True)
    subprocess.check_call(
        [str(venv / "bin/hf"), "buckets", "sync", f"{bucket_root}/{adapter_subpath}", str(adap_dir)],
        env=env,
    )
    subprocess.check_call(
        [
            str(venv / "bin/python"),
            str(overlay / "guardian/merge_lora_fp32.py"),
            "--base", str(base_dir),
            "--adapter", str(adap_dir),
            "--out", str(merged_dir),
            "--device", "cuda",
            "--local-only",
        ],
        env=env,
    )
    return merged_dir


def main() -> int:
    aws_ip = _get_hp("aws_ip")
    served_model = _get_hp("served_model", "guardian-s6-r4-purerft-soup")
    adapter_subpath = _get_hp("adapter_subpath", "checkpoints/stage6-hard-cwe/s6-r4-purerft-soup")
    initial_mode = _get_hp("mode", "adapter")
    stage_uri = _get_hp(
        "stage_uri",
        "hf://buckets/northwoodsystems/halo-runs/checkpoints/stage6-hard-cwe/stage_s6_r4_purerft",
    )
    bucket_root = _get_hp("bucket_root", "hf://buckets/northwoodsystems/halo-runs")
    tp_size = int(_get_hp("tp_size", "1"))
    max_num_seqs = int(_get_hp("max_num_seqs", "16"))
    gpu_mem_util = _get_hp("gpu_memory_utilization", "0.90")

    # Secrets read strictly from SageMaker private input channel — never printed!
    sec_dir = Path("/opt/ml/input/data/secrets")
    hf_token = (sec_dir / "hf_token").read_text().strip()
    key_dst = Path("/tmp/.aws_tunnel_key")
    key_dst.write_bytes((sec_dir / "aws_key.pem").read_bytes())
    os.chmod(key_dst, 0o600)

    egress_ip = subprocess.check_output("curl -sf https://ifconfig.me", shell=True, text=True).strip()
    print(f"SAGEMAKER_EGRESS_IP={egress_ip}", flush=True)
    run("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader")
    run("df -h / /tmp /opt/dlami/nvme 2>/dev/null || df -h / /tmp")

    work, free_gib = _pick_scratch_root()
    keep_raw_cache = free_gib >= 240.0
    print(f"[sm-serve] work={work} free_gib={free_gib:.1f} keep_raw_cache={keep_raw_cache}", flush=True)

    venv = work / "venv_vllm"
    overlay = work / "overlay"
    base_dir = work / "models/qwen3.8-27b-super-merged"
    merged_dir = work / "models/active-merged"
    adap_dir = work / "adapter"
    tmp_dir = work / "tmp"
    for d in (work / "hf", work / "models", overlay, adap_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token
    env["HF_HOME"] = str(work / "hf")
    env["TMPDIR"] = str(tmp_dir)
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    if subprocess.run("command -v ssh >/dev/null 2>&1", shell=True).returncode != 0:
        run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-client")

    if subprocess.run("command -v uv >/dev/null 2>&1", shell=True).returncode != 0:
        run("curl -LsSf https://astral.sh/uv/install.sh | sh")
    uv_bin = str(Path.home() / ".local/bin/uv") if (Path.home() / ".local/bin/uv").exists() else "uv"
    env["PATH"] = f"/usr/local/cuda/bin:{Path.home() / '.local/bin'}:{venv / 'bin'}:{env.get('PATH', '')}"

    subprocess.check_call([uv_bin, "venv", "--python", "3.12", str(venv)], env=env)
    subprocess.check_call(
        [
            uv_bin, "pip", "install",
            "--python", str(venv / "bin/python"),
            "vllm==0.32.0", "peft>=0.22.0", "huggingface-hub>=1.0.0", "hf-transfer", "safetensors",
        ],
        env=env,
    )

    subprocess.check_call(
        [str(venv / "bin/hf"), "buckets", "cp", f"{stage_uri}/overlay.tar.gz", str(work / "overlay.tar.gz")],
        env=env,
    )
    subprocess.check_call(["tar", "-xzf", str(work / "overlay.tar.gz"), "-C", str(overlay)], env=env)

    # Start persistent auto-reconnecting reverse SSH tunnel to EC2:8001 -> local:8000
    tun = subprocess.Popen(
        [
            "bash", "-c",
            "while true; do "
            "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
            "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
            f"-i {key_dst} -N -R 127.0.0.1:8001:127.0.0.1:8000 ubuntu@{aws_ip}; "
            "sleep 3; done",
        ],
        stdin=subprocess.DEVNULL,
    )

    active_target = {
        "mode": initial_mode,
        "served_model": served_model,
        "adapter_subpath": adapter_subpath,
    }
    vllm_proc: subprocess.Popen | None = None

    def stop_vllm() -> None:
        nonlocal vllm_proc
        if vllm_proc is not None:
            print("[sm-serve] stopping previous vLLM server...", flush=True)
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
                vllm_proc.wait(timeout=10)
            vllm_proc = None
            subprocess.run("pkill -9 -f 'vllm|VLLM' || true", shell=True)
            time.sleep(3)

    def start_vllm(target: dict) -> None:
        nonlocal vllm_proc
        stop_vllm()
        serve_path = _prepare_model_path(
            target,
            venv=venv,
            overlay=overlay,
            base_dir=base_dir,
            merged_dir=merged_dir,
            adap_dir=adap_dir,
            work=work,
            bucket_root=bucket_root,
            env=env,
            keep_raw_cache=keep_raw_cache,
        )
        mname = str(target["served_model"])
        vllm_cmd = [
            str(venv / "bin/vllm"), "serve", str(serve_path),
            "--served-model-name", mname,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--tensor-parallel-size", str(tp_size),
            "--quantization", "fp8",
            "--language-model-only",
            "--max-model-len", "131072",
            "--max-num-seqs", str(max_num_seqs),
            "--gpu-memory-utilization", str(gpu_mem_util),
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_xml",
            "--reasoning-parser", "qwen3",
            "--chat-template", str(overlay / "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"),
        ]
        print(f"[sm-serve] launching vLLM FP8 TP={tp_size} model={mname} path={serve_path}", flush=True)
        vllm_proc = subprocess.Popen(vllm_cmd, env=env)

    try:
        # Check if EC2 already specifies a newer sm_target.json before initial boot
        remote = _read_remote_target(aws_ip, key_dst)
        if remote and remote.get("mode"):
            active_target = remote
        if active_target.get("mode") == "shutdown":
            print("[sm-serve] shutdown requested before start, exiting 0", flush=True)
            return 0
        start_vllm(active_target)

        t0 = time.time()
        while True:
            time.sleep(15)
            if vllm_proc is not None and vllm_proc.poll() is not None:
                rc = vllm_proc.returncode
                print(f"[sm-serve] WARNING: vLLM exited unexpectedly rc={rc}; restarting in 5s", flush=True)
                time.sleep(5)
                start_vllm(active_target)
                continue
            remote = _read_remote_target(aws_ip, key_dst)
            if remote and remote.get("mode") == "shutdown":
                print(f"[sm-serve] CLEAN SHUTDOWN requested at t={int(time.time()-t0)}s", flush=True)
                return 0
            if remote and (
                remote.get("mode") != active_target.get("mode")
                or remote.get("served_model") != active_target.get("served_model")
                or remote.get("adapter_subpath") != active_target.get("adapter_subpath")
            ):
                print(f"[sm-serve] HOT-SWAP detected: {active_target} -> {remote}", flush=True)
                active_target = remote
                start_vllm(active_target)
    finally:
        stop_vllm()
        tun.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
