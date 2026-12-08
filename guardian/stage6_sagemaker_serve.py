#!/usr/bin/env python3
"""SageMaker TrainingJob entry script: merge base_super (+ optional HF bucket adapter) and serve vLLM FP8 (TP=4)
over an encrypted reverse SSH tunnel directly into our AWS EC2 m7i.8xlarge Docker worker.

Runs inside AWS PyTorch cu130 DLC on ml.g6.12xlarge (4x L4 96GB @ $5.75/hr) or ml.g6e.12xlarge (4x L40S 192GB @ $13.12/hr).
Uses the 549+ GB NVMe scratch at /tmp so model merges & vLLM cache never touch root overlay.
Terminates cleanly as soon as the sentinel endpoint/job stops or MaxRuntimeInSeconds is reached.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: str, check: bool = True) -> int:
    print(f"[sm-serve] $ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def main() -> int:
    aws_ip = os.environ["SM_HP_AWS_IP"]
    served_model = os.environ.get("SM_HP_SERVED_MODEL", "base-super")
    adapter_subpath = os.environ.get("SM_HP_ADAPTER_SUBPATH", "NONE")
    stage_uri = os.environ.get(
        "SM_HP_STAGE_URI",
        "hf://buckets/northwoodsystems/halo-runs/checkpoints/stage6-hard-cwe/stage_s6",
    )
    bucket_root = os.environ.get("SM_HP_BUCKET_ROOT", "hf://buckets/northwoodsystems/halo-runs")
    tp_size = int(os.environ.get("SM_HP_TP_SIZE", "4"))

    # Secrets are read from SageMaker input channel (/opt/ml/input/data/secrets) — never logged!
    sec_dir = Path("/opt/ml/input/data/secrets")
    hf_token = (sec_dir / "hf_token").read_text().strip()
    key_dst = Path("/tmp/.aws_tunnel_key")
    key_dst.write_bytes((sec_dir / "aws_key.pem").read_bytes())
    os.chmod(key_dst, 0o600)

    egress_ip = subprocess.check_output("curl -sf https://ifconfig.me", shell=True, text=True).strip()
    print(f"SAGEMAKER_EGRESS_IP={egress_ip}", flush=True)
    run("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader")
    run("df -h / /tmp")

    work = Path("/tmp/sm_work")
    venv = work / "venv_vllm"
    overlay = work / "overlay"
    base_dir = work / "models/qwen3.8-27b-super-merged"
    merged_dir = work / "models/active-merged"
    adap_dir = work / "adapter"
    for d in (work / "hf", work / "models", overlay, adap_dir):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token
    env["HF_HOME"] = str(work / "hf")
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    # 1. Install uv + isolated Python 3.12 vLLM==0.32.0 venv on NVMe /tmp
    if subprocess.run("command -v uv >/dev/null 2>&1", shell=True).returncode != 0:
        run("curl -LsSf https://astral.sh/uv/install.sh | sh")
    uv_bin = str(Path.home() / ".local/bin/uv") if (Path.home() / ".local/bin/uv").exists() else "uv"
    env["PATH"] = f"/usr/local/cuda/bin:{Path.home() / '.local/bin'}:{venv / 'bin'}:{env.get('PATH', '')}"

    subprocess.check_call([uv_bin, "venv", "--python", "3.12", str(venv)], env=env)
    subprocess.check_call(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(venv / "bin/python"),
            "vllm==0.32.0",
            "peft>=0.22.0",
            "huggingface-hub>=1.0.0",
            "hf-transfer",
            "safetensors",
        ],
        env=env,
    )

    # 2. Pull overlay from HF bucket
    subprocess.check_call([str(venv / "bin/hf"), "buckets", "cp", f"{stage_uri}/overlay.tar.gz", str(work / "overlay.tar.gz")], env=env)
    subprocess.check_call(["tar", "-xzf", str(work / "overlay.tar.gz"), "-C", str(overlay)], env=env)

    # 3. Merge base_super (+ optional Stage 6 adapter)
    subprocess.check_call(
        [
            str(venv / "bin/python"),
            str(overlay / "guardian/merge_lora_fp32.py"),
            "--base",
            "Qwen/Qwen3.8-27B",
            "--adapter",
            "harness-hub/Qwen3.8-27B-super-adapter",
            "--out",
            str(base_dir),
            "--device",
            "cuda",
            "--skip-if-exists",
        ],
        env=env,
    )
    subprocess.run(f"rm -rf {work / 'hf/hub/models--Qwen--Qwen3.8-27B'}", shell=True)

    if not adapter_subpath or adapter_subpath == "NONE":
        serve_path = base_dir
    else:
        subprocess.check_call([str(venv / "bin/hf"), "buckets", "sync", f"{bucket_root}/{adapter_subpath}", str(adap_dir)], env=env)
        subprocess.check_call(
            [
                str(venv / "bin/python"),
                str(overlay / "guardian/merge_lora_fp32.py"),
                "--base",
                str(base_dir),
                "--adapter",
                str(adap_dir),
                "--out",
                str(merged_dir),
                "--device",
                "cuda",
                "--local-only",
            ],
            env=env,
        )
        subprocess.run(f"rm -rf {base_dir}", shell=True)
        serve_path = merged_dir

    # 4. Start auto-reconnecting reverse SSH tunnel to AWS m7i.8xlarge:8001 -> local 8000
    tun = subprocess.Popen(
        [
            "bash",
            "-c",
            "while true; do "
            "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
            "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
            f"-i {key_dst} -N -R 127.0.0.1:8001:127.0.0.1:8000 ubuntu@{aws_ip}; "
            "sleep 3; done",
        ],
        stdin=subprocess.DEVNULL,
    )

    # 5. Launch vLLM FP8 TP=4 in foreground
    vllm_cmd = [
        str(venv / "bin/vllm"),
        "serve",
        str(serve_path),
        "--served-model-name",
        served_model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(tp_size),
        "--quantization",
        "fp8",
        "--language-model-only",
        "--max-model-len",
        "131072",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_xml",
        "--reasoning-parser",
        "qwen3",
        "--chat-template",
        str(overlay / "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"),
    ]
    print(f"[sm-serve] launching vLLM FP8 TP={tp_size} model={served_model}", flush=True)
    try:
        return subprocess.call(vllm_cmd, env=env)
    finally:
        tun.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
