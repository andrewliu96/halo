#!/usr/bin/env python3
"""Run Colab vLLM FP8 server + reverse SSH tunnel INSIDE an active `colab exec --timeout 0` cell.

Keeping this runner executing inside the Jupyter kernel with a 20s heartbeat guarantees
Colab always sees the runtime as BUSY (never idle-reaped!). To gracefully stop serving
and switch to training (keeping the Colab VM and cached base_super merge intact), create
the sentinel file `/content/STOP_SERVE` (e.g. via `colab ssh -s <sess> -- touch /content/STOP_SERVE </dev/null`).
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

STOP_FILE = Path("/content/STOP_SERVE")
STOP_FILE.unlink(missing_ok=True)

aws_ip = os.environ["AWS_IP"]
adapter_subpath = os.environ.get("ADAPTER_SUBPATH", "NONE")
served_model = os.environ.get("SERVED_MODEL_NAME", "base-super")
hf_token = Path("/content/.hf_token").read_text().strip()

# 1. Start persistent auto-reconnecting reverse SSH tunnel (AWS 127.0.0.1:8001 -> Colab 127.0.0.1:8000)
subprocess.run("pkill -9 -f 'ssh.*127.0.0.1:8001' || true", shell=True)
tunnel_proc = subprocess.Popen(
    [
        "bash",
        "-c",
        f"while [ ! -f {STOP_FILE} ]; do "
        "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
        "-o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
        f"-i /content/.aws_tunnel_key -N -R 127.0.0.1:8001:127.0.0.1:8000 ubuntu@{aws_ip}; "
        "sleep 2; done",
    ],
    stdin=subprocess.DEVNULL,
    stdout=open("/content/ssh_tunnel.log", "wb"),
    stderr=subprocess.STDOUT,
)

# 2. Start vLLM FP8 server (reuses cached /content/work/models/qwen3.8-27b-super-merged)
env = os.environ.copy()
env["HF_TOKEN"] = hf_token
env["ADAPTER_SUBPATH"] = adapter_subpath
env["SERVED_MODEL_NAME"] = served_model
serve_log = open("/content/vllm_serve.log", "wb")
serve_proc = subprocess.Popen(
    ["bash", "/content/stage6_colab_serve.sh"],
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=serve_log,
    stderr=subprocess.STDOUT,
)

print(f"[keepalive] started serve pid={serve_proc.pid} tunnel pid={tunnel_proc.pid} model={served_model} aws={aws_ip}", flush=True)

t0 = time.time()
rc = 0
try:
    while True:
        if STOP_FILE.exists():
            print(f"[keepalive] {STOP_FILE} detected at {time.time()-t0:.0f}s; shutting down serve cleanly...", flush=True)
            break
        ret = serve_proc.poll()
        if ret is not None:
            print(f"[keepalive] ERROR: stage6_colab_serve.sh exited early with rc={ret}!", flush=True)
            tail = subprocess.check_output("tail -n 30 /content/vllm_serve.log || true", shell=True, text=True)
            print(tail, flush=True)
            rc = ret or 2
            break
        # 20s heartbeat to Jupyter kernel stdout -> Colab ALWAYS sees kernel BUSY!
        gpu = subprocess.check_output(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader",
            shell=True,
            text=True,
        ).strip()
        vllm_ok = subprocess.run("curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1", shell=True).returncode == 0
        tun_ok = subprocess.run(f"pgrep -f 'ssh.*{aws_ip}' >/dev/null 2>&1", shell=True).returncode == 0
        print(f"[keepalive t={time.time()-t0:5.0f}s] vllm_ready={int(vllm_ok)} tunnel={int(tun_ok)} gpu=({gpu})", flush=True)
        time.sleep(20)
finally:
    for proc in (serve_proc, tunnel_proc):
        try:
            proc.terminate()
        except Exception:
            pass
    subprocess.run("pkill -9 -f 'vllm serve|VLLM::EngineCore' || true", shell=True)
    serve_log.close()
    STOP_FILE.unlink(missing_ok=True)
    print(f"[keepalive] exited rc={rc}", flush=True)

if rc != 0:
    sys.exit(rc)
