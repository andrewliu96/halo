#!/usr/bin/env python3
"""SageMaker Real-Time Inference Endpoint server (`/usr/local/bin/serve`) wrapping vLLM==0.32.0 FP8.

Runs completely offline inside a SageMaker Real-Time Endpoint (NO outbound internet required!):
  - Reads uncompressed model bundle from `/opt/ml/model/`:
      * `/opt/ml/model/vanilla_qwen38_27b/`      (raw Qwen/Qwen3.8-27B — used directly for vanilla baseline!)
      * `/opt/ml/model/super_adapter/`           (harness-hub/Qwen3.8-27B-super-adapter)
      * `/opt/ml/model/s6-r4-purerft-soup/`      (Stage 6 R4 alpha=0.70 soup adapter)
      * `/opt/ml/model/s6-r4-purerft-raw/`       (Stage 6 R4 alpha=1.00 raw adapter)
      * `/opt/ml/model/overlay/`                 (guardian/merge_lora_fp32.py + jinja-templates/qwen3/...)
  - Merges in exact FP32->BF16 onto fast NVMe scratch (`/tmp/sm_ep_work`) and launches `vllm serve`
    on `127.0.0.1:8000` with FP8 quantization, prefix caching, `qwen3_xml` tool parser, `qwen3` reasoning parser.
  - Exposes SageMaker HTTP contract on `0.0.0.0:8080`:
      * `GET  /ping`        -> 200 OK once vLLM is healthy (503 while starting/swapping)
      * `POST /invocations` ->
          - If JSON has `{"__control__": "status"}` -> returns active model & vLLM health JSON
          - If JSON has `{"__control__": "swap", "mode": "r4_soup"|"r4_raw"|"base_super"|"vanilla"}` ->
            hot-swaps vLLM inside the SAME running SageMaker Endpoint (~45-90s, zero endpoint recreation!)
          - Otherwise proxies OpenAI `/v1/chat/completions` (or `X-VLLM-Path` header) directly to
            `http://127.0.0.1:8000`, supporting both non-streaming JSON and SSE streaming (`Transfer-Encoding: chunked`)
            compatible with `sagemaker-runtime:InvokeEndpointWithResponseStream`!
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

MODEL_ROOT = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
INITIAL_MODE = os.environ.get("GUARDIAN_INITIAL_MODE", "r4_soup")
TP_SIZE = int(os.environ.get("GUARDIAN_TP_SIZE", "1"))
MAX_NUM_SEQS = int(os.environ.get("GUARDIAN_MAX_NUM_SEQS", "16"))
GPU_MEM_UTIL = os.environ.get("GUARDIAN_GPU_MEM_UTIL", "0.90")
VLLM_PORT = 8000
SERVE_PORT = 8080

MODE_NAMES = {
    "r4_soup": "guardian-s6-r4-purerft-soup",
    "r4_raw": "guardian-s6-r4-purerft-raw",
    "base_super": "base-super",
    "vanilla": "qwen3.8-27b-vanilla",
}


def pick_scratch() -> Path:
    candidates = [Path("/opt/dlami/nvme"), Path("/tmp"), Path("/opt/ml/temp")]
    best, best_free = Path("/tmp"), -1
    for c in candidates:
        if c.exists():
            free = shutil.disk_usage(c).free
            print(f"[ep-serve] scratch {c}: {free / (1024**3):.1f} GiB free", flush=True)
            if free > best_free:
                best_free = free
                best = c
    d = best / "sm_ep_work"
    d.mkdir(parents=True, exist_ok=True)
    return d


class VLLMManager:
    def __init__(self, scratch: Path) -> None:
        self.scratch = scratch
        self.base_super_dir = scratch / "base_super_merged"
        self.active_dir = scratch / "active_merged"
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.active_mode: str = ""
        self.served_model: str = ""
        self.ready: bool = False
        self.swapping: bool = False
        self.last_error: str = ""

    def _overlay(self) -> Path:
        return MODEL_ROOT / "overlay"

    def _merge(self, base: Path, adapter: Path, out: Path) -> None:
        cmd = [
            sys.executable,
            str(self._overlay() / "guardian/merge_lora_fp32.py"),
            "--base", str(base),
            "--adapter", str(adapter),
            "--out", str(out),
            "--device", "cuda",
            "--local-only",
            "--skip-if-exists",
        ]
        print(f"[ep-serve] merging {adapter.name} -> {out}", flush=True)
        subprocess.check_call(cmd)

    def _prepare_path(self, mode: str) -> Path:
        vanilla = MODEL_ROOT / "vanilla_qwen38_27b"
        if mode == "vanilla":
            return vanilla

        if not (self.base_super_dir / "merge_receipt.json").exists():
            self._merge(vanilla, MODEL_ROOT / "super_adapter", self.base_super_dir)
        if mode == "base_super":
            return self.base_super_dir

        adap_map = {
            "r4_soup": MODEL_ROOT / "s6-r4-purerft-soup",
            "r4_raw": MODEL_ROOT / "s6-r4-purerft-raw",
        }
        adap = adap_map[mode]
        shutil.rmtree(self.active_dir, ignore_errors=True)
        self._merge(self.base_super_dir, adap, self.active_dir)
        return self.active_dir

    def _stop_proc(self) -> None:
        self.ready = False
        if self.proc is not None:
            print("[ep-serve] stopping vLLM...", flush=True)
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
            self.proc = None
        subprocess.run("pkill -9 -f 'vllm serve|VLLM::EngineCore' || true", shell=True)
        time.sleep(3)

    def wait_vllm_ready(self, timeout_s: int = 900) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc is not None and self.proc.poll() is not None:
                self.last_error = f"vllm exited rc={self.proc.returncode}"
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=3) as resp:
                    if resp.status == 200:
                        self.ready = True
                        return True
            except Exception:
                pass
            time.sleep(3)
        self.last_error = "timeout waiting for vllm"
        return False

    def switch_mode(self, mode: str) -> dict:
        if mode not in MODE_NAMES:
            raise ValueError(f"Unknown mode {mode}; expected one of {list(MODE_NAMES)}")
        with self.lock:
            self.swapping = True
            self.last_error = ""
            try:
                self._stop_proc()
                serve_path = self._prepare_path(mode)
                served_name = MODE_NAMES[mode]
                env = os.environ.copy()
                env["CUDA_HOME"] = "/usr/local/cuda"
                env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"
                env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
                env["TOKENIZERS_PARALLELISM"] = "false"
                vllm_bin = str(Path(sys.executable).parent / "vllm")
                cmd = [
                    vllm_bin, "serve", str(serve_path),
                    "--served-model-name", served_name,
                    "--host", "127.0.0.1",
                    "--port", str(VLLM_PORT),
                    "--tensor-parallel-size", str(TP_SIZE),
                    "--quantization", "fp8",
                    "--language-model-only",
                    "--max-model-len", "131072",
                    "--max-num-seqs", str(MAX_NUM_SEQS),
                    "--gpu-memory-utilization", str(GPU_MEM_UTIL),
                    "--enable-prefix-caching",
                    "--enable-auto-tool-choice",
                    "--tool-call-parser", "qwen3_xml",
                    "--reasoning-parser", "qwen3",
                    "--chat-template", str(self._overlay() / "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"),
                ]
                print(f"[ep-serve] launching vLLM mode={mode} model={served_name} path={serve_path}", flush=True)
                self.proc = subprocess.Popen(cmd, env=env)
                self.active_mode = mode
                self.served_model = served_name
                ok = self.wait_vllm_ready(timeout_s=900)
                print(f"[ep-serve] vLLM ready={ok} mode={mode} model={served_name}", flush=True)
                return {"ok": ok, "mode": mode, "served_model": served_name, "error": self.last_error}
            finally:
                self.swapping = False


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(mgr: VLLMManager):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/ping":
                if mgr.ready or mgr.swapping:
                    self._send_json(200, {"status": "ok", "ready": mgr.ready, "swapping": mgr.swapping, "model": mgr.served_model})
                else:
                    self._send_json(503, {"status": "starting", "error": mgr.last_error})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            if "__control__" in payload:
                act = payload["__control__"]
                if act == "status":
                    self._send_json(200, {
                        "ready": mgr.ready,
                        "swapping": mgr.swapping,
                        "mode": mgr.active_mode,
                        "served_model": mgr.served_model,
                        "error": mgr.last_error,
                    })
                    return
                if act == "models":
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=5) as r:
                            data = r.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    except Exception as e:
                        self._send_json(503, {"error": str(e)})
                    return
                if act == "swap":
                    target_mode = str(payload["mode"])
                    if target_mode not in MODE_NAMES:
                        self._send_json(400, {"error": f"unknown mode: {target_mode}"})
                        return
                    threading.Thread(target=mgr.switch_mode, args=(target_mode,), daemon=True).start()
                    self._send_json(202, {"status": "swapping", "target_mode": target_mode, "served_model": MODE_NAMES[target_mode]})
                    return
                self._send_json(400, {"error": f"unknown control action: {act}"})
                return

            vllm_path = str(payload.pop("__vllm_path__", "/v1/chat/completions"))
            fwd_body = json.dumps(payload).encode("utf-8")
            is_stream = bool(payload.get("stream", False))

            conn = http.client.HTTPConnection("127.0.0.1", VLLM_PORT, timeout=600)
            try:
                conn.request(
                    "POST",
                    vllm_path,
                    body=fwd_body,
                    headers={"Content-Type": "application/json", "Connection": "close"},
                )
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "text/event-stream" if is_stream else "application/json")
                if is_stream:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except BrokenPipeError:
                pass
            except Exception as e:
                try:
                    self._send_json(502, {"error": str(e)})
                except Exception:
                    pass
            finally:
                conn.close()

    return Handler


def main() -> int:
    subprocess.run("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader", shell=True)
    subprocess.run("df -h / /tmp /opt/ml/model 2>/dev/null || df -h / /tmp", shell=True)
    scratch = pick_scratch()
    mgr = VLLMManager(scratch)

    # Start HTTP server FIRST in background thread so /ping is responsive while vLLM boots!
    srv = ThreadingHTTPServer(("0.0.0.0", SERVE_PORT), make_handler(mgr))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    print(f"[ep-serve] HTTP server listening on 0.0.0.0:{SERVE_PORT}", flush=True)

    res = mgr.switch_mode(INITIAL_MODE)
    if not res["ok"]:
        print(f"[ep-serve] FATAL initial vLLM start failed: {res}", flush=True)
        return 1

    print("[ep-serve] READY FOR INVOCATIONS!", flush=True)
    while True:
        time.sleep(30)
        if not mgr.swapping and mgr.proc is not None and mgr.proc.poll() is not None:
            print(f"[ep-serve] vLLM crashed rc={mgr.proc.returncode}, restarting {mgr.active_mode}", flush=True)
            mgr.switch_mode(mgr.active_mode)


if __name__ == "__main__":
    raise SystemExit(main())
