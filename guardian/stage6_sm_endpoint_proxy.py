#!/usr/bin/env python3
"""Local OpenAI-compatible HTTP bridge on AWS EC2 (`127.0.0.1:8001`) -> SageMaker Real-Time Endpoint.

Translates standard OpenAI `/v1/models` and `/v1/chat/completions` (both streaming SSE and non-streaming)
into AWS `sagemaker-runtime:InvokeEndpoint` / `InvokeEndpointWithResponseStream` calls over AWS private network,
so both `stage4c_aws_opencode_worker.py` and unmodified `harbor==0.27.0` work with zero code changes!
"""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import threading
import time
from typing import Any

import boto3
from botocore.config import Config


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(sm_client: Any, endpoint_name: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/v1/models"):
                try:
                    resp = sm_client.invoke_endpoint(
                        EndpointName=endpoint_name,
                        ContentType="application/json",
                        Body=json.dumps({"__control__": "models"}).encode("utf-8"),
                    )
                    data = resp["Body"].read()
                    self._send_bytes(200, data)
                except Exception as e:
                    self._send_bytes(502, json.dumps({"error": str(e)}).encode("utf-8"))
                return
            if self.path == "/health":
                self._send_bytes(200, b'{"status":"ok"}')
                return
            self._send_bytes(404, b'{"error":"not found"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_bytes(400, json.dumps({"error": f"bad json: {e}"}).encode("utf-8"))
                return

            if "__control__" not in payload:
                payload["__vllm_path__"] = self.path
            is_stream = bool(payload.get("stream", False)) and "__control__" not in payload
            body_bytes = json.dumps(payload).encode("utf-8")

            try:
                if is_stream:
                    resp = sm_client.invoke_endpoint_with_response_stream(
                        EndpointName=endpoint_name,
                        ContentType="application/json",
                        Body=body_bytes,
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for event in resp["Body"]:
                        chunk = event.get("PayloadPart", {}).get("Bytes")
                        if chunk:
                            self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                            self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    resp = sm_client.invoke_endpoint(
                        EndpointName=endpoint_name,
                        ContentType="application/json",
                        Body=body_bytes,
                    )
                    data = resp["Body"].read()
                    ctype = resp.get("ContentType", "application/json")
                    self._send_bytes(200, data, ctype=ctype)
            except BrokenPipeError:
                pass
            except Exception as e:
                try:
                    self._send_bytes(502, json.dumps({"error": str(e)}).encode("utf-8"))
                except Exception:
                    pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint-name", required=True)
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()

    cfg = Config(read_timeout=600, connect_timeout=30, max_pool_connections=64, retries={"max_attempts": 2})
    sm = boto3.client("sagemaker-runtime", region_name=args.region, config=cfg)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(sm, args.endpoint_name))
    print(f"[sm-ep-proxy] http://{args.host}:{args.port} -> SageMaker endpoint {args.endpoint_name} ({args.region})", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
