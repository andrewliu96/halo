#!/usr/bin/env python3
"""Lightweight streaming HTTP->HTTPS reverse proxy injecting HF Bearer auth.

Listens on the isolated Docker bridge gateway (e.g. 172.28.0.1:8000 or 0.0.0.0:8000)
so network-isolated CVE containers talk to http://172.28.0.1:8000/v1 while the host
forwards directly over HTTPS to Hugging Face Jobs `--expose 8000` with HF_TOKEN.
Supports SSE streaming (`stream: true`) with zero buffering.
"""

from __future__ import annotations

import argparse
import http.client
import os
import ssl
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "authorization",
}


def make_handler(upstream_url: str, hf_token: str):
    parsed = urllib.parse.urlsplit(upstream_url.rstrip("/"))
    use_ssl = parsed.scheme == "https"
    host = parsed.hostname or ""
    port = parsed.port or (443 if use_ssl else 80)
    base_path = parsed.path.rstrip("/")
    ssl_ctx = ssl.create_default_context() if use_ssl else None

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            pass

        def _forward(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None

            out_headers = {}
            for k, v in self.headers.items():
                if k.lower() not in HOP_BY_HOP:
                    out_headers[k] = v
            out_headers["Host"] = parsed.netloc
            if hf_token:
                out_headers["Authorization"] = f"Bearer {hf_token}"
            if body is not None:
                out_headers["Content-Length"] = str(len(body))
            out_headers["Connection"] = "close"

            target_path = base_path + self.path
            conn = (
                http.client.HTTPSConnection(host, port, timeout=600, context=ssl_ctx)
                if use_ssl
                else http.client.HTTPConnection(host, port, timeout=600)
            )
            try:
                conn.request(self.command, target_path, body=body, headers=out_headers)
                resp = conn.getresponse()
                self.send_response(resp.status, resp.reason)
                is_chunked = False
                for k, v in resp.getheaders():
                    lk = k.lower()
                    if lk in ("connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"):
                        continue
                    if lk == "transfer-encoding" and "chunked" in v.lower():
                        is_chunked = True
                        self.send_header("Transfer-Encoding", "chunked")
                        continue
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    chunk = resp.read(16384)
                    if not chunk:
                        break
                    if is_chunked:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                if is_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except Exception as exc:
                msg = f"Proxy error: {exc}\n".encode("utf-8")
                try:
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(msg)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(msg)
                except Exception:
                    pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        do_GET = _forward
        do_POST = _forward
        do_PUT = _forward
        do_DELETE = _forward
        do_OPTIONS = _forward
        do_HEAD = _forward

    return ProxyHandler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--listen", default="0.0.0.0:8000")
    p.add_argument("--upstream", required=True)
    p.add_argument("--token-env", default="HF_TOKEN")
    args = p.parse_args()
    host, port_s = args.listen.rsplit(":", 1)
    token = os.environ.get(args.token_env, "").strip()
    server = ThreadingHTTPServer((host, int(port_s)), make_handler(args.upstream, token))
    print(f"[hf_auth_proxy] listening on http://{host}:{port_s} -> {args.upstream}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
