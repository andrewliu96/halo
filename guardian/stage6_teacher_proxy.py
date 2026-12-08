#!/usr/bin/env python3
"""Stage 6 Multi-Teacher OpenAI-Compatible Streaming Proxy (AWS Bedrock Ergo/Kimi + Nebius GLM-5.4/DeepSeek).

Runs on the AWS Docker host (`172.28.0.1:8000`) so unmodified `opencode@1.18.35` inside air-gapped
`guardian-internal` containers can talk to:
  1. AWS Bedrock `converse_stream` (`us.amazon.ergo-1.0`, `global.amazon.ergo-1.0`, `us.moonshotai.kimi-k3.1`)
     - Translates OpenAI `/v1/chat/completions` <-> Bedrock Converse cleanly (multi-turn toolUse/toolResult,
       explicit `cachePoint` prompt caching for `$0.03/M` cached input on Ergo 1.0, jittered retries on throttling).
     - Streams `reasoningContent.text` -> OpenAI `delta.reasoning_content` so `opencode@1.18.35` captures 100%
       of `<think>` reasoning losslessly!
  2. Nebius Token Factory (`zai-org/GLM-5.4`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, etc.)
     - Streams OpenAI SSE directly and normalizes `delta.reasoning` -> `delta.reasoning_content` (critical for
       DeepSeek-V4.1-Flash on Nebius!).
     - Tracks live token spend across all providers and enforces `--max-nebius-usd` hard budget cap.
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import os
import random
import socketserver
import ssl
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

BEDROCK_ALIASES: dict[str, str] = {
    "ergo": "us.amazon.ergo-1.0",
    "ergo-1.0": "us.amazon.ergo-1.0",
    "amazon.ergo-1.0": "us.amazon.ergo-1.0",
    "us.amazon.ergo-1.0": "us.amazon.ergo-1.0",
    "global.amazon.ergo-1.0": "global.amazon.ergo-1.0",
    "kimi": "us.moonshotai.kimi-k3.1",
    "kimi-k3.1": "us.moonshotai.kimi-k3.1",
    "us.moonshotai.kimi-k3.1": "us.moonshotai.kimi-k3.1",
    "global.moonshotai.kimi-k3.1": "global.moonshotai.kimi-k3.1",
    "glm-5": "zai.glm-5",
    "zai.glm-5": "zai.glm-5",
    "deepseek-v3.2": "deepseek.v3.2",
    "deepseek.v3.2": "deepseek.v3.2",
    "minimax-m2.5": "minimax.minimax-m2.5",
    "minimax.minimax-m2.5": "minimax.minimax-m2.5",
}

BEDROCK_EXTRA_FIELDS: dict[str, dict[str, Any]] = {
    "zai.glm-5": {"reasoning_config": "high"},
    "deepseek.v3.2": {"reasoning_config": "high"},
}

BEDROCK_NO_CACHE: set[str] = {
    "zai.glm-5",
    "deepseek.v3.2",
    "minimax.minimax-m2.5",
}

OPENROUTER_ALIASES: dict[str, str] = {
    "hy4": "tencent/hy4",
    "tencent/hy4": "tencent/hy4",
    "hy4-preview": "tencent/hy4-preview",
    "tencent/hy4-preview": "tencent/hy4-preview",
    "hy4-flash": "tencent/hy4-flash",
    "or-deepseek-v4.1-flash": "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash-1017": "deepseek/deepseek-v4.1-flash-1017",
    "or-glm-5.4": "z-ai/glm-5.4",
    "z-ai/glm-5.4": "z-ai/glm-5.4",
    "or-qwen3.8-2.4t": "qwen/qwen3.8-2.4t-a95b",
}

NEBIUS_ALIASES: dict[str, str] = {
    "glm-5.4": "zai-org/GLM-5.4",
    "zai-org/GLM-5.4": "zai-org/GLM-5.4",
    "glm-5.3": "zai-org/GLM-5.3",
    "zai-org/GLM-5.3": "zai-org/GLM-5.3",
    "deepseek-v4.1-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-v4.1-flash-fast": "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast": "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "deepseek-ai/DeepSeek-V4-Pro-0813": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "minimax-m3.1-flash": "MiniMaxAI/MiniMax-M3.1-Flash",
    "MiniMaxAI/MiniMax-M3.1-Flash": "MiniMaxAI/MiniMax-M3.1-Flash",
}

# Approximate per-1M token pricing for live spend tracking & safety budget caps (USD)
PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    # model_id: (input, cached_input, output)
    "us.amazon.ergo-1.0": (1.00, 0.03, 3.00),
    "global.amazon.ergo-1.0": (1.00, 0.03, 3.00),
    "us.moonshotai.kimi-k3.1": (1.20, 0.20, 4.00),
    "global.moonshotai.kimi-k3.1": (1.20, 0.20, 4.00),
    "zai.glm-5": (1.00, 0.20, 3.20),
    "deepseek.v3.2": (0.60, 0.15, 2.00),
    "minimax.minimax-m2.5": (0.50, 0.12, 1.80),
    "zai-org/GLM-5.4": (1.40, 0.26, 4.40),
    "zai-org/GLM-5.3": (1.00, 0.20, 3.20),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.60, 0.15, 2.00),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast": (0.80, 0.20, 2.50),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.00, 0.25, 3.00),
    "MiniMaxAI/MiniMax-M3.1-Flash": (0.50, 0.12, 1.80),
    "tencent/hy4": (0.834, 0.042, 2.501),
    "tencent/hy4-preview": (0.834, 0.042, 2.501),
    "tencent/hy4-flash": (0.07, 0.02, 0.28),
    "deepseek/deepseek-v4.1-flash-1017": (0.02, 0.001, 0.20),
    "z-ai/glm-5.4": (1.40, 0.26, 4.40),
    "qwen/qwen3.8-2.4t-a95b": (2.00, 0.40, 6.00),
}


class SpendTracker:
    def __init__(
        self,
        max_nebius_usd: float = 65.0,
        max_aws_usd: float = 400.0,
        max_openrouter_usd: float = 74.0,
        stats_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.max_nebius_usd = max_nebius_usd
        self.max_aws_usd = max_aws_usd
        self.max_openrouter_usd = max_openrouter_usd
        self.stats_path = stats_path
        self.by_model: dict[str, dict[str, float]] = {}
        self.req_count = 0

    def record(self, provider: str, model_id: str, in_tok: int, cache_read_tok: int, out_tok: int, exact_usd: float | None = None) -> None:
        if exact_usd is not None and exact_usd >= 0.0:
            usd = float(exact_usd)
        else:
            p_in, p_cache, p_out = PRICING_PER_M.get(model_id, (1.20, 0.25, 4.00))
            uncached_in = max(0, in_tok - cache_read_tok)
            usd = (uncached_in * p_in + cache_read_tok * p_cache + out_tok * p_out) / 1_000_000.0
        with self._lock:
            self.req_count += 1
            st = self.by_model.setdefault(
                model_id,
                {"provider": provider, "requests": 0, "in_tok": 0, "cache_read_tok": 0, "out_tok": 0, "est_usd": 0.0},
            )
            st["requests"] += 1
            st["in_tok"] += int(in_tok)
            st["cache_read_tok"] += int(cache_read_tok)
            st["out_tok"] += int(out_tok)
            st["est_usd"] = round(float(st["est_usd"]) + usd, 6)
            if self.stats_path and self.req_count % 20 == 0:
                self._flush_unlocked()

    def provider_usd(self, provider: str) -> float:
        with self._lock:
            return sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == provider)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            aws_u = round(sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == "bedrock"), 4)
            neb_u = round(sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == "nebius"), 4)
            or_u = round(sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == "openrouter"), 4)
            return {"requests": self.req_count, "aws_est_usd": aws_u, "nebius_est_usd": neb_u, "openrouter_est_usd": or_u, "by_model": dict(self.by_model)}

    def flush(self) -> None:
        with self._lock:
            self._flush_unlocked()

    def _flush_unlocked(self) -> None:
        if self.stats_path:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            aws_u = round(sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == "bedrock"), 4)
            neb_u = round(sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == "nebius"), 4)
            or_u = round(sum(float(v["est_usd"]) for v in self.by_model.values() if v["provider"] == "openrouter"), 4)
            payload = {"requests": self.req_count, "aws_est_usd": aws_u, "nebius_est_usd": neb_u, "openrouter_est_usd": or_u, "by_model": self.by_model}
            self.stats_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ----------------------------- OpenAI <-> AWS Bedrock Converse Translation -----------------------------


def _flatten_content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p)
    return str(content)


def _sanitize_json_schema(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("$schema", "additionalProperties") and k == "$schema":
                continue
            out[k] = _sanitize_json_schema(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_json_schema(x) for x in obj]
    return obj


def openai_to_bedrock_converse(
    req: dict[str, Any],
    model_id: str,
    enable_cache: bool = True,
) -> dict[str, Any]:
    """Translate OpenAI Chat Completions payload -> AWS Bedrock Converse request dict."""
    oai_msgs = req.get("messages") or []
    system_blocks: list[dict[str, Any]] = []
    conv_msgs: list[dict[str, Any]] = []

    def _append_msg(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if conv_msgs and conv_msgs[-1]["role"] == role:
            conv_msgs[-1]["content"].extend(blocks)
        else:
            conv_msgs.append({"role": role, "content": list(blocks)})

    for m in oai_msgs:
        role = str(m.get("role") or "user")
        if role in ("system", "developer"):
            txt = _flatten_content_to_text(m.get("content")).strip()
            if txt:
                system_blocks.append({"text": txt})
            continue

        if role == "tool":
            tcid = str(m.get("tool_call_id") or f"call_{uuid.uuid4().hex[:8]}")
            txt = _flatten_content_to_text(m.get("content"))
            if not txt:
                txt = "(empty output)"
            _append_msg(
                "user",
                [{"toolResult": {"toolUseId": tcid, "content": [{"text": txt}]}}],
            )
            continue

        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            txt = _flatten_content_to_text(m.get("content"))
            if txt:
                blocks.append({"text": txt})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "bash")
                tcid = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {"value": parsed_args}
                    except Exception:
                        parsed_args = {"raw": raw_args}
                else:
                    parsed_args = {}
                blocks.append({"toolUse": {"toolUseId": tcid, "name": name, "input": parsed_args}})
            if not blocks:
                blocks.append({"text": " "})
            _append_msg("assistant", blocks)
            continue

        # Default: user
        txt = _flatten_content_to_text(m.get("content"))
        if not txt:
            txt = " "
        _append_msg("user", [{"text": txt}])

    # Converse requires first message to be user
    if not conv_msgs or conv_msgs[0]["role"] != "user":
        conv_msgs.insert(0, {"role": "user", "content": [{"text": "Continue."}]})

    # Convert tools
    tool_config: dict[str, Any] | None = None
    oai_tools = req.get("tools") or []
    if oai_tools:
        b_tools: list[dict[str, Any]] = []
        for t in oai_tools:
            fn = t.get("function") or t
            name = str(fn.get("name") or "")
            if not name:
                continue
            desc = str(fn.get("description") or f"Tool {name}")[:4096]
            params = fn.get("parameters") or {"type": "object", "properties": {}}
            schema = _sanitize_json_schema(params)
            if not isinstance(schema, dict) or "type" not in schema:
                schema = {"type": "object", "properties": {}}
            b_tools.append({"toolSpec": {"name": name, "description": desc, "inputSchema": {"json": schema}}})
        if b_tools:
            if enable_cache:
                b_tools.append({"cachePoint": {"type": "default"}})
            tool_config = {"tools": b_tools}
            tc_opt = req.get("tool_choice")
            if tc_opt == "required":
                tool_config["toolChoice"] = {"any": {}}
            elif isinstance(tc_opt, dict) and tc_opt.get("type") == "function":
                fname = (tc_opt.get("function") or {}).get("name")
                if fname:
                    tool_config["toolChoice"] = {"tool": {"name": str(fname)}}

    # Prompt caching (up to 4 cachePoints total: system + tools + last 2 user turns)
    if enable_cache:
        if system_blocks:
            system_blocks.append({"cachePoint": {"type": "default"}})
        user_idxs = [i for i, m in enumerate(conv_msgs) if m["role"] == "user"]
        for ui in user_idxs[-2:]:
            conv_msgs[ui]["content"].append({"cachePoint": {"type": "default"}})

    max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 16384)
    max_tokens = max(256, min(max_tokens, 32768))
    inf_cfg: dict[str, Any] = {"maxTokens": max_tokens}
    if req.get("temperature") is not None:
        inf_cfg["temperature"] = float(req["temperature"])
    if req.get("top_p") is not None:
        inf_cfg["topP"] = float(req["top_p"])

    kwargs: dict[str, Any] = {
        "modelId": model_id,
        "messages": conv_msgs,
        "inferenceConfig": inf_cfg,
    }
    if system_blocks:
        kwargs["system"] = system_blocks
    if tool_config:
        kwargs["toolConfig"] = tool_config
    extra = BEDROCK_EXTRA_FIELDS.get(model_id)
    if extra:
        kwargs["additionalModelRequestFields"] = dict(extra)
    return kwargs


def _map_stop_reason(sr: str | None) -> str:
    if sr == "tool_use":
        return "tool_calls"
    if sr == "max_tokens":
        return "length"
    return "stop"


# ----------------------------- Multi-Teacher Proxy Server -----------------------------


def start_teacher_proxy(
    *,
    listen_host: str = "172.28.0.1",
    listen_port: int = 8000,
    aws_region: str = "us-east-1",
    aws_profile: str = "",
    nebius_api_key: str = "",
    openrouter_api_key: str = "",
    max_nebius_usd: float = 65.0,
    max_aws_usd: float = 400.0,
    max_openrouter_usd: float = 74.0,
    stats_path: Path | None = None,
) -> tuple[socketserver.ThreadingTCPServer, SpendTracker]:
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=aws_profile) if aws_profile else boto3.Session()
    bedrock_client = session.client(
        "bedrock-runtime",
        region_name=aws_region,
        config=Config(read_timeout=300, connect_timeout=30, retries={"max_attempts": 2}, max_pool_connections=64),
    )
    tracker = SpendTracker(
        max_nebius_usd=max_nebius_usd,
        max_aws_usd=max_aws_usd,
        max_openrouter_usd=max_openrouter_usd,
        stats_path=stats_path,
    )
    ssl_ctx = ssl.create_default_context()

    def _resolve_model(raw_model: str) -> tuple[str, str]:
        m = raw_model.strip()
        if m.startswith("vllm/"):
            m = m[5:]
        if m in OPENROUTER_ALIASES:
            return "openrouter", OPENROUTER_ALIASES[m]
        if m in BEDROCK_ALIASES:
            return "bedrock", BEDROCK_ALIASES[m]
        if m in NEBIUS_ALIASES:
            return "nebius", NEBIUS_ALIASES[m]
        if any(m.startswith(p) for p in ("tencent/", "deepseek/", "z-ai/", "qwen/")):
            return "openrouter", m
        if any(m.startswith(p) for p in ("us.", "global.", "amazon.", "moonshotai.")):
            return "bedrock", m
        return "nebius", m

    class TeacherProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/models"):
                all_ids = sorted(set(OPENROUTER_ALIASES.keys()) | set(BEDROCK_ALIASES.keys()) | set(NEBIUS_ALIASES.keys()))
                self._send_json(200, {"object": "list", "data": [{"id": x, "object": "model"} for x in all_ids]})
                return
            if self.path.rstrip("/").endswith("/stats"):
                self._send_json(200, tracker.snapshot())
                return
            self._send_json(200, {"status": "ok"})

        def do_OPTIONS(self) -> None:
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            raw_model = str(req.get("model") or "tencent/hy4")
            provider, resolved_model = _resolve_model(raw_model)

            if provider == "nebius" and tracker.provider_usd("nebius") >= tracker.max_nebius_usd:
                self._send_json(429, {"error": {"message": f"Nebius safety budget cap reached (${tracker.max_nebius_usd})"}})
                return
            if provider == "openrouter" and tracker.provider_usd("openrouter") >= tracker.max_openrouter_usd:
                self._send_json(429, {"error": {"message": f"OpenRouter safety budget cap reached (${tracker.max_openrouter_usd})"}})
                return
            if provider == "bedrock" and tracker.provider_usd("bedrock") >= tracker.max_aws_usd:
                self._send_json(429, {"error": {"message": f"AWS Bedrock safety budget cap reached (${tracker.max_aws_usd})"}})
                return

            if provider == "bedrock":
                self._handle_bedrock(req, raw_model, resolved_model)
            elif provider == "openrouter":
                self._handle_openai_upstream(req, raw_model, resolved_model, "openrouter", "openrouter.ai", "/api/v1/chat/completions", openrouter_api_key)
            else:
                self._handle_openai_upstream(req, raw_model, resolved_model, "nebius", "api.studio.nebius.com", "/v1/chat/completions", nebius_api_key)

        def _write_sse(self, obj: dict[str, Any]) -> None:
            payload = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
            self.wfile.flush()

        def _end_sse(self) -> None:
            done_b = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(done_b):x}\r\n".encode("ascii") + done_b + b"\r\n0\r\n\r\n")
            self.wfile.flush()

        def _handle_bedrock(self, req: dict[str, Any], raw_model: str, model_id: str) -> None:
            stream = bool(req.get("stream", False))
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            use_cache = model_id not in BEDROCK_NO_CACHE
            last_err: Exception | None = None

            for attempt in range(7):
                kwargs = openai_to_bedrock_converse(req, model_id, enable_cache=use_cache)
                try:
                    if not stream:
                        resp = bedrock_client.converse(**kwargs)
                        blocks = (resp.get("output") or {}).get("message", {}).get("content") or []
                        reas_parts, txt_parts, tcs = [], [], []
                        for blk in blocks:
                            if "reasoningContent" in blk:
                                rt = (blk["reasoningContent"].get("reasoningText") or {}).get("text")
                                if rt:
                                    reas_parts.append(str(rt))
                            elif "text" in blk:
                                txt_parts.append(str(blk["text"]))
                            elif "toolUse" in blk:
                                tu = blk["toolUse"]
                                tcs.append(
                                    {
                                        "id": str(tu.get("toolUseId") or f"call_{uuid.uuid4().hex[:8]}"),
                                        "type": "function",
                                        "function": {
                                            "name": str(tu["name"]),
                                            "arguments": json.dumps(tu.get("input") or {}, ensure_ascii=False),
                                        },
                                    }
                                )
                        usage = resp.get("usage") or {}
                        in_t = int(usage.get("inputTokens") or 0)
                        out_t = int(usage.get("outputTokens") or 0)
                        cr_t = int(usage.get("cacheReadInputTokens") or 0)
                        tracker.record("bedrock", model_id, in_t + cr_t, cr_t, out_t)
                        msg_out: dict[str, Any] = {"role": "assistant", "content": "".join(txt_parts) or None}
                        if reas_parts:
                            msg_out["reasoning_content"] = "".join(reas_parts)
                        if tcs:
                            msg_out["tool_calls"] = tcs
                        self._send_json(
                            200,
                            {
                                "id": cid,
                                "object": "chat.completion",
                                "created": created,
                                "model": raw_model,
                                "choices": [{"index": 0, "message": msg_out, "finish_reason": _map_stop_reason(resp.get("stopReason"))}],
                                "usage": {
                                    "prompt_tokens": in_t + cr_t,
                                    "completion_tokens": out_t,
                                    "total_tokens": in_t + cr_t + out_t,
                                    "prompt_tokens_details": {"cached_tokens": cr_t},
                                },
                            },
                        )
                        return

                    # Streaming converse_stream
                    resp = bedrock_client.converse_stream(**kwargs)
                    event_stream = resp["stream"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    # Initial role delta
                    self._write_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": raw_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                    )

                    block_to_tool_idx: dict[int, int] = {}
                    next_tool_idx = 0
                    finish_reason = "stop"
                    in_t, out_t, cr_t = 0, 0, 0

                    for ev in event_stream:
                        if "contentBlockStart" in ev:
                            cbs = ev["contentBlockStart"]
                            bidx = int(cbs.get("contentBlockIndex", 0))
                            start = cbs.get("start") or {}
                            if "toolUse" in start:
                                tu = start["toolUse"]
                                t_idx = next_tool_idx
                                next_tool_idx += 1
                                block_to_tool_idx[bidx] = t_idx
                                self._write_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": raw_model,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {
                                                    "tool_calls": [
                                                        {
                                                            "index": t_idx,
                                                            "id": str(tu.get("toolUseId") or f"call_{uuid.uuid4().hex[:8]}"),
                                                            "type": "function",
                                                            "function": {"name": str(tu["name"]), "arguments": ""},
                                                        }
                                                    ]
                                                },
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                                )
                        elif "contentBlockDelta" in ev:
                            cbd = ev["contentBlockDelta"]
                            bidx = int(cbd.get("contentBlockIndex", 0))
                            delta = cbd.get("delta") or {}
                            if "reasoningContent" in delta:
                                rtxt = delta["reasoningContent"].get("text")
                                if rtxt:
                                    self._write_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": raw_model,
                                            "choices": [{"index": 0, "delta": {"reasoning_content": str(rtxt)}, "finish_reason": None}],
                                        }
                                    )
                            elif "text" in delta:
                                txt = delta["text"]
                                if txt:
                                    self._write_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": raw_model,
                                            "choices": [{"index": 0, "delta": {"content": str(txt)}, "finish_reason": None}],
                                        }
                                    )
                            elif "toolUse" in delta:
                                arg_chunk = delta["toolUse"].get("input")
                                if arg_chunk is not None:
                                    t_idx = block_to_tool_idx.get(bidx, max(0, next_tool_idx - 1))
                                    self._write_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": raw_model,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "tool_calls": [
                                                            {"index": t_idx, "function": {"arguments": str(arg_chunk)}}
                                                        ]
                                                    },
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    )
                        elif "messageStop" in ev:
                            finish_reason = _map_stop_reason(ev["messageStop"].get("stopReason"))
                        elif "metadata" in ev:
                            usage = ev["metadata"].get("usage") or {}
                            in_t = int(usage.get("inputTokens") or 0)
                            out_t = int(usage.get("outputTokens") or 0)
                            cr_t = int(usage.get("cacheReadInputTokens") or 0)

                    tracker.record("bedrock", model_id, in_t + cr_t, cr_t, out_t)
                    self._write_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": raw_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": in_t + cr_t,
                                "completion_tokens": out_t,
                                "total_tokens": in_t + cr_t + out_t,
                                "prompt_tokens_details": {"cached_tokens": cr_t},
                            },
                        }
                    )
                    self._end_sse()
                    return
                except Exception as exc:
                    last_err = exc
                    es = str(exc)
                    if use_cache and ("cachePoint" in es or "prompt caching" in es.lower() or "ValidationException" in es):
                        use_cache = False
                        continue
                    retryable = any(k in es for k in ("Throttling", "ServiceUnavailable", "ModelTimeout", "TooManyRequests", "InternalServer", "ReadTimeout"))
                    if retryable and attempt < 6:
                        time.sleep(min(25.0, (1.8 ** attempt) + random.uniform(0.2, 1.5)))
                        continue
                    break

            self._send_json(502, {"error": {"message": f"Bedrock error ({model_id}): {last_err}"}})

        def _handle_openai_upstream(
            self,
            req: dict[str, Any],
            raw_model: str,
            model_id: str,
            provider_name: str,
            up_host: str,
            up_path: str,
            api_key: str,
        ) -> None:
            if not api_key:
                self._send_json(500, {"error": {"message": f"{provider_name} API key not configured"}})
                return
            fwd_req = dict(req)
            fwd_req["model"] = model_id
            fwd_req.pop("reasoning_effort", None)
            if fwd_req.get("stream"):
                fwd_req["stream_options"] = {"include_usage": True}
            if provider_name == "openrouter":
                fwd_req["usage"] = {"include": True}
                if "reasoning" not in fwd_req:
                    fwd_req["reasoning"] = {"effort": "high"}
            payload = json.dumps(fwd_req, ensure_ascii=False).encode("utf-8")
            headers = {
                "Host": up_host,
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Connection": "close",
            }

            last_err: Exception | None = None
            for attempt in range(6):
                conn = None
                try:
                    conn = http.client.HTTPSConnection(up_host, 443, timeout=300, context=ssl_ctx)
                    conn.request("POST", up_path, body=payload, headers=headers)
                    resp = conn.getresponse()
                    if resp.status in (429, 502, 503, 504, 529) and attempt < 5:
                        try:
                            resp.read()
                        except Exception:
                            pass
                        conn.close()
                        time.sleep(min(25.0, (1.8 ** attempt) + random.uniform(0.2, 1.5)))
                        continue

                    if resp.status != 200 or not fwd_req.get("stream"):
                        raw_resp = resp.read()
                        conn.close()
                        if resp.status == 200:
                            try:
                                d = json.loads(raw_resp.decode("utf-8"))
                                for ch in d.get("choices") or []:
                                    m = ch.get("message") or {}
                                    if m.get("reasoning") and not m.get("reasoning_content"):
                                        m["reasoning_content"] = m["reasoning"]
                                u = d.get("usage") or {}
                                cr = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
                                exact_c = float(u["cost"]) if u.get("cost") is not None else None
                                tracker.record(provider_name, model_id, int(u.get("prompt_tokens") or 0), cr, int(u.get("completion_tokens") or 0), exact_usd=exact_c)
                                raw_resp = json.dumps(d, ensure_ascii=False).encode("utf-8")
                            except Exception:
                                pass
                        self.send_response(resp.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw_resp)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(raw_resp)
                        return

                    # Streaming SSE forwarding + normalize `reasoning` -> `reasoning_content`
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    buf = b""
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line_b, buf = buf.split(b"\n", 1)
                            line = line_b.decode("utf-8", errors="replace").rstrip("\r")
                            if not line:
                                continue
                            if line.startswith("data:"):
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    self._end_sse()
                                    conn.close()
                                    return
                                try:
                                    ev = json.loads(data_str)
                                    for ch in ev.get("choices") or []:
                                        dl = ch.get("delta") or {}
                                        if dl.get("reasoning") and not dl.get("reasoning_content"):
                                            dl["reasoning_content"] = dl["reasoning"]
                                    u = ev.get("usage")
                                    if isinstance(u, dict) and (u.get("prompt_tokens") or u.get("completion_tokens")):
                                        cr = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
                                        exact_c = float(u["cost"]) if u.get("cost") is not None else None
                                        tracker.record(provider_name, model_id, int(u.get("prompt_tokens") or 0), cr, int(u.get("completion_tokens") or 0), exact_usd=exact_c)
                                    self._write_sse(ev)
                                except Exception:
                                    out_l = (line + "\n\n").encode("utf-8")
                                    self.wfile.write(f"{len(out_l):x}\r\n".encode("ascii") + out_l + b"\r\n")
                                    self.wfile.flush()
                    self._end_sse()
                    conn.close()
                    return
                except Exception as exc:
                    last_err = exc
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    if attempt < 5:
                        time.sleep(min(20.0, (1.8 ** attempt) + random.uniform(0.2, 1.2)))
            self._send_json(502, {"error": {"message": f"{provider_name} error ({model_id}): {last_err}"}})

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer((listen_host, listen_port), TeacherProxyHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(f"[stage6-proxy] listening on http://{listen_host}:{listen_port} (Bedrock={aws_region}, OpenRouter={'ON' if openrouter_api_key else 'OFF'}, Nebius={'ON' if nebius_api_key else 'OFF'})", flush=True)
    return srv, tracker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="172.28.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--aws-region", default="us-east-1")
    ap.add_argument("--aws-profile", default="")
    ap.add_argument("--max-nebius-usd", type=float, default=65.0)
    ap.add_argument("--max-aws-usd", type=float, default=400.0)
    ap.add_argument("--stats-path", type=Path, default=None)
    args = ap.parse_args()

    neb_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    srv, tracker = start_teacher_proxy(
        listen_host=args.host,
        listen_port=args.port,
        aws_region=args.aws_region,
        aws_profile=args.aws_profile,
        nebius_api_key=neb_key,
        max_nebius_usd=args.max_nebius_usd,
        max_aws_usd=args.max_aws_usd,
        stats_path=args.stats_path,
    )
    try:
        while True:
            time.sleep(30)
            tracker.flush()
    except KeyboardInterrupt:
        tracker.flush()
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
