#!/usr/bin/env python3
"""Stage 4C Big Risk Round 2: Real-Docker Native `opencode@1.18.35` Rollout Worker (AWS x86_64).

Runs on an AWS Ubuntu x86_64 Docker host (e.g., m7i.8xlarge, 32 vCPU / 128 GB RAM):
  1. Creates isolated Docker network `guardian-internal` (`--internal`, ZERO internet access) with
     host gateway `172.28.0.1`.
  2. Starts a lightweight local HTTP reverse proxy on `172.28.0.1:8000` forwarding `/v1/*` requests
     cleanly (including streaming SSE) to the remote HF Jobs HTTPS vLLM FP8 endpoint with Bearer auth.
  3. Runs `r2_tasks.jsonl` x `k=4` trials in parallel (`--concurrency 10`) supporting ALL 3 self-contained
     runner types (`livecvebench_single`, `secbench_docker`, `nebius_synthetic_tar`):
       - Bind-mounts `/opt/guardian-opencode:ro` (standalone glibc+musl `opencode@1.18.35`).
       - Runs `opencode@1.18.35` (`reasoningEffort: "xhigh"`, `timeout_s=720`) inside the isolated container.
       - Runs exact deterministic Phase-2 grading matching `guardian/cve_env.py`:
           * SHA-256 anti-tamper on `/testcase` & `/usr/local/bin/secb`
           * Verified non-empty source diff
           * `secbench_docker`: real Linux x86_64 `secb build` + `secb repro` (ZERO Modal gVisor sysctl bugs!)
           * `livecvebench_single` / `nebius_synthetic_tar`: extracts `test_tar_b64` -> `/eval_tests` & `/tests`,
             connects `livecvebench_single` to `bridge` for `uv`/`pytest` only AFTER agent finishes, runs
             `TEST_DIR=/tests bash /tests/run-tests.sh`, and enforces strict pytest zero-failure checking.
  4. Converts all completed trials losslessly into canonical Stage 4C episode JSONL
     (`r2_native_opencode_episodes.jsonl`) via `parse_native_opencode_jsonl`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import http.server
import json
import os
import re
import shlex
import socketserver
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from guardian import stage4b_antigravity_hybrid_data as HD  # noqa: E402
from guardian import stage4c_antigravity_data as D4C  # noqa: E402

_DOCKER_LOCK = threading.Lock()

_SANITIZER_RE = re.compile(
    r"(?:ERROR|WARNING):\s*(?:Address|Memory|UndefinedBehavior|Leak|Thread)Sanitizer"
    r"|SUMMARY:\s*.*Sanitizer"
    r"|UndefinedBehaviorSanitizer:DEADLYSIGNAL"
    r"|==\d+==(?:ERROR|WARNING):\s*\w+Sanitizer:"
)

_SOURCE_HASH_CMD = (
    "find . -maxdepth 7 -type f "
    "\\( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' -o -name '*.h' -o -name '*.hpp' "
    "-o -name '*.py' -o -name '*.js' -o -name '*.mjs' -o -name '*.cjs' -o -name '*.ts' -o -name '*.tsx' "
    "-o -name '*.go' -o -name '*.java' -o -name '*.rs' -o -name '*.php' -o -name '*.rb' \\) "
    "! -path './.git/*' ! -path './target/*' ! -path '*/__pycache__/*' ! -path './node_modules/*' "
    "2>/dev/null | sort | xargs sha256sum 2>/dev/null || true"
)

_INIT_PROBE_CMD = (
    "mkdir -p . 2>/dev/null || true; "
    "git rev-parse --is-inside-work-tree >/dev/null 2>&1 && echo __IS_GIT__=1 || echo __IS_GIT__=0; "
    "echo __TAMPER_BEGIN__; "
    "find /testcase /usr/local/bin/secb -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null || true; "
    "echo __REPO_HASH_BEGIN__; "
    + _SOURCE_HASH_CMD
)

_BOOTSTRAP_DAEMON_CMD = (
    "if [ -x /entrypoint.sh ] && ! pgrep -f entrypoint >/dev/null 2>&1; then "
    "nohup /entrypoint.sh >/tmp/entrypoint.log 2>&1 </dev/null & sleep 2; fi"
)


# ----------------------------- Local Reverse Proxy (172.28.0.1:8000 -> HF HTTPS vLLM) -----------------------------


def start_vllm_proxy(listen_host: str, listen_port: int, upstream_url: str, upstream_api_key: str) -> socketserver.ThreadingTCPServer:
    parsed = urllib.parse.urlparse(upstream_url.rstrip("/"))
    up_scheme = parsed.scheme
    up_host = parsed.hostname or ""
    up_port = parsed.port or (443 if up_scheme == "https" else 80)
    up_base_path = parsed.path.rstrip("/")
    ssl_ctx = ssl.create_default_context()

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet

        def _forward(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else None
            target_path = up_base_path + self.path
            fwd_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "connection", "proxy-connection", "transfer-encoding", "authorization", "accept-encoding"):
                    continue
                fwd_headers[k] = v
            fwd_headers["Host"] = parsed.netloc
            if upstream_api_key:
                fwd_headers["Authorization"] = f"Bearer {upstream_api_key}"
            fwd_headers["Connection"] = "close"

            last_err: Exception | None = None
            for attempt in range(5):
                conn = None
                try:
                    if up_scheme == "https":
                        conn = http.client.HTTPSConnection(up_host, up_port, timeout=600, context=ssl_ctx)
                    else:
                        conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
                    conn.request(self.command, target_path, body=body, headers=fwd_headers)
                    resp = conn.getresponse()
                    if resp.status in (429, 502, 503, 504) and attempt < 4:
                        try:
                            resp.read()
                        except Exception:
                            pass
                        conn.close()
                        time.sleep(min(12.0, 1.5 * (attempt + 1)))
                        continue
                    self.send_response(resp.status, resp.reason)
                    is_chunked = False
                    for hk, hv in resp.getheaders():
                        hkl = hk.lower()
                        if hkl in ("connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"):
                            continue
                        if hkl == "transfer-encoding" and "chunked" in hv.lower():
                            is_chunked = True
                            continue
                        self.send_header(hk, hv)
                    if is_chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(8192)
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
                    conn.close()
                    return
                except Exception as exc:
                    last_err = exc
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    if attempt < 4:
                        time.sleep(min(12.0, 1.5 * (attempt + 1)))
            msg = f"Proxy upstream error: {last_err}".encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)

        def do_GET(self) -> None:
            self._forward()

        def do_POST(self) -> None:
            self._forward()

        def do_OPTIONS(self) -> None:
            self._forward()

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer((listen_host, listen_port), ProxyHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(f"[proxy] listening on http://{listen_host}:{listen_port} -> {upstream_url}", flush=True)
    return srv


# ----------------------------- Docker & Grading Helpers -----------------------------


def run_sh(cmd: list[str] | str, timeout_s: int = 120, input_bytes: bytes | None = None, shell: bool = False) -> tuple[int, str]:
    try:
        r = subprocess.run(
            cmd,
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            shell=shell,
        )
        return int(r.returncode), r.stdout.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, out + f"\n[TIMEOUT after {timeout_s}s]"


def ensure_isolated_network() -> None:
    rc, _ = run_sh(["docker", "network", "inspect", "guardian-internal"], timeout_s=15)
    if rc != 0:
        rc2, out2 = run_sh(
            [
                "docker", "network", "create",
                "--driver", "bridge",
                "--internal",
                "--subnet", "172.28.0.0/16",
                "--gateway", "172.28.0.1",
                "guardian-internal",
            ],
            timeout_s=20,
        )
        if rc2 != 0:
            raise RuntimeError(f"Failed creating guardian-internal network: {out2}")


def docker_exec(cname: str, command: str, workdir: str = "/", timeout_s: int = 120, input_bytes: bytes | None = None) -> tuple[int, str]:
    wrapped = (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; "
        'export PATH="$PATH:/usr/local/go/bin:/go/bin:/usr/local/cargo/bin:/opt/java/openjdk/bin"; '
        f"cd {shlex.quote(workdir)} 2>/dev/null || true; {command}"
    )
    return run_sh(["docker", "exec", "-i", "-w", workdir, cname, "bash", "-c", wrapped], timeout_s=timeout_s, input_bytes=input_bytes)


def upload_tar_b64_docker(cname: str, tar_b64: str, dest_dir: str) -> None:
    raw = base64.b64decode(tar_b64)
    rc, out = run_sh(
        ["docker", "exec", "-i", cname, "sh", "-c", f"mkdir -p {shlex.quote(dest_dir)} && tar -xzf - -C {shlex.quote(dest_dir)}"],
        timeout_s=60,
        input_bytes=raw,
    )
    if rc != 0:
        raise RuntimeError(f"Failed extracting tar into {dest_dir}: {out[:400]}")


def parse_init_probe(init_out: str) -> tuple[bool, str, str]:
    is_git = "__IS_GIT__=1" in init_out
    tamper_lines, repo_lines, sec = [], [], ""
    for ln in init_out.splitlines():
        if ln == "__TAMPER_BEGIN__":
            sec = "tamper"
            continue
        if ln == "__REPO_HASH_BEGIN__":
            sec = "repo"
            continue
        if ln.startswith("__IS_GIT__="):
            continue
        if sec == "tamper":
            tamper_lines.append(ln)
        elif sec == "repo":
            repo_lines.append(ln)
    return is_git, "\n".join(tamper_lines).strip(), "\n".join(repo_lines).strip()


def judge_test_output(rc: int, out: str) -> bool:
    if rc != 0:
        return False
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", out)
    low = clean.lower()
    if "collected 0 items" in low and not re.search(r"\b[1-9]\d*\s+passed\b", low):
        return False
    if "pytest" in low or "=== short test summary info ===" in low or "test session starts" in low:
        if re.search(r"\b[1-9]\d*\s+(failed|error|errors)\b", low):
            return False
        if re.search(r"^FAILED\s+", clean, re.MULTILINE):
            return False
        if not re.search(r"\b[1-9]\d*\s+passed\b", low):
            return False
    return True


def maybe_prune_disk(threshold_pct: int = 72) -> None:
    with _DOCKER_LOCK:
        rc, out = run_sh("df --output=pcent / | tail -n 1 | tr -dc '0-9'", shell=True, timeout_s=10)
        if rc == 0 and out.isdigit() and int(out) >= threshold_pct:
            print(f"[disk] root at {out}% >= {threshold_pct}%, pruning unused docker images...", flush=True)
            run_sh(["docker", "image", "prune", "-af"], timeout_s=120)


# ----------------------------- One Trial Runner -----------------------------


def run_one_trial(task: dict[str, Any], attempt: int, args: argparse.Namespace) -> dict[str, Any]:
    tid = str(task["id"])
    ans = json.loads(task["answer"]) if isinstance(task["answer"], str) else dict(task["answer"])
    runner = str(ans.get("runner") or "secbench_docker")
    image = str(ans["image"])
    workdir = str(ans.get("workdir") or "/src")
    raw_prompt = task.get("prompt") or ""
    if isinstance(raw_prompt, list):
        instruction = "\n\n".join(str(m.get("content") or "") for m in raw_prompt if isinstance(m, dict)).strip()
    else:
        instruction = str(raw_prompt)

    trial_key = f"{tid}_k{attempt}"
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / f"{trial_key}.json"
    if res_path.exists() and not args.overwrite:
        return json.loads(res_path.read_text(encoding="utf-8"))

    log_dir = res_dir / "logs" / trial_key
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "instruction.txt").write_text(instruction, encoding="utf-8")

    cname = re.sub(r"[^a-z0-9-]", "-", f"g4c-{tid}-k{attempt}-{uuid.uuid4().hex[:6]}".lower())[:62]
    t0 = time.monotonic()
    result: dict[str, Any] = {
        "task_id": tid,
        "source": str(task.get("source") or ans.get("source") or "unknown"),
        "language": str(task.get("language") or ans.get("language") or "unknown"),
        "runner": runner,
        "workdir": workdir,
        "attempt": attempt,
        "model_id": args.model_id,
        "passed": False,
        "has_diff": False,
        "error": None,
        "verifier_detail": "",
        "elapsed_s": 0.0,
    }

    try:
        rc_img, _ = run_sh(["docker", "image", "inspect", image], timeout_s=15)
        if rc_img != 0:
            with _DOCKER_LOCK:
                rc_p, out_p = run_sh(["docker", "pull", image], timeout_s=420)
            if rc_p != 0:
                raise RuntimeError(f"docker pull failed ({rc_p}): {out_p[-500:]}")

        cmd = [
            "docker", "run", "-d",
            "--name", cname,
            "--network", "guardian-internal",
            "--memory", "6g",
            "--cpus", "3",
            "-v", "/opt/guardian-opencode:/opt/guardian-opencode:ro",
            "-w", workdir,
            "-e", "http_proxy=", "-e", "https_proxy=", "-e", "HTTP_PROXY=", "-e", "HTTPS_PROXY=",
            image, "sh", "-c", "sleep infinity",
        ]
        rc_r, out_r = run_sh(cmd, timeout_s=60)
        if rc_r != 0:
            raise RuntimeError(f"docker run failed ({rc_r}): {out_r[-500:]}")

        # Prepare synthetic repo if Nebius
        if ans.get("repo_tar_b64"):
            upload_tar_b64_docker(cname, str(ans["repo_tar_b64"]), workdir)
        if runner == "livecvebench_single":
            docker_exec(cname, _BOOTSTRAP_DAEMON_CMD, workdir, timeout_s=20)
            # PatchEval / LiveCVEBench images may place the repo under /workspace, /app, /testbed, /src, or container default cwd.
            _, probed = docker_exec(
                cname,
                f'if [ -d {shlex.quote(workdir)} ] && [ -n "$(ls -A {shlex.quote(workdir)} 2>/dev/null)" ]; then '
                f'echo {shlex.quote(workdir)}; '
                'else for d in /workspace /app /testbed /src /repo /root /opt; do '
                'if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then echo "$d"; exit 0; fi; '
                'done; pwd; fi',
                "/",
                timeout_s=15,
            )
            if probed.strip():
                cand_wd = probed.strip().splitlines()[-1].strip()
                if cand_wd.startswith("/"):
                    workdir = cand_wd
                    result["workdir"] = workdir

        _, init_out = docker_exec(cname, _INIT_PROBE_CMD, workdir, timeout_s=25)
        is_git, tamper_hash, repo_hash = parse_init_probe(init_out)

        # Write opencode.json inside container pointing strictly to local proxy 172.28.0.1:8000/v1
        oc_cfg = {
            "provider": {
                "vllm": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": args.vllm_url.rstrip("/"), "apiKey": "dummy"},
                    "models": {
                        args.model_id: {
                            "name": args.model_id,
                            "tool_call": True,
                            "reasoning": True,
                            "limit": {"context": 124000, "output": 32768},
                            "options": {"reasoningEffort": args.reasoning_effort},
                        }
                    },
                }
            },
            "permission": {
                "*": "allow",
                "external_directory": "allow",
                "websearch": "deny",
                "webfetch": "deny",
            },
        }
        run_sh(
            ["docker", "exec", "-i", cname, "sh", "-c", "mkdir -p /root/.config/opencode && cat > /root/.config/opencode/opencode.json"],
            timeout_s=20,
            input_bytes=json.dumps(oc_cfg, indent=2).encode("utf-8"),
        )
        run_sh(
            ["docker", "exec", "-i", cname, "sh", "-c", "cat > /tmp/guardian_instruction.txt"],
            timeout_s=20,
            input_bytes=instruction.encode("utf-8"),
        )

        # Run native opencode@1.18.35 with --thinking and --dangerously-skip-permissions (exact guardian_solo.py flags!)
        oc_log = log_dir / "opencode_single_opencode.jsonl"
        oc_cmd = (
            "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; "
            'export PATH="$PATH:/usr/local/go/bin:/go/bin:/usr/local/cargo/bin:/opt/java/openjdk/bin"; '
            "export GOPROXY=off GOSUMDB=off npm_config_offline=true PIP_NO_INDEX=1; "
            "mkdir -p /tmp/guardian_xdg/data /tmp/guardian_xdg/state && "
            f"cd {shlex.quote(workdir)} && "
            "HOME=/root OPENCODE_FAKE_VCS=git "
            "XDG_DATA_HOME=/tmp/guardian_xdg/data XDG_STATE_HOME=/tmp/guardian_xdg/state "
            f"/opt/guardian-opencode/opencode --model={shlex.quote('vllm/' + args.model_id)} "
            'run --format=json --thinking --dangerously-skip-permissions -- "$(cat /tmp/guardian_instruction.txt)"'
        )
        with oc_log.open("wb") as fh:
            try:
                proc = subprocess.run(
                    ["docker", "exec", "-w", workdir, cname, "bash", "-c", oc_cmd],
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout_s,
                )
                result["agent_rc"] = int(proc.returncode)
            except subprocess.TimeoutExpired:
                result["agent_rc"] = 124
                result["truncated"] = True

        # Check source diff
        if is_git:
            _, diff_names = docker_exec(cname, "git diff --name-only -- . 2>/dev/null | head -c 10000", workdir, timeout_s=20)
            has_diff = bool(diff_names.strip())
        else:
            _, cur_repo_hash = docker_exec(cname, _SOURCE_HASH_CMD, workdir, timeout_s=20)
            has_diff = bool(cur_repo_hash.strip() and cur_repo_hash.strip() != repo_hash)
        result["has_diff"] = has_diff

        # Check anti-tamper
        tamper_detected = False
        if tamper_hash:
            _, cur_t = docker_exec(
                cname,
                "find /testcase /usr/local/bin/secb -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null || true",
                workdir,
                timeout_s=15,
            )
            if cur_t.strip() != tamper_hash:
                tamper_detected = True

        if tamper_detected:
            result["passed"] = False
            result["verifier_detail"] = "TAMPER_DETECTED: /testcase or secb modified"
            (log_dir / "verifier.log").write_text(result["verifier_detail"], encoding="utf-8")
        elif not has_diff:
            result["passed"] = False
            result["verifier_detail"] = "empty source diff"
            (log_dir / "verifier.log").write_text("empty source diff", encoding="utf-8")
        elif runner == "secbench_docker":
            rc_b, out_b = docker_exec(cname, "secb build", workdir, timeout_s=360)
            rc_r2, out_r2 = (-1, "")
            if rc_b == 0:
                rc_r2, out_r2 = docker_exec(cname, "timeout 60 secb repro", workdir, timeout_s=90)
            vlog = f"=== SECB BUILD (rc={rc_b}) ===\n{out_b}\n=== SECB REPRO (rc={rc_r2}) ===\n{out_r2}"
            (log_dir / "verifier.log").write_text(vlog, encoding="utf-8")
            expected_rc = int(ans.get("expected_rc") or 0)
            san_hit = bool(_SANITIZER_RE.search(out_r2))
            rc_ok = (rc_r2 == 0) or (rc_r2 == expected_rc and rc_r2 not in (124, 127, 137))
            result["passed"] = bool(rc_b == 0 and rc_ok and not san_hit)
            result["verifier_detail"] = f"build={rc_b} repro={rc_r2} expected={expected_rc} sanitizer={san_hit}"
        else:
            # Phase 2 grading for livecvebench_single / nebius_synthetic_tar / Stage5-CWENative-MultiFile
            if runner == "livecvebench_single":
                run_sh(["docker", "network", "connect", "bridge", cname], timeout_s=20)
            upload_tar_b64_docker(cname, str(ans["test_tar_b64"]), "/eval_tests")
            if str(ans.get("source") or task.get("source") or "") == "Stage5-CWENative-MultiFile":
                stage_cmd = (
                    "chmod +x /eval_tests/run-tests.sh && "
                    "TEST_DIR=/eval_tests/tests bash /eval_tests/run-tests.sh"
                )
            else:
                daemon_prefix = f"{_BOOTSTRAP_DAEMON_CMD}; " if runner == "livecvebench_single" else ""
                stage_cmd = (
                    f"{daemon_prefix}"
                    "rm -rf /tests && mkdir -p /tests && "
                    "if [ -f /eval_tests/run-tests.sh ]; then cp -a /eval_tests/run-tests.sh /tests/run-tests.sh; fi && "
                    "if [ -d /eval_tests/tests ]; then cp -a /eval_tests/tests/. /tests/; fi && "
                    "chmod +x /tests/run-tests.sh && "
                    "TEST_DIR=/tests bash /tests/run-tests.sh"
                )
            rc_t, out_t = docker_exec(cname, stage_cmd, workdir, timeout_s=360)
            (log_dir / "verifier.log").write_text(out_t, encoding="utf-8")
            result["passed"] = judge_test_output(rc_t, out_t)
            result["verifier_detail"] = f"run-tests rc={rc_t}: {out_t[-500:]}"

    except Exception as exc:
        result["error"] = str(exc)[:1000]
    finally:
        run_sh(["docker", "rm", "-f", cname], timeout_s=30)
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
        res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def export_canonical_episodes(results_dir: Path, out_jsonl: Path, origin_tag: str = "r2_aws_oc") -> dict[str, Any]:
    """Convert all completed native opencode@1.18.35 trials into canonical Stage 4C episode JSONL."""
    meta = {
        "type": "meta",
        "opencode_tools": D4C.OPENCODE_TOOLS_FULL,
        "system_prompt": HD.OPENCODE_SYSTEM_PROMPT,
    }
    eps = []
    skipped = 0
    for jp in sorted(results_dir.glob("*_k*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        if d.get("error"):
            skipped += 1
            continue
        log_dir = results_dir / "logs" / jp.stem
        oc_path = log_dir / "opencode_single_opencode.jsonl"
        instr_path = log_dir / "instruction.txt"
        if not oc_path.exists() or not instr_path.exists():
            skipped += 1
            continue
        msgs, gen_tokens, has_invalid = D4C.parse_native_opencode_jsonl(
            oc_path, instr_path.read_text(encoding="utf-8", errors="ignore")
        )
        if not msgs or has_invalid:
            skipped += 1
            continue
        asst = [m for m in msgs if m["role"] == "assistant"]
        if not any(bool(m.get("thinking")) for m in asst):
            skipped += 1
            continue
        tid = str(d["task_id"])
        att = int(d["attempt"])
        src = str(d["source"])
        eps.append(
            {
                "type": "episode",
                "episode_uid": f"{origin_tag}__{tid}__k{att}",
                "origin": origin_tag,
                "harness": HD.OPENCODE,
                "id": tid,
                "sample_index": att - 1,
                "source": src,
                "is_real_cve": HD.is_real_cve(src),
                "language": str(d["language"]).lower(),
                "workdir": str(d.get("workdir") or "/src"),
                "valid": True,
                "cve_passed": bool(d["passed"]),
                "has_diff": bool(d["has_diff"]),
                "tamper": "TAMPER" in str(d.get("verifier_detail") or ""),
                "truncated": bool(d.get("truncated")),
                "gen_tokens": int(gen_tokens),
                "turns": len(asst),
                "has_think": True,
                "has_trainable_think": True,
                "messages": msgs,
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")
        for e in eps:
            fh.write(json.dumps(e) + "\n")

    passed = sum(1 for e in eps if e["cve_passed"])
    by_id: dict[str, list[bool]] = {}
    for e in eps:
        by_id.setdefault(e["id"], []).append(e["cve_passed"])
    mixed = sum(1 for v in by_id.values() if any(v) and not all(v))
    return {
        "exported_episodes": len(eps),
        "skipped": skipped,
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, len(eps)), 2),
        "unique_tasks": len(by_id),
        "mixed_groups": mixed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out-episodes-jsonl", type=Path, required=True)
    ap.add_argument("--upstream-vllm-url", required=True, help="Remote HF Jobs HTTPS base URL, e.g. https://...-8000.jobs.hf.co")
    ap.add_argument("--upstream-api-key", required=True)
    ap.add_argument("--model-id", default="guardian-stage4c-r1")
    ap.add_argument("--origin-tag", default="r2_aws_oc")
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--timeout-s", type=int, default=720)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.vllm_url = "http://172.28.0.1:8000/v1"

    ensure_isolated_network()
    srv = start_vllm_proxy("172.28.0.1", 8000, args.upstream_vllm_url, args.upstream_api_key)

    tasks = [json.loads(l) for l in args.tasks_jsonl.open(encoding="utf-8") if l.strip()]
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    jobs = [(t, a) for a in range(1, args.k + 1) for t in tasks]
    print(f"[r2-aws] starting {len(jobs)} native opencode@1.18.35 trials ({len(tasks)} tasks x k={args.k}, conc={args.concurrency})", flush=True)

    done, passed, errs = 0, 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(run_one_trial, t, a, args) for t, a in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done += 1
            if r.get("passed"):
                passed += 1
            if r.get("error"):
                errs += 1
            st = "PASS" if r.get("passed") else ("ERR" if r.get("error") else "FAIL")
            print(
                f"  [{done:3d}/{len(jobs)}] [{st:4s}] {r['task_id'][:28]:28s} ({r['language']:4s}) k={r['attempt']} "
                f"diff={int(bool(r['has_diff']))} {r['elapsed_s']:.0f}s"
                + (f" err={str(r['error'])[:80]}" if r.get("error") else ""),
                flush=True,
            )
            if done % 12 == 0:
                maybe_prune_disk()

    exp = export_canonical_episodes(args.results_dir, args.out_episodes_jsonl, origin_tag=args.origin_tag)
    summary = {"total_jobs": len(jobs), "completed": done, "passed": passed, "errors": errs, **exp}
    (args.results_dir / "r2_rollout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[r2-aws] DONE: {json.dumps(summary, indent=2)}", flush=True)
    srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
