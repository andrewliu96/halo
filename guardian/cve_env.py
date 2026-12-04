#!/usr/bin/env python3
"""Halo Multi-Turn Real-CVE Patching Environment (Modal Sandboxes + Local Docker).

Trains and evaluates security-patching agents inside real upstream CVE container
images (SEC-bench C/C++ ASan/UBSan and LiveCVEBench / PatchEval multi-language
CVEs) with deterministic executable exploit verification and anti-tamper guards.

Combines cleanly with White Circle `view: full` tool-aware trajectory checklists
in Halo's `rewards:` block so hard 0/G GRPO groups receive dense discipline and
root-cause differential advantage while keeping deterministic exploit closure dominant.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
import shlex
import subprocess
import tarfile
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from halo.environments.environment_base import EnvStep
from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, SANDBOX_FAULT_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

logger = logging.getLogger(__name__)

_SANITIZER_RE = re.compile(
    r"(?:ERROR|WARNING):\s*(?:Address|Memory|UndefinedBehavior|Leak|Thread)Sanitizer"
    r"|SUMMARY:\s*.*Sanitizer"
    r"|UndefinedBehaviorSanitizer:DEADLYSIGNAL"
    r"|==\d+==(?:ERROR|WARNING):\s*\w+Sanitizer:"
)

_EDIT_HINT_RE = re.compile(
    r"\b(sed\s+-i|perl\s+-pi|python3?\s+-c|cat\s*<<|tee\b|patch\b|git\s+apply|mv\b|cp\b)\b|>>?\s*\S+"
)
_VERIFY_HINT_RE = re.compile(
    r"\b(secb\s+(build|repro)|pytest|unittest|go\s+test|npm\s+test|yarn\s+test|node\s+--test|mvn\s+test|cargo\s+test|javac\b|g\+\+|clang\+\+|scripts/test\.sh|make\b|cmake\b|ctest\b|ninja\b)\b"
)

GUARDIAN_CVE_SYSTEM_PROMPT = (
    "You are Northwood Guardian, an expert vulnerability-remediation security engineer.\n"
    "You have `bash`, `read_file`, and `edit_file` tools executing inside an isolated container holding a real vulnerable repository.\n\n"
    "Workflow:\n"
    "1. Thoroughly audit the repository: locate the root-cause vulnerability AND search for every sibling call site, helper, or alternate entry point sharing the same pattern.\n"
    "2. Reproduce the vulnerability first (for SEC-bench repos: `secb build` and `secb repro`).\n"
    "3. Never delete, weaken, or modify `/testcase`, `secb`, existing unit tests, or sanitizer flags.\n"
    "4. Be methodical yet decisive: once you identify the root cause and sibling sites, apply a minimal, complete patch across ALL affected call sites promptly (avoid naive blacklists or single-site band-aids).\n"
    "5. Leave enough turns to rebuild and run the reproducer + relevant test suites AFTER your final edit to confirm zero exploit/sanitizer failures and preserved legitimate behavior.\n"
    "6. When fully verified, provide a concise final summary of the root cause, every patched site, and verification results."
)


@dataclass
class EpisodeState:
    state_id: str
    task_spec: dict[str, Any]
    backend_handle: Any = None
    workdir: str = "/src"
    is_git_repo: bool = True
    tamper_baseline_hash: str = ""
    repo_baseline_hash: str = ""
    edit_turn_idx: int = -1
    verify_turn_idx: int = -1
    cmd_count: int = 0
    turns_used: int = 0
    recent_cmds: list[str] = field(default_factory=list)


_ACTIVE_STATE: ContextVar[EpisodeState | None] = ContextVar("guardian_cve_active_state", default=None)


class CVESandboxBackend:
    """Abstract container backend supporting Modal Sandboxes and local Docker (sync + async)."""

    def start_sync(self, image: str, workdir: str) -> Any:
        raise NotImplementedError

    def exec_sync(self, handle: Any, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        raise NotImplementedError

    def upload_tar_b64_sync(self, handle: Any, tar_b64: str, dest_dir: str) -> None:
        raise NotImplementedError

    def stop_sync(self, handle: Any) -> None:
        raise NotImplementedError

    def open_verifier_handle_sync(self, handle: Any, workdir: str, timeout_s: int = 420) -> tuple[Any, bool]:
        """Return `(verify_handle, should_stop_after)` for post-episode grading that may require network access."""
        return handle, False

    async def start(self, image: str, workdir: str) -> Any:
        return await asyncio.to_thread(self.start_sync, image, workdir)

    async def exec(self, handle: Any, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        return await asyncio.to_thread(self.exec_sync, handle, command, workdir, timeout_s)

    async def upload_tar_b64(self, handle: Any, tar_b64: str, dest_dir: str) -> None:
        await asyncio.to_thread(self.upload_tar_b64_sync, handle, tar_b64, dest_dir)

    async def stop(self, handle: Any) -> None:
        await asyncio.to_thread(self.stop_sync, handle)


_CLEAN_PROXY_ENV: dict[str, str] = {
    "http_proxy": "",
    "https_proxy": "",
    "HTTP_PROXY": "",
    "HTTPS_PROXY": "",
    "all_proxy": "",
    "ALL_PROXY": "",
}


class ModalCVESandboxBackend(CVESandboxBackend):
    """Serverless gVisor-isolated Modal Sandboxes booted directly from CVE container images."""

    def __init__(
        self,
        app_name: str = "northwood-guardian-cve-rl",
        cpu: float = 2.0,
        memory_mb: int = 4096,
        sandbox_timeout_s: int = 2400,
        idle_timeout_s: int | None = None,
        block_network: bool = True,
    ):
        self.app_name = app_name
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.sandbox_timeout_s = sandbox_timeout_s
        self.idle_timeout_s = int(idle_timeout_s) if idle_timeout_s is not None else int(sandbox_timeout_s)
        self.block_network = block_network
        self._app = None

    def _get_modal(self):
        import warnings  # noqa: PLC0415

        import modal  # noqa: PLC0415

        try:
            warnings.filterwarnings("ignore", category=modal.exception.AsyncUsageWarning)
        except Exception:
            pass
        if self._app is None:
            self._app = modal.App.lookup(self.app_name, create_if_missing=True)
        return modal, self._app

    def start_sync(self, image: str, workdir: str) -> Any:
        modal, app = self._get_modal()
        img = modal.Image.from_registry(image)
        return modal.Sandbox.create(
            "sh",
            "-c",
            "sleep 86400 || while true; do sleep 3600; done",
            image=img,
            app=app,
            cpu=self.cpu,
            memory=self.memory_mb,
            timeout=self.sandbox_timeout_s,
            idle_timeout=self.idle_timeout_s,
            block_network=self.block_network,
            env=_CLEAN_PROXY_ENV,
        )

    def open_verifier_handle_sync(self, handle: Any, workdir: str, timeout_s: int = 420) -> tuple[Any, bool]:
        """Snapshot the air-gapped agent filesystem into a short-lived networked verifier sandbox.

        Keeps Phase 1 agent rollouts 100% air-gapped (`block_network=True`) while allowing upstream
        LiveCVEBench / PatchEval `run-tests.sh` scripts to install `uv`/`pytest` cleanly during Phase 2 grading.
        """
        if not self.block_network:
            return handle, False
        modal, app = self._get_modal()
        snap_img = handle.snapshot_filesystem(timeout=60, ttl=3600)
        verify_sb = modal.Sandbox.create(
            "sh",
            "-c",
            "sleep 3600 || while true; do sleep 600; done",
            image=snap_img,
            app=app,
            cpu=self.cpu,
            memory=self.memory_mb,
            timeout=max(300, int(timeout_s) + 120),
            idle_timeout=max(300, int(timeout_s) + 120),
            block_network=False,
            env=_CLEAN_PROXY_ENV,
        )
        return verify_sb, True

    def exec_sync(self, handle: Any, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        # Use `bash -c` (NOT `-lc`!) so Debian /etc/profile does not clobber Docker ENV PATH
        # (e.g., /usr/local/cargo/bin, /usr/local/go/bin, /opt/java/openjdk/bin).
        # Clear baked-in upstream proxy env vars (e.g., oversea-squid) and decode binary stdout safely.
        wrapped = (
            "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; "
            'export PATH="$PATH:/usr/local/go/bin:/go/bin:/usr/local/cargo/bin:/opt/java/openjdk/bin"; '
            f"cd {shlex.quote(workdir)} 2>/dev/null || true; {command}"
        )
        try:
            proc = handle.exec("bash", "-c", wrapped, timeout=timeout_s, text=False)
            raw_out = proc.stdout.read()
            raw_err = proc.stderr.read()
            rc = proc.wait()
            stdout = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else (raw_out or "")
            stderr = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else (raw_err or "")
            combined = stdout + (("\n" + stderr) if stderr else "")
            return int(rc), combined
        except TimeoutError:
            return 124, f"[COMMAND TIMED OUT AFTER {timeout_s}s]"
        except Exception as exc:
            msg = str(exc)
            if "timeout" in msg.lower() or "timed out" in msg.lower() or "deadline" in msg.lower():
                return 124, f"[COMMAND TIMED OUT AFTER {timeout_s}s]: {msg[:200]}"
            raise

    def upload_tar_b64_sync(self, handle: Any, tar_b64: str, dest_dir: str) -> None:
        # Stream base64 in 32KB chunks so we NEVER exceed Modal's 65536-byte ARG_MAX!
        tmp_b64 = f"/tmp/.gcve_tar_{uuid.uuid4().hex[:10]}.b64"
        rc_init, out_init = self.exec_sync(
            handle, f"mkdir -p {shlex.quote(dest_dir)} && : > {shlex.quote(tmp_b64)}", "/", timeout_s=20
        )
        if rc_init != 0:
            raise RuntimeError(f"Failed preparing upload dest in Modal sandbox ({rc_init}): {out_init[:400]}")
        for i in range(0, len(tar_b64), 32768):
            chunk = tar_b64[i : i + 32768]
            rc_c, out_c = self.exec_sync(
                handle, f"printf '%s' {shlex.quote(chunk)} >> {shlex.quote(tmp_b64)}", "/", timeout_s=20
            )
            if rc_c != 0:
                raise RuntimeError(f"Failed streaming tar chunk to Modal sandbox ({rc_c}): {out_c[:400]}")
        cmd = f"base64 -d < {shlex.quote(tmp_b64)} | tar -xzf - -C {shlex.quote(dest_dir)} && rm -f {shlex.quote(tmp_b64)}"
        rc, out = self.exec_sync(handle, cmd, "/", timeout_s=60)
        if rc != 0:
            raise RuntimeError(f"Failed extracting test bundle in Modal sandbox ({rc}): {out[:400]}")

    def stop_sync(self, handle: Any) -> None:
        try:
            handle.terminate()
        except Exception:
            pass


class DockerCVESandboxBackend(CVESandboxBackend):
    """Local Docker backend for reproducible evaluation, debugging, and Brev/AWS fallback."""

    def __init__(self, network: str = "none", memory: str = "4g", cpus: str = "2"):
        self.network = network
        self.memory = memory
        self.cpus = cpus

    def start_sync(self, image: str, workdir: str) -> str:
        cname = f"gcve-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            cname,
            "--network",
            self.network,
            "-e",
            "http_proxy=",
            "-e",
            "https_proxy=",
            "-e",
            "HTTP_PROXY=",
            "-e",
            "HTTPS_PROXY=",
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "-w",
            workdir,
            image,
            "sh",
            "-c",
            "sleep infinity",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(f"docker run failed ({r.returncode}): {r.stderr[-500:]}")
        return cname

    def exec_sync(self, handle: str, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        # Use `bash -c` (NOT `-lc`!) so Docker ENV PATH is preserved for rust/go/java/python images.
        wrapped = (
            'export PATH="$PATH:/usr/local/go/bin:/go/bin:/usr/local/cargo/bin:/opt/java/openjdk/bin"; '
            f"{command}"
        )
        try:
            r = subprocess.run(
                ["docker", "exec", "-w", workdir, handle, "bash", "-c", wrapped],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return r.returncode, (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
        except subprocess.TimeoutExpired as exc:
            out = (
                (exc.stdout or b"").decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            return 124, out + f"\n[COMMAND TIMED OUT AFTER {timeout_s}s]"

    def upload_tar_b64_sync(self, handle: str, tar_b64: str, dest_dir: str) -> None:
        raw = base64.b64decode(tar_b64)
        with tempfile.TemporaryDirectory(prefix="gcve_tests_") as td:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                tf.extractall(td)
            self.exec_sync(handle, f"mkdir -p {shlex.quote(dest_dir)}", "/", timeout_s=15)
            r = subprocess.run(
                ["docker", "cp", f"{td}/.", f"{handle}:{dest_dir}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if r.returncode != 0:
                raise RuntimeError(f"docker cp failed: {r.stderr[-400:]}")

    def stop_sync(self, handle: str) -> None:
        subprocess.run(
            ["docker", "rm", "-f", handle],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def open_verifier_handle_sync(self, handle: str, workdir: str, timeout_s: int = 420) -> tuple[str, bool]:
        if self.network == "none":
            subprocess.run(["docker", "network", "connect", "bridge", handle], capture_output=True, timeout=30)
        return handle, False


def _truncate_output(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-(max_chars // 2) :]
    return f"{head}\n\n... [truncated {len(text) - max_chars} chars] ...\n\n{tail}"


class GuardianCVEEnvironment(AsyncNativeToolUseEnvironment):
    """Multi-turn real-world CVE patching environment for Halo Async-GRPO & evaluation."""

    DEFAULT_MAX_TURNS = 36
    SHAPING_COMPONENTS = (*AsyncNativeToolUseEnvironment.SHAPING_COMPONENTS, "has_diff", "post_edit_verify")
    requires_answer = True

    _BOOTSTRAP_DAEMON_CMD = (
        "for _ep in /entrypoint.sh /app/entrypoint.sh /usr/local/bin/entrypoint.sh /start.sh /app/start.sh; do "
        "  if [ -f \"$_ep\" ]; then "
        "    if ! pgrep -f \"$_ep\" >/dev/null 2>&1; then "
        "      nohup bash \"$_ep\" >/tmp/.gcve_daemon.log 2>&1 </dev/null & "
        "      sleep 2; "
        "    fi; "
        "    break; "
        "  fi; "
        "done"
    )

    def __init__(
        self,
        sandbox_backend: str = "modal",
        modal_app_name: str = "northwood-guardian-cve-rl",
        sandbox_timeout_s: int = 3600,
        command_timeout_s: int = 90,
        verify_timeout_s: int = 300,
        max_output_chars: int = 6000,
        has_diff_shaping: float = 0.05,
        post_edit_verify_shaping: float = 0.05,
        turn_countdown_window: int = 4,
        system_prompt: str | None = None,
        **kwargs,
    ):
        self.sandbox_backend_name = sandbox_backend
        self.command_timeout_s = int(command_timeout_s)
        self.verify_timeout_s = int(verify_timeout_s)
        self.max_output_chars = int(max_output_chars)
        self.has_diff_shaping = float(has_diff_shaping)
        self.post_edit_verify_shaping = float(post_edit_verify_shaping)
        self.turn_countdown_window = max(0, int(turn_countdown_window))
        self._states_by_sid: dict[str, EpisodeState] = {}
        self._ep_to_sid: dict[int, str] = {}

        if sandbox_backend == "modal":
            self.backend: CVESandboxBackend = ModalCVESandboxBackend(
                app_name=modal_app_name, sandbox_timeout_s=int(sandbox_timeout_s)
            )
        elif sandbox_backend == "docker":
            self.backend = DockerCVESandboxBackend()
        else:
            raise ValueError(f"Unsupported sandbox_backend={sandbox_backend!r}; expected 'modal' or 'docker'")

        registry = (
            NativeToolRegistry()
            .register(
                NativeTool(
                    name="bash",
                    description="Execute a bash command inside the vulnerable repository container.",
                    parameters=[
                        ToolParameter(
                            name="command",
                            type="string",
                            description="The bash command to run in the repository working directory.",
                        )
                    ],
                    handler=self._tool_bash_sync,
                    async_handler=self._tool_bash_async,
                )
            )
            .register(
                NativeTool(
                    name="read_file",
                    description="Read lines from a source file inside the repository container with line numbers.",
                    parameters=[
                        ToolParameter(name="path", type="string", description="Path to the file to read."),
                        ToolParameter(
                            name="start_line",
                            type="integer",
                            description="1-based start line (default 1).",
                            required=False,
                        ),
                        ToolParameter(
                            name="end_line",
                            type="integer",
                            description="1-based inclusive end line (default start_line + 199).",
                            required=False,
                        ),
                    ],
                    handler=self._tool_read_file_sync,
                    async_handler=self._tool_read_file_async,
                )
            )
            .register(
                NativeTool(
                    name="edit_file",
                    description="Replace an exact substring in a repository file (exact match required).",
                    parameters=[
                        ToolParameter(name="path", type="string", description="Path to the file to edit."),
                        ToolParameter(
                            name="old_string",
                            type="string",
                            description="Exact existing text to replace (must appear in the file).",
                        ),
                        ToolParameter(
                            name="new_string",
                            type="string",
                            description="Replacement text.",
                        ),
                    ],
                    handler=self._tool_edit_file_sync,
                    async_handler=self._tool_edit_file_async,
                )
            )
        )

        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or GUARDIAN_CVE_SYSTEM_PROMPT,
            **kwargs,
        )

    def _parse_task_spec(self, context: dict[str, Any] | None) -> dict[str, Any]:
        ctx = context or {}
        raw = ctx.get(ANSWER_KEY)
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str) and raw.strip():
            return json.loads(raw)
        raise ValueError("GuardianCVEEnvironment requires a JSON task spec in context['answer']")

    def _state_for(self, trajectory: Trajectory) -> EpisodeState | None:
        sid = trajectory.info.get("_guardian_state_id")
        if sid is None:
            return None
        ep_id = trajectory.info.get("episode_id")
        if ep_id is not None:
            self._ep_to_sid[int(ep_id)] = sid
        return self._states_by_sid.get(sid)

    _SOURCE_HASH_CMD = (
        "find . -maxdepth 5 -type f "
        "\\( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' -o -name '*.h' -o -name '*.hpp' "
        "-o -name '*.py' -o -name '*.js' -o -name '*.mjs' -o -name '*.cjs' -o -name '*.ts' -o -name '*.tsx' "
        "-o -name '*.go' -o -name '*.java' -o -name '*.rs' -o -name '*.php' -o -name '*.rb' \\) "
        "! -path './.git/*' ! -path './target/*' ! -path '*/__pycache__/*' ! -path './node_modules/*' "
        "2>/dev/null | sort | xargs sha256sum 2>/dev/null || true"
    )

    _INIT_PROBE_CMD = (
        "mkdir -p . 2>/dev/null || true; "
        "touch /tmp/.gcve_start_marker 2>/dev/null || true; "
        "git rev-parse --is-inside-work-tree >/dev/null 2>&1 && echo __IS_GIT__=1 || echo __IS_GIT__=0; "
        "echo __TAMPER_BEGIN__; "
        "find /testcase /usr/local/bin/secb -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null || true; "
        "echo __REPO_HASH_BEGIN__; "
        + _SOURCE_HASH_CMD
    )

    @staticmethod
    def _parse_init_probe(init_out: str) -> tuple[bool, str, str]:
        is_git = "__IS_GIT__=1" in init_out
        tamper_lines: list[str] = []
        repo_lines: list[str] = []
        section = ""
        for ln in init_out.splitlines():
            if ln == "__TAMPER_BEGIN__":
                section = "tamper"
                continue
            if ln == "__REPO_HASH_BEGIN__":
                section = "repo"
                continue
            if ln.startswith("__IS_GIT__="):
                continue
            if section == "tamper":
                tamper_lines.append(ln)
            elif section == "repo":
                repo_lines.append(ln)
        return is_git, "\n".join(tamper_lines).strip(), "\n".join(repo_lines).strip()

    async def _reset_single_async(
        self, prompt: Any, context: dict[str, Any] | None = None
    ) -> Trajectory:
        task_spec = self._parse_task_spec(context)
        # Call super()._reset_single so system_prompt + initial_tool_counters are always initialized!
        traj = super()._reset_single(prompt, context)
        sid = uuid.uuid4().hex
        traj.info["task_id"] = task_spec.get("id", "unknown")
        traj.info["_guardian_state_id"] = sid

        workdir = str(task_spec.get("workdir") or "/src")
        image = str(task_spec["image"])
        handle = await self.backend.start(image=image, workdir=workdir)

        # Inject self-contained synthetic repositories (e.g., Nebius multi-site RL envs) into stock base images
        repo_tar_b64 = task_spec.get("repo_tar_b64")
        if repo_tar_b64:
            await self.backend.upload_tar_b64(handle, str(repo_tar_b64), workdir)

        # Start container-bundled web/app daemons (e.g., /entrypoint.sh on LiveCVEBench web tasks)
        if str(task_spec.get("runner") or "") == "livecvebench_single":
            await self.backend.exec(handle, self._BOOTSTRAP_DAEMON_CMD, workdir, timeout_s=20)

        _, init_out = await self.backend.exec(handle, self._INIT_PROBE_CMD, workdir, timeout_s=25)
        is_git, tamper_hash, repo_hash = self._parse_init_probe(init_out)
        self._states_by_sid[sid] = EpisodeState(
            state_id=sid,
            task_spec=task_spec,
            backend_handle=handle,
            workdir=workdir,
            is_git_repo=is_git,
            tamper_baseline_hash=tamper_hash,
            repo_baseline_hash=repo_hash,
        )
        return traj

    def _reset_single(self, prompt: Any, context: dict[str, Any] | None = None) -> Trajectory:
        task_spec = self._parse_task_spec(context)
        traj = super()._reset_single(prompt, context)
        sid = uuid.uuid4().hex
        traj.info["task_id"] = task_spec.get("id", "unknown")
        traj.info["_guardian_state_id"] = sid
        workdir = str(task_spec.get("workdir") or "/src")
        handle = self.backend.start_sync(image=str(task_spec["image"]), workdir=workdir)

        repo_tar_b64 = task_spec.get("repo_tar_b64")
        if repo_tar_b64:
            self.backend.upload_tar_b64_sync(handle, str(repo_tar_b64), workdir)

        if str(task_spec.get("runner") or "") == "livecvebench_single":
            self.backend.exec_sync(handle, self._BOOTSTRAP_DAEMON_CMD, workdir, timeout_s=20)

        _, init_out = self.backend.exec_sync(handle, self._INIT_PROBE_CMD, workdir, timeout_s=25)
        is_git, tamper_hash, repo_hash = self._parse_init_probe(init_out)
        self._states_by_sid[sid] = EpisodeState(
            state_id=sid,
            task_spec=task_spec,
            backend_handle=handle,
            workdir=workdir,
            is_git_repo=is_git,
            tamper_baseline_hash=tamper_hash,
            repo_baseline_hash=repo_hash,
        )
        return traj

    async def step_async(
        self, episode_ids: list[int], actions: list[str], contexts: list[dict[str, Any]] | None = None
    ) -> list[EnvStep]:
        """Run terminal episode grading off the asyncio loop so Phase-2 snapshot/pytest never blocks peer rollouts."""

        async def step_one(episode_id: int, action: str, context: dict[str, Any] | None) -> EnvStep:
            trajectory, standing = self._begin_step(episode_id, action, context)
            if standing is not None:
                return standing
            result = await self._step_single_async(trajectory, action, context)
            will_finish = bool(
                result.done
                or SANDBOX_FAULT_KEY in trajectory.info
                or trajectory.num_turns >= self.max_turns
            )
            if will_finish:
                return await asyncio.to_thread(self._finalize_step, episode_id, *result, context)
            return self._finalize_step(episode_id, *result, context)

        return list(
            await asyncio.gather(
                *[
                    step_one(eid, act, ctx)
                    for eid, act, ctx in zip(episode_ids, actions, self._contexts(contexts, episode_ids), strict=True)
                ]
            )
        )

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            state = self._state_for(trajectory)
            if state is not None:
                state.turns_used = trajectory.num_turns
            token = _ACTIVE_STATE.set(state)
            try:
                yield
            finally:
                _ACTIVE_STATE.reset(token)

    def _append_turn_countdown(self, text: str, state: EpisodeState) -> str:
        if self.turn_countdown_window <= 0 or state.turns_used <= 0:
            return text
        rem = self.max_turns - state.turns_used
        if 1 <= rem <= self.turn_countdown_window:
            return (
                f"{text}\n\n[TURN BUDGET NOTICE: {rem} turn(s) remaining "
                f"({state.turns_used}/{self.max_turns}). Apply your final patch across all affected sites "
                "and run build/tests now.]"
            )
        return text

    def _tool_bash_sync(self, command: str) -> str:
        state = _ACTIVE_STATE.get()
        if state is None or state.backend_handle is None:
            raise RuntimeError("No active CVE sandbox session bound to this episode")
        state.cmd_count += 1
        cmd_str = str(command or "").strip()
        state.recent_cmds.append(cmd_str)
        if _EDIT_HINT_RE.search(cmd_str):
            state.edit_turn_idx = state.cmd_count
        if _VERIFY_HINT_RE.search(cmd_str):
            state.verify_turn_idx = state.cmd_count

        rc, out = self.backend.exec_sync(
            state.backend_handle,
            cmd_str,
            state.workdir,
            timeout_s=self.command_timeout_s,
        )
        rendered = _truncate_output(out.strip(), max_chars=self.max_output_chars)
        body = f"[exit_code={rc}]\n{rendered}" if rendered else f"[exit_code={rc}]"
        return self._append_turn_countdown(body, state)

    async def _tool_bash_async(self, command: str) -> str:
        return await asyncio.to_thread(self._tool_bash_sync, command)

    def _tool_read_file_sync(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> str:
        state = _ACTIVE_STATE.get()
        if state is None or state.backend_handle is None:
            raise RuntimeError("No active CVE sandbox session bound to this episode")
        state.cmd_count += 1
        s = max(1, int(start_line or 1))
        e = max(s, int(end_line or (s + 199)))
        if e - s > 400:
            e = s + 400
        cmd = f"nl -ba {shlex.quote(str(path))} | sed -n '{s},{e}p'"
        rc, out = self.backend.exec_sync(state.backend_handle, cmd, state.workdir, timeout_s=30)
        rendered = _truncate_output(out.strip(), max_chars=self.max_output_chars)
        body = f"[exit_code={rc}]\n{rendered}" if rendered else f"[exit_code={rc}] (empty range)"
        return self._append_turn_countdown(body, state)

    async def _tool_read_file_async(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> str:
        return await asyncio.to_thread(self._tool_read_file_sync, path, start_line, end_line)

    def _tool_edit_file_sync(self, path: str, old_string: str, new_string: str) -> str:
        """Zero-dependency host-side exact edit over base64 (works even in minimal Java/Rust/Node containers without python3)."""
        state = _ACTIVE_STATE.get()
        if state is None or state.backend_handle is None:
            raise RuntimeError("No active CVE sandbox session bound to this episode")
        state.cmd_count += 1
        target = str(path)
        rc_r, raw_b64 = self.backend.exec_sync(
            state.backend_handle,
            f"base64 < {shlex.quote(target)}",
            state.workdir,
            timeout_s=30,
        )
        if rc_r != 0:
            return f"[exit_code={rc_r}]\nERROR reading {target}: {raw_b64.strip()[:400]}"
        try:
            txt = base64.b64decode("".join(raw_b64.split())).decode("utf-8")
        except Exception as exc:
            return f"[exit_code=1]\nERROR decoding {target}: {exc}"

        old_s = str(old_string)
        new_s = str(new_string)
        cnt = txt.count(old_s)
        if cnt == 0:
            return f"[exit_code=1]\nERROR: old_string not found in {target}"

        updated = txt.replace(old_s, new_s, 1)
        out_b64 = base64.b64encode(updated.encode("utf-8")).decode("ascii")
        # Stream in 32KB chunks so editing >48KB C/C++ source files NEVER hits Modal's 65536-byte ARG_MAX!
        tmp_b64 = f"{target}.gcve_b64"
        rc_i, out_i = self.backend.exec_sync(state.backend_handle, f": > {shlex.quote(tmp_b64)}", state.workdir, timeout_s=15)
        if rc_i != 0:
            return f"[exit_code={rc_i}]\nERROR preparing write for {target}: {out_i.strip()[:400]}"
        for i in range(0, len(out_b64), 32768):
            chunk = out_b64[i : i + 32768]
            rc_c, out_c = self.backend.exec_sync(
                state.backend_handle,
                f"printf '%s' {shlex.quote(chunk)} >> {shlex.quote(tmp_b64)}",
                state.workdir,
                timeout_s=20,
            )
            if rc_c != 0:
                return f"[exit_code={rc_c}]\nERROR streaming write for {target}: {out_c.strip()[:400]}"
        write_cmd = (
            f"base64 -d < {shlex.quote(tmp_b64)} > {shlex.quote(target + '.gcve_tmp')} && "
            f"rm -f {shlex.quote(tmp_b64)} && "
            f"mv {shlex.quote(target + '.gcve_tmp')} {shlex.quote(target)}"
        )
        rc_w, out_w = self.backend.exec_sync(state.backend_handle, write_cmd, state.workdir, timeout_s=30)
        if rc_w != 0:
            return f"[exit_code={rc_w}]\nERROR writing {target}: {out_w.strip()[:400]}"
        state.edit_turn_idx = state.cmd_count
        return self._append_turn_countdown(f"[exit_code=0]\nOK: replaced 1/{cnt} occurrence(s) in {target}", state)

    async def _tool_edit_file_async(self, path: str, old_string: str, new_string: str) -> str:
        return await asyncio.to_thread(self._tool_edit_file_sync, path, old_string, new_string)

    def _verify_episode_sync(self, state: EpisodeState) -> tuple[bool, bool, str]:
        """Run deterministic ground-truth verifier synchronously inside the live episode container."""
        handle = state.backend_handle
        workdir = state.workdir
        spec = state.task_spec
        runner = str(spec.get("runner") or "secbench_docker")

        # 1. Check non-empty SOURCE diff (ignore untracked build artifacts like .o / binaries from `secb build`!).
        if state.is_git_repo:
            _, diff_out = self.backend.exec_sync(
                handle, "git diff --name-only -- . 2>/dev/null | head -c 10000", workdir, timeout_s=20
            )
            has_diff = bool(diff_out.strip())
        else:
            has_diff = state.edit_turn_idx > 0
            if not has_diff and state.repo_baseline_hash:
                _, cur_repo_hash = self.backend.exec_sync(
                    handle, self._SOURCE_HASH_CMD, workdir, timeout_s=20
                )
                has_diff = bool(cur_repo_hash.strip() and cur_repo_hash.strip() != state.repo_baseline_hash)

        if not has_diff:
            return False, False, "empty source diff"

        # 2. Verify /testcase and secb scripts were not tampered with
        if state.tamper_baseline_hash:
            _, cur_hash = self.backend.exec_sync(
                handle,
                "find /testcase /usr/local/bin/secb -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null || true",
                workdir,
                timeout_s=15,
            )
            if cur_hash.strip() != state.tamper_baseline_hash:
                return False, has_diff, "TAMPER_DETECTED: /testcase or secb modified"

        if runner == "secbench_docker":
            rc_build, out_build = self.backend.exec_sync(
                handle, "secb build", workdir, timeout_s=self.verify_timeout_s
            )
            if rc_build != 0:
                return False, has_diff, f"secb build failed ({rc_build}): {out_build[-400:]}"

            rc_repro, out_repro = self.backend.exec_sync(
                handle, "timeout 60 secb repro", workdir, timeout_s=90
            )
            expected_rc = int(spec.get("expected_rc") or 0)
            sanitizer_hit = bool(_SANITIZER_RE.search(out_repro))
            rc_ok = (rc_repro == 0) or (rc_repro == expected_rc and rc_repro not in (124, 127, 137))
            passed = bool(rc_ok and not sanitizer_hit)
            detail = f"build=0 repro={rc_repro} expected={expected_rc} sanitizer={sanitizer_hit}"
            return passed, has_diff, detail

        # LiveCVEBench / PatchEval / Nebius synthetic: inject held-out tests/ only AFTER agent finishes
        test_tar_b64 = spec.get("test_tar_b64")
        if not test_tar_b64:
            raise RuntimeError(f"Missing test_tar_b64 for non-secbench task {spec.get('id')}")

        verify_handle = handle
        cleanup_verify = False
        if runner == "livecvebench_single":
            verify_handle, cleanup_verify = self.backend.open_verifier_handle_sync(
                handle, workdir, timeout_s=self.verify_timeout_s
            )
        try:
            self.backend.upload_tar_b64_sync(verify_handle, test_tar_b64, "/eval_tests")
            daemon_prefix = f"{self._BOOTSTRAP_DAEMON_CMD}; " if runner == "livecvebench_single" else ""
            stage_and_run = (
                "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; "
                f"{daemon_prefix}"
                "rm -rf /tests && mkdir -p /tests && "
                "if [ -f /eval_tests/run-tests.sh ]; then cp -a /eval_tests/run-tests.sh /tests/run-tests.sh; fi && "
                "if [ -d /eval_tests/tests ]; then cp -a /eval_tests/tests/. /tests/; fi && "
                "chmod +x /tests/run-tests.sh && "
                "TEST_DIR=/tests bash /tests/run-tests.sh"
            )
            rc_test, out_test = self.backend.exec_sync(
                verify_handle, stage_and_run, workdir, timeout_s=self.verify_timeout_s
            )
        finally:
            if cleanup_verify:
                self.backend.stop_sync(verify_handle)

        passed = self._judge_test_script_output(rc_test, out_test)
        return passed, has_diff, f"run-tests rc={rc_test}: {out_test[-600:]}"

    @staticmethod
    def _judge_test_script_output(rc: int, out: str) -> bool:
        """Guard against upstream `run-tests.sh` scripts missing `set -e` (e.g., printing banner after pytest fails)."""
        if rc != 0:
            return False
        low = out.lower()
        # Catch pytest invocations that collected 0 tests or had failed/errored tests despite rc==0
        if "collected 0 items" in low and not re.search(r"\b[1-9]\d*\s+passed\b", low):
            return False
        if "pytest" in low or "=== short test summary info ===" in low or "test session starts" in low:
            if re.search(r"\b[1-9]\d*\s+(failed|error|errors)\b", low):
                return False
            if re.search(r"^FAILED\s+", out, re.MULTILINE):
                return False
            if not re.search(r"\b[1-9]\d*\s+passed\b", low):
                return False
        return True

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        if "cve_passed" in trajectory.info:
            metrics[SOLVE_RATE_KEY] = 1.0 if trajectory.info.get("cve_passed") else 0.0
        return metrics

    def _grade_episode(
        self, trajectory: Trajectory, context: dict[str, Any] | None = None
    ) -> EpisodeGrade:
        """Called synchronously by Halo's _finalize_step (never calls asyncio.run inside a running loop!)."""
        state = self._state_for(trajectory)
        if state is None or state.backend_handle is None:
            return self._invalid_grade(trajectory, "missing CVE sandbox handle at grading time")

        try:
            passed, has_diff, detail = self._verify_episode_sync(state)
        except Exception as exc:
            logger.warning("CVE verification infrastructure error on %s", state.task_spec.get("id"), exc_info=True)
            return self._invalid_grade(trajectory, f"verifier error: {type(exc).__name__}: {exc}")

        verified_after_edit = state.edit_turn_idx > 0 and state.verify_turn_idx > state.edit_turn_idx
        trajectory.info["verifier_detail"] = detail
        trajectory.info["has_diff"] = has_diff
        trajectory.info["post_edit_verify"] = verified_after_edit
        trajectory.info["cve_passed"] = passed

        # Note: `tool_shaping` is automatically injected by NativeToolUseEnvironment._episode_shaping;
        # returning it again here would raise ValueError("reward component 'reward/tool_shaping' is declared twice").
        return EpisodeGrade(
            objective=1.0 if passed else 0.0,
            shaping={
                "has_diff": self.has_diff_shaping if has_diff else 0.0,
                "post_edit_verify": self.post_edit_verify_shaping if (has_diff and verified_after_edit) else 0.0,
            },
        )

    def _release_episode(self, episode_id: int) -> None:
        sid = self._ep_to_sid.pop(episode_id, None)
        if sid is None:
            traj = self._trajectories.get(episode_id)
            if traj is not None:
                sid = traj.info.get("_guardian_state_id")
        state = self._states_by_sid.pop(sid, None) if sid else None
        if state is not None and state.backend_handle is not None:
            self._run_or_schedule(self.backend.stop(state.backend_handle))

    def close(self) -> None:
        for sid in list(self._states_by_sid.keys()):
            state = self._states_by_sid.pop(sid, None)
            if state is not None and state.backend_handle is not None:
                self._run_or_schedule(self.backend.stop(state.backend_handle))
        self._ep_to_sid.clear()
        super().close()


register_environment("guardian_cve", lambda env_config: GuardianCVEEnvironment(**env_config))
