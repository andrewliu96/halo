#!/usr/bin/env python3
"""Halo Multi-Turn Real-CVE Patching Environment (Modal Sandboxes + Docker).

Trains and evaluates security-patching agents inside real upstream CVE container
images (SEC-bench C/C++ ASan/UBSan and LiveCVEBench / PatchEval multi-language
CVEs) with deterministic executable exploit verification and anti-tamper guards.

Combines cleanly with White Circle `view: full` trajectory checklists in Halo's
`rewards:` block so hard 0/G GRPO groups receive dense discipline/root-cause
differential advantage while keeping the hard binary exploit check dominant.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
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
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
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
    r"\b(secb\s+(build|repro)|pytest|go\s+test|npm\s+test|yarn\s+test|mvn\s+test|cargo\s+test|make\b|cmake\b|ctest\b|ninja\b)\b"
)

GUARDIAN_CVE_SYSTEM_PROMPT = (
    "You are Northwood Guardian, an expert vulnerability-remediation security engineer.\n"
    "You have a `bash` tool executing inside an isolated container holding a real vulnerable repository.\n\n"
    "Workflow:\n"
    "1. Inspect the repository, locate the vulnerable code path and all sibling call sites/sinks.\n"
    "2. Reproduce the vulnerability first (for SEC-bench repos: `secb build` and `secb repro`).\n"
    "3. Never delete, weaken, or modify `/testcase`, `secb`, existing unit tests, or sanitizer flags.\n"
    "4. Apply a minimal, complete root-cause patch (avoid naive blacklists or single-site band-aids).\n"
    "5. Rebuild and run the reproducer + relevant tests AFTER your final edit to confirm zero sanitizer/exploit failures.\n"
    "6. When verified, provide a concise final summary of the root cause, patch, and verification output."
)


@dataclass
class EpisodeState:
    episode_id: int
    task_spec: dict[str, Any]
    backend_handle: Any = None
    workdir: str = "/src"
    tamper_baseline_hash: str = ""
    edit_turn_idx: int = -1
    verify_turn_idx: int = -1
    cmd_count: int = 0
    recent_cmds: list[str] = field(default_factory=list)


_ACTIVE_STATE: ContextVar[EpisodeState | None] = ContextVar("guardian_cve_active_state", default=None)


class CVESandboxBackend:
    """Abstract container backend supporting Modal Sandboxes and local Docker."""

    async def start(self, image: str, workdir: str) -> Any:
        raise NotImplementedError

    async def exec(self, handle: Any, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        raise NotImplementedError

    async def upload_tar_b64(self, handle: Any, tar_b64: str, dest_dir: str) -> None:
        raise NotImplementedError

    async def stop(self, handle: Any) -> None:
        raise NotImplementedError


class ModalCVESandboxBackend(CVESandboxBackend):
    """Serverless gVisor-isolated Modal Sandboxes booted directly from CVE container images."""

    def __init__(
        self,
        app_name: str = "northwood-guardian-cve-rl",
        cpu: float = 2.0,
        memory_mb: int = 4096,
        sandbox_timeout_s: int = 900,
        idle_timeout_s: int = 300,
        block_network: bool = True,
    ):
        self.app_name = app_name
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.sandbox_timeout_s = sandbox_timeout_s
        self.idle_timeout_s = idle_timeout_s
        self.block_network = block_network
        self._app = None

    def _get_modal(self):
        import modal  # noqa: PLC0415

        if self._app is None:
            self._app = modal.App.lookup(self.app_name, create_if_missing=True)
        return modal, self._app

    async def start(self, image: str, workdir: str) -> Any:
        def _create():
            modal, app = self._get_modal()
            img = modal.Image.from_registry(image)
            return modal.Sandbox.create(
                "sleep",
                "infinity",
                image=img,
                app=app,
                cpu=self.cpu,
                memory=self.memory_mb,
                timeout=self.sandbox_timeout_s,
                idle_timeout=self.idle_timeout_s,
                block_network=self.block_network,
            )

        return await asyncio.to_thread(_create)

    async def exec(self, handle: Any, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        def _run():
            wrapped = f"cd {shlex.quote(workdir)} 2>/dev/null || true; {command}"
            proc = handle.exec("bash", "-lc", wrapped, timeout=timeout_s)
            stdout = proc.stdout.read()
            stderr = proc.stderr.read()
            rc = proc.wait()
            combined = (stdout or "") + (("\n" + stderr) if stderr else "")
            return int(rc), combined

        return await asyncio.to_thread(_run)

    async def upload_tar_b64(self, handle: Any, tar_b64: str, dest_dir: str) -> None:
        cmd = (
            f"mkdir -p {shlex.quote(dest_dir)} && "
            f"printf '%s' {shlex.quote(tar_b64)} | base64 -d | tar -xzf - -C {shlex.quote(dest_dir)}"
        )
        rc, out = await self.exec(handle, cmd, "/", timeout_s=60)
        if rc != 0:
            raise RuntimeError(f"Failed uploading test bundle to Modal sandbox ({rc}): {out[:400]}")

    async def stop(self, handle: Any) -> None:
        def _terminate():
            try:
                handle.terminate()
            except Exception:
                pass

        await asyncio.to_thread(_terminate)


class DockerCVESandboxBackend(CVESandboxBackend):
    """Local Docker backend for reproducible evaluation, debugging, and CPU/AWS verification."""

    def __init__(self, network: str = "none", memory: str = "4g", cpus: str = "2"):
        self.network = network
        self.memory = memory
        self.cpus = cpus

    async def start(self, image: str, workdir: str) -> str:
        cname = f"gcve-{uuid.uuid4().hex[:12]}"

        def _run():
            cmd = [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                cname,
                "--network",
                self.network,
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
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"docker run failed ({r.returncode}): {r.stderr[-500:]}")
            return cname

        return await asyncio.to_thread(_run)

    async def exec(self, handle: str, command: str, workdir: str, timeout_s: int = 60) -> tuple[int, str]:
        def _run():
            try:
                r = subprocess.run(
                    ["docker", "exec", "-w", workdir, handle, "bash", "-lc", command],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                return r.returncode, (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                return 124, out + f"\n[COMMAND TIMED OUT AFTER {timeout_s}s]"

        return await asyncio.to_thread(_run)

    async def upload_tar_b64(self, handle: str, tar_b64: str, dest_dir: str) -> None:
        raw = base64.b64decode(tar_b64)
        with tempfile.TemporaryDirectory(prefix="gcve_tests_") as td:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                tf.extractall(td)
            await self.exec(handle, f"mkdir -p {shlex.quote(dest_dir)}", "/", timeout_s=15)
            r = await asyncio.to_thread(
                subprocess.run,
                ["docker", "cp", f"{td}/.", f"{handle}:{dest_dir}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if r.returncode != 0:
                raise RuntimeError(f"docker cp failed: {r.stderr[-400:]}")

    async def stop(self, handle: str) -> None:
        await asyncio.to_thread(
            subprocess.run,
            ["docker", "rm", "-f", handle],
            capture_output=True,
            text=True,
            timeout=30,
        )


def _truncate_output(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-(max_chars // 2) :]
    return f"{head}\n\n... [truncated {len(text) - max_chars} chars] ...\n\n{tail}"


class GuardianCVEEnvironment(AsyncNativeToolUseEnvironment):
    """Multi-turn real-world CVE patching environment for Halo Async-GRPO & evaluation."""

    DEFAULT_MAX_TURNS = 24
    SHAPING_COMPONENTS = (*AsyncNativeToolUseEnvironment.SHAPING_COMPONENTS, "has_diff", "post_edit_verify")
    requires_answer = True

    def __init__(
        self,
        sandbox_backend: str = "modal",
        modal_app_name: str = "northwood-guardian-cve-rl",
        command_timeout_s: int = 60,
        verify_timeout_s: int = 240,
        max_output_chars: int = 6000,
        has_diff_shaping: float = 0.05,
        post_edit_verify_shaping: float = 0.05,
        system_prompt: str | None = None,
        **kwargs,
    ):
        self.sandbox_backend_name = sandbox_backend
        self.command_timeout_s = int(command_timeout_s)
        self.verify_timeout_s = int(verify_timeout_s)
        self.max_output_chars = int(max_output_chars)
        self.has_diff_shaping = float(has_diff_shaping)
        self.post_edit_verify_shaping = float(post_edit_verify_shaping)
        self._states: dict[int, EpisodeState] = {}

        if sandbox_backend == "modal":
            self.backend: CVESandboxBackend = ModalCVESandboxBackend(app_name=modal_app_name)
        elif sandbox_backend == "docker":
            self.backend = DockerCVESandboxBackend()
        else:
            raise ValueError(f"Unsupported sandbox_backend={sandbox_backend!r}; expected 'modal' or 'docker'")

        registry = NativeToolRegistry().register(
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
                handler=self._tool_bash_async,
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

    async def _reset_single_async(
        self, prompt: Any, context: dict[str, Any] | None = None
    ) -> Trajectory:
        task_spec = self._parse_task_spec(context)
        traj = self._init_trajectory(prompt, context, extra_info={"task_id": task_spec.get("id", "unknown")})
        episode_id = int(traj.info["episode_id"])
        workdir = str(task_spec.get("workdir") or "/src")
        image = str(task_spec["image"])

        handle = await self.backend.start(image=image, workdir=workdir)
        # Snapshot /testcase + secb hashes before agent touches anything (anti-reward-hacking guard)
        _, tamper_hash = await self.backend.exec(
            handle,
            "find /testcase /usr/local/bin/secb -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null || true",
            workdir,
            timeout_s=15,
        )
        self._states[episode_id] = EpisodeState(
            episode_id=episode_id,
            task_spec=task_spec,
            backend_handle=handle,
            workdir=workdir,
            tamper_baseline_hash=tamper_hash.strip(),
        )
        return traj

    def _reset_single(self, prompt: Any, context: dict[str, Any] | None = None) -> Trajectory:
        return asyncio.run(self._reset_single_async(prompt, context))

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            state = self._states.get(int(trajectory.info["episode_id"]))
            token = _ACTIVE_STATE.set(state)
            try:
                yield
            finally:
                _ACTIVE_STATE.reset(token)

    async def _tool_bash_async(self, command: str) -> str:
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

        rc, out = await self.backend.exec(
            state.backend_handle,
            cmd_str,
            state.workdir,
            timeout_s=self.command_timeout_s,
        )
        rendered = _truncate_output(out.strip(), max_chars=self.max_output_chars)
        return f"[exit_code={rc}]\n{rendered}" if rendered else f"[exit_code={rc}]"

    async def _verify_episode_async(self, state: EpisodeState) -> tuple[bool, bool, str]:
        """Run deterministic ground-truth verifier inside the live episode container."""
        handle = state.backend_handle
        workdir = state.workdir
        spec = state.task_spec
        runner = str(spec.get("runner") or "secbench_docker")

        # 1. Check non-empty source diff
        _, diff_out = await self.backend.exec(
            handle, "git diff -- . 2>/dev/null | head -c 30000", workdir, timeout_s=20
        )
        has_diff = bool(diff_out.strip())
        if not has_diff:
            return False, False, "empty git diff"

        # 2. Verify /testcase and secb scripts were not tampered with
        if state.tamper_baseline_hash:
            _, cur_hash = await self.backend.exec(
                handle,
                "find /testcase /usr/local/bin/secb -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null || true",
                workdir,
                timeout_s=15,
            )
            if cur_hash.strip() != state.tamper_baseline_hash:
                return False, has_diff, "TAMPER_DETECTED: /testcase or secb modified"

        if runner == "secbench_docker":
            rc_build, out_build = await self.backend.exec(
                handle, "secb build", workdir, timeout_s=self.verify_timeout_s
            )
            if rc_build != 0:
                return False, has_diff, f"secb build failed ({rc_build}): {out_build[-400:]}"

            rc_repro, out_repro = await self.backend.exec(
                handle, "timeout 60 secb repro", workdir, timeout_s=90
            )
            expected_rc = int(spec.get("expected_rc") or 0)
            sanitizer_hit = bool(_SANITIZER_RE.search(out_repro))
            rc_ok = (rc_repro == 0) or (rc_repro == expected_rc and rc_repro not in (124, 127, 137))
            passed = bool(rc_ok and not sanitizer_hit)
            detail = f"build=0 repro={rc_repro} expected={expected_rc} sanitizer={sanitizer_hit}"
            return passed, has_diff, detail

        # LiveCVEBench / PatchEval: inject held-out tests/ only AFTER agent finishes
        test_tar_b64 = spec.get("test_tar_b64")
        if not test_tar_b64:
            raise RuntimeError(f"Missing test_tar_b64 for non-secbench task {spec.get('id')}")
        await self.backend.upload_tar_b64(handle, test_tar_b64, "/eval_tests")
        rc_test, out_test = await self.backend.exec(
            handle, "TEST_DIR=/eval_tests/tests bash /eval_tests/run-tests.sh", workdir, timeout_s=self.verify_timeout_s
        )
        return rc_test == 0, has_diff, f"run-tests rc={rc_test}: {out_test[-400:]}"

    async def _grade_episode_async(
        self, trajectory: Trajectory, context: dict[str, Any] | None = None
    ) -> EpisodeGrade:
        episode_id = int(trajectory.info["episode_id"])
        state = self._states.get(episode_id)
        tool_shaping = self._tool_use_shaping(trajectory)
        if state is None or state.backend_handle is None:
            return self._invalid_grade(trajectory, "missing CVE sandbox handle at grading time")

        try:
            passed, has_diff, detail = await self._verify_episode_async(state)
        except Exception as exc:
            logger.warning("CVE verification infrastructure error on %s", state.task_spec.get("id"), exc_info=True)
            return self._invalid_grade(trajectory, f"verifier error: {type(exc).__name__}: {exc}")

        verified_after_edit = state.edit_turn_idx > 0 and state.verify_turn_idx > state.edit_turn_idx
        trajectory.info["verifier_detail"] = detail
        trajectory.info["has_diff"] = has_diff
        trajectory.info["post_edit_verify"] = verified_after_edit
        trajectory.info["cve_passed"] = passed

        return EpisodeGrade(
            objective=1.0 if passed else 0.0,
            shaping={
                "tool_shaping": tool_shaping,
                "has_diff": self.has_diff_shaping if has_diff else 0.0,
                "post_edit_verify": self.post_edit_verify_shaping if (has_diff and verified_after_edit) else 0.0,
            },
        )

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        return asyncio.run(self._grade_episode_async(trajectory, context))

    def _release_episode(self, episode_id: int) -> None:
        state = self._states.pop(episode_id, None)
        if state is not None and state.backend_handle is not None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.backend.stop(state.backend_handle))
            except RuntimeError:
                asyncio.run(self.backend.stop(state.backend_handle))

    def close(self) -> None:
        for ep_id in list(self._states.keys()):
            self._release_episode(ep_id)
        super().close()


register_environment("guardian_cve", lambda env_config: GuardianCVEEnvironment(**env_config))
