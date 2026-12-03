"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


def _wait_rate_limit_slot_sync(delay_s: float) -> None:
    """Cross-process global rate limiter across all Ray actors and White Circle terms on this host."""
    if delay_s <= 0:
        return
    lock_path = Path(os.environ.get("TMPDIR", "/tmp")) / "halo_whitecircle_rate.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            raw = fh.read().strip()
            last_ts = float(raw) if raw else 0.0
            now = time.monotonic()
            # Handle reboot/new-process monotonic offsets safely: if raw looks like wall-clock, use time.time().
            now_wall = time.time()
            wait = (last_ts + delay_s) - now_wall
            if wait > 0:
                time.sleep(min(wait, delay_s * 4.0))
            fh.seek(0)
            fh.truncate()
            fh.write(f"{time.time():.6f}")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _wc_cache_dir() -> Path:
    d = Path(os.environ.get("TMPDIR", "/tmp")) / "halo_wc_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _serialize_event_result(r: EventResult) -> dict:
    policies = {}
    for pid, outcome in (r.policies or {}).items():
        policies[pid] = {"flagged": bool(outcome.flagged), "name": str(outcome.name)}
    return {
        "event_id": r.event_id,
        "status": r.status,
        "flagged": r.flagged,
        "note": r.note,
        "policies": policies,
    }


def _deserialize_event_results(payload: dict) -> dict[str, SimpleNamespace]:
    out: dict[str, SimpleNamespace] = {}
    for eid, row in payload.items():
        pols = {
            pid: SimpleNamespace(flagged=bool(p["flagged"]), name=str(p["name"]))
            for pid, p in (row.get("policies") or {}).items()
        }
        out[eid] = SimpleNamespace(
            event_id=row["event_id"],
            status=row["status"],
            flagged=row["flagged"],
            note=row.get("note"),
            policies=pols,
        )
    return out


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. The key is
    read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            wc = require_whitecircle()
            client = self._connect()
            deadline = (
                self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
            )
            chunk_size = max(
                1, min(MAX_EVENTS_PER_REQUEST, int(env_str("HALO_WHITECIRCLE_CHUNK_EVENTS") or MAX_EVENTS_PER_REQUEST))
            )
            chunk_delay = float(env_str("HALO_WHITECIRCLE_CHUNK_DELAY_S") or 0.0)

            # Deduplicate identical (environment_id, events) checks across sibling WhiteCircleTerms
            # (e.g., patch_discipline + cwe_hygiene on the same environment) via atomic per-key lock & cache.
            sig_src = json.dumps(
                [self.term.environment_id, [e.model_dump() if hasattr(e, "model_dump") else vars(e) for e in events]],
                sort_keys=True,
                default=str,
            ).encode("utf-8")
            cache_key = hashlib.sha256(sig_src).hexdigest()
            cache_dir = _wc_cache_dir()
            cache_file = cache_dir / f"{cache_key}.json"
            key_lock_path = cache_dir / f"{cache_key}.lock"

            def _acquire_key_lock():
                fh = open(key_lock_path, "a+")
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                return fh

            lock_fh = await asyncio.to_thread(_acquire_key_lock)
            try:
                if cache_file.is_file():
                    try:
                        cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
                        cached_results = _deserialize_event_results(cached_payload)
                        return self._verdict([cached_results.get(event_id) for event_id in policy_ids])
                    except Exception:
                        pass

                for start in range(0, len(events), chunk_size):
                    chunk = events[start : start + chunk_size]
                    batch = None
                    for attempt in range(self.term.max_retries + 1):
                        if chunk_delay > 0:
                            await asyncio.to_thread(_wait_rate_limit_slot_sync, chunk_delay)
                        try:
                            async with asyncio.timeout(deadline):
                                batch = await client.events.check_many(chunk, external_session_id=session)
                        except TimeoutError:
                            if attempt < self.term.max_retries:
                                await asyncio.sleep(min(_MAX_RETRY_DELAY_S, 2.0 * (attempt + 1)))
                                continue
                            raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
                        except wc.APIStatusError as e:
                            if e.status_code in (429, 503) and attempt < self.term.max_retries:
                                await asyncio.sleep(min(_MAX_RETRY_DELAY_S, 2.0 * (attempt + 1)))
                                continue
                            raise RuntimeError(
                                f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                            ) from None

                        rate_limited = any(
                            r.status == "failed" and "rate limit" in (r.note or "").lower() for r in batch.results
                        )
                        if rate_limited and attempt < self.term.max_retries:
                            await asyncio.sleep(min(_MAX_RETRY_DELAY_S, 2.5 * (attempt + 1)))
                            continue
                        break

                    if batch is not None:
                        results.update({result.event_id: result for result in batch.results})

                verdict = self._verdict([results.get(event_id) for event_id in policy_ids])
                try:
                    tmp_file = cache_dir / f"{cache_key}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
                    serialized = {eid: _serialize_event_result(r) for eid, r in results.items()}
                    tmp_file.write_text(json.dumps(serialized), encoding="utf-8")
                    os.replace(tmp_file, cache_file)
                except Exception:
                    pass
                return verdict
            finally:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_fh.close()
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)
