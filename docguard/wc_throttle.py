"""Keep DocGuard's White Circle checks under the project's per-second Event limit.

The White Circle project allows 10 Events per second across all keys, and a ``view: full`` DocGuard conversation is
about 22 Events. Two cases:

* A Halo whose White Circle scorer has the per-process AIMD pacer (newer Halo): pin that pacer at the cap.
* The Halo baked into ``halo:hopper-1.3.0`` (the training image): its scorer sends a whole conversation in one request,
  never paces, never resends a rate-limited Event, and leaves model tool calls without ``role: assistant`` (so
  assistant-only policies never read them). Every conversation over 10 Events then fails, which is what voided every
  M4 episode. Here ``WhiteCircleScorer.score_one`` is replaced with a paced version: requests of at most ``cap`` Events,
  at most ``cap`` Events per second per process, a rate-limited attempt resent whole under a new session with backoff
  (up to the term's ``max_retries``), and tool calls marked as assistant output, as newer Halo does.

``DOCGUARD_WC_MAX_EVENTS_PER_S`` sets the cap (default 8); 0 turns all of this off.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
import uuid
from collections import deque

logger = logging.getLogger(__name__)

DEFAULT_MAX_EVENTS_PER_S = 8
_RATE_LIMIT_NOTE = "rate limit exceeded"
_MAX_BACKOFF_S = 8.0


class _Limiter:
    """Sliding one-second window of sent Events, shared by every scorer in the process."""

    def __init__(self, cap: int):
        self.cap = cap
        self._sent: deque[float] = deque()
        self._lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def acquire(self, n: int) -> None:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:
            self._lock, self._loop = asyncio.Lock(), loop
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._sent and self._sent[0] <= now - 1.0:
                    self._sent.popleft()
                if len(self._sent) + n <= self.cap:
                    self._sent.extend([now] * n)
                    return
                await asyncio.sleep(self._sent[0] + 1.0 - now + random.uniform(0.05, 0.25))

    def cool_down(self) -> None:
        """After a rejection, count the whole window as spent so the next send waits a full second."""
        now = time.monotonic()
        self._sent = deque([now] * self.cap)


def _events(wc_mod, sample, view):
    """Newer Halo's conversation events: model tool calls carry ``role: assistant`` and blank text is skipped."""
    event_cls = wc_mod.require_whitecircle().Event
    events, policy_ids = [], []
    for index, message in enumerate(wc_mod.scored_messages(sample, view)):
        role, text = message["role"], wc_mod.content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for call in message.get("tool_calls") or []:
            item = {
                "type": "tool",
                "name": call.get("function", call).get("name"),
                "call_id": call.get("id"),
                "arguments": wc_mod.call_arguments(call),
            }
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


def _paced_score_one(wc_mod, limiter: _Limiter):
    from halo.rewards.scorers.base import ScoreResult  # noqa: PLC0415 — the training image's own class

    def is_limited(result) -> bool:
        return result.status == "failed" and _RATE_LIMIT_NOTE in (result.note or "").lower()

    async def score_one(self, sample):
        try:
            events, policy_ids = _events(wc_mod, sample, self.term.view)
            if not policy_ids:
                return ScoreResult(0.0, {self._key(wc_mod._FLAGGED): 0.0}, detail="empty completion")
            client = self._connect()
            for attempt in range(self.term.max_retries + 1):
                session = uuid.uuid4().hex
                results, limited = {}, False
                for start in range(0, len(events), limiter.cap):
                    chunk = events[start : start + limiter.cap]
                    await limiter.acquire(len(chunk))
                    batch = await asyncio.wait_for(
                        client.events.check_many(chunk, external_session_id=session),
                        timeout=self.term.request_timeout * 2,
                    )
                    if any(is_limited(r) for r in batch.results):
                        limited = True
                        break
                    results.update({r.event_id: r for r in batch.results})
                if not limited:
                    return self._verdict([results.get(event_id) for event_id in policy_ids])
                limiter.cool_down()
                wait = min(_MAX_BACKOFF_S, 2.0**attempt) + random.uniform(0.05, 0.5)
                logger.info("White Circle rate-limited (attempt %d); resending in %.1fs", attempt + 1, wait)
                await asyncio.sleep(wait)
            raise ValueError(f"no verdict: rate-limited on all {self.term.max_retries + 1} attempts")
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    return score_one


def install_whitecircle_throttle(region: str = "us", max_events_per_s: int | None = None) -> int | None:
    """Install the cap in this process; returns it, or ``None`` when there is no key or the cap is off."""
    if max_events_per_s is None:
        max_events_per_s = int(os.environ.get("DOCGUARD_WC_MAX_EVENTS_PER_S", DEFAULT_MAX_EVENTS_PER_S))
    if max_events_per_s <= 0 or not (os.environ.get("WHITECIRCLE_API_KEY") or "").strip():
        return None
    try:
        from halo.rewards.scorers import whitecircle as wc_mod  # noqa: PLC0415 — optional, only with the key set
    except ImportError:
        return None
    cap = int(max_events_per_s)
    resolve = getattr(wc_mod, "_resolve_pacer", None)
    if resolve is None:
        scorer_cls = wc_mod.WhiteCircleScorer
        if getattr(scorer_cls, "_docguard_cap", None) is None:
            scorer_cls.score_one = _paced_score_one(wc_mod, _Limiter(cap))
            scorer_cls._docguard_cap = cap
        logger.warning("DocGuard White Circle pacing installed on the old scorer: %d events/s per process", cap)
        return scorer_cls._docguard_cap
    pacer = resolve(region, wc_mod._api_key())
    if getattr(pacer, "_docguard_cap", None) is None:
        observe = pacer.observe

        def clamped_observe(*args, **kwargs):
            cooldown = observe(*args, **kwargs)
            if pacer._limit is None or pacer._limit > pacer._docguard_cap:
                pacer._limit = pacer._docguard_cap
            return cooldown

        pacer.observe = clamped_observe
    pacer._docguard_cap = cap
    if pacer._limit is None or pacer._limit > cap:
        pacer._limit = cap
    logger.warning("DocGuard White Circle throttle: %d events/s per process", cap)
    return cap
