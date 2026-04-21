"""Prober: sweeps the watchlist against the running daemon.

Each sweep iterates enabled watchlist entries, hits the daemon's
``/complete`` endpoint, classifies the answer, and updates the
entry's last_status + consecutive_failures. When the consecutive-failure
count reaches :attr:`Prober.TRIGGER_FAILURE_THRESHOLD` on an entry that
was previously good, emits :class:`~crispr_lm.events.MonitorTriggered`
so the GUI / auto-fix loop can react.

The sweep is a plain method — schedule it however the caller wants
(an asyncio task in the FastAPI app, a cron-like loop in a CLI, or a
one-shot call in a test).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from crispr_lm.events import EventBus, MonitorTriggered, get_default_bus
from crispr_lm.monitor.watchlist import Watchlist, WatchlistEntry

_log = logging.getLogger(__name__)


class _DaemonProto(Protocol):
    """Duck-typed daemon client — just needs ``complete(prompt, system)``."""

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str: ...

    def is_ready(self) -> bool: ...


# Default classifier reused from splice.app and pipeline. Moved here into a
# pure-Python helper so the monitor doesn't import FastAPI.
def classify_answer(final: str, expected: str, wrong: str) -> str:
    """Classify a daemon answer as fixed / wrong / mixed / neither.

    Matches the semantics used by /baseline and /edit in splice.app.
    Returns ``"fixed"`` iff ``expected`` is in the answer and ``wrong`` is not.
    """
    fl = (final or "").lower()
    has_expected = bool(expected) and expected.lower() in fl
    has_wrong = bool(wrong) and wrong.lower() in fl
    if has_expected and not has_wrong:
        return "fixed"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


_CHANNEL_OPEN_RE = re.compile(r"<\|channel>\w*\n?")
_CHANNEL_AFTER_CLOSE_NAME_RE = re.compile(r"^\w+\n")


def strip_thinking(content: str) -> str:
    """Extract the final answer from a thinking-mode daemon response.

    Handles the Gemma thinking-channel format produced under
    ``<|think|>``-prefixed system prompts. Observed shapes:

    - **No tags.** Raw text is the answer (``"1914"``).
    - **Closed thought channel.** ``<|channel>thought\\n...<channel|>final\\n1914``
      — content after the last ``<channel|>`` close tag is the final answer.
    - **Closed thought, no explicit final channel tag.**
      ``<|channel>thought\\n...<channel|>1914`` — same rule applies; content
      after ``<channel|>`` is the answer.
    - **Truncated open-only thought channel.** ``<|channel>thought\\nREASONING``
      — the response hit its token budget mid-thought and never emitted the
      close tag. The *substantive* content is still the reasoning trace;
      returning ``""`` (the pre-2026-04-21 behavior) blanked legitimate
      answers the daemon DID commit inside the trace and made the verify
      path falsely report "NOT FIXED" on successfully-patched defects.
      We now strip ``<|channel>NAME\\n`` opening headers and return what's
      left — callers that need strict final-answer semantics can check
      whether the raw content contained a ``<channel|>`` closer.
    """
    if "<channel|>" in content:
        tail = content.rsplit("<channel|>", 1)[-1]
        # The close tag is sometimes followed by the name of the next
        # channel (``final\n<answer>``) and sometimes by the answer
        # directly (``Canberra``). Drop the leading ``WORD\n`` if present.
        tail = _CHANNEL_AFTER_CLOSE_NAME_RE.sub("", tail, count=1)
        return tail.strip()
    # Open-only thought channel: strip the opening marker(s) and return
    # the remaining content, which is the truncated reasoning / answer
    # the model did manage to produce.
    return _CHANNEL_OPEN_RE.sub("", content).strip()


@dataclass
class SweepResult:
    """Returned from :meth:`Prober.sweep`."""

    checked: int = 0
    skipped: int = 0
    triggered: list[str] = field(default_factory=list)  # entry ids that triggered
    errors: dict[str, str] = field(default_factory=dict)  # entry id → error msg


class Prober:
    """Sweeps a watchlist against a daemon and emits MonitorTriggered.

    ``TRIGGER_FAILURE_THRESHOLD`` is the anti-flap count: a trigger fires
    only after this many consecutive sweeps where the entry was in a bad
    state. Default 3 — one transient wrong answer doesn't kick off a
    whole edit pipeline.
    """

    TRIGGER_FAILURE_THRESHOLD: int = 3

    def __init__(
        self,
        watchlist: Watchlist,
        daemon_factory: Callable[[], _DaemonProto],
        bus: EventBus | None = None,
        system_prompt: str = "<|think|>\nAnswer concisely.",
    ) -> None:
        self.watchlist = watchlist
        self.daemon_factory = daemon_factory
        self.bus = bus or get_default_bus()
        self.system_prompt = system_prompt

    def sweep(self) -> SweepResult:
        """Run one pass over the enabled watchlist entries."""
        result = SweepResult()
        try:
            daemon = self.daemon_factory()
        except Exception as exc:  # noqa: BLE001
            _log.warning("monitor: daemon factory failed: %s", exc)
            return result

        try:
            ready = daemon.is_ready()
        except Exception as exc:  # noqa: BLE001
            _log.warning("monitor: daemon.is_ready failed: %s", exc)
            return result
        if not ready:
            # Whole sweep skipped — daemon may be restarting. Skipping is
            # quieter than thrashing on connection errors, and on-recovery
            # the consecutive-failure counter is untouched so we don't
            # accidentally clear a real failure streak.
            return result

        for entry in self.watchlist.list_all(enabled_only=True):
            try:
                self._probe_one(daemon, entry, result)
            except Exception as exc:  # noqa: BLE001
                _log.exception("monitor: probe error on %s", entry.id)
                result.errors[entry.id] = f"{type(exc).__name__}: {exc}"
        return result

    def _probe_one(
        self,
        daemon: _DaemonProto,
        entry: WatchlistEntry,
        result: SweepResult,
    ) -> None:
        try:
            raw = daemon.complete(entry.prompt, system=self.system_prompt)
        except Exception as exc:
            # Transient network/daemon problem on one entry — skip but don't
            # reset the consecutive-failure counter.
            result.skipped += 1
            result.errors[entry.id] = f"complete: {exc}"
            return

        final = strip_thinking(raw)
        status = classify_answer(final, entry.expected, entry.wrong)

        prior_status = entry.last_status
        prior_fails = entry.consecutive_failures

        is_bad = status in ("wrong", "mixed", "neither")
        new_fails = prior_fails + 1 if is_bad else 0

        self.watchlist.record_check(entry.id, status, new_fails)
        result.checked += 1

        # Trigger only on transition into sustained failure: the counter
        # crosses the threshold for the first time. Already-triggered
        # entries (new_fails >= threshold on a prior sweep) don't re-fire
        # until they recover and fail again.
        threshold = self.TRIGGER_FAILURE_THRESHOLD
        just_tripped = new_fails == threshold and prior_fails < threshold
        if just_tripped:
            self.bus.emit(
                MonitorTriggered(
                    run_id=f"mon-{entry.id}",
                    watchlist_id=entry.id,
                    prompt=entry.prompt,
                    expected=entry.expected,
                    observed=final[:200],
                    consecutive_failures=new_fails,
                )
            )
            result.triggered.append(entry.id)
            _log.info(
                "monitor: trigger %s (prior=%s, new status=%s, fails=%d)",
                entry.id,
                prior_status,
                status,
                new_fails,
            )
