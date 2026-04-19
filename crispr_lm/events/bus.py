"""EventBus: single-process, thread-safe event fan-out for CRISPR-LM.

The bus has one job: take typed :class:`~crispr_lm.events.schema.Event` objects
emitted from anywhere in the process (pipeline steps, policy engine, monitor)
and deliver them to two places:

  1. **JSONL on disk** at ``pipeline_runs/events.jsonl`` (append-only,
     crash-safe). This is the system of record. GUI cold-start replay and
     offline analysis read from here.

  2. **In-process async subscribers** (``asyncio.Queue`` per subscriber). The
     SSE endpoint in ``splice/app.py`` is a subscriber; so is the policy
     engine, eventually.

Emission is synchronous from the caller's perspective — ``emit()`` appends to
the JSONL file under a thread lock and schedules a deliver-to-queue task on
each subscriber's event loop. This means the pipeline (plain sync code) and
FastAPI (async) can both emit without awaiting anything.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import threading
import uuid
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from crispr_lm.events.schema import Event

_log = logging.getLogger(__name__)

_SubEntry = tuple[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop]

DEFAULT_EVENT_LOG = Path("pipeline_runs/events.jsonl")
RING_BUFFER_SIZE = 2000  # in-memory tail for late-joining subscribers / replay


def _event_to_jsonable(event: Event) -> dict[str, Any]:
    """Serialize an Event to a JSON-safe dict.

    Delegates to :meth:`Event.to_dict`, which handles the ``event_type`` class
    var and iterates declared fields. Nested dicts/lists in event payloads must
    already be JSON-safe (enforced by schema design).
    """
    return event.to_dict()


class EventBus:
    """Process-wide event fan-out.

    Thread-safe for ``emit()`` (the JSONL append is lock-guarded). Subscribers
    receive events via :meth:`subscribe`, an async context manager yielding an
    async iterator.

    Every bus has a monotonic sequence counter. The bus assigns ``seq`` to each
    event on emit so callers don't need to track it.
    """

    def __init__(
        self,
        log_path: Path | str = DEFAULT_EVENT_LOG,
        ring_size: int = RING_BUFFER_SIZE,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._seq = itertools.count(start=self._last_seq_from_disk() + 1)
        self._ring: deque[dict[str, Any]] = deque(maxlen=ring_size)
        # subscriber -> (queue, event_loop). Loop captured at subscribe time so
        # sync emitters can schedule puts thread-safely.
        self._subscribers: dict[int, _SubEntry] = {}
        self._sub_lock = threading.Lock()
        self._next_sub_id = itertools.count()

    def _last_seq_from_disk(self) -> int:
        """Recover the last sequence number from disk for crash-safe continuity."""
        if not self.log_path.exists():
            return -1
        last = -1
        try:
            with self.log_path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        seq = json.loads(line).get("seq", -1)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(seq, int) and seq > last:
                        last = seq
        except OSError as e:
            _log.warning("could not read event log %s: %s", self.log_path, e)
        return last

    # ── emission ───────────────────────────────────────────────────────────

    def emit(self, event: Event) -> int:
        """Emit an event. Returns the assigned sequence number.

        Safe to call from any thread. The JSONL append and ring-buffer push
        happen under the write lock; subscriber queues receive via
        ``loop.call_soon_threadsafe`` so async consumers don't race with sync
        producers.
        """
        seq = next(self._seq)
        # ``Event`` is frozen, so mutate via serialization only.
        data = _event_to_jsonable(event)
        data["seq"] = seq

        with self._write_lock:
            with self.log_path.open("a") as f:
                f.write(json.dumps(data, separators=(",", ":")) + "\n")
                f.flush()
            self._ring.append(data)

        self._fanout(data)
        return seq

    def _fanout(self, data: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers.values())
        for queue, loop in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, data)
            except (RuntimeError, asyncio.QueueFull) as e:
                # Loop closed or subscriber backpressure overflow — drop.
                _log.debug("fanout drop: %s", e)

    # ── subscription ───────────────────────────────────────────────────────

    def subscribe(self, replay_since: int | None = None, maxsize: int = 256) -> _Subscription:
        """Async context manager for an event subscription.

        - ``replay_since=None`` (default): only live events are delivered.
        - ``replay_since=-1``: include everything in the ring buffer.
        - ``replay_since=N`` (N ≥ 0): include buffered events with ``seq > N``
          (used by GUI reconnects, where N is the last-seen seq).
        """
        return _Subscription(self, replay_since=replay_since, maxsize=maxsize)

    def _register(
        self,
        queue: asyncio.Queue[dict[str, Any]],
        loop: asyncio.AbstractEventLoop,
    ) -> int:
        with self._sub_lock:
            sub_id = next(self._next_sub_id)
            self._subscribers[sub_id] = (queue, loop)
        return sub_id

    def _unregister(self, sub_id: int) -> None:
        with self._sub_lock:
            self._subscribers.pop(sub_id, None)

    # ── replay ─────────────────────────────────────────────────────────────

    def replay(self, since: int = -1, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return all events with ``seq > since``, optionally filtered by run_id.

        Reads from disk so it is crash-safe and sees events emitted before this
        bus instance was constructed. Pairs with GUI cold-start hydration.
        """
        results: list[dict[str, Any]] = []
        if not self.log_path.exists():
            return results
        with self.log_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if data.get("seq", -1) <= since:
                    continue
                if run_id is not None and data.get("run_id") != run_id:
                    continue
                results.append(data)
        return results

    def ring_snapshot(self) -> list[dict[str, Any]]:
        """Copy of the in-memory ring buffer (no disk read)."""
        return list(self._ring)


class _Subscription:
    """Async context manager handed back by ``EventBus.subscribe()``."""

    def __init__(self, bus: EventBus, replay_since: int | None, maxsize: int) -> None:
        self._bus = bus
        self._replay_since = replay_since
        self._maxsize = maxsize
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._sub_id: int | None = None

    async def __aenter__(self) -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=self._maxsize)
        self._sub_id = self._bus._register(self._queue, loop)

        if self._replay_since is not None:
            # Deliver buffered past events before live ones. Reads the ring
            # buffer (fast-path) rather than the disk to keep latency bounded;
            # GUI cold-start can still ``bus.replay()`` from disk first if it
            # needs events older than the ring.
            for data in self._bus.ring_snapshot():
                if data.get("seq", -1) > self._replay_since:
                    try:
                        self._queue.put_nowait(data)
                    except asyncio.QueueFull:
                        _log.warning(
                            "subscriber replay queue full, truncating at seq=%s",
                            data.get("seq"),
                        )
                        break

        return self._iter()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._sub_id is not None:
            self._bus._unregister(self._sub_id)
        self._sub_id = None
        self._queue = None

    async def _iter(self) -> AsyncIterator[dict[str, Any]]:
        assert self._queue is not None
        while True:
            data = await self._queue.get()
            yield data


# ── module-level default bus ───────────────────────────────────────────────

_default_bus: EventBus | None = None
_default_bus_lock = threading.Lock()


def get_default_bus() -> EventBus:
    """Lazily-initialized process-wide bus.

    The pipeline, FastAPI app, monitor, and tests all share this instance
    unless they construct their own. Tests that want isolation should build a
    fresh ``EventBus`` with a tmp_path log.
    """
    global _default_bus
    with _default_bus_lock:
        if _default_bus is None:
            _default_bus = EventBus()
        return _default_bus


def reset_default_bus() -> None:
    """Drop the default bus — test hook only."""
    global _default_bus
    with _default_bus_lock:
        _default_bus = None


def new_run_id() -> str:
    """Generate a short run identifier for correlating events."""
    return uuid.uuid4().hex[:12]
