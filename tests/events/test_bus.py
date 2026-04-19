"""EventBus: emit, persist, replay, subscribe."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest

from crispr_lm.events.bus import EventBus, new_run_id
from crispr_lm.events.schema import RunStarted, StepStarted, TrainStep, event_from_dict


def _make_bus(tmp_path: Path) -> EventBus:
    return EventBus(log_path=tmp_path / "events.jsonl", ring_size=500)


def test_emit_assigns_monotonic_seq(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)
    run = new_run_id()
    seqs = [
        bus.emit(RunStarted(run_id=run)),
        bus.emit(StepStarted(run_id=run, step="diagnose")),
        bus.emit(TrainStep(run_id=run, step_index=0, loss=1.0)),
    ]
    assert seqs == [0, 1, 2]


def test_emit_persists_jsonl(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)
    bus.emit(RunStarted(run_id="r", mode="observe"))
    bus.emit(TrainStep(run_id="r", step_index=1, loss=0.5))

    lines = (tmp_path / "events.jsonl").read_text().strip().split("\n")
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["event_type"] == "run_started"
    assert first["mode"] == "observe"
    assert first["seq"] == 0

    # second emit should be the TrainStep at seq=1
    second = json.loads(lines[1])
    assert second["event_type"] == "train_step"
    assert second["seq"] == 1


def test_replay_filters_by_run_id_and_since(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)
    bus.emit(RunStarted(run_id="a"))  # seq 0
    bus.emit(RunStarted(run_id="b"))  # seq 1
    bus.emit(StepStarted(run_id="a", step="diagnose"))  # seq 2
    bus.emit(StepStarted(run_id="b", step="diagnose"))  # seq 3

    all_events = bus.replay()
    assert len(all_events) == 4

    only_a = bus.replay(run_id="a")
    assert {e["seq"] for e in only_a} == {0, 2}

    since_1 = bus.replay(since=1)
    assert {e["seq"] for e in since_1} == {2, 3}


def test_seq_continues_across_bus_reconstruction(tmp_path: Path) -> None:
    """If the bus is rebuilt (crash / restart) seq resumes from disk."""
    bus1 = _make_bus(tmp_path)
    bus1.emit(RunStarted(run_id="r"))  # seq 0
    bus1.emit(StepStarted(run_id="r", step="diagnose"))  # seq 1

    bus2 = _make_bus(tmp_path)
    seq = bus2.emit(TrainStep(run_id="r", step_index=0, loss=0.1))
    assert seq == 2

    lines = (tmp_path / "events.jsonl").read_text().strip().split("\n")
    assert [json.loads(line)["seq"] for line in lines] == [0, 1, 2]


def test_emit_is_threadsafe(tmp_path: Path) -> None:
    """Concurrent emits must produce unique, contiguous seq numbers."""
    bus = _make_bus(tmp_path)
    n_per_thread = 50
    n_threads = 4

    def worker() -> None:
        for i in range(n_per_thread):
            bus.emit(TrainStep(run_id="r", step_index=i, loss=float(i)))

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = (tmp_path / "events.jsonl").read_text().strip().split("\n")
    seqs = sorted(json.loads(line)["seq"] for line in lines)
    assert seqs == list(range(n_per_thread * n_threads))


def test_ring_buffer_bounded(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl", ring_size=5)
    for i in range(12):
        bus.emit(TrainStep(run_id="r", step_index=i, loss=float(i)))
    snap = bus.ring_snapshot()
    assert len(snap) == 5
    assert [e["step_index"] for e in snap] == [7, 8, 9, 10, 11]


def test_replay_round_trips_to_typed_events(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)
    bus.emit(RunStarted(run_id="r", mode="policy"))
    bus.emit(TrainStep(run_id="r", step_index=0, loss=2.5))

    for data in bus.replay():
        evt = event_from_dict(data)
        if evt.event_type == "train_step":
            assert isinstance(evt, TrainStep)
            assert evt.loss == pytest.approx(2.5)


# ── async subscription ────────────────────────────────────────────────────
# These are sync tests that drive the event loop via asyncio.run, so no pytest
# plugin is required. The bus is designed to work under any running loop.


def test_subscribe_receives_live_events(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)

    async def run() -> list[dict]:
        async def emit_later() -> None:
            await asyncio.sleep(0.02)
            bus.emit(RunStarted(run_id="r"))
            bus.emit(TrainStep(run_id="r", step_index=0, loss=1.0))

        received: list[dict] = []
        task = asyncio.create_task(emit_later())
        async with bus.subscribe() as stream:
            async for data in stream:
                received.append(data)
                if len(received) == 2:
                    break
        await task
        return received

    received = asyncio.run(run())
    assert received[0]["event_type"] == "run_started"
    assert received[1]["event_type"] == "train_step"


def test_subscribe_replay_delivers_ring_backlog(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)
    bus.emit(RunStarted(run_id="r"))  # seq 0 — before subscribe
    bus.emit(StepStarted(run_id="r", step="diagnose"))  # seq 1

    async def run() -> list[dict]:
        collected: list[dict] = []

        async def collect() -> None:
            async with bus.subscribe(replay_since=-1) as stream:
                async for data in stream:
                    collected.append(data)
                    if len(collected) == 3:
                        break

        task = asyncio.create_task(collect())
        await asyncio.sleep(0.02)
        bus.emit(TrainStep(run_id="r", step_index=0, loss=0.3))  # seq 2 — live
        await asyncio.wait_for(task, timeout=1.0)
        return collected

    collected = asyncio.run(run())
    assert [e["seq"] for e in collected] == [0, 1, 2]


def test_unsubscribe_on_exit(tmp_path: Path) -> None:
    bus = _make_bus(tmp_path)

    async def run() -> tuple[int, int]:
        async with bus.subscribe():
            during = len(bus._subscribers)
        after = len(bus._subscribers)
        return during, after

    during, after = asyncio.run(run())
    assert during == 1
    assert after == 0
