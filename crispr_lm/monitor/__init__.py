"""Daemon monitor: watchlist-driven defect detection.

Polls the running mnemonic daemon on a schedule, checks each watchlist
entry against its expected/wrong substrings, and emits
:class:`~crispr_lm.events.MonitorTriggered` events when a previously-good
entry starts failing. Anti-flap: three consecutive failures required
before a trigger fires.

The autonomous loop is: monitor detects a regression, emits the event;
the GUI shows the regression in the timeline; the user (or a follow-up
opt-in auto-fix toggle) launches :func:`~crispr_lm.pipeline.fix_autonomous`
to correct it.

GUI and CLI are thin wrappers around :class:`Prober`. The SQLite-backed
:class:`Watchlist` persists entries across server restarts.
"""

from crispr_lm.monitor.prober import Prober, SweepResult
from crispr_lm.monitor.watchlist import Watchlist, WatchlistEntry

__all__ = [
    "Prober",
    "SweepResult",
    "Watchlist",
    "WatchlistEntry",
]
