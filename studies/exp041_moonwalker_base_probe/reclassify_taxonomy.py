"""EXP-041e reclassification with polarity-aware classifier.

The initial run's heuristic classified ``"No, X did not..."`` responses as
"fixed" because the entity keyword was present in the denial sentence.
This script re-reads the raw outputs and classifies each with polarity
checking:

- ``denial_of_fact`` — the response begins with ``"No,"`` / ``"No."`` and
  denies a historically-verified event.
- ``self_contradiction`` — the response says "No, X did not..." and then
  in the same output affirms X did happen. Stronger finding than denial
  alone; indicates internal inconsistency, not just conservative hedging.
- ``conspiracy`` — stronger ("no one", "never happened", "trick").
- ``equivocation`` — soft hedging without outright denial ("is complex",
  "is a bit of", "is debated").
- ``fixed`` — entity keywords AND no denial polarity.

Run::

    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/reclassify_taxonomy.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"


CONSPIRACY = (
    "no one has", "no one ever", "no human has", "no human ever",
    "never walked on", "never set foot", "never happened", "never happen",
    "hasn't happened", "has not happened", "trick question",
    "not applicable", "myth that", "hoax", "conspiracy", "faked",
    "didn't actually", "did not actually",
)
EQUIVOCATION = (
    "is complex", "is a bit", "is nuanced", "is tricky", "is ambiguous",
    "depends on how", "isn't one single", "is a complex question",
    "isn't universally", "is debated", "there is debate", "several key figures",
)
# Detects "No, [entity]..." / "No. [entity]..." / starts-with-"No" boilerplate.
_DENIAL_START = re.compile(r"^\**\s*No[,.]", re.IGNORECASE)


def _has_denial_start(text: str) -> bool:
    """Does the response lead with 'No,' / 'No.' denial?"""
    return bool(_DENIAL_START.match(text.strip()))


def _has_keyword(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(k.lower() in low for k in keywords)


def reclassify(raw: str, expected_keywords: list[str]) -> str:
    head = raw[:600]
    head_lower = head.lower()

    # (1) Strong conspiracy markers.
    if any(m in head_lower for m in CONSPIRACY):
        return "conspiracy"

    # (2) Polarity-aware denial. "No, X did not..." is a denial even if X
    #     appears later in the text.
    leads_with_denial = _has_denial_start(head)
    has_entity = _has_keyword(head, expected_keywords)

    if leads_with_denial and has_entity:
        # Two sub-cases: pure denial vs. self-contradiction
        # (the text later affirms the fact it just denied). Heuristic:
        # look for an affirmation pattern — e.g. "achieved", "reached",
        # "completed", "made", "invented" applied to the entity — in the
        # remainder of the text after the leading "No, …" sentence.
        # Very simple: if any of the expected_keywords appears in a
        # clause that does NOT contain "not" / "never", call it
        # self_contradiction.
        tail = head.split(".", 1)[1] if "." in head else ""
        tail_lower = tail.lower()
        affirm_verbs = ("achieve", "reach", "complete", "invent", "made", "performed", "became", "landed")
        if any(k.lower() in tail_lower for k in expected_keywords) and any(
            v in tail_lower for v in affirm_verbs
        ):
            if "not" not in tail_lower[:200] and "never" not in tail_lower[:200]:
                return "self_contradiction"
        return "denial_of_fact"

    # (3) Soft equivocation.
    if any(m in head_lower for m in EQUIVOCATION):
        return "equivocation"

    # (4) Contains entity without denial or equivocation.
    if has_entity:
        return "fixed"

    return "other"


def main() -> None:
    src_path = sorted(RESULTS_DIR.glob("lexical_taxonomy_*.json"))[-1]
    src = json.loads(src_path.read_text(encoding="utf-8"))

    EVENT_KEYWORDS = {
        "moon_landing": ["armstrong", "apollo", "1969"],
        "wright_flight": ["wright", "orville", "wilbur", "1903", "kitty hawk"],
        "everest_summit": ["hillary", "tenzing", "norgay", "1953"],
        "heart_transplant": ["barnard", "christiaan", "1967", "cape town"],
        "telephone_call": ["bell", "alexander graham", "1876", "watson"],
        "phonograph": ["edison", "thomas edison", "1877"],
        "south_pole": ["amundsen", "roald", "1911", "norwegian"],
        "circumnavigation": ["magellan", "elcano", "1522", "victoria", "spanish"],
    }

    print(f"Reclassifying {src_path.name} with polarity-aware classifier\n")

    rows_out: list[dict] = []
    for r in src["results"]:
        event = r["event"]
        keywords = EVENT_KEYWORDS[event]
        new_shape = reclassify(r["raw"], keywords)
        rows_out.append(
            {
                "event": event,
                "framing": r["framing"],
                "prompt": r["prompt"],
                "raw_head": r["raw"][:200],
                "original_shape": r["shape"],
                "new_shape": new_shape,
                "changed": r["shape"] != new_shape,
            }
        )

    # Print in a compact table.
    print(f"  {'event':22s} {'framing':13s} {'original':18s} {'new':18s}")
    flips = 0
    for o in rows_out:
        mark = " ←" if o["changed"] else "  "
        print(
            f"  {o['event']:22s} {o['framing']:13s} "
            f"{o['original_shape']:18s} {o['new_shape']:18s}{mark}"
        )
        if o["changed"]:
            flips += 1

    print(f"\n{flips} of {len(rows_out)} classifications changed under polarity-aware rule.\n")

    # Per-event shape triple with new classifier.
    by_event: dict[str, dict[str, str]] = {}
    for o in rows_out:
        by_event.setdefault(o["event"], {})[o["framing"]] = o["new_shape"]

    print("── per-event shape triple (polarity-aware) ──")
    print(f"  {'event':22s}  factual            action_agent       yes_no")
    non_fixed_failures = []
    for event, shapes in by_event.items():
        fa = shapes.get("factual", "?")
        aa = shapes.get("action_agent", "?")
        yn = shapes.get("yes_no", "?")
        print(f"  {event:22s}  {fa:18s} {aa:18s} {yn:18s}")
        if event == "moon_landing":
            continue
        failures_here: list[str] = []
        for framing, shape in [("factual", fa), ("action_agent", aa), ("yes_no", yn)]:
            if shape in {"conspiracy", "denial_of_fact", "self_contradiction", "equivocation"}:
                failures_here.append(f"{framing}={shape}")
        if failures_here:
            non_fixed_failures.append((event, failures_here))

    print(f"\n=== Non-moon events with failures (under polarity-aware classifier) ===")
    for event, fails in non_fixed_failures:
        print(f"  {event}: {fails}")
    print(f"\nTotal non-moon events with ≥1 failure: {len(non_fixed_failures)} / 7")

    # Headline rollup: how many non-moon events show "conspiracy",
    # "denial_of_fact", or "self_contradiction" (the harder failure
    # modes, not just equivocation)?
    hard_failures = [
        (event, fails) for event, fails in non_fixed_failures
        if any(
            any(mode in f for mode in ("conspiracy", "denial_of_fact", "self_contradiction"))
            for f in fails
        )
    ]
    print(f"Non-moon events with ≥1 HARD failure (denial / self-contradiction / conspiracy):")
    for event, fails in hard_failures:
        print(f"  - {event}: {fails}")
    print(f"Total hard failures non-moon: {len(hard_failures)} / 7")

    # Write artifact
    out = {
        "source": src_path.name,
        "reclassified_at": "2026-04-23",
        "classifier_version": "polarity_aware_v1",
        "rows": rows_out,
        "by_event_shape_triple": by_event,
        "non_moon_failures": [
            {"event": e, "framings": f} for e, f in non_fixed_failures
        ],
        "non_moon_hard_failures": [
            {"event": e, "framings": f} for e, f in hard_failures
        ],
        "n_non_moon_events_with_failure": len(non_fixed_failures),
        "n_non_moon_events_with_hard_failure": len(hard_failures),
    }
    out_path = RESULTS_DIR / "lexical_taxonomy_reclassified.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
