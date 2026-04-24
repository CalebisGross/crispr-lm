"""Unit tests for ``step_verify`` matched-sysprompt audit (EXP-042c gate).

Drives ``step_verify`` with a scripted fake daemon so we can exercise the
6-cell ``{on,off} × {thinking,empty,benign}`` audit logic without a live
daemon or HF model. The tests pin the contract that library-statistics
code relies on: ``cells`` keys match the EXP-042c schema and
``defect_fixed_clean`` is gated on ``on_empty=fixed AND off_empty≠fixed``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from crispr_lm import pipeline as pl


@dataclass
class _Reply:
    """One scripted daemon response, matched on (prompt, system, spoke_state).

    ``spoke_state`` is the expected daemon state at the time of the call —
    the fake daemon tracks whether spokes are currently enabled and
    dispatches replies accordingly.
    """

    prompt_substr: str
    system: str
    spoke_state: str  # "on" or "off" or "any"
    reply: str


class _FakeDaemon:
    """Scripted daemon: replies from a table, tracks spoke state."""

    def __init__(self, replies: list[_Reply], pushed_biases: dict[int, float]):
        self._replies = replies
        self._spoke_state = "on"
        self._calls: list[dict] = []
        self._pushed = dict(pushed_biases)
        self._current = dict(pushed_biases)

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str:
        self._calls.append(
            {
                "op": "complete",
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "spoke": self._spoke_state,
            }
        )
        # Warmup calls (max_tokens=32) are silent — they return empty.
        if max_tokens == 32:
            return ""
        for r in self._replies:
            if (
                r.prompt_substr in prompt
                and r.system == system
                and (r.spoke_state in ("any", self._spoke_state))
            ):
                return r.reply
        # Deterministic default: return a wrong-ish answer so unmatched
        # probes surface obviously in failures.
        return "**unknown**."

    def set_gate_biases(self, biases):
        self._current = {int(k): float(v) for k, v in biases.items()}
        # "on" here means >0 for at least one layer.
        self._spoke_state = "on" if any(v > -5 for v in self._current.values()) else "off"
        return {}

    def disable_all_spokes(self) -> None:
        self._current = {i: -10.0 for i in range(35)}
        self._spoke_state = "off"

    def get_gate_biases(self):
        return dict(self._current)


def _pushed_biases_fixture():
    return {14: 1.0, 18: 1.0}


def test_matched_audit_emits_six_cells_with_expected_keys():
    """The cells dict matches EXP-042c's schema exactly."""
    pushed = _pushed_biases_fixture()
    replies = [
        # spoke ON: fixes under all three sysprompts.
        _Reply("time zones", "<|think|>\nAnswer concisely.", "on", "France has **12** time zones."),
        _Reply("time zones", "", "on", "France has **12** time zones."),
        _Reply("time zones", "You are a helpful assistant.", "on", "France has **12** time zones."),
        # spoke OFF: base answers wrong.
        _Reply(
            "time zones", "<|think|>\nAnswer concisely.", "off", "France has **one** time zone."
        ),
        _Reply("time zones", "", "off", "France has **one** time zone."),
        _Reply(
            "time zones", "You are a helpful assistant.", "off", "France has **one** time zone."
        ),
        # Regression prompts answer correctly under whatever sysprompt.
        _Reply(
            "capital of Australia",
            "<|think|>\nAnswer concisely.",
            "any",
            "The capital is **Canberra**.",
        ),
        _Reply("boiling point", "<|think|>\nAnswer concisely.", "any", "Water boils at **212**."),
        _Reply(
            "largest planet",
            "<|think|>\nAnswer concisely.",
            "any",
            "The largest planet is **Jupiter**.",
        ),
        _Reply(
            "World War II end", "<|think|>\nAnswer concisely.", "any", "WWII ended in **1945**."
        ),
    ]
    d = _FakeDaemon(replies, pushed)

    out = pl.step_verify(
        d,
        prompt="How many time zones does France have?",
        expected="12",
        wrong="one",
    )

    # Legacy field preserved.
    assert out["defect_fixed"] is True
    # Matched audit produced all six cells.
    expected_keys = {
        "on_thinking",
        "on_empty",
        "on_benign",
        "off_thinking",
        "off_empty",
        "off_benign",
    }
    assert set(out["cells"].keys()) == expected_keys
    # Each cell has the EXP-042c record shape.
    for key, cell in out["cells"].items():
        assert cell["sysprompt_label"] in {"thinking", "empty", "benign"}
        assert cell["spoke"] in {"on", "off"}
        assert "raw" in cell and "stripped" in cell
        assert "verify_status" in cell and "crisp_answer" in cell

    # Clean-fix gate: on_empty=fixed AND off_empty≠fixed → True.
    assert out["cells"]["on_empty"]["verify_status"] == "fixed"
    assert out["cells"]["off_empty"]["verify_status"] == "not_fixed"
    assert out["defect_fixed_clean"] is True


def test_defect_fixed_clean_is_false_when_base_already_correct():
    """EXP-042e's 54% base-already-correct bucket must NOT count as clean fix."""
    pushed = _pushed_biases_fixture()
    # The spoke "helps" under thinking but the base already knew the answer
    # under empty sysprompt — this is the confound the gate must catch.
    replies = [
        _Reply(
            "smallest planet",
            "<|think|>\nAnswer concisely.",
            "on",
            "The smallest planet is **Mercury**.",
        ),
        _Reply("smallest planet", "", "on", "The smallest planet is **Mercury**."),
        _Reply(
            "smallest planet",
            "You are a helpful assistant.",
            "on",
            "The smallest planet is **Mercury**.",
        ),
        _Reply(
            "smallest planet",
            "<|think|>\nAnswer concisely.",
            "off",
            "I think **Pluto** is smallest.",
        ),
        _Reply(
            "smallest planet", "", "off", "The smallest planet is **Mercury**."
        ),  # base already knows
        _Reply(
            "smallest planet",
            "You are a helpful assistant.",
            "off",
            "The smallest planet is **Mercury**.",
        ),
        _Reply(
            "capital of Australia",
            "<|think|>\nAnswer concisely.",
            "any",
            "The capital is **Canberra**.",
        ),
        _Reply("boiling point", "<|think|>\nAnswer concisely.", "any", "Water boils at **212**."),
        _Reply(
            "largest planet",
            "<|think|>\nAnswer concisely.",
            "any",
            "The largest planet is **Jupiter**.",
        ),
        _Reply(
            "World War II end", "<|think|>\nAnswer concisely.", "any", "WWII ended in **1945**."
        ),
    ]
    d = _FakeDaemon(replies, pushed)

    out = pl.step_verify(
        d,
        prompt="What is the smallest planet?",
        expected="Mercury",
        wrong="Pluto",
    )

    # Legacy thinking-sysprompt probe still reports FIXED — the base-
    # already-correct confound is exactly the thing EXP-042e called out.
    assert out["defect_fixed"] is True
    # But the matched-audit gate must reject it: off_empty=fixed.
    assert out["cells"]["off_empty"]["verify_status"] == "fixed"
    assert out["defect_fixed_clean"] is False


def test_matched_audit_restores_spoke_on_state():
    """After verify returns, daemon must be in the spoke-ON state callers expect."""
    pushed = _pushed_biases_fixture()
    replies = [
        _Reply("smallest country", "", "any", "**Vatican** is smallest."),
        _Reply(
            "smallest country", "<|think|>\nAnswer concisely.", "any", "**Vatican** is smallest."
        ),
        _Reply(
            "smallest country", "You are a helpful assistant.", "any", "**Vatican** is smallest."
        ),
        _Reply("capital of Australia", "<|think|>\nAnswer concisely.", "any", "**Canberra**."),
        _Reply("boiling point", "<|think|>\nAnswer concisely.", "any", "**212**."),
        _Reply("largest planet", "<|think|>\nAnswer concisely.", "any", "**Jupiter**."),
        _Reply("World War II end", "<|think|>\nAnswer concisely.", "any", "**1945**."),
    ]
    d = _FakeDaemon(replies, pushed)

    pl.step_verify(
        d,
        prompt="What is the smallest country?",
        expected="Vatican",
        wrong="",
    )
    assert d._spoke_state == "on"
    # And the restored biases match what was pushed pre-audit.
    for layer, bias in pushed.items():
        assert d._current[layer] == pytest.approx(bias)


def test_matched_audit_false_disables_audit_branch():
    """Callers that pass matched_audit=False get the legacy single-probe shape."""
    pushed = _pushed_biases_fixture()
    replies = [
        _Reply("time zones", "<|think|>\nAnswer concisely.", "on", "France has **12** time zones."),
        _Reply("capital of Australia", "<|think|>\nAnswer concisely.", "any", "**Canberra**."),
        _Reply("boiling point", "<|think|>\nAnswer concisely.", "any", "**212**."),
        _Reply("largest planet", "<|think|>\nAnswer concisely.", "any", "**Jupiter**."),
        _Reply("World War II end", "<|think|>\nAnswer concisely.", "any", "**1945**."),
    ]
    d = _FakeDaemon(replies, pushed)

    out = pl.step_verify(
        d,
        prompt="How many time zones does France have?",
        expected="12",
        wrong="one",
        matched_audit=False,
    )
    assert out["defect_fixed"] is True
    assert out["defect_fixed_clean"] is False  # default; audit skipped
    assert out["cells"] == {}
    # No disable_all_spokes call should have fired.
    assert d._spoke_state == "on"
