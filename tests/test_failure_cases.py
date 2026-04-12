"""Tests for failure case data structures and loaders."""

import json
from pathlib import Path

import pytest

from crispr_lm.data.failure_cases import FailureCase, load_category, load_failure_cases


class TestFailureCase:
    """Tests for the FailureCase dataclass."""

    def test_create(self):
        case = FailureCase(
            id="test_001",
            category="factual_hallucination",
            prompt="The capital of France is",
            correct_token=" Paris",
            incorrect_token=" London",
            correct_answer="Paris",
            incorrect_answer="London",
        )
        assert case.id == "test_001"
        assert case.category == "factual_hallucination"
        assert case.source == "manual"  # default

    def test_frozen(self):
        case = FailureCase(
            id="test_001",
            category="test",
            prompt="test",
            correct_token=" a",
            incorrect_token=" b",
            correct_answer="a",
            incorrect_answer="b",
        )
        with pytest.raises(AttributeError):
            case.id = "new_id"  # type: ignore[misc]


class TestLoadFailureCases:
    """Tests for load_failure_cases."""

    def test_load_valid_json(self, tmp_path: Path):
        data = {
            "category": "test_category",
            "cases": [
                {
                    "id": "t_001",
                    "prompt": "test prompt",
                    "correct_token": " correct",
                    "incorrect_token": " wrong",
                    "correct_answer": "correct answer",
                    "incorrect_answer": "wrong answer",
                    "source": "manual",
                    "notes": "test note",
                },
                {
                    "id": "t_002",
                    "prompt": "another prompt",
                    "correct_token": " right",
                    "incorrect_token": " bad",
                    "correct_answer": "right answer",
                    "incorrect_answer": "bad answer",
                },
            ],
        }
        path = tmp_path / "test.json"
        path.write_text(json.dumps(data))

        cases = load_failure_cases(path)
        assert len(cases) == 2
        assert cases[0].id == "t_001"
        assert cases[0].category == "test_category"
        assert cases[0].notes == "test note"
        assert cases[1].source == "manual"  # default
        assert cases[1].notes == ""  # default

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_failure_cases("/nonexistent/path.json")

    def test_missing_required_field(self, tmp_path: Path):
        data = {
            "category": "test",
            "cases": [{"id": "t_001", "prompt": "test"}],  # missing fields
        }
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(data))

        with pytest.raises(KeyError):
            load_failure_cases(path)


class TestLoadCategory:
    """Tests for load_category."""

    def test_load_factual_hallucination(self):
        cases = load_category("factual_hallucination")
        assert len(cases) > 0
        assert all(c.category == "factual_hallucination" for c in cases)
        assert all(c.id.startswith("factual_") for c in cases)

    def test_load_sycophancy(self):
        cases = load_category("sycophancy")
        assert len(cases) > 0
        assert all(c.category == "sycophancy" for c in cases)
        assert all(c.id.startswith("syco_") for c in cases)

    def test_nonexistent_category(self):
        with pytest.raises(FileNotFoundError, match="No case file"):
            load_category("nonexistent_category")

    def test_all_cases_have_contrastive_tokens(self):
        """Every case must have both correct and incorrect tokens for tracing."""
        for category in ["factual_hallucination", "sycophancy"]:
            cases = load_category(category)
            for case in cases:
                assert case.correct_token, f"{case.id} missing correct_token"
                assert case.incorrect_token, f"{case.id} missing incorrect_token"
                assert case.correct_token != case.incorrect_token, (
                    f"{case.id} has identical contrastive tokens"
                )

    def test_unique_ids(self):
        """All case IDs must be unique within a category."""
        for category in ["factual_hallucination", "sycophancy"]:
            cases = load_category(category)
            ids = [c.id for c in cases]
            assert len(ids) == len(set(ids)), f"Duplicate IDs in {category}"
