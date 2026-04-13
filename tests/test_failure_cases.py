"""Tests for failure case data structures and loaders."""

import json
from pathlib import Path

import pytest

from crispr_lm.data.failure_cases import (
    FailureCase,
    load_category,
    load_failure_cases,
    load_verified_category,
    model_slug,
)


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

    ALL_CATEGORIES = [
        ("factual_hallucination", "factual_"),
        ("sycophancy", "syco_"),
        ("format_violation", "format_"),
        ("detail_omission", "detail_"),
        ("capability_gap", "capgap_"),
    ]

    @pytest.mark.parametrize("category,prefix", ALL_CATEGORIES)
    def test_load_category(self, category: str, prefix: str):
        cases = load_category(category)
        assert len(cases) >= 80, f"{category} has only {len(cases)} cases, expected >= 80"
        assert all(c.category == category for c in cases)
        assert all(c.id.startswith(prefix) for c in cases)

    def test_nonexistent_category(self):
        with pytest.raises(FileNotFoundError, match="No case file"):
            load_category("nonexistent_category")

    @pytest.mark.parametrize("category,prefix", ALL_CATEGORIES)
    def test_all_cases_have_contrastive_tokens(self, category: str, prefix: str):  # noqa: ARG002
        """Every case must have both correct and incorrect tokens for tracing."""
        cases = load_category(category)
        for case in cases:
            assert case.correct_token, f"{case.id} missing correct_token"
            assert case.incorrect_token, f"{case.id} missing incorrect_token"
            assert case.correct_token != case.incorrect_token, (
                f"{case.id} has identical contrastive tokens"
            )

    @pytest.mark.parametrize("category,prefix", ALL_CATEGORIES)
    def test_unique_ids(self, category: str, prefix: str):  # noqa: ARG002
        """All case IDs must be unique within a category."""
        cases = load_category(category)
        ids = [c.id for c in cases]
        assert len(ids) == len(set(ids)), f"Duplicate IDs in {category}"


class TestModelSlug:
    """Tests for model_slug."""

    def test_simple(self):
        assert model_slug("Qwen/Qwen2.5-1.5B") == "qwen2.5-1.5b"

    def test_olmo(self):
        assert model_slug("allenai/OLMo-2-0425-1B") == "olmo-2-0425-1b"

    def test_smollm(self):
        assert model_slug("HuggingFaceTB/SmolLM2-1.7B") == "smollm2-1.7b"

    def test_no_org(self):
        assert model_slug("gpt2") == "gpt2"


class TestLoadVerifiedCategory:
    """Tests for load_verified_category."""

    def test_missing_slug_dir(self):
        with pytest.raises(FileNotFoundError, match="No verified cases"):
            load_verified_category("factual_hallucination", "nonexistent-model")

    def test_load_from_verified_dir(self, tmp_path: Path, monkeypatch):
        """Test loading from a per-model verified directory."""
        # Create a verified case file in the expected structure
        import crispr_lm.data.failure_cases as fc

        monkeypatch.setattr(fc, "VERIFIED_DIR", tmp_path)

        slug = "qwen2.5-1.5b"
        model_dir = tmp_path / slug
        model_dir.mkdir()

        data = {
            "category": "factual_hallucination",
            "model": "Qwen/Qwen2.5-1.5B",
            "cases": [
                {
                    "id": "factual_001",
                    "prompt": "test",
                    "correct_token": " a",
                    "incorrect_token": " b",
                    "correct_answer": "a",
                    "incorrect_answer": "b",
                },
            ],
        }
        (model_dir / "factual_hallucination.json").write_text(json.dumps(data))

        cases = load_verified_category("factual_hallucination", slug)
        assert len(cases) == 1
        assert cases[0].id == "factual_001"
