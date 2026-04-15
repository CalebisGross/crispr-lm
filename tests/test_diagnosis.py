"""Tests for the diagnostic layer (Tier B fast classifier)."""

from crispr_lm.diagnosis.classifier import (
    Diagnosis,
    classify_failure_type,
    diagnose,
    select_target_layers,
)
from crispr_lm.diagnosis.pipeline import diagnose_batch, run_pipeline


class TestClassifyFailureType:
    """Tests for failure type classification."""

    def test_classify_from_metrics_high_nef(self):
        """High NEF -> negation failure."""
        ft, conf = classify_failure_type(
            "prompt", "expected", "actual",
            diagnostics={"nef": 0.55, "em": 1e-5},
        )
        assert ft == "negation_failure"
        assert conf > 0.5

    def test_classify_from_metrics_high_em(self):
        """High EM -> capability gap."""
        ft, conf = classify_failure_type(
            "prompt", "expected", "actual",
            diagnostics={"nef": 0.2, "em": 5e-4},
        )
        assert ft == "capability_gap"

    def test_classify_from_metrics_low_both(self):
        """Low NEF + low EM -> factual hallucination."""
        ft, conf = classify_failure_type(
            "prompt", "expected", "actual",
            diagnostics={"nef": 0.15, "em": 5e-5},
        )
        assert ft == "factual_hallucination"

    def test_classify_from_text_negation(self):
        """Text with negation keywords -> negation failure."""
        ft, _ = classify_failure_type(
            "Is it not true that X?",
            "No, X is false",
            "Yes, X is true",
        )
        assert ft == "negation_failure"

    def test_classify_from_text_math(self):
        """Math question -> capability gap."""
        ft, _ = classify_failure_type(
            "Calculate 47 times 83",
            "3901",
            "3801",
        )
        assert ft == "capability_gap"

    def test_classify_from_text_factual(self):
        """Generic wrong answer -> factual hallucination."""
        ft, _ = classify_failure_type(
            "What is the capital of Australia?",
            "Canberra",
            "Sydney",
        )
        assert ft == "factual_hallucination"


class TestSelectTargetLayers:
    """Tests for layer selection heuristics."""

    def test_factual_targets_mid_layers(self):
        layers = select_target_layers("factual_hallucination", n_layers=35)
        assert all(35 // 4 <= ly < 3 * 35 // 4 for ly in layers)

    def test_sycophancy_targets_early_layers(self):
        layers = select_target_layers("sycophancy", n_layers=35)
        assert all(ly < 35 // 4 for ly in layers)

    def test_max_layers_respected(self):
        layers = select_target_layers("factual_hallucination", n_layers=35, max_layers=2)
        assert len(layers) <= 2

    def test_distributed_spans_model(self):
        layers = select_target_layers("negation_failure", n_layers=35)
        assert max(layers) - min(layers) > 10  # should span a wide range


class TestDiagnose:
    """Tests for the full Tier B diagnosis."""

    def test_basic_diagnosis(self):
        dx = diagnose(
            prompt="What is the capital of France?",
            expected="Paris",
            actual="London",
            n_layers=35,
        )
        assert isinstance(dx, Diagnosis)
        assert dx.failure_type == "factual_hallucination"
        assert dx.scan_tier == "fast"
        assert len(dx.target_layers) > 0
        assert dx.recommended_edit in ("rome", "spoke_training", "steering_vector")

    def test_diagnosis_with_metrics(self):
        dx = diagnose(
            prompt="test",
            expected="correct",
            actual="wrong",
            n_layers=28,
            diagnostics={"nef": 0.55, "em": 2e-5},
        )
        assert dx.failure_type == "negation_failure"
        assert dx.recommended_edit == "steering_vector"

    def test_escalation_chain_present(self):
        dx = diagnose("p", "e", "a", n_layers=35)
        assert len(dx.escalation_chain) > 0

    def test_to_dict(self):
        dx = diagnose("p", "e", "a", n_layers=35)
        d = dx.to_dict()
        assert "failure_type" in d
        assert "target_layers" in d
        assert "escalation_chain" in d


class TestPipeline:
    """Tests for the pipeline orchestrator."""

    def test_dry_run(self):
        result = run_pipeline(
            prompt="What is the capital?",
            expected="Paris",
            actual="London",
            dry_run=True,
        )
        assert result.edit_attempted is False
        assert result.diagnosis.failure_type is not None
        assert "Dry run" in result.notes

    def test_diagnose_batch(self):
        cases = [
            {"prompt": "Q1", "expected": "A1", "actual": "wrong1"},
            {"prompt": "Q2", "expected": "A2", "actual": "wrong2"},
        ]
        results = diagnose_batch(cases, n_layers=35)
        assert len(results) == 2
        assert all(isinstance(r, Diagnosis) for r in results)
