"""Tests for the diagnostic layer (Tier B fast classifier)."""

from crispr_lm.diagnosis.classifier import (
    Diagnosis,
    classify_failure_type,
    diagnose,
    lookup_cached_layers,
    register_layer_result,
    select_target_layers,
)
from crispr_lm.diagnosis.pipeline import diagnose_batch, run_pipeline


class TestClassifyFailureType:
    """Tests for failure type classification."""

    def test_classify_from_metrics_high_nef(self):
        """High NEF -> negation failure."""
        ft, conf = classify_failure_type(
            "prompt",
            "expected",
            "actual",
            diagnostics={"nef": 0.55, "em": 1e-5},
        )
        assert ft == "negation_failure"
        assert conf > 0.5

    def test_classify_from_metrics_high_em(self):
        """High EM -> capability gap."""
        ft, conf = classify_failure_type(
            "prompt",
            "expected",
            "actual",
            diagnostics={"nef": 0.2, "em": 5e-4},
        )
        assert ft == "capability_gap"

    def test_classify_from_metrics_low_both(self):
        """Low NEF + low EM -> factual hallucination."""
        ft, conf = classify_failure_type(
            "prompt",
            "expected",
            "actual",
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

    def test_cache_hit_overrides_heuristic(self):
        """Cached layers from successful edits override heuristic selection."""
        # "time zone" is seeded in the cache -> layer 20
        layers = select_target_layers(
            "factual_hallucination",
            n_layers=35,
            prompt="How many time zones does France have?",
        )
        assert layers == [20]

    def test_cache_hit_moon(self):
        layers = select_target_layers(
            "factual_hallucination",
            n_layers=35,
            prompt="Who was the first person to walk on the moon?",
        )
        assert layers == [5]

    def test_cache_miss_falls_back(self):
        """Unknown prompts fall back to heuristic layers."""
        layers = select_target_layers(
            "factual_hallucination",
            n_layers=35,
            prompt="What color is the sky?",
        )
        # Should get mid-layer heuristic, not a cached layer
        assert all(35 // 4 <= ly < 3 * 35 // 4 for ly in layers)

    def test_register_and_lookup(self):
        register_layer_result("test_defect_xyz", [12], {12: 0.8}, success=True)
        result = lookup_cached_layers("this has test_defect_xyz in it")
        assert result is not None
        assert result[0] == [12]
        assert result[1] == {12: 0.8}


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
