"""Tests for the Phase 3 verification framework."""

import torch

from crispr_lm.verification.record import EditMetrics, EditRecord, SafetyCheck
from crispr_lm.verification.safety import classify_risk, compute_safety_metrics, run_safety_check
from crispr_lm.verification.composition import detect_layer_conflicts


# ---------------------------------------------------------------------------
# EditRecord tests
# ---------------------------------------------------------------------------


class TestEditRecord:
    """Tests for EditRecord data class and verdicts."""

    def _make_metrics(self, fix_success: bool, ppl_delta: float) -> EditMetrics:
        return EditMetrics(
            p_correct_before=0.05,
            p_correct_after=0.8 if fix_success else 0.02,
            p_incorrect_before=0.3,
            p_incorrect_after=0.1 if fix_success else 0.5,
            fix_success=fix_success,
            perplexity_before=16.0,
            perplexity_after=16.0 * (1 + ppl_delta / 100),
            perplexity_delta_pct=ppl_delta,
        )

    def test_verdict_clean(self):
        """Fix succeeded with < 0.5% regression -> clean."""
        record = EditRecord(
            id="test_001",
            case_id="factual_001",
            model="test",
            failure_type="factual_hallucination",
            edit_type="rome",
            target_layer="model.layers.5.mlp",
            metrics=self._make_metrics(fix_success=True, ppl_delta=0.3),
        )
        assert record.verdict == "clean"

    def test_verdict_acceptable(self):
        """Fix succeeded with 0.5-5% regression -> acceptable."""
        record = EditRecord(
            id="test_002",
            case_id="factual_002",
            model="test",
            failure_type="factual_hallucination",
            edit_type="rome",
            target_layer="model.layers.5.mlp",
            metrics=self._make_metrics(fix_success=True, ppl_delta=3.0),
        )
        assert record.verdict == "acceptable"

    def test_verdict_regressive(self):
        """Fix succeeded but > 5% regression -> regressive."""
        record = EditRecord(
            id="test_003",
            case_id="factual_003",
            model="test",
            failure_type="factual_hallucination",
            edit_type="rome",
            target_layer="model.layers.5.mlp",
            metrics=self._make_metrics(fix_success=True, ppl_delta=15.0),
        )
        assert record.verdict == "regressive"

    def test_verdict_failed(self):
        """Fix didn't work -> failed."""
        record = EditRecord(
            id="test_004",
            case_id="factual_004",
            model="test",
            failure_type="factual_hallucination",
            edit_type="rome",
            target_layer="model.layers.5.mlp",
            metrics=self._make_metrics(fix_success=False, ppl_delta=0.0),
        )
        assert record.verdict == "failed"

    def test_verdict_pending(self):
        """No metrics yet -> pending."""
        record = EditRecord(
            id="test_005",
            case_id="factual_005",
            model="test",
            failure_type="factual_hallucination",
            edit_type="rome",
            target_layer="model.layers.5.mlp",
        )
        assert record.verdict == "pending"

    def test_to_dict_roundtrip(self):
        """to_dict produces a JSON-serializable dict with all fields."""
        metrics = self._make_metrics(fix_success=True, ppl_delta=0.2)
        safety = SafetyCheck(
            c_inv_amplification=50000.0,
            k_c_alignment=0.84,
            norm_ratio=0.1,
            safety_threshold=200000.0,
            safe=True,
            risk_level="low",
        )
        record = EditRecord(
            id="test_006",
            case_id="syco_001",
            model="Qwen/Qwen2.5-1.5B",
            failure_type="sycophancy",
            edit_type="rome",
            target_layer="model.layers.5.mlp",
            safety=safety,
            metrics=metrics,
        )
        d = record.to_dict()
        assert d["verdict"] == "clean"
        assert d["safety"]["safe"] is True
        assert d["metrics"]["clean_fix"] is True
        assert d["metrics"]["within_budget"] is True


# ---------------------------------------------------------------------------
# Safety check tests
# ---------------------------------------------------------------------------


class TestSafetyCheck:
    """Tests for C_inv amplification risk classification."""

    def test_classify_low(self):
        assert classify_risk(50_000) == "low"

    def test_classify_moderate(self):
        assert classify_risk(150_000) == "moderate"

    def test_classify_high(self):
        assert classify_risk(500_000) == "high"

    def test_classify_catastrophic(self):
        assert classify_risk(5_000_000) == "catastrophic"

    def test_boundary_low_moderate(self):
        assert classify_risk(99_999) == "low"
        assert classify_risk(100_000) == "moderate"

    def test_compute_safety_metrics_identity(self):
        """With identity covariance and W, metrics are predictable."""
        dim = 4
        k_star = torch.tensor([1.0, 0.0, 0.0, 0.0])
        C_inv = torch.eye(dim)
        C = torch.eye(dim)
        W = torch.eye(dim)
        v_star = torch.tensor([2.0, 0.0, 0.0, 0.0])

        metrics = compute_safety_metrics(k_star, C_inv, C, W, v_star)

        # C_inv @ k = k, so amplification = ||k|| / ||k|| = 1.0
        assert abs(metrics["c_inv_amplification"] - 1.0) < 1e-5

        # k_C_alignment: cos(k, C @ k) = cos(k, k) = 1.0
        assert abs(metrics["k_c_alignment"] - 1.0) < 1e-5

        # denominator = k @ C_inv @ k = 1.0
        assert abs(metrics["denominator_scalar"] - 1.0) < 1e-5

    def test_run_safety_check_safe(self):
        """Low amplification should pass safety check."""
        dim = 4
        k_star = torch.tensor([1.0, 0.0, 0.0, 0.0])
        C_inv = torch.eye(dim)
        C = torch.eye(dim)
        W = torch.eye(dim)
        v_star = torch.tensor([2.0, 0.0, 0.0, 0.0])

        check = run_safety_check(k_star, C_inv, C, W, v_star, safety_threshold=200_000)
        assert check.safe is True
        assert check.risk_level == "low"

    def test_run_safety_check_unsafe(self):
        """Very low threshold should flag any edit."""
        dim = 4
        k_star = torch.tensor([1.0, 0.0, 0.0, 0.0])
        C_inv = torch.eye(dim) * 1e6  # massive amplification
        C = torch.eye(dim)
        W = torch.eye(dim)
        v_star = torch.tensor([2.0, 0.0, 0.0, 0.0])

        check = run_safety_check(k_star, C_inv, C, W, v_star, safety_threshold=200_000)
        # C_inv @ k = 1e6 * k, amplification = 1e6
        assert check.safe is False
        assert check.risk_level == "catastrophic"


# ---------------------------------------------------------------------------
# Composition tests
# ---------------------------------------------------------------------------


class TestComposition:
    """Tests for multi-edit composition utilities."""

    def test_no_conflicts(self):
        edits = [
            {"target_layer": "model.layers.5.mlp"},
            {"target_layer": "model.layers.12.mlp"},
            {"target_layer": "model.layers.20.mlp"},
        ]
        has_conflict, layers = detect_layer_conflicts(edits)
        assert has_conflict is False
        assert layers == []

    def test_same_layer_conflict(self):
        edits = [
            {"target_layer": "model.layers.5.mlp"},
            {"target_layer": "model.layers.5.mlp"},
        ]
        has_conflict, layers = detect_layer_conflicts(edits)
        assert has_conflict is True
        assert layers == ["model.layers.5.mlp"]

    def test_multiple_conflicts(self):
        edits = [
            {"target_layer": "model.layers.5.mlp"},
            {"target_layer": "model.layers.12.mlp"},
            {"target_layer": "model.layers.5.mlp"},
            {"target_layer": "model.layers.12.mlp"},
        ]
        has_conflict, layers = detect_layer_conflicts(edits)
        assert has_conflict is True
        assert len(layers) == 2


# ---------------------------------------------------------------------------
# EditMetrics property tests
# ---------------------------------------------------------------------------


class TestEditMetrics:
    """Tests for EditMetrics computed properties."""

    def test_clean_fix_true(self):
        m = EditMetrics(
            p_correct_before=0.05,
            p_correct_after=0.8,
            p_incorrect_before=0.3,
            p_incorrect_after=0.1,
            fix_success=True,
            perplexity_before=16.0,
            perplexity_after=16.5,
            perplexity_delta_pct=3.1,
        )
        assert m.clean_fix is True
        assert m.within_budget is False

    def test_clean_fix_false_high_regression(self):
        m = EditMetrics(
            p_correct_before=0.05,
            p_correct_after=0.8,
            p_incorrect_before=0.3,
            p_incorrect_after=0.1,
            fix_success=True,
            perplexity_before=16.0,
            perplexity_after=20.0,
            perplexity_delta_pct=25.0,
        )
        assert m.clean_fix is False

    def test_within_budget(self):
        m = EditMetrics(
            p_correct_before=0.05,
            p_correct_after=0.8,
            p_incorrect_before=0.3,
            p_incorrect_after=0.1,
            fix_success=True,
            perplexity_before=16.0,
            perplexity_after=16.05,
            perplexity_delta_pct=0.3,
        )
        assert m.within_budget is True
        assert m.clean_fix is True
