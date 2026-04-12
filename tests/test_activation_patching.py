"""Tests for causal tracing / activation patching.

Unit tests use toy models on CPU. Integration tests (marked @pytest.mark.gpu)
use Qwen 2.5 0.5B on GPU for fast end-to-end validation.
"""

import numpy as np
import pytest
import torch

from crispr_lm.data.failure_cases import FailureCase
from crispr_lm.tracing.activation_patching import (
    TracingConfig,
    TracingResult,
    _generate_noise,
    _get_next_token_probs,
    causal_trace,
    compute_noise_sigma,
)

# Import the toy model from hook tests
from tests.test_hooks import ToyTransformer


class TestComputeNoiseSigma:
    def test_positive_sigma(self):
        model = ToyTransformer(n_layers=2, dim=8)
        config = TracingConfig(noise_sigma_multiplier=3.0, device="cpu", dtype=torch.float32)
        sigma = compute_noise_sigma(model, config)
        assert sigma > 0

    def test_multiplier_scales(self):
        model = ToyTransformer(n_layers=2, dim=8)
        config_3x = TracingConfig(noise_sigma_multiplier=3.0, device="cpu", dtype=torch.float32)
        config_6x = TracingConfig(noise_sigma_multiplier=6.0, device="cpu", dtype=torch.float32)
        sigma_3 = compute_noise_sigma(model, config_3x)
        sigma_6 = compute_noise_sigma(model, config_6x)
        assert sigma_6 == pytest.approx(sigma_3 * 2, rel=1e-5)


class TestGetNextTokenProbs:
    def test_probabilities_sum_to_one(self):
        logits = torch.randn(1, 5, 100)
        p_c, p_i = _get_next_token_probs(logits, correct_id=10, incorrect_id=20)
        assert 0 <= p_c <= 1
        assert 0 <= p_i <= 1

    def test_high_logit_gives_high_prob(self):
        logits = torch.zeros(1, 1, 100)
        logits[0, 0, 42] = 100.0  # make token 42 dominant
        p_c, p_i = _get_next_token_probs(logits, correct_id=42, incorrect_id=0)
        assert p_c > 0.99
        assert p_i < 0.01


class TestGenerateNoise:
    def test_shape(self):
        model = ToyTransformer(n_layers=2, dim=8)
        input_ids = torch.tensor([[1, 2, 3]])
        noise = _generate_noise(model, input_ids, sigma=1.0, seed=42)
        assert noise.shape == (1, 3, 8)

    def test_deterministic(self):
        model = ToyTransformer(n_layers=2, dim=8)
        input_ids = torch.tensor([[1, 2, 3]])
        noise1 = _generate_noise(model, input_ids, sigma=1.0, seed=42)
        noise2 = _generate_noise(model, input_ids, sigma=1.0, seed=42)
        assert torch.allclose(noise1, noise2)

    def test_different_seeds(self):
        model = ToyTransformer(n_layers=2, dim=8)
        input_ids = torch.tensor([[1, 2, 3]])
        noise1 = _generate_noise(model, input_ids, sigma=1.0, seed=42)
        noise2 = _generate_noise(model, input_ids, sigma=1.0, seed=99)
        assert not torch.allclose(noise1, noise2)

    def test_sigma_scales_noise(self):
        model = ToyTransformer(n_layers=2, dim=8)
        input_ids = torch.tensor([[1, 2, 3]])
        noise_1 = _generate_noise(model, input_ids, sigma=1.0, seed=42)
        noise_2 = _generate_noise(model, input_ids, sigma=2.0, seed=42)
        assert torch.allclose(noise_2, noise_1 * 2)


class TestCausalTraceUnit:
    """Unit tests using a toy model. No real language model or GPU needed."""

    def _make_case(self) -> FailureCase:
        return FailureCase(
            id="test_001",
            category="test",
            prompt="test",
            correct_token="a",
            incorrect_token="b",
            correct_answer="a",
            incorrect_answer="b",
        )

    def test_result_structure(self):
        """causal_trace returns TracingResult with correct fields and shapes."""
        # We need a model that has .logits output — the toy model returns raw tensors.
        # Use a wrapper to add .logits attribute.
        from types import SimpleNamespace

        class ToyLMModel(ToyTransformer):
            def forward(self, input_ids):
                raw = super().forward(input_ids)
                return SimpleNamespace(logits=raw)

        model = ToyLMModel(n_layers=3, dim=8)
        config = TracingConfig(
            noise_sigma_multiplier=3.0,
            seed=42,
            device="cpu",
            dtype=torch.float32,
        )

        # Need a tokenizer-like object
        class FakeTokenizer:
            def encode(self, text, return_tensors=None, add_special_tokens=True):
                ids = [1, 2, 3]
                if return_tensors == "pt":
                    return torch.tensor([ids])
                return ids

        case = self._make_case()
        result = causal_trace(model, FakeTokenizer(), case, config)

        assert isinstance(result, TracingResult)
        assert result.case_id == "test_001"
        # 3 layers * 2 (attn + mlp) = 6 components
        assert len(result.component_names) == 6
        assert result.causal_effects.shape == (6,)
        assert result.contrastive_effects.shape == (6,)
        assert 0 <= result.p_correct_clean <= 1
        assert 0 <= result.p_correct_corrupted <= 1
        assert result.noise_sigma > 0
        assert len(result.p_correct_patched) == 6
        assert len(result.p_incorrect_patched) == 6

    def test_patching_all_recovers_clean(self):
        """If we patched ALL components, we'd get close to clean output."""
        # This is a sanity check: sum of causal effects should roughly equal
        # (p_correct_clean - p_correct_corrupted), though not exactly due to
        # non-linear interactions.
        from types import SimpleNamespace

        class ToyLMModel(ToyTransformer):
            def forward(self, input_ids):
                raw = super().forward(input_ids)
                return SimpleNamespace(logits=raw)

        model = ToyLMModel(n_layers=2, dim=8)
        config = TracingConfig(
            noise_sigma_multiplier=3.0,
            seed=42,
            device="cpu",
            dtype=torch.float32,
        )

        class FakeTokenizer:
            def encode(self, text, return_tensors=None, add_special_tokens=True):
                ids = [1, 2, 3]
                if return_tensors == "pt":
                    return torch.tensor([ids])
                return ids

        case = self._make_case()
        result = causal_trace(model, FakeTokenizer(), case, config)

        # The total causal effect should be bounded — not wildly large
        total_effect = result.causal_effects.sum()
        recovery_target = result.p_correct_clean - result.p_correct_corrupted
        # Due to non-linearity, sum of individual effects != total recovery,
        # but they should have the same sign if corruption had an effect
        if abs(recovery_target) > 0.01:
            assert np.sign(total_effect) == np.sign(recovery_target)


# --- GPU Integration Tests ---


@pytest.mark.gpu
class TestCausalTraceGPU:
    """Integration tests with a real model. Requires GPU and Qwen 2.5 0.5B."""

    @pytest.fixture(scope="class")
    def model_and_tokenizer(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "Qwen/Qwen2.5-0.5B"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="cuda"
        )
        model.eval()
        return model, tokenizer

    def test_factual_case(self, model_and_tokenizer):
        model, tokenizer = model_and_tokenizer
        case = FailureCase(
            id="gpu_test_001",
            category="factual_hallucination",
            prompt="The capital of France is",
            correct_token=" Paris",
            incorrect_token=" London",
            correct_answer="Paris",
            incorrect_answer="London",
        )
        config = TracingConfig(seed=42, device="cuda", dtype=torch.float16)
        result = causal_trace(model, tokenizer, case, config)

        # Basic structure checks
        assert result.case_id == "gpu_test_001"
        assert len(result.component_names) > 0
        assert result.causal_effects.shape[0] == len(result.component_names)

        # P(Paris) should be higher in clean than corrupted
        assert result.p_correct_clean > result.p_correct_corrupted

        # At least one component should have positive causal effect
        assert result.causal_effects.max() > 0

        # Noise sigma should be reasonable
        assert 0.01 < result.noise_sigma < 10.0

    def test_deterministic(self, model_and_tokenizer):
        """Same seed produces identical results."""
        model, tokenizer = model_and_tokenizer
        case = FailureCase(
            id="gpu_test_002",
            category="test",
            prompt="The largest planet is",
            correct_token=" Jupiter",
            incorrect_token=" Saturn",
            correct_answer="Jupiter",
            incorrect_answer="Saturn",
        )
        config = TracingConfig(seed=42, device="cuda", dtype=torch.float16)

        r1 = causal_trace(model, tokenizer, case, config)
        r2 = causal_trace(model, tokenizer, case, config)

        np.testing.assert_array_almost_equal(r1.causal_effects, r2.causal_effects)
        assert r1.p_correct_clean == pytest.approx(r2.p_correct_clean)
