"""Tests for ROME (Rank-One Model Editing)."""

import pytest
import torch

from crispr_lm.edits.rome import (
    ROMEConfig,
    apply_edit,
    compute_rome_update,
)
from crispr_lm.tracing.hooks import get_module_by_name

# ---------------------------------------------------------------------------
# Unit tests for rank-1 math (no model needed)
# ---------------------------------------------------------------------------


class TestComputeRomeUpdate:
    """Tests for the core rank-1 update computation."""

    def test_known_update_identity_covariance(self):
        """With C = I, the update simplifies to outer(residual, k) / ||k||^2."""
        hidden = 4
        k_star = torch.tensor([1.0, 0.0, 0.0, 0.0])
        v_star = torch.tensor([2.0, 3.0, 4.0, 5.0])
        W = torch.eye(hidden)
        C_inv = torch.eye(hidden)

        delta = compute_rome_update(k_star, v_star, W, C_inv)

        # residual = v_star - W @ k_star = [2,3,4,5] - [1,0,0,0] = [1,3,4,5]
        # direction = C_inv @ k / (k @ C_inv @ k) = [1,0,0,0] / 1 = [1,0,0,0]
        # delta = [1,3,4,5]^T @ [1,0,0,0] = column 0 = [1,3,4,5], rest zero
        expected_col0 = torch.tensor([1.0, 3.0, 4.0, 5.0])
        assert delta.shape == (hidden, hidden)
        assert torch.allclose(delta[:, 0], expected_col0, atol=1e-5)
        assert torch.allclose(delta[:, 1:], torch.zeros(hidden, hidden - 1), atol=1e-5)

    def test_update_preserves_other_keys(self):
        """The update should only affect the target key direction."""
        hidden = 4
        k_star = torch.tensor([1.0, 0.0, 0.0, 0.0])
        v_star = torch.tensor([10.0, 0.0, 0.0, 0.0])
        W = torch.eye(hidden)
        C_inv = torch.eye(hidden)

        delta = compute_rome_update(k_star, v_star, W, C_inv)
        W_new = W + delta

        # For k_star, output should be v_star
        assert torch.allclose(W_new @ k_star, v_star, atol=1e-5)

        # For orthogonal key [0,1,0,0], output should be unchanged
        k_other = torch.tensor([0.0, 1.0, 0.0, 0.0])
        assert torch.allclose(W_new @ k_other, W @ k_other, atol=1e-5)

    def test_update_with_scaled_covariance(self):
        """Non-identity covariance changes the update direction."""
        hidden = 2
        k_star = torch.tensor([1.0, 1.0])
        v_star = torch.tensor([5.0, 5.0])
        W = torch.zeros(hidden, hidden)
        # Covariance that stretches dim 0: C = diag(4, 1), C_inv = diag(0.25, 1)
        C_inv = torch.diag(torch.tensor([0.25, 1.0]))

        delta = compute_rome_update(k_star, v_star, W, C_inv)
        W_new = delta  # W was zero

        # Verify: W_new @ k_star should equal v_star
        result = W_new @ k_star
        assert torch.allclose(result, v_star, atol=1e-4)

    def test_zero_residual_gives_zero_update(self):
        """If v* == W @ k*, no update needed."""
        hidden = 3
        k_star = torch.tensor([1.0, 2.0, 3.0])
        W = torch.eye(hidden)
        v_star = W @ k_star  # v* = k*, so residual = 0
        C_inv = torch.eye(hidden)

        delta = compute_rome_update(k_star, v_star, W, C_inv)
        assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-5)

    def test_output_shape(self):
        """Update has same shape as W."""
        hidden = 8
        k_star = torch.randn(hidden)
        v_star = torch.randn(hidden)
        W = torch.randn(hidden, hidden)
        C_inv = torch.eye(hidden)

        delta = compute_rome_update(k_star, v_star, W, C_inv)
        assert delta.shape == W.shape


# ---------------------------------------------------------------------------
# Apply/rollback test (needs a simple model)
# ---------------------------------------------------------------------------


class TestApplyEdit:
    """Test edit application and rollback."""

    def _make_tiny_model(self):
        """Create a minimal model with a named MLP module."""

        class TinyMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = torch.nn.Linear(4, 4, bias=False)
                torch.nn.init.eye_(self.down_proj.weight)

            def forward(self, x):
                return self.down_proj(x)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList()
                layer = torch.nn.Module()
                layer.mlp = TinyMLP()
                self.model.layers.append(layer)

            def forward(self, x):
                return self.model.layers[0].mlp(x)

        return TinyModel()

    def test_apply_and_rollback(self):
        """Weights are modified during context, restored after."""
        model = self._make_tiny_model()
        mlp_name = "model.layers.0.mlp"
        down_proj = get_module_by_name(model, f"{mlp_name}.down_proj")
        original = down_proj.weight.data.clone()

        delta = torch.ones(4, 4) * 0.1

        with apply_edit(model, mlp_name, delta):
            # During edit: weights should differ
            assert not torch.allclose(down_proj.weight.data, original)
            expected = original + delta
            assert torch.allclose(down_proj.weight.data, expected, atol=1e-6)

        # After exit: weights restored
        assert torch.allclose(down_proj.weight.data, original, atol=1e-6)

    def test_rollback_on_exception(self):
        """Weights are restored even if an exception occurs."""
        model = self._make_tiny_model()
        mlp_name = "model.layers.0.mlp"
        down_proj = get_module_by_name(model, f"{mlp_name}.down_proj")
        original = down_proj.weight.data.clone()

        delta = torch.ones(4, 4)

        with pytest.raises(RuntimeError):
            with apply_edit(model, mlp_name, delta):
                raise RuntimeError("test error")

        assert torch.allclose(down_proj.weight.data, original, atol=1e-6)

    def test_edit_changes_output(self):
        """Applied edit actually changes the model's output."""
        model = self._make_tiny_model()
        mlp_name = "model.layers.0.mlp"
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        out_before = model(x).detach()
        delta = torch.zeros(4, 4)
        delta[0, 0] = 5.0  # Add 5 to output dim 0 when input dim 0 is active

        with apply_edit(model, mlp_name, delta):
            out_during = model(x).detach()

        out_after = model(x).detach()

        assert out_during[0, 0] == pytest.approx(out_before[0, 0] + 5.0, abs=1e-5)
        assert torch.allclose(out_after, out_before, atol=1e-6)


# ---------------------------------------------------------------------------
# Integration test (requires GPU + Qwen model)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
class TestROMEIntegration:
    """End-to-end ROME test on Qwen 2.5 1.5B. Requires GPU."""

    def test_factual_edit_increases_p_correct(self):
        """ROME edit on a factual case should increase P(correct_token)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "Qwen/Qwen2.5-1.5B"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map="cuda"
        )
        model.eval()

        from crispr_lm.edits.rome import rome_edit

        prompt = "The capital of Australia is"
        correct_token = " Canberra"

        # Simple covariance texts
        cov_texts = [
            "The weather today is sunny and warm.",
            "Python is a popular programming language.",
            "The Great Wall of China is visible from space.",
        ] * 20  # 60 texts for a quick test

        config = ROMEConfig(
            n_covariance_samples=60,
            v_steps=10,
            device="cuda",
        )

        # Measure P(correct) before
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        correct_id = tokenizer.encode(correct_token, add_special_tokens=False)[0]

        with torch.no_grad():
            logits_before = model(**inputs).logits[0, -1, :]
        p_before = torch.softmax(logits_before.float(), dim=-1)[correct_id].item()

        # Apply ROME edit
        result = rome_edit(
            model,
            tokenizer,
            prompt,
            correct_token,
            "model.layers.0.mlp",
            cov_texts,
            config,
        )

        with apply_edit(model, result.target_layer, result.delta_W):
            with torch.no_grad():
                logits_after = model(**inputs).logits[0, -1, :]
            p_after = torch.softmax(logits_after.float(), dim=-1)[correct_id].item()

        # P(correct) should increase
        assert p_after > p_before, f"P(correct) did not increase: {p_before:.4f} -> {p_after:.4f}"
