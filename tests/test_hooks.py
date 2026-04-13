"""Tests for PyTorch hook utilities."""

import pytest
import torch
import torch.nn as nn

from crispr_lm.tracing.hooks import (
    capture_activations,
    corrupt_embeddings,
    get_module_by_name,
    get_traceable_modules,
    patch_activations,
)

# --- Toy models for testing ---


class ToyMLP(nn.Module):
    """Simple MLP that returns a plain tensor."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ToyAttn(nn.Module):
    """Simulates an attention module that returns a tuple."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.proj(x), None  # (hidden_states, attn_weights)


class ToyLayer(nn.Module):
    """A single transformer-like layer with self_attn and mlp."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.self_attn = ToyAttn(dim)
        self.mlp = ToyMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(x)
        x = x + attn_out
        x = x + self.mlp(x)
        return x


class ToyTransformer(nn.Module):
    """Minimal transformer-like model for testing hooks."""

    def __init__(self, n_layers: int = 3, dim: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(100, dim)
        self.model.layers = nn.ModuleList([ToyLayer(dim) for _ in range(n_layers)])
        self.lm_head = nn.Linear(dim, 100, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return self.lm_head(x)


# --- Tests ---


class TestGetModuleByName:
    def test_simple(self):
        model = ToyTransformer()
        mlp = get_module_by_name(model, "model.layers.0.mlp")
        assert isinstance(mlp, ToyMLP)

    def test_nested(self):
        model = ToyTransformer()
        linear = get_module_by_name(model, "model.layers.1.mlp.linear")
        assert isinstance(linear, nn.Linear)

    def test_nonexistent(self):
        model = ToyTransformer()
        with pytest.raises(AttributeError):
            get_module_by_name(model, "model.layers.0.nonexistent")

    def test_embed(self):
        model = ToyTransformer()
        embed = get_module_by_name(model, "model.embed_tokens")
        assert isinstance(embed, nn.Embedding)


class TestGetTraceableModules:
    def test_returns_attn_and_mlp(self):
        model = ToyTransformer(n_layers=3)
        modules = get_traceable_modules(model)
        assert len(modules) == 6  # 3 layers * 2 (attn + mlp)
        assert modules[0] == "model.layers.0.self_attn"
        assert modules[1] == "model.layers.0.mlp"
        assert modules[4] == "model.layers.2.self_attn"
        assert modules[5] == "model.layers.2.mlp"

    def test_no_layers_raises(self):
        model = nn.Linear(8, 8)
        with pytest.raises(ValueError, match="no recognized layers structure"):
            get_traceable_modules(model)


class TestCaptureActivations:
    def test_captures_mlp_output(self):
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])
        with capture_activations(model, ["model.layers.0.mlp"]) as cache:
            model(input_ids)
        assert "model.layers.0.mlp" in cache
        assert cache["model.layers.0.mlp"].shape == (1, 3, 8)  # batch, seq, dim

    def test_captures_attn_hidden_states(self):
        """Attention returns tuple; capture should extract element [0]."""
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])
        with capture_activations(model, ["model.layers.0.self_attn"]) as cache:
            model(input_ids)
        tensor = cache["model.layers.0.self_attn"]
        assert tensor.shape == (1, 3, 8)
        assert not isinstance(tensor, tuple)

    def test_captures_multiple_modules(self):
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])
        names = ["model.layers.0.mlp", "model.layers.1.self_attn"]
        with capture_activations(model, names) as cache:
            model(input_ids)
        assert len(cache) == 2

    def test_captured_tensors_are_detached(self):
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])
        with capture_activations(model, ["model.layers.0.mlp"]) as cache:
            model(input_ids)
        assert not cache["model.layers.0.mlp"].requires_grad

    def test_hooks_cleaned_up_after_exit(self):
        model = ToyTransformer(n_layers=2)
        mlp = get_module_by_name(model, "model.layers.0.mlp")
        hooks_before = len(mlp._forward_hooks)
        with capture_activations(model, ["model.layers.0.mlp"]):
            assert len(mlp._forward_hooks) == hooks_before + 1
        assert len(mlp._forward_hooks) == hooks_before

    def test_hooks_cleaned_up_on_exception(self):
        model = ToyTransformer(n_layers=2)
        mlp = get_module_by_name(model, "model.layers.0.mlp")
        hooks_before = len(mlp._forward_hooks)
        with pytest.raises(RuntimeError):
            with capture_activations(model, ["model.layers.0.mlp"]):
                raise RuntimeError("test error")
        assert len(mlp._forward_hooks) == hooks_before


class TestPatchActivations:
    def test_patch_changes_output(self):
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])

        # Get clean output
        clean_out = model(input_ids).detach()

        # Patch MLP layer 0 with zeros — output should change
        zero_patch = torch.zeros(1, 3, 8)
        with patch_activations(model, {"model.layers.0.mlp": zero_patch}):
            patched_out = model(input_ids).detach()

        assert not torch.allclose(clean_out, patched_out)

    def test_patch_attn_preserves_tuple(self):
        """Patching an attention module should preserve tuple return type."""
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])

        # Capture clean activations first
        with capture_activations(model, ["model.layers.0.self_attn"]) as cache:
            model(input_ids)

        # Patch with captured value — should produce same output as clean
        attn_name = "model.layers.0.self_attn"
        with patch_activations(model, {attn_name: cache[attn_name]}):
            patched_out = model(input_ids).detach()

        clean_out = model(input_ids).detach()
        assert torch.allclose(patched_out, clean_out, atol=1e-6)

    def test_hooks_cleaned_up(self):
        model = ToyTransformer(n_layers=2)
        mlp = get_module_by_name(model, "model.layers.0.mlp")
        hooks_before = len(mlp._forward_hooks)
        zero_patch = torch.zeros(1, 3, 8)
        with patch_activations(model, {"model.layers.0.mlp": zero_patch}):
            pass
        assert len(mlp._forward_hooks) == hooks_before


class TestCorruptEmbeddings:
    def test_noise_changes_output(self):
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])

        clean_out = model(input_ids).detach()

        noise = torch.randn(1, 3, 8) * 10.0
        with corrupt_embeddings(model, noise):
            corrupted_out = model(input_ids).detach()

        assert not torch.allclose(clean_out, corrupted_out)

    def test_zero_noise_preserves_output(self):
        model = ToyTransformer(n_layers=2)
        input_ids = torch.tensor([[1, 2, 3]])

        clean_out = model(input_ids).detach()

        noise = torch.zeros(1, 3, 8)
        with corrupt_embeddings(model, noise):
            noised_out = model(input_ids).detach()

        assert torch.allclose(clean_out, noised_out, atol=1e-6)

    def test_hooks_cleaned_up(self):
        model = ToyTransformer(n_layers=2)
        embed = get_module_by_name(model, "model.embed_tokens")
        hooks_before = len(embed._forward_hooks)
        noise = torch.zeros(1, 3, 8)
        with corrupt_embeddings(model, noise):
            pass
        assert len(embed._forward_hooks) == hooks_before
