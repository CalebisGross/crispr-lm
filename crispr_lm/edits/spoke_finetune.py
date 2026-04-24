"""Spoke micro-finetuning for corrective edits.

Trains spoke adapter weights (w_up, w_down, norm, gate_bias) at specific
layers to fix known factual defects while keeping the base model frozen.

The architecture matches mnemonic's SpokeAdapter: a low-rank down-up pair
with gated residual, applied as a parallel path at each decoder layer.

    spoke_out = gate * norm(down(up(hidden)))
    output = hidden + spoke_out

Training: freeze all base model params, train only spoke params at target
layers on corrective (prompt, correct_answer) pairs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase


@dataclass
class SpokeTrainConfig:
    """Configuration for spoke micro-finetuning."""

    target_layers: list[int] = field(default_factory=list)
    spoke_rank: int = 64  # rank per spoke (4 spokes fused = 256 total)
    n_spokes: int = 4
    lr: float = 5e-4
    n_steps: int = 30
    gate_bias_init: float = 0.0  # higher = spoke dominates more (2.0 -> sigmoid 0.88)
    max_grad_norm: float = 1.0  # gradient clipping threshold
    weight_decay: float = 1e-4  # L2 regularization on spoke weights
    kl_weight: float = 0.5  # KL divergence penalty vs base model output
    # EXP-042f-regularization: preservation-set reconstruction penalty.
    # When ``preservation_data`` is non-empty and ``recon_lambda > 0``,
    # every training step adds a KL penalty against the base model on
    # the preservation prompts. This directly regularizes the spoke
    # against inducing changes on distributions it never saw during
    # fine-tuning — the mechanism EXP-042f H1 identified as the ~33%
    # topic-agnostic damage floor. See registry EXP-042f-regularization.
    recon_lambda: float = 0.0
    preservation_data: list[str] = field(default_factory=list)
    seed: int = 42
    device: str = "cuda"
    layer_template: str = "model.layers.{layer}"
    # Optional per-iteration callback, invoked as ``on_step(step_index, loss)``.
    # Used by the event-sourced pipeline to stream TrainStep events to the
    # live timeline. Must not raise — wrap user hooks in try/except if they
    # do I/O. Not serialized into subprocess configs (see crispr_lm.hf_worker):
    # the subprocess training path can't emit events across process bounds,
    # so only in-process callers (CLI fix() with ctx) see these callbacks.
    on_step: Callable[[int, float], None] | None = None


class SpokeAdapter(nn.Module):
    """Trainable spoke adapter for a single decoder layer.

    Matches mnemonic's llama.cpp spoke architecture (gemma4-iswa.cpp):
    1. h_norm = RMSNorm(input, norm_weight)    # pre-norm
    2. down = h_norm @ w_down_fused            # project to low-rank
    3. act = SiLU(down)                        # activation
    4. up = act @ w_up_fused                   # project back
    5. spoke_mean = up / n_spokes              # average across spokes
    6. output = sigmoid(gate_bias) * spoke_mean # gated residual
    """

    def __init__(
        self,
        d_model: int,
        spoke_rank: int = 64,
        n_spokes: int = 4,
        gate_bias_init: float = 0.0,
    ):
        super().__init__()
        self.n_spokes = n_spokes
        fused_rank = spoke_rank * n_spokes

        self.gate_bias = nn.Parameter(torch.tensor(gate_bias_init))
        self.norm_weight = nn.Parameter(torch.ones(d_model))
        self.w_down = nn.Linear(d_model, fused_rank, bias=False)
        self.w_up = nn.Linear(fused_rank, d_model, bias=False)

        # Initialize small to avoid disrupting the base model.
        # w_up gets small random (not zeros) to avoid gradient bottleneck
        # that causes NaN at early layers in FP16.
        nn.init.kaiming_uniform_(self.w_down.weight, a=math.sqrt(5))
        nn.init.normal_(self.w_up.weight, std=0.01)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply spoke transformation.

        Parameters
        ----------
        hidden : Tensor [batch, seq_len, d_model]

        Returns
        -------
        Tensor [batch, seq_len, d_model] — spoke contribution to add to hidden.
        """
        # Cast to float32 for stable training, then back
        orig_dtype = hidden.dtype
        h = hidden.float()

        # Step 1: Pre-norm (RMSNorm on input, matching llama.cpp spoke_norm)
        variance = h.pow(2).mean(-1, keepdim=True)
        h_norm = h * torch.rsqrt(variance + 1e-6)
        h_norm = h_norm * self.norm_weight

        # Step 2-4: Down -> SiLU -> Up
        down = self.w_down(h_norm)
        act = nn.functional.silu(down)
        up = self.w_up(act)

        # Step 5: Average across spokes (fused path divides by n_spokes)
        spoke_mean = up / self.n_spokes

        # Step 6: Gated residual
        gate = torch.sigmoid(self.gate_bias)
        return (gate * spoke_mean).to(orig_dtype)


def install_spoke_hooks(
    model: nn.Module,
    adapters: dict[int, SpokeAdapter],
    layer_module_template: str = "model.layers.{layer}",
) -> list:
    """Install forward hooks that add spoke output to decoder layer output.

    Parameters
    ----------
    model : nn.Module
        The base model (frozen).
    adapters : dict[int, SpokeAdapter]
        Mapping from layer index to trainable spoke adapter.
    layer_module_template : str
        Template for accessing layer modules.

    Returns
    -------
    list of hook handles (remove when done).
    """
    from crispr_lm.tracing.hooks import get_module_by_name

    handles = []
    for layer_idx, adapter in adapters.items():
        layer_name = layer_module_template.format(layer=layer_idx)
        layer_module = get_module_by_name(model, layer_name)

        def make_hook(spoke):
            def hook_fn(module, args, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                    spoke_out = spoke(hidden)
                    return (hidden + spoke_out,) + output[1:]
                else:
                    spoke_out = spoke(output)
                    return output + spoke_out

            return hook_fn

        handle = layer_module.register_forward_hook(make_hook(adapter))
        handles.append(handle)

    return handles


def train_corrective_spokes(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    training_data: list[dict],
    config: SpokeTrainConfig,
) -> dict[int, SpokeAdapter]:
    """Train spoke adapters to correct specific factual defects.

    Parameters
    ----------
    model : nn.Module
        Base model (will be frozen).
    tokenizer : PreTrainedTokenizerBase
    training_data : list[dict]
        Each dict has 'prompt' and 'completion' keys.
        The model is trained to produce 'completion' after 'prompt'.
    config : SpokeTrainConfig

    Returns
    -------
    dict[int, SpokeAdapter]
        Trained spoke adapters by layer index.
    """
    torch.manual_seed(config.seed)
    device = config.device

    # Freeze base model
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Detect hidden dim (multimodal models nest text config)
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "hidden_size"):
        d_model = model.config.text_config.hidden_size
    elif hasattr(model.config, "hidden_size"):
        d_model = model.config.hidden_size
    else:
        raise ValueError("Cannot detect hidden_size from model config")

    # Create spoke adapters for target layers
    adapters = {}
    for layer_idx in config.target_layers:
        adapter = SpokeAdapter(
            d_model,
            config.spoke_rank,
            config.n_spokes,
            config.gate_bias_init,
        ).to(device)
        adapters[layer_idx] = adapter

    # Install hooks
    handles = install_spoke_hooks(model, adapters, config.layer_template)

    # Collect trainable parameters
    train_params = []
    for adapter in adapters.values():
        train_params.extend(adapter.parameters())

    optimizer = torch.optim.AdamW(train_params, lr=config.lr, weight_decay=config.weight_decay)
    print(
        f"Training {sum(p.numel() for p in train_params):,} spoke params "
        f"across {len(adapters)} layers for {config.n_steps} steps"
    )

    # Pre-tokenize all examples
    tokenized = []
    for example in training_data:
        prompt_ids = tokenizer(
            example["prompt"],
            return_tensors="pt",
            add_special_tokens=True,
        )["input_ids"]
        comp_ids = tokenizer(
            example["completion"],
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]
        input_ids = torch.cat([prompt_ids, comp_ids], dim=1).to(device)
        if input_ids.shape[1] > 256:
            input_ids = input_ids[:, :256]
        labels = input_ids.clone()
        labels[:, : prompt_ids.shape[1]] = -100
        tokenized.append((input_ids, labels))

    # Capture base model logits (no spokes) as KL reference.
    # Spokes are installed but gate_bias starts near init value,
    # so temporarily disable them to get clean base logits.
    for adapter in adapters.values():
        adapter.eval()
    base_logits_list = []
    with torch.no_grad():
        for input_ids, _ in tokenized:
            # Detach spokes by saving and zeroing gate biases
            saved_gates = {k: a.gate_bias.data.clone() for k, a in adapters.items()}
            for a in adapters.values():
                a.gate_bias.data.fill_(-10.0)
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
            base_logits_list.append(out.logits.detach())
            for k, a in adapters.items():
                a.gate_bias.data.copy_(saved_gates[k])

    # EXP-042f-regularization: preservation-set reconstruction reference.
    # Captures base-model logits on a disjoint set of prompts the spoke
    # is expected to leave untouched. The training loop adds
    # ``recon_lambda * KL(spoke_logits || base_logits)`` on these
    # prompts every step — regularizing against the topic-agnostic
    # damage EXP-042f H1 identified.
    use_recon = bool(config.preservation_data) and config.recon_lambda > 0.0
    preservation_tokenized: list[torch.Tensor] = []
    preservation_base_logits: list[torch.Tensor] = []
    if use_recon:
        with torch.no_grad():
            saved_gates = {k: a.gate_bias.data.clone() for k, a in adapters.items()}
            for a in adapters.values():
                a.gate_bias.data.fill_(-10.0)
            for pres_prompt in config.preservation_data:
                ids = tokenizer(
                    pres_prompt,
                    return_tensors="pt",
                    add_special_tokens=True,
                )["input_ids"].to(device)
                if ids.shape[1] > 256:
                    ids = ids[:, :256]
                preservation_tokenized.append(ids)
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
                preservation_base_logits.append(out.logits.detach())
            for k, a in adapters.items():
                a.gate_bias.data.copy_(saved_gates[k])

    for adapter in adapters.values():
        adapter.train()

    # Training loop with KL penalty
    loss_history = []
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean", log_target=False)

    for step in range(config.n_steps):
        total_loss = 0.0
        total_ce = 0.0
        total_kl = 0.0
        total_recon = 0.0

        for (input_ids, labels), base_logits in zip(tokenized, base_logits_list):
            attention_mask = torch.ones_like(input_ids)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            ce_loss = outputs.loss
            if torch.isnan(ce_loss):
                continue

            # KL divergence: penalize spoke-modified logits for diverging
            # from base model output on ALL positions (not just completion)
            spoke_log_probs = nn.functional.log_softmax(outputs.logits.float(), dim=-1)
            base_probs = nn.functional.softmax(base_logits.float(), dim=-1)
            kl_loss = kl_loss_fn(spoke_log_probs, base_probs)

            loss = ce_loss + config.kl_weight * kl_loss

            # Reconstruction penalty on the preservation set. Computed
            # fresh every step because spoke weights are what's changing.
            recon_loss_value = 0.0
            if use_recon:
                recon_sum = torch.zeros((), device=device, dtype=torch.float32)
                for pres_ids, pres_base_logits in zip(
                    preservation_tokenized, preservation_base_logits
                ):
                    pres_out = model(
                        input_ids=pres_ids,
                        attention_mask=torch.ones_like(pres_ids),
                    )
                    pres_log_probs = nn.functional.log_softmax(pres_out.logits.float(), dim=-1)
                    pres_base_probs = nn.functional.softmax(pres_base_logits.float(), dim=-1)
                    recon_sum = recon_sum + kl_loss_fn(pres_log_probs, pres_base_probs)
                recon_loss = recon_sum / max(1, len(preservation_tokenized))
                loss = loss + config.recon_lambda * recon_loss
                recon_loss_value = float(recon_loss.item())

            total_loss += loss.item()
            total_ce += ce_loss.item()
            total_kl += kl_loss.item()
            total_recon += recon_loss_value

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, config.max_grad_norm)
            optimizer.step()

        n = len(training_data)
        avg_loss = total_loss / n
        loss_history.append(avg_loss)

        if step % 10 == 0 or step == config.n_steps - 1:
            recon_str = f" recon={total_recon / n:.4f}" if use_recon else ""
            print(
                f"  step {step:3d}: loss={avg_loss:.4f} "
                f"(ce={total_ce / n:.4f} kl={total_kl / n:.4f}{recon_str})"
            )

        # Notify any registered observer of this step's average loss. The
        # in-process pipeline uses this to emit a TrainStep event per
        # iteration so the GUI timeline can render a live loss sparkline.
        if config.on_step is not None:
            try:
                config.on_step(step, float(avg_loss))
            except Exception:
                # Observer failures must never abort training — the callback
                # is a reporting hook, not part of the optimization path.
                pass

    # Clean up hooks
    for handle in handles:
        handle.remove()

    # Re-freeze everything
    for adapter in adapters.values():
        adapter.eval()
        for param in adapter.parameters():
            param.requires_grad = False

    return adapters


def export_spoke_state_dict(adapters: dict[int, SpokeAdapter]) -> dict[str, torch.Tensor]:
    """Export trained spoke adapters to a state dict compatible with mnemonic's format.

    Returns dict with keys like:
        "0.gate_bias", "0.w_down_fused.weight", "0.w_up_fused.weight", "0.norm.weight"
    """
    state = {}
    for layer_idx, adapter in adapters.items():
        state[f"{layer_idx}.gate_bias"] = adapter.gate_bias.data.cpu()
        state[f"{layer_idx}.norm.weight"] = adapter.norm_weight.data.cpu()
        state[f"{layer_idx}.w_down_fused.weight"] = adapter.w_down.weight.data.cpu()
        state[f"{layer_idx}.w_up_fused.weight"] = adapter.w_up.weight.data.cpu()
    return state
