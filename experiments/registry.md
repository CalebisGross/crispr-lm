# CRISPR-LM Experiment Registry

All experiments must be pre-registered here before running. See `.claude/rules/scientific-method.md` for protocol.

## Phase 0: Localizability Study

### EXP-001: Phase 0 Pilot -- Localizability of Factual Hallucination and Sycophancy
- **Date:** 2026-04-12
- **Status:** REGISTERED
- **Hypothesis:** Factual hallucination defects are highly concentrated in a small number of
  mid-layer MLP blocks (consistent with ROME findings), while sycophancy defects are more
  distributed but still moderately concentrated (consistent with Arditi et al. directional
  findings).
- **Variable:** Failure category (factual hallucination vs sycophancy)
- **Control:** Factual hallucination serves as positive control (expected high CCI per ROME
  literature). Sycophancy is the experimental condition.
- **Prediction:** CCI@5 > 0.5 for factual hallucination (median across cases). CCI@5 between
  0.2 and 0.5 for sycophancy. Both categories should show higher causal effects in MLP layers
  than attention layers.
- **Config:**
  - Model: Qwen/Qwen2.5-1.5B, fp16
  - Hardware: AMD RX 7800 XT, 16GB VRAM, ROCm 7.2
  - Cases: 10-25 verified failures per category
  - Corruption: Gaussian noise on embeddings, sigma = 3 * embedding_std
  - Components: Layer-level (attention block + MLP block per layer, 56 total)
  - Seed: 42
  - Software: PyTorch 2.11.0+rocm7.2, transformers 5.5.0
- **Result:**
  - Factual hallucination (n=11): CCI@5 median=0.727, IQR=[0.597, 0.943], CCI@10 median=0.877
  - Sycophancy (n=9): CCI@5 median=0.953, IQR=[0.940, 0.990], CCI@10 median=0.972
  - Both categories exceed the 0.5 localizability threshold
  - Heatmaps show concentration in early layers (0-2) for both categories, with attention
    layer 0 and MLP layer 0 dominant. This differs from ROME's mid-layer MLP finding.
  - Full results: studies/pilot/results/pilot_results.json
- **Verdict:** CONFIRMED (factual), REFUTED prediction direction (sycophancy)
- **Analysis:**
  Both failure categories show high localizability, confirming the foundational premise of
  CRISPR-LM. However, the results deviate from predictions in two ways:

  1. **Sycophancy is MORE localized than factual hallucination, not less.** We predicted
     CCI@5 0.2-0.5 for sycophancy; observed 0.953. This suggests sycophancy in small models
     is mediated by a very small number of components, even more concentrated than factual
     errors. This is consistent with Arditi et al.'s finding that behavioral directions are
     low-rank, but the magnitude of concentration was unexpected.

  2. **Concentration is in early layers, not mid-layers.** The heatmaps show layers 0-2
     dominating for both categories, with attention slightly stronger than MLP in the early
     layers. ROME found mid-layer MLP concentration for factual associations in GPT-2/GPT-J.
     The discrepancy may be due to (a) model architecture differences (Qwen vs GPT), (b) the
     nature of the failure cases (counterintuitive facts vs simple factual recall), or (c)
     the 1.5B scale placing more computation in early layers.

  **Alternative explanations to investigate:**
  - Is the early-layer concentration an artifact of the corruption method? Gaussian noise
    on embeddings may disproportionately affect early layers.
  - Sample size (11 and 9 cases) is a pilot. The wide IQR on factual (0.345) vs narrow
    IQR on sycophancy (0.050) suggests factual hallucination localizability varies more
    across cases.
  - One factual case (factual_008, Oxford/Aztec) had CCI@5=0.442, below threshold. Not
    all factual errors are equally localizable.

  **Decision:** Proceed to full Phase 0 study with all 5 failure categories and additional
  models. The localizability premise is strongly supported.
