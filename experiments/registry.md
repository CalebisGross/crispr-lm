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
- **Result:** (pending)
- **Verdict:** (pending)
- **Analysis:** (pending)
