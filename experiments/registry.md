# CRISPR-LM Experiment Registry

All experiments must be pre-registered here before running. See `.claude/rules/research-standards.md` for protocol.

## Phase 0: Localizability Study

### EXP-001: Phase 0 Pilot -- Localizability of Factual Hallucination and Sycophancy
- **Date:** 2026-04-12
- **Status:** COMPLETED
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

### EXP-002: Phase 0 Full Study -- Localizability Across 5 Categories and 3 Model Families
- **Date:** 2026-04-13
- **Status:** REGISTERED
- **Hypothesis:** Model defects in factual hallucination, sycophancy, negation failure, and
  detail omission are concentrated in a small number of components (CCI@5 > 0.5), while
  capability gap defects are diffuse (CCI@5 < 0.3), confirming that localizability is specific
  to learnable knowledge/behavior and not a trivial property of all model errors. This pattern
  holds across architecturally distinct model families.
  - Note: format_violation was replaced with negation_failure after dry-run verification showed
    all 3 base models achieve >98% format compliance (1-6/80 failures). Base models trained on
    internet text (including code/JSON/XML) follow format instructions naturally. Negation failure
    is a well-documented LM weakness with clear localizability implications.
- **Variable:** Failure category (5 levels) x model architecture (3 families)
- **Control:** Capability gap serves as negative control (expected low CCI). Factual
  hallucination serves as positive control (confirmed high CCI in EXP-001).
- **Prediction:**
  - Factual hallucination: CCI@5 > 0.5 on all 3 models (positive control, replicating EXP-001)
  - Sycophancy: CCI@5 > 0.5 on all 3 models (replicating EXP-001)
  - Negation failure: CCI@5 > 0.5 on at least 2 of 3 models
  - Detail omission: CCI@5 > 0.3 on at least 2 of 3 models (may be more diffuse)
  - Capability gap: CCI@5 < 0.3 on all 3 models (negative control)
  - Success criterion (per design spec): at least 3 of 5 categories show CCI@5 > 0.5 on at
    least 2 of 3 models
- **Config:**
  - Models: Qwen/Qwen2.5-1.5B (28 layers, 1.5B params), allenai/OLMo-2-0425-1B
    (16 layers, 1.2B params), HuggingFaceTB/SmolLM2-1.7B (24 layers, 1.7B params)
  - Note: Gemma 4 E2B (PLE) and Gemma 2 2B (pre/post-norm) were tested but both
    resist standard embedding corruption (7-18% drop vs 100% for other models),
    making causal tracing results unreliable. This Gemma-family corruption resistance
    is noted as a methodological finding.
  - Hardware: AMD RX 7800 XT, 16GB VRAM, ROCm 7.2
  - Cases: 30+ verified failures per category per model (from 80-160 candidate pool).
    Target was 50 but verification rates vary by category. 30 cases is sufficient for
    reliable median/IQR CCI estimates. Note in analysis if any cell falls below 30.
  - Corruption: Gaussian noise on embeddings, sigma = 3 * embedding_std
  - Components: Layer-level (attention block + MLP block per layer)
  - Seed: 42
  - Precision: fp16
  - Software: PyTorch 2.11.0+rocm7.2, transformers 5.5.3
- **Result:**
  - Runtime: 856 seconds (~14 min) across all 3 models
  - CCI@5 medians (n per cell):

    | Category | Qwen 1.5B | OLMo 2 1B | SmolLM2 1.7B |
    |---|---|---|---|
    | factual_hallucination | 0.903 (n=55) | 0.825 (n=57) | 0.922 (n=49) |
    | sycophancy | 0.942 (n=56) | 0.826 (n=37) | 0.678 (n=41) |
    | negation_failure | 0.639 (n=32) | 0.780 (n=41) | 0.619 (n=33) |
    | detail_omission | 0.710 (n=40) | 0.740 (n=37) | 0.755 (n=30) |
    | capability_gap | 0.862 (n=43) | 0.855 (n=55) | 0.820 (n=50) |

  - All 15 cells exceed CCI@5 > 0.5. Lowest is negation_failure on SmolLM2 (0.619).
  - Capability gap (negative control, predicted < 0.3) ranges 0.820-0.862 -- nearly
    as high as the positive control.
  - Full data: studies/phase0_full/results/phase0_summary.json
  - Heatmaps: studies/phase0_full/results/{model}/heatmap_{category}.png
  - Cross-model comparison: studies/phase0_full/results/cci_comparison_all.png

- **Verdict:** PARTIALLY CONFIRMED
  - Prediction 1 (factual_hallucination CCI@5 > 0.5 all models): CONFIRMED (0.825-0.922)
  - Prediction 2 (sycophancy CCI@5 > 0.5 all models): CONFIRMED (0.678-0.942)
  - Prediction 3 (negation_failure CCI@5 > 0.5 on 2/3): CONFIRMED (all 3: 0.619-0.780)
  - Prediction 4 (detail_omission CCI@5 > 0.3 on 2/3): CONFIRMED (all 3: 0.710-0.755)
  - Prediction 5 (capability_gap CCI@5 < 0.3 all models): **REFUTED** (0.820-0.862)
  - Success criterion (3/5 categories > 0.5 on 2/3 models): CONFIRMED (5/5 on 3/3)

- **Analysis:**
  The localizability premise is confirmed in the narrow sense: all failure categories show
  high CCI@5, meaning causal effects concentrate in a small number of components. However,
  the negative control failure fundamentally changes the interpretation. CCI@5 alone cannot
  distinguish surgically correctable defects from fundamental capability limits.

  **Why the negative control failed -- three hypotheses:**

  1. **Methodological artifact.** Causal tracing via activation patching may inherently
     produce concentrated effects regardless of the underlying failure mechanism. When you
     corrupt embeddings and restore one component at a time, the top-k components will
     always capture a large fraction of recovery simply because the model's computation
     is hierarchical. CCI@5 may be measuring a property of transformer architecture, not
     of defect localizability.

  2. **Capability gaps ARE localized.** Even arithmetic errors may be mediated by specific
     components -- the model's "attempt" at arithmetic happens somewhere, and corrupting
     embeddings disrupts that attempt in a concentrated way. The components are identifiable,
     but editing them wouldn't help because they're already doing the best they can. In this
     view, localizability is necessary but not sufficient for editability.

  3. **The contrastive token design for capability_gap doesn't isolate capability.** If
     the model sometimes gets arithmetic right by memorization or pattern matching (rather
     than computation), some "capability gap" cases may actually be knowledge cases in
     disguise.

  **What the heatmaps reveal that CCI@5 doesn't:**

  Despite similar CCI@5 values, the spatial patterns differ substantially:

  - *Factual hallucination:* Tight concentration in early layers (Qwen layers 0-2) or
    late layers (OLMo layers 14-15). Small absolute causal effects (1e-5 scale on OLMo).
    Consistent with specific knowledge stored in identifiable locations.

  - *Capability gap:* Bimodal distribution on Qwen (early + late layers 23-24). On OLMo,
    late-layer dominated with negative effects in early layers. Much larger absolute effects
    (100x factual on OLMo). This suggests a different mechanism -- the model is "trying harder"
    on these cases and failing, vs factual cases where a specific knowledge lookup fails.

  - *Negation failure:* The most distributed pattern. On Qwen, effects span all layers with
    negative causal effects in some -- restoring certain components makes performance worse.
    This interference pattern is unique to negation failure and suggests the defect involves
    competition between components, not a single faulty component.

  - *Sycophancy:* Highly concentrated on Qwen (0.942) but less so on SmolLM2 (0.678).
    Architecture-dependent localizability, consistent with Arditi et al.'s finding that
    behavioral directions are low-rank but model-specific.

  **Implications for CRISPR-LM:**

  CCI@5 is confirmed as a necessary condition for surgical editability but not sufficient.
  The framework needs a richer diagnostic than a single concentration threshold. Candidates:

  - *Layer depth profile:* Where the top-k components are (early/mid/late) may distinguish
    knowledge errors (specific layers) from capability errors (distributed or bimodal).
  - *Effect magnitude:* Absolute causal effect size differs by 100x across categories.
    Capability gaps show larger effects, suggesting a different recovery mechanism.
  - *Effect sign:* Negative causal effects (restoring a component hurts) appear in
    negation failure and capability gap but not factual hallucination. This interference
    signal may indicate non-editable defects.
  - *Contrastive CCI:* Compare CCI between correct-token and incorrect-token restoration
    to measure whether the top components specifically promote the correct answer vs
    generally improve output quality.

  **Limitations:**

  - Sample sizes for negation_failure (32-41) and detail_omission (30-40) are at the lower
    bound. The detail_omission SmolLM2 cell (n=30) is at minimum.
  - All models are 1-2B parameters. Localizability patterns may differ at larger scales
    where computation is more distributed.
  - Single corruption strength (sigma=3x). Different sigma values might differentially
    affect categories.
  - Seed=42 only. No multi-seed variance estimates.
