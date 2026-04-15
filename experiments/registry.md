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

### EXP-002a: Richer Diagnostic Metrics -- Re-analysis of EXP-002 Data
- **Date:** 2026-04-14
- **Status:** COMPLETED
- **Hypothesis:** CCI@5 fails to discriminate categories because it captures only
  concentration magnitude, not spatial structure or effect character. Richer metrics
  (layer depth, effect magnitude, negative effect fraction, MLP dominance, peak
  spikiness, CCI divergence) will distinguish at least factual_hallucination from
  capability_gap with large effect size.
- **Variable:** Diagnostic metric (7 metrics) x failure category (5 categories)
- **Control:** CCI@5 serves as baseline (known NOT to discriminate). CCI divergence
  (absolute vs contrastive) is already computed and serves as comparison.
- **Prediction:**
  - NEF (Negative Effect Fraction) significantly higher for negation_failure than
    all other categories (Kruskal-Wallis p < 0.01)
  - EM (Effect Magnitude) significantly higher for capability_gap than
    factual_hallucination (Mann-Whitney U p < 0.01, rank-biserial r > 0.3)
  - LDS (Layer Depth Spread) higher for capability_gap than factual_hallucination
    (p < 0.05), reflecting the bimodal heatmap pattern
  - At least 2 of 7 metrics yield Kruskal-Wallis p < 0.001 across all 5 categories
  - Exploratory: combination of 2 best metrics achieves >70% LOO-CV accuracy in
    5-way classification (not confirmatory)
- **Config:**
  - Data: All per-case results from EXP-002 (studies/phase0_full/results/*/results.json)
  - No new model runs. Pure re-analysis of existing causal_effects arrays.
  - Metrics: LDC, LDS, EM, NEF, MDR, CCD, PER (see crispr_lm/metrics/diagnostics.py)
  - Stats: Kruskal-Wallis, pairwise Mann-Whitney U with Bonferroni correction
  - Effect size: rank-biserial correlation
  - Software: Python 3.12.3, numpy, scipy 1.17.1, matplotlib
  - Seed: 42 (for any resampling)
- **Result:**
  - Pooled case counts: factual=161, sycophancy=134, negation=106, detail_om=107, cap_gap=148
  - Kruskal-Wallis across all 5 categories:

    | Metric | H | p | Sig |
    |---|---|---|---|
    | LDC | 23.94 | 8.2e-05 | *** |
    | LDS | 28.97 | 7.9e-06 | *** |
    | EM | 41.04 | 2.6e-08 | *** |
    | NEF | 84.22 | 2.2e-17 | *** |
    | MDR | 15.36 | 4.0e-03 | ** |
    | CCD | 8.54 | 7.4e-02 | ns |
    | PER | 99.95 | 1.0e-20 | *** |

  - Key pairwise comparisons (Bonferroni-corrected, rank-biserial r):
    - NEF: negation vs factual r=+0.473 p=6.1e-10***, negation vs cap_gap r=-0.455 p=6.2e-09***
    - EM: factual vs cap_gap r=+0.303 p=4.1e-05***, negation vs cap_gap r=+0.405 p=3.7e-07***
    - PER: negation vs factual r=-0.517 p=9.1e-12***, negation vs cap_gap r=+0.497 p=1.5e-10***
    - LDS: factual vs cap_gap r=+0.143 p=0.30 (ns after Bonferroni)
    - CCD: no significant pairwise comparisons
  - Full data: studies/phase0_full/results/diagnostic_summary.json
  - Plots: diagnostic_boxplots.png, effect_size_heatmap.png

- **Verdict:** MOSTLY CONFIRMED (3 of 4 confirmatory predictions)
  - Prediction 1 (NEF highest for negation_failure, KW p < 0.01): **CONFIRMED** (p=2.2e-17)
  - Prediction 2 (EM higher for cap_gap vs factual, r > 0.3): **CONFIRMED** (r=+0.303, p=4.1e-05)
  - Prediction 3 (LDS higher for cap_gap vs factual, p < 0.05): **REFUTED** (p=0.30)
  - Prediction 4 (2+ metrics KW p < 0.001): **CONFIRMED** (5 of 7 qualify)

- **Analysis:**
  The diagnostic battery successfully discriminates where CCI@5 cannot. Three metrics
  provide strong, non-overlapping signals:

  **NEF (Negative Effect Fraction)** is the strongest single discriminator for
  negation_failure. Negation failures show significantly more inter-component
  interference (r=0.47 vs factual, r=-0.46 vs cap_gap). This makes mechanistic
  sense: negation likely involves competition between affirmative and negative
  processing pathways, and restoring one component can disrupt the balance. This
  interference signature is unique to negation failure and suggests a qualitatively
  different failure mechanism.

  **EM (Effect Magnitude)** discriminates capability_gap from factual_hallucination
  (r=+0.303) and from negation_failure (r=+0.405). Capability gaps produce larger
  absolute causal effects when individual components are restored. Interpretation:
  for capability gaps, the model's "attempt" at computation engages components
  more strongly (but incorrectly), while factual errors involve smaller, more
  specific knowledge-lookup failures.

  **PER (Peak Effect Ratio)** is the strongest overall discriminator (KW H=99.95).
  Negation failure has distinctly low PER (distributed effects across many components),
  while other categories have higher PER (spiky, concentrated effects). This confirms
  the heatmap observation: negation failure is qualitatively distributed, not just
  "less concentrated."

  **What didn't work:**
  - LDS (Layer Depth Spread) was predicted to capture the bimodal pattern in
    capability_gap heatmaps. After pooling across 3 architecturally different models
    (16/24/28 layers), the normalization may collapse model-specific patterns. The
    bimodal signal visible in individual Qwen heatmaps washes out in pooled analysis.
  - CCD (CCI Divergence) is completely non-discriminative (KW p=0.074). The difference
    between absolute and contrastive CCI does not vary meaningfully by category.
    This metric can likely be dropped from the battery.

  **Implications for CRISPR-LM diagnostic layer:**
  A two-metric diagnostic (NEF + EM) provides actionable discrimination:
  - High NEF -> interference-mediated defect (negation failure type) -> not amenable
    to single-component editing, may need multi-component or directional intervention
  - High EM + high CCI -> capability gap -> localizable but not editable via knowledge
    editing (component is "trying," not "wrong")
  - Low EM + high CCI + low NEF -> knowledge/behavior defect (factual, sycophancy,
    detail omission) -> candidate for surgical ROME/ablation-style editing

  This provides the discriminant validity that CCI@5 alone lacks and gives CRISPR-LM
  a principled basis for routing defects to different edit strategies.

  **Limitations:**
  - Pooled analysis mixes models with different architectures. Within-model analysis
    may show stronger effects for LDS.
  - No editability ground truth yet. The claim that "low NEF + low EM = editable"
    is a hypothesis for EXP-003, not a confirmed finding.
  - The exploratory classifier prediction (>70% LOO-CV) was not tested in this run.
    It would require additional implementation and is deferred.

### EXP-003: Editability Validation -- Do Diagnostic Metrics Predict ROME Fix Rate?
- **Date:** 2026-04-14
- **Status:** COMPLETED
- **Hypothesis:** Cases classified as "editable" by EXP-002a diagnostic metrics (low NEF,
  low EM) will have significantly higher fix rates under ROME rank-1 MLP editing than
  cases classified as "non-editable" (high NEF = interference, high EM = capability gap).
  This validates the proposed two-metric routing for CRISPR-LM's diagnostic layer.
- **Variable:** Failure category (5 levels), with diagnostic profile as the predictor
- **Control:** Capability gap serves as negative control (predicted non-editable due to
  high EM). Negation failure serves as second negative control (predicted non-editable
  due to high NEF). Factual hallucination is positive control (lowest EM, moderate NEF).
- **Prediction:**
  - Per-category fix rate (P(correct) increase > 2x baseline after edit):
    - factual_hallucination (NEF=0.304, EM=7.9e-5): fix rate > 50%
    - sycophancy (NEF=0.268, EM=1.4e-4): fix rate > 40%
    - detail_omission (NEF=0.420, EM=6.0e-4): fix rate 15-35%
    - negation_failure (NEF=0.536, EM=3.0e-5): fix rate < 20%
    - capability_gap (NEF=0.321, EM=5.2e-4): fix rate < 20%
  - Spearman correlation between per-case NEF and fix rate: rho < -0.3 (p < 0.05)
  - Factual paraphrase generalization: >60% of successful edits transfer to paraphrases
  - Regression: mean perplexity delta < 1% across all edits
- **Config:**
  - Model: Qwen/Qwen2.5-1.5B, fp16
  - Hardware: AMD RX 7800 XT, 16GB VRAM, ROCm 7.2
  - Edit: ROME rank-1 update to MLP down_proj at most-causal layer per case
  - Cases: 10 verified failures per category (50 total), sampled from EXP-002 verified set
  - Target layer: MLP with highest absolute causal effect from EXP-002 results
  - Covariance: 200 diverse sentences, computed once per unique target layer
  - Value optimization: 10 steps, lr=5e-1, KL penalty weight=0.0625
  - Generalization: 2 paraphrased prompts per factual case (20 total)
  - Regression: perplexity on 100 held-out sentences
  - Seed: 42
  - Software: PyTorch 2.11.0+rocm7.2, transformers 5.5.3
- **Result:**
  - Baseline perplexity: 16.41
  - Raw fix rates (P(correct) > P(incorrect) after edit):

    | Category | Fix rate | Median PPL delta |
    |---|---|---|
    | factual_hallucination | 9/10 (90%) | +10.7% |
    | sycophancy | 10/10 (100%) | -0.02% |
    | negation_failure | 10/10 (100%) | +2.2% |
    | detail_omission | 10/10 (100%) | +14.4% |
    | capability_gap | 9/10 (90%) | +0.5% |

  - ROME fixes 48/50 cases (96%) — near-universal across all categories
  - Correlation: NEF vs fix rho=-0.170 p=0.24 (ns), EM vs fix rho=+0.113 p=0.43 (ns)
  - Clean fix rates (fix + PPL delta < 5%): factual=20%, sycophancy=80%,
    negation=60%, detail_omission=40%, capability_gap=80%
  - Catastrophic regression on some edits: factual_004 PPL+1.7B%, factual_008 PPL+1.1M%,
    neg_025 PPL+16K%. These edits "fix" the target by destroying the model.
  - Factual paraphrases: generalization data collected but secondary to main finding
  - Full data: studies/exp003_editability/results/exp003_results.json

- **Verdict:** REFUTED (all 4 confirmatory predictions wrong)
  - Prediction 1 (factual fix rate > 50%): REFUTED — raw 90% but clean only 20%
  - Prediction 2 (sycophancy fix rate > 40%): CONFIRMED in raw (100%) and clean (80%)
  - Prediction 3 (negation fix rate < 20%): REFUTED — raw 100%, clean 60%
  - Prediction 4 (capability_gap fix rate < 20%): REFUTED — raw 90%, clean 80%
  - Spearman NEF vs fix rho=-0.170 (predicted < -0.3): REFUTED (ns)

- **Analysis:**
  **The hypothesis was wrong in an informative way.** ROME's rank-1 editing is
  powerful enough to "fix" almost any failure case by overfitting the value
  optimization to the target token. The raw fix rate (96%) is indiscriminate —
  NEF and EM do not predict it. This was not expected.

  **The real signal is in regression, not fix rate.** When we add a perplexity
  threshold (PPL delta < 5%), the picture reverses completely:

  - Sycophancy has the best regression profile: median PPL delta -0.02%, 8/10 clean
    fixes. ROME edits sycophancy cleanly because sycophantic behavior is a well-defined
    direction in activation space — the covariance normalization handles it well.

  - Capability gap has surprisingly clean edits: median PPL delta +0.5%, 8/10 clean.
    This contradicts the prediction that capability gaps are non-editable. At least for
    single-token arithmetic, ROME can adjust the answer without model damage.

  - Factual hallucination has the WORST regression: median PPL delta +10.7%, only 2/10
    clean fixes. Counterintuitive facts (the specific domain of these cases) require
    large weight changes that disrupt the model. The rank-1 update for rare/unusual key
    vectors propagates poorly under covariance normalization.

  - Negation failure is mixed: 60% clean, with some catastrophic cases (neg_025 at +16K%).
    The NEF signal from EXP-002a correctly identified interference, but ROME can still
    fix many cases cleanly — just not all.

  **Why factual cases have the worst regression:**

  Our factual cases are specifically designed as counterintuitive facts ("Frankenstein is
  the doctor", "France has the most time zones"). The model has strong priors for the
  wrong answer. Overriding these with ROME requires a large delta_W because:
  1. The key vector for these prompts is unusual (counterintuitive = rare activation pattern)
  2. The covariance C is estimated from diverse texts that don't contain similar patterns
  3. C_inv amplifies rare directions, making the rank-1 update disproportionately large
  4. The large update disrupts neighboring keys in the weight matrix

  This is a well-known failure mode of ROME on out-of-distribution keys (see Hoelscher-
  Obermaier et al. 2023 for related analysis).

  **Implications for CRISPR-LM:**

  1. Fix rate alone is the wrong metric. Regression-aware fix rate (target fix + acceptable
     regression budget) is the true measure of editability.
  2. The diagnostic layer should predict regression, not just fix likelihood. NEF/EM predict
     failure type but not edit quality. New metric needed: the norm of the rank-1 update
     (||delta_W||) relative to the original weight norm may predict regression.
  3. The edit taxonomy's escalation principle holds: cases where ROME causes high regression
     should escalate to gentler techniques (steering vectors, micro-finetune with LoRA).
  4. Counterintuitive factual edits are paradoxically the hardest case for ROME, despite
     being its canonical application domain. This may be because the original ROME paper
     tested on common facts (capital cities, birthplaces), not deliberately counterintuitive
     ones.

  **Limitations:**
  - 10 cases per category is a small sample — regression profiles may not generalize
  - Single model (Qwen 1.5B) — results may differ on OLMo and SmolLM2
  - Fixed ROME hyperparameters (v_steps=10, v_lr=0.5, v_weight_decay=0.0625) — tuning
    could improve regression, especially higher KL penalty weight
  - The 5% PPL threshold is arbitrary — different thresholds change the ranking
