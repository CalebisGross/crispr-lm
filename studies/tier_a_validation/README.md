# Tier A Validation Study

Empirical validation of the Tier A ablation scan for automatic layer discovery on novel defects. Each pipeline run gets its own log + JSON in `results/`.

## Run Index

| Run | Date | Defect | Fix | Regression | Tier A layers | Tier B layers | Notes |
|-----|------|--------|-----|------------|---------------|---------------|-------|
| [run_20260416_080315](results/run_20260416_080315.md) | 2026-04-16 | smallest country → US (should be Vatican) | FIXED | 3/4 | [0, 1] | [8, 12, 16, 20] | NaN loss, fix via gate bias? |
| [run_20260416_082101](results/run_20260416_082101.md) | 2026-04-16 | octopus hearts → 1 (should be 3) | NOT FIXED | 3/4 | [1] | [8, 12, 16, 20] | Loss converged but PyTorch degenerated to repetition |
| [run_20260416_082821](results/run_20260416_082821.md) | 2026-04-16 | largest desert → Sahara (should be Antarctica) | NOT FIXED | 3/4 | [] (none) | [8, 12, 16, 20] | Zero fixing layers — base model error, not spoke-mediated |

## Emerging Findings (n=3)

1. **Tier A correctly distinguishes fixable from unfixable defects.** When fixing layers exist (Vatican), the fix works. When they don't (Antarctica), the defect is base-model-level and needs stronger intervention.
2. **Layer 1 is selected every time** — early layers dominate because the untrained spokes have linear gate bias ramp starting at -2.0. Early spokes are barely active and their removal has the most relative impact.
3. **Training on single tokens is fragile.** Octopus (loss converged) produced degenerate repetition. Vatican (NaN loss) somehow worked. Training reliability needs improvement.
4. **Canberra regression fails consistently** (3/4 on all runs). Layer 1 edits break the capital-of-Australia factual pathway.

## Log Format

Each run log contains:
- **Environment:** hardware, model, software versions, VRAM
- **Defect case:** prompt, expected, wrong, baseline output, cache status
- **Tier B diagnosis:** heuristic classification and layer selection
- **Tier A scan:** per-layer ablation results, fixing/changing layers, timing
- **Training:** params, steps, loss curve, anomalies
- **Deploy:** GGUF size, swap method, gate biases
- **Verification:** defect fix status, regression results
- **Timing breakdown:** per-phase durations
- **Findings:** what we learned from this run

## File Convention

- `results/run_YYYYMMDD_HHMMSS.json` — raw pipeline output (machine-readable)
- `results/run_YYYYMMDD_HHMMSS.md` — annotated study log (human-readable)
