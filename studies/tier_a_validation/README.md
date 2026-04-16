# Tier A Validation Study

Empirical validation of the Tier A ablation scan for automatic layer discovery on novel defects. Each pipeline run gets its own log + JSON in `results/`.

## Run Index

| Run | Date | Defect | Fix | Regression | Tier A layers | Tier B layers | Notes |
|-----|------|--------|-----|------------|---------------|---------------|-------|
| [run_20260416_080315](results/run_20260416_080315.md) | 2026-04-16 | smallest country → US (should be Vatican) | FIXED | 3/4 | [0, 1] | [8, 12, 16, 20] | NaN training loss, fix via gate bias? |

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
