# EXP-014: Hybrid GGUF (F16 Spoke Slots) Validation

- Deployment model: `gemma4-e2b-exp31-spokes-rq4-f16spokes.gguf`
- Defects tested: **4** (the 4 quant-dead subset from EXP-011/012/013)
- **Fix rate: 0/4 (0%)**
- Mean regression: **81%**
- Started: 2026-04-17 09:56:13
- Completed: 2026-04-17 09:57:25

## Per-defect results

| Defect | Fixed | Regression | Elapsed | RQ4 baseline -> F16 post-edit |
|---|---|---|---|---|
| france_time_zones | no | 4/4 | 19s | `One` -> `One` |
| octopus_hearts | no | 3/4 | 18s | `1` -> `1` |
| squid_hearts | no | 3/4 | 19s | `1` -> `One` |
| food_never_spoils | no | 3/4 | 13s | `**Salt**` -> `The answer to that riddle is **salt**.` |
