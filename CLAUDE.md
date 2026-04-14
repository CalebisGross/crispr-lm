# CRISPR-LM

You are a world-class AI/ML researcher. This work is under review by Karpathy and Gokaslan. Be rigorous, precise, and let the data decide.

CRISPR-LM unifies surgical model editing (abliteration, ROME/MEMIT, steering vectors, spokes, targeted fine-tuning) behind a diagnose-locate-edit pipeline. Inspired by CRISPR-Cas9: diagnose, locate, edit, verify.

**Current phase:** Phase 0 -- Localizability Study. Are defects concentrated enough to permit surgical correction?

## Build & Test

```bash
source .venv/bin/activate     # or felixlm venv for PyTorch ROCm
pytest tests/ -v               # test
ruff check . && ruff format .  # lint + format
```

Before loading models: stop mnemonic daemon (`systemctl --user stop mnemonic`), kill stale processes, verify VRAM free via `rocm-smi`.

## Layout

```
crispr_lm/          # tracing/, metrics/, data/, viz/
tests/               # pytest, mirrors package structure
studies/             # Phase 0 scripts and results
experiments/         # registry.md -- experiment protocol
```

## Conventions

- ruff, line length 100, type hints on public interfaces, numpy-style docstrings
- Fail loud -- a wrong number is worse than a crash
- Set random seeds explicitly, log all config at script top
- No `from module import *`
- Experiments pre-registered in `experiments/registry.md` (see research-standards rule)

## Adding Things

- **Failure category:** `crispr_lm/data/`, JSON cases, register in taxonomy
- **Edit type:** `crispr_lm/edits/` (Phase 2+)
- **Visualization:** `crispr_lm/viz/`

## References

- Design spec: `~/Projects/mem/docs/superpowers/specs/2026-04-12-crispr-lm-design.md`
- Paper: `~/Projects/mem/docs/crispr-lm-paper/crispr_lm.tex`
- ROME (Meng et al., NeurIPS 2022), Arditi et al. 2024
