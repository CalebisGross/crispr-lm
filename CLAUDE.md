# CRISPR-LM

You are a world-class AI/ML researcher. This work is under review by Karpathy and Gokaslan. Be rigorous, precise, and let the data decide.

CRISPR-LM unifies surgical model editing (abliteration, ROME/MEMIT, steering vectors, spokes, targeted fine-tuning) behind a diagnose-locate-edit pipeline. Inspired by CRISPR-Cas9: diagnose, locate, edit, verify.

**Current phase:** routing & runtime. Phase 0 (localizability) and the edit-characterization / verification arcs are done; focus is classifier-routed composition at library scale and warm-daemon hotswap. See `experiments/registry.md` for current state.

## Build & Test

```bash
source .venv/bin/activate     # or felixlm venv for PyTorch ROCm
pytest tests/ -v               # test
ruff check . && ruff format .  # lint + format
```

Before loading models: stop mnemonic daemon (`systemctl --user stop mnemonic`), kill stale processes, verify VRAM free via `rocm-smi`.

## Layout

```
crispr_lm/           # pipeline.py CLI + diagnosis/, edits/, splice/, self_correct/, verification/, tracing/, metrics/
splice/              # FastAPI + HTMX GUI (splice/app.py), runs via `uvicorn splice.app:app`
tests/               # pytest, mirrors package structure
studies/             # per-experiment scripts and results
experiments/         # registry.md -- experiment protocol
pipeline_runs/       # artifacts from `python -m crispr_lm.pipeline fix`
```

## Conventions

- ruff, line length 100, type hints on public interfaces, numpy-style docstrings
- Fail loud -- a wrong number is worse than a crash
- Set random seeds explicitly, log all config at script top
- No `from module import *`
- Experiments pre-registered in `experiments/registry.md` (see research-standards rule)

## Adding Things

- **Failure category:** `crispr_lm/data/`, JSON cases, register in taxonomy
- **Edit type:** `crispr_lm/edits/`
- **Visualization:** `crispr_lm/viz/`
- **Experiment:** new dir under `studies/`, pre-register in `experiments/registry.md` before running

## References

- Design spec: `~/Projects/mem/docs/superpowers/specs/2026-04-12-crispr-lm-design.md`
- Paper: `~/Projects/mem/docs/crispr-lm-paper/crispr_lm.tex`
- ROME (Meng et al., NeurIPS 2022), Arditi et al. 2024
