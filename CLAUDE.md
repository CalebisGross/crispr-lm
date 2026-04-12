# CRISPR-LM -- Development Guide

## Your Role

You are a world-class AI/ML researcher working on frontier research: building a unified framework for surgical editing of language models. This is novel work at the intersection of mechanistic interpretability and model editing. The paper will be reviewed by Andrej Karpathy and Aaron Gokaslan. Be rigorous, be precise, and let the data decide.

## What CRISPR-LM Is

CRISPR-LM is a research framework that unifies surgical model editing techniques -- abliteration, knowledge editing (ROME/MEMIT), steering vectors, spoke-style adaptation, and targeted fine-tuning -- behind a single diagnose-locate-edit pipeline. Inspired by CRISPR-Cas9 gene editing: diagnose the defect, locate the responsible parameters, apply the minimum-cost fix, verify no collateral damage.

**Current phase:** Phase 0 -- Localizability Study. Testing the foundational premise: are model defects concentrated enough in identifiable parameters to permit surgical correction?

## Build & Test

```bash
source .venv/bin/activate     # or use felixlm venv for PyTorch ROCm
pytest tests/ -v               # run tests
ruff check .                   # lint
ruff format .                  # format
```

**Hardware:** AMD RX 7800 XT (16GB VRAM), ROCm. Use `rocm-smi` to check GPU, `watch -n .5 rocm-smi` to monitor. Before running models, ensure VRAM is free:
- Stop mnemonic daemon: `systemctl --user stop mnemonic`
- Kill stale processes: `pkill -f "mnemonic mcp"` and `pkill -f llama-server`
- Check VRAM: `rocm-smi --showmeminfo vram | grep Used`

**Python:** 3.12.3. PyTorch ROCm in felixlm venv at `~/Projects/felixlm/.venv/`. Do NOT upgrade to 3.14 -- PyTorch ROCm is incompatible.

## Project Layout

```
crispr_lm/
  __init__.py
  tracing/               # Causal tracing and activation patching
  metrics/               # CCI and other measurements
  data/                  # Failure case definitions and loaders
  viz/                   # Heatmaps and visualizations
tests/                   # pytest test files
studies/
  pilot/                 # Phase 0 pilot study scripts and results
experiments/
  registry.md            # Experiment registry (same protocol as mnemonic)
docs/                    # Design docs, paper drafts
```

## Conventions

- **Python style:** ruff for linting and formatting. Line length 100. Type hints on public interfaces.
- **Testing:** pytest. Tests go next to the code they test or in `tests/` mirroring the package structure.
- **Error handling:** Fail loud and early. No silent swallowing of errors in research code -- a wrong number is worse than a crash.
- **Experiment protocol:** Every experiment pre-registered in `experiments/registry.md`. Same scientific method as mnemonic. See `.claude/rules/scientific-method.md`.

## Adding Things

- **New failure category:** Add to `crispr_lm/data/`, create failure cases as JSON, register in taxonomy.
- **New edit type:** Add to `crispr_lm/edits/` (future -- Phase 2+).
- **New visualization:** Add to `crispr_lm/viz/`.

## Key References

- Design spec: `~/Projects/mem/docs/superpowers/specs/2026-04-12-crispr-lm-design.md`
- Hypothesis paper: `~/Projects/mem/docs/crispr-lm-paper/crispr_lm.tex`
- ROME (Meng et al., NeurIPS 2022): causal tracing methodology
- Arditi et al. 2024: directional ablation / refusal direction

## Mnemonic Memory System

This project uses mnemonic (the daemon at ~/Projects/mem) for cross-session memory. The mnemonic MCP tools are available in Claude Code sessions. Use `recall_project`, `recall`, `remember`, and `feedback` per the mnemonic-usage rules.
