# CRISPR-LM

Surgical model editing for language models. Diagnose defects, locate them in parameter space, fix them with the cheapest intervention, and verify nothing else broke.

Like CRISPR-Cas9 for biology: guide RNA finds the target, Cas9 cuts, repair template fixes it.

## What it does

```bash
python -m crispr_lm.pipeline fix \
  --prompt "How many time zones does France have?" \
  --expected "France has 12 time zones" \
  --wrong " one "
```

**198 seconds** from defect report to verified fix deployed to a running model:

1. **Diagnose** -- classify the defect type, recommend edit method + target layers
2. **Train** -- freeze the base model, train corrective spoke weights (10s)
3. **Build** -- export trained spokes to GGUF (30s)
4. **Deploy** -- hot-swap the model in the running daemon via SPLICE
5. **Verify** -- test the fix + regression check with thinking mode

## Results

Tested on Gemma 4 E2B with 3 factual defects:

| Defect | Before | After | Regression |
|---|---|---|---|
| France time zones | "one" | **"12 time zones"** | 0/4 degraded |
| Moon landing | "no human has walked" | **"Neil Armstrong"** | 0/4 degraded |
| Great Wall visibility | "yes, visible" | **"not visible from space"** | 0/4 degraded |

3/3 fixes, zero regression, via per-layer gate bias tuning through the running daemon.

## Architecture

```
crispr_lm/
  diagnosis/         # Tier B fast classifier + pipeline orchestrator
    classifier.py    # Defect type routing (NEF/EM metrics -> edit method)
    pipeline.py      # Diagnose -> edit -> verify loop
  edits/
    rome.py          # Rank-1 factual rewrite (Meng et al. 2022)
    spoke_finetune.py  # Spoke adapter training for SPLICE
  verification/
    record.py        # EditRecord with full provenance
    regression.py    # KL divergence, cross-category, budget enforcement
    safety.py        # C_inv amplification pre-edit safety gate
    composition.py   # Multi-edit interaction testing
    evaluate.py      # Token probability + perplexity measurement
  splice/
    editor.py        # HTTP client for SPLICE spoke editing
  tracing/
    activation_patching.py  # Causal tracing via embedding corruption
    hooks.py         # Forward hook utilities
  metrics/
    cci.py           # Causal Concentration Index
    diagnostics.py   # NEF, EM, PER, LDC, LDS, MDR, CCD
  pipeline.py        # One-command end-to-end CLI

studies/             # 8 pre-registered experiments (EXP-001 through EXP-008)
experiments/
  registry.md        # Full experiment protocol with results
tests/               # 150 tests
```

## Key findings (8 experiments)

- **CCI@5 is necessary but not sufficient** for surgical editability (EXP-002)
- **NEF + EM discriminate** failure types where CCI cannot (EXP-002a)
- **ROME fix rate is universal** (96%), regression is the real differentiator (EXP-003)
- **C_inv amplification** is the first significant regression predictor (EXP-005)
- **Edits compose sub-additively** -- 3 edits at +0.44% vs +0.49% sum (EXP-006)
- **Thinking mode is critical** -- gives the model reasoning capacity to integrate spoke corrections (EXP-008)
- **Per-layer gate tuning** via SPLICE enables real-time fix/regression trade-off (EXP-008)

## Setup

```bash
# Uses the felixlm venv (PyTorch ROCm)
source ~/Projects/felixlm/.venv/bin/activate

# Run tests
pytest tests/ -v -m "not gpu"

# Lint
ruff check . && ruff format --check .
```

## Edit taxonomy (escalation order)

1. **Steering vectors** -- inference-time, no weight change
2. **Directional ablation** -- rank-1 projection removal
3. **ROME** -- rank-1 factual rewrite in MLP
4. **Spoke training** -- train adapter weights, hot-swap via SPLICE
5. **Micro-finetune** -- LoRA at identified layers

The diagnostic layer recommends the cheapest method first, escalates on failure.

## SPLICE integration

Connects to mnemonic's daemon for live spoke editing:
- `POST /api/v1/splice/edit` -- set gate biases (enable/disable spokes)
- `POST /api/v1/splice/tensor` -- push arbitrary spoke tensor data
- `POST /api/v1/complete` -- raw LLM completion for testing
- `GET /api/v1/splice/status` -- read current spoke state

## License

MIT
