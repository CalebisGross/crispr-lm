# CRISPR-LM

Surgical model editing for language models. Diagnose defects, locate them in parameter space, fix them with the cheapest intervention, and verify nothing else broke.

Like CRISPR-Cas9 for biology: guide RNA finds the target, Cas9 cuts, repair template fixes it.

## What it does

Fix a defect end-to-end in one command:

```bash
python -m crispr_lm.pipeline fix \
  --prompt "How many time zones does France have?" \
  --expected "France has 12 time zones" \
  --wrong " one "
```

Five stages: **diagnose** (classify + recommend edit method) → **logit-lens localize** (per-layer residual decoding picks target layers) → **train spokes** (thinking-scaffolded rank-fused adapters, ~10s on GPU; optional preservation-KL regularization) → **push F32** (live tensor push to the running daemon, auto-quantized to RQ4) → **verify** (matched-sysprompt 6-cell audit across `{on,off} × {thinking,empty,benign}`, plus regression probes).

There's also a FastAPI + HTMX GUI for interactive editing — diagnose, edit, rollback, baseline, with the live-timeline showing the matched-audit clean-fix verdict alongside the legacy gate:

```bash
uvicorn splice.app:app --reload
# browse http://localhost:8000
```

## Results

Tested on Gemma 4 E2B. Two phases of findings:

**Phase A — infrastructure + routing (completed, numbers hold under their original methodology):**

| Regime | Metric | Source |
| --- | --- | --- |
| Single defects, thinking-scaffolded training (legacy verify) | 9/10 fixed | [EXP-025](experiments/registry.md#exp-025) |
| 7-defect library, oracle router + cold restart (legacy verify) | 7/7 fixed, 4/4 regression | [EXP-029b](experiments/registry.md#exp-029b) |
| 7-defect library, warm hotswap (13.2× faster, legacy verify) | 6/7 fixed, 3/4 regression | [EXP-031b](experiments/registry.md#exp-031b) |
| 50-defect classifier routing (class-only; no spokes) | macro-F1 0.94, neg 0.90 | [EXP-034b](experiments/registry.md#exp-034b) |

**Phase B — matched-sysprompt audit + mechanism (2026-04-23 onwards):**

The Phase-A fix-rates use a thinking-sysprompt single probe, which [EXP-042c](experiments/registry.md#exp-042c) / [EXP-042e](experiments/registry.md#exp-042e) showed overstates the real spoke contribution by ~5×. Under matched-sysprompt audit (`on/empty=fixed AND off/empty≠fixed` — the base-already-correct and sysprompt-bypass confounds rejected):

| Regime | Metric | Source |
| --- | --- | --- |
| 50-defect library at default regime, matched-audit | clean fix **8%** (CI [3.2, 18.8]%); spoke-induced regression **18%** | [EXP-042e](experiments/registry.md#exp-042e) |
| Aggressive training (100 steps × 20 examples), matched-audit | net 0 (fix 2/14, regression 2/14) — training scaling is not the bottleneck | [EXP-042b](experiments/registry.md#exp-042b) |
| Spoke-induced-damage mechanism probe | **H1 CONFIRMED:** 33% topic-agnostic collateral damage, damage fires even when training fails | [EXP-042f](experiments/registry.md#exp-042f) |
| Preservation-KL mitigation at λ=0.1 | REFUTED: damage rate unchanged (2.33→2.00, noise); favorable side-effect on training loss | [EXP-042f-reg](experiments/registry.md#exp-042f-regularization) |

**Current state:** default-regime spoke training is net-harmful on the 50-defect library under matched audit (4 help, 9 hurt). The paper narrative has pivoted to negative-result + mechanism: "targeted spoke training introduces a bounded topic-agnostic collateral-damage floor, independent of training topic, matching our 18% library-scale regression rate — a novel safety concern for targeted model editing." λ-sweep for stronger regularization is in flight.

New library-statistics code should aggregate on `defect_fixed_clean` from `step_verify` output. `defect_fixed` is retained for legacy continuity but does NOT reflect real spoke contribution.

## Architecture

```
crispr_lm/
  pipeline.py           # One-command `fix` CLI: diagnose -> lens -> train -> push -> verify
  diagnosis/
    classifier.py       # Tier B fast classifier (NEF/EM -> edit method)
    pipeline.py         # Diagnose -> edit -> verify orchestrator
  edits/
    rome.py             # Rank-1 factual rewrite (Meng et al. 2022)
    spoke_finetune.py   # Rank-fused spoke adapter training (thinking-scaffolded)
  splice/editor.py      # HTTP client: push tensors + gate biases to the live daemon
  self_correct/         # harvest_triple defect detection + unified_retrieve (fs/git/memory)
  verification/
    record.py           # EditRecord with full provenance
    regression.py       # KL divergence, cross-category regression budget
    safety.py           # C_inv amplification pre-edit safety gate
    composition.py      # Multi-edit interaction tests
    evaluate.py         # Token probability + perplexity
  tracing/              # Activation patching + forward hooks
  metrics/              # CCI, NEF, EM, PER, LDC, LDS, MDR, CCD

splice/app.py           # FastAPI GUI: /diagnose, /edit, /rollback, /baseline (+ HTMX partials)
studies/                # 35+ pre-registered experiments (EXP-001 onward)
experiments/registry.md # Experiment protocol, hypotheses, results, verdicts
tests/                  # 205 tests (not gpu) + a small gpu-gated suite
pipeline_runs/          # Per-run artifacts from `pipeline fix`
```

## Setup

```bash
# PyTorch ROCm venv shared with felixlm
source ~/Projects/felixlm/.venv/bin/activate

pytest tests/ -m "not gpu" -q    # run CPU tests
ruff check . && ruff format --check .
```

Before loading models locally: stop the mnemonic daemon (`systemctl --user stop mnemonic`), kill stale processes, check `rocm-smi` for free VRAM. The daemon should be restarted once weights are resident.

## Edit taxonomy (escalation order)

1. **Steering vectors** — inference-time, no weight change
2. **Directional ablation** — rank-1 projection removal
3. **ROME** — rank-1 factual rewrite in MLP
4. **Spoke training** — train adapter weights, hot-swap via SPLICE
5. **Micro-finetune** — LoRA at identified layers

The diagnostic layer recommends the cheapest method first and escalates on failure.

## SPLICE runtime integration

Connects to mnemonic's daemon for live spoke editing:

- `POST /api/v1/splice/edit` — set gate biases (enable/disable spokes per layer)
- `POST /api/v1/splice/tensor` — push arbitrary spoke tensor data (F32 auto-quantized to the tensor's native type)
- `POST /api/v1/complete` — raw LLM completion for probing
- `GET /api/v1/splice/status` — read current gate biases + sigmoid activation per layer

No GGUF rebuild is required to deploy a trained spoke; the F32 push path delivers directly to the running model (see [EXP-024](experiments/registry.md#exp-024) for the deployment validation).

## Key research directions surfaced by the registry

- **Localizability (Phase 0, EXP-001/002/002a):** CCI@5 is necessary but not sufficient; NEF + EM discriminate failure types where CCI cannot.
- **Edit characterization (EXP-003-006):** ROME fix rate is ~universal; regression is the real differentiator. C_inv amplification is the first significant regression predictor. Composition is sub-additive.
- **Training recipe (EXP-018/023/025):** train-eval prompt matching and a thinking-scaffolded training recipe together produce a 9/10 fix rate on EXP-011 defects.
- **Composition ceiling (EXP-027/028/029b):** block-diagonal spoke packing plus prompt-routed single-defect activation breaks the 4-defect composition ceiling; routed-SPLICE hits 7/7.
- **Classifier routing (EXP-033/034/034b):** sentence embeddings (MiniLM) + relative-margin decision rule route at macro-F1 0.94 on a 50-defect library with 5 paraphrases per defect.
- **Runtime (EXP-031b):** warm-daemon hotswap with ramp-preserving restore cuts per-prompt edit latency from ~3s to ~0.2s.

Full pre-registered protocol with verdicts: [experiments/registry.md](experiments/registry.md).

## License

MIT
