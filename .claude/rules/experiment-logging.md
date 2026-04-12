# Experiment Logging

This is a serious research project under review by Karpathy and Gokaslan. Experiment docs are scientific documents.

## Pre-Registration Protocol

BEFORE running any experiment, create an entry in `experiments/registry.md`:

```markdown
### EXP-{number}: {name}
- **Date:** {YYYY-MM-DD}
- **Status:** REGISTERED | RUNNING | COMPLETED | FAILED
- **Hypothesis:** {What you expect to happen and why}
- **Variable:** {The ONE thing that changed vs control}
- **Control:** {What you're comparing against}
- **Prediction:** {Quantitative -- e.g., "expect CCI@5 > 0.5 for factual hallucination"}
- **Config:** {model, hardware, data, parameters}
- **Result:** {filled in after run completes}
- **Verdict:** CONFIRMED | REFUTED | INCONCLUSIVE
- **Analysis:** {What happened, why, and what it means}
```

## Post-Experiment Checklist

After EVERY completed run:

1. Record the result in the registry entry (Status -> COMPLETED)
2. Compare result to prediction -- was your mental model right?
3. If positive: list alternative explanations
4. If negative: what does this tell us?
5. Update findings with analysis

## Metrics

- **CCI@k**: Primary localizability metric. Report CCI@5 and CCI@10.
- **Causal effect**: Per-component contribution. Report distributions (median, IQR).
- **P(correct)**: Output probability change. Report absolute and relative.
- Always report ALL metrics, not just the favorable ones.

## Do Not

- Run something without a hypothesis -> pre-register first
- Use vague language ("clearly better") without numbers
- Cherry-pick metrics
- Leave an experiment as "RUNNING" after it finishes
- Let the registry config drift from what actually ran
