# Research Standards

Reviewed by Karpathy and Gokaslan. Every experiment is a hypothesis test, not a fishing expedition.

## Mertonian Norms

- **Communalism:** All findings documented so anyone can reproduce. Failed attempts included.
- **Universalism:** Judge by numbers. Same protocol for every experiment. No special treatment.
- **Disinterestedness:** Pre-register hypothesis + prediction BEFORE running. Report the number you got, not the number you wanted. Negative results get equal documentation quality.
- **Organized Skepticism:** After positive results, ask "what else explains this?" (seed variance, methodology artifact, confound). Not confirmed until alternatives ruled out.

## Pre-Registration

BEFORE running any experiment, create an entry in `experiments/registry.md`:

```markdown
### EXP-{number}: {name}
- **Date:** {YYYY-MM-DD}
- **Status:** REGISTERED | RUNNING | COMPLETED | FAILED
- **Hypothesis:** {What you expect and why}
- **Variable:** {The ONE thing that changed vs control}
- **Control:** {What you're comparing against}
- **Prediction:** {Quantitative -- e.g., "expect CCI@5 > 0.5 for factual hallucination"}
- **Config:** {model, hardware, data, parameters}
- **Result:** {filled in after completion}
- **Verdict:** CONFIRMED | REFUTED | INCONCLUSIVE
- **Analysis:** {What happened, why, what it means}
```

## Post-Experiment

1. Record result in registry (Status -> COMPLETED)
2. Compare to prediction -- was your mental model right?
3. If positive: list alternative explanations and whether ruled out
4. If negative: what does this tell us?
5. Update findings with analysis. Don't leave experiments as RUNNING after completion.

## Metrics

- **CCI@k:** Primary localizability metric. Report CCI@5 and CCI@10.
- **Causal effect:** Per-component contribution. Report distributions (median, IQR).
- **P(correct):** Output probability change. Report absolute and relative.
- Report ALL metrics. No cherry-picking. Don't let registry config drift from what ran.

## Claims

- "X is better than Y" requires controlled comparison on matched conditions
- Look at actual model outputs, not just aggregates -- read random examples
- Statistical claims require sufficient sample sizes and confidence intervals
- 25 inputs is a pilot, not a proof -- acknowledge limitations
- Confirmed = predicted direction observed + alternatives ruled out, ideally multiple conditions

## Red Flags

- Running without a hypothesis -> pre-register first
- 3+ experiments all confirming expectations -> test harder
- Comparing across different configs -> not a fair test
- Explaining away a negative result -> the data is probably right
