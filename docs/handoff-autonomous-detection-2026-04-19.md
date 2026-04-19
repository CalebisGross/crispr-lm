# Handoff: Autonomous Defect Detection — Features #3 and #4

**Context for next session.** Written 2026-04-19, after shipping Features #1
(thumbs-down triage) and #2 (low-confidence badge) on branch
`feat/autonomous-events`. The user asked for a system that "detects defects
on its own" and approved a four-part roadmap; #3 and #4 are the research
half of it, saved here so a future session can pick them up without
re-litigating the design.

## What's already landed (don't rebuild)

- **Feature #1 — one-click triage.** `splice/templates/_baseline_result.html`
  has a 👎 button that opens an inline form prefilled with the prompt + the
  daemon's answer. User types what the answer should have been and it's
  added to the watchlist in one shot. Routes: `POST /watchlist/triage` and
  `POST /watchlist/triage/confirm` in `splice/app.py`. Entries get
  `category="triage"` so they're distinguishable from manual adds.
- **Feature #2 — low-confidence badge.** Any daemon answer whose reported
  `mean_prob` falls below `LOW_CONFIDENCE_THRESHOLD = 0.40` (in
  `splice/app.py`) gets a prominent ⚠ LOW CONFIDENCE badge. This is a
  self-report signal — the daemon is telling on itself. Surfaced in
  `_baseline_result.html`; not yet plumbed into the monitor's sweep.

**Both features are passive.** They catch defects the moment the user
(or a low-confidence response) notices them. #3 and #4 are active —
they *look for* defects without waiting.

## Feature #3 — Self-consistency probe

**Goal.** Every Nth user-driven prompt, the monitor re-asks the same
question with a semantically-equivalent paraphrase. If the two answers
disagree, the daemon is inconsistent on that topic, which is a strong
candidate for a drift defect even though neither answer is necessarily
"wrong".

### Design sketch

Extend `crispr_lm/monitor/prober.py`:

- New `ConsistencyProber(daemon_factory, bus, paraphraser, sample_rate)`
  class. Runs alongside the existing watchlist `Prober` but operates on
  *ambient* prompts rather than a registered watchlist.
- Input: a feed of recent prompts the daemon handled. Simplest source:
  tail the daemon's own request log (mnemonic daemon exposes this via
  MCP tool `list_sessions`). Sample every Nth prompt (sample_rate, e.g.
  1-in-20) to keep daemon load bounded.
- Paraphrase source: the MiniLM nearest-neighbor over a curated
  paraphrase bank, NOT an LLM-generated paraphrase (see scientific
  risks below). The router's library in
  `studies/exp033_classifier_scale/defect_library.json` already has
  hand-written paraphrases per defect; use those as seed, extend the
  bank over time with triage-captured prompts.
- Comparison: semantic-equivalence check via MiniLM cosine similarity
  on the two answers. Below threshold (e.g. 0.75) → emit new
  `InconsistencyDetected` event carrying (prompt_a, answer_a,
  prompt_b, answer_b, similarity).

### New event type

Add to `crispr_lm/events/schema.py`:

```python
@dataclass(frozen=True, slots=True)
class InconsistencyDetected(Event):
    event_type: ClassVar[str] = "inconsistency_detected"
    prompt_a: str = ""
    answer_a: str = ""
    prompt_b: str = ""   # paraphrase
    answer_b: str = ""
    similarity: float = 0.0
```

Per-type template `splice/templates/events/_inconsistency_detected.html`
renders both prompt+answer pairs side by side with a 👎 button on each,
so the user can triage either answer (or both) straight from the timeline.

### GUI surface

- Monitor card gets a "Consistency probe" section with its own start/stop
  + sample-rate slider.
- Timeline renders each `InconsistencyDetected` event prominently (amber
  accent, side-by-side comparison).
- State panel: rolling count of inconsistencies detected in the last hour.

### Scientific risks + pre-registration gates

**Risk A — paraphrase leakage.** If the paraphraser and the router use
the same embedder, inconsistency detection is biased toward
topic-concentration regions and misses drift in under-represented areas.
*Mitigation:* paraphrase bank must be curated (not embedder-generated);
if we ever move to active paraphrasing, use a different embedder
(`bge-small-en-v1.5`) from the router (`all-MiniLM-L6-v2`).

**Risk B — false-positive inconsistencies on legitimate variation.**
The daemon might give equivalent answers ("12", "twelve") that a naive
string compare flags as different. *Mitigation:* use MiniLM cosine on
the *answers* (not prompts) and pre-register a calibration sweep —
label 200 answer-pairs as equivalent/not and pick the threshold that
maximizes F1.

**Risk C — catching the same defect over and over.** *Mitigation:*
dedup by (prompt-hash, answer_a-hash, answer_b-hash) — a repeated
trigger is the same defect, not a new one.

### Pre-registration template

```markdown
### EXP-038: Self-Consistency Probe Calibration
- Hypothesis: MiniLM cosine-similarity threshold θ on answer pairs,
  applied to a known inconsistency set, achieves macro-F1 ≥ 0.85 with
  false-positive rate ≤ 10% on legitimate paraphrase variation.
- Variable: θ ∈ [0.60, 0.95] in 0.05 steps.
- Controls: labeled set of 100 genuine inconsistencies + 100 legitimate
  equivalent-answer pairs (curated by hand, SHA256 locked).
- Prediction: θ = 0.75 ± 0.05.
- Kill criterion: if best-θ F1 < 0.70 on the calibration set, consistency
  probing is unreliable — don't ship.
```

### Starting files

- Extend: `crispr_lm/monitor/prober.py` (new class), `splice/app.py`
  (routes), `crispr_lm/events/schema.py` (event type).
- New: `crispr_lm/monitor/paraphrase_bank.py`,
  `splice/templates/events/_inconsistency_detected.html`.
- Test file template: `tests/events/test_consistency_probe.py`.

---

## Feature #4 — Gate-bias ablation disagreement

**Goal.** For any recent daemon answer, silently re-run the same prompt
with spokes disabled (`daemon.disable_all_spokes()`) and compare. If the
spoked and base answers disagree materially, the spokes introduced the
discrepancy. Either it's an intended edit (we know it's one we applied)
or it's a *side effect* (we didn't mean to change this prompt). The
latter is a regression candidate.

### Design sketch

Extend `crispr_lm/monitor/prober.py`:

- New `AblationProber` that takes two "versions" of the daemon state
  per prompt: current (with spokes) and ablated (spokes off).
- **Cannot naively toggle spokes globally** while the daemon is serving
  users — ablation would corrupt their traffic. Needs daemon-level
  support: a `disable_spokes_for_request` flag on the /complete
  endpoint (requires mnemonic-daemon change), OR a second daemon
  process ("shadow daemon") kept in sync with the main one minus
  spokes. The shadow daemon is the cleaner path and unblocks other
  experiments too.
- Given the two answers: semantic-equivalence check (MiniLM cosine
  again). Disagreement above threshold → classify:
  - **Intended edit:** the prompt matches a library entry (router
    cache hit). Don't flag.
  - **Unintended side effect:** no library match + disagreement.
    Flag as a candidate regression. Emit new `SideEffectDetected`
    event.

### New event type

```python
@dataclass(frozen=True, slots=True)
class SideEffectDetected(Event):
    event_type: ClassVar[str] = "side_effect_detected"
    prompt: str = ""
    spoked_answer: str = ""
    ablated_answer: str = ""
    similarity: float = 0.0
    matched_library_id: int | None = None
```

### Infrastructure prerequisite

**Shadow-daemon decision.** The cleanest implementation needs either:
1. A daemon-side `ablate` flag on /complete (small mnemonic patch), OR
2. A second mnemonic process bound to a different port running the
   base-only model (no spokes loaded). Spun up with systemd
   `mnemonic-shadow.service`.

Option 2 doubles VRAM; option 1 requires a mnemonic feature. Pre-reg
decision in the handoff: coordinate with mnemonic maintainers to add
the per-request ablate flag — substantially cheaper to build and
operate than running two daemons.

### Scientific risks + pre-registration gates

**Risk A — disagreements that aren't real regressions.** Temp=0
daemons do drift across cold-starts (documented in EXP-021 audit memory).
Two completions of the same prompt on consecutive requests can differ
without any real semantic disagreement. *Mitigation:* take N samples of
each side (spoked and ablated), use the MODE of each, then compare. If
the spoked side is unstable, don't flag — we're diagnosing noise, not
an edit effect.

**Risk B — the ablation itself breaks the model.** Disabling all spokes
drops the EXP-31 ramp, which the base model depended on; ablated
answers may be broken regardless of whether a specific edit was applied.
*Mitigation:* compare ablated vs "spoked with EXP-31 ramp only, our
spokes disabled" — subtract out the ramp effect. Requires per-spoke
selective ablation on the daemon side.

**Risk C — attack surface.** If side-effect detection auto-triggers a
rollback, an adversarial prompt designed to make the spoked answer
disagree with the base could trigger rollback of genuinely-good edits.
*Mitigation:* side-effect events inform humans, never trigger
auto-rollback. Keep the HITL modal in the loop.

### Pre-registration template

```markdown
### EXP-039: Gate-Bias Ablation Disagreement as Regression Signal
- Hypothesis: ablation disagreement on non-library prompts correlates
  with genuine side-effect regressions at Pearson r ≥ 0.5.
- Variable: per-spoke ablation ON vs OFF, held constant across N=100
  prompts sampled from MMLU+TriviaQA (outside the library coverage).
- Control: same daemon, same temp, same system prompt; only difference
  is ablation flag.
- Prediction: agreement rate ≥ 95% on non-library prompts (spokes should
  be silent on prompts they don't cover); disagreement rate on
  intentionally-covered prompts should be 100% (sanity check — spokes
  DO change those).
- Kill criterion: if non-library disagreement rate > 10%, ablation isn't
  a useful regression signal (too noisy).
```

### Starting files

- Extend: `crispr_lm/monitor/prober.py`, `crispr_lm/events/schema.py`.
- New: `crispr_lm/monitor/ablation_prober.py`.
- Test file template: `tests/events/test_ablation_prober.py`.
- Coordination: file a mnemonic-daemon PR for the per-request ablate
  flag before starting this work — otherwise shadow-daemon ops tax is
  high.

---

## Connective tissue

Both features feed the same timeline + triage surface. Their events
(`inconsistency_detected`, `side_effect_detected`) should get per-type
templates in `splice/templates/events/` with an inline 👎 button so the
user can one-click triage straight from the detected case. The watchlist
then accumulates real-world defects from three sources:

1. User-flagged wrongs (#1, already shipping)
2. Self-consistency inconsistencies (#3)
3. Ablation side-effects (#4)

Low-confidence (#2) doesn't write to the watchlist directly but
conditions the UI to highlight suspect answers so the user is more
likely to click 👎.

## Memory note to load on session start

When this session starts, the LLM should `recall` with query
"autonomous defect detection roadmap" to surface this design + the
shipped-features context. If `feat/autonomous-events` branch has been
merged, adapt paths accordingly — the core design above is
branch-agnostic.

## Suggested sequencing

1. Land mnemonic-daemon per-request `ablate` flag (1-2 days).
2. Build calibration sets for EXP-038 and EXP-039 (half-day each).
3. Ship #3 (self-consistency probe) first — no daemon changes needed
   if we stick to curated paraphrases. Smaller risk surface.
4. Ship #4 after the ablate flag lands.
5. After both ship, revisit the self-learning loop (EXP-035) — these
   two features are the defect-generation feed it needs.
