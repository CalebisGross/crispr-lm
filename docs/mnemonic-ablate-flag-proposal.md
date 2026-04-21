# Proposal: per-request spoke-ablation flag on mnemonic `/api/v1/complete`

**Author:** Opus 4.7 session 2026-04-19
**Target repo:** [appsprout-dev/mnemonic](https://github.com/AppSprout-dev/mnemonic)
**Consumer:** CRISPR-LM Feature #4 (gate-bias ablation disagreement, EXP-039)

## Problem

Feature #4 of the autonomous defect detection roadmap ([handoff](handoff-autonomous-detection-2026-04-19.md)) needs a side-by-side completion: one with the current spoke stack active, one with spokes silenced, same prompt, same daemon. If the two answers disagree on a prompt not covered by the spoke library, that's a candidate *regression* — the spokes changed behavior we didn't intend to change.

The current `/api/v1/complete` endpoint does not expose any spoke control. The only lever is the process-wide `SetSpokeGateBias` on the `SpokeEditor` interface — mutating it from the caller would corrupt concurrent traffic.

The crispr-lm handoff pre-scoped two implementation paths:

1. **Per-request `ablate` flag** on `/complete` (this proposal).
2. **Shadow daemon** — a second mnemonic process, same weights, no spokes, on a different port.

Option 2 doubles VRAM on the 7800 XT (16 GB), which is already tight for the 4B-class model that `feat/autonomous-events` runs on. Option 1 is substantially cheaper to build and operate.

## Proposed API

Extend `completeRequest` in [internal/api/routes/complete.go](https://github.com/AppSprout-dev/mnemonic/blob/main/internal/api/routes/complete.go):

```go
type completeRequest struct {
    Prompt         string              `json:"prompt,omitempty"`
    Messages       []llm.Message       `json:"messages,omitempty"`
    System         string              `json:"system,omitempty"`
    MaxTokens      int                 `json:"max_tokens,omitempty"`
    Temperature    float32             `json:"temperature,omitempty"`
    ResponseFormat *llm.ResponseFormat `json:"response_format,omitempty"`

    // NEW ↓ — zero out gate_biases on specific layers for the duration of
    // this request, then restore the prior values. Empty list + true means
    // "ablate all layers that currently have a non-zero gate bias".
    // Default false → behavior identical to today.
    Ablate        bool  `json:"ablate,omitempty"`
    AblateLayers  []int `json:"ablate_layers,omitempty"`
}
```

Response body adds an `ablated_layers` field so the caller can confirm what actually happened:

```json
{
  "content": "...",
  "ablated_layers": [4, 5, 6, 7, 8, 12],
  ...
}
```

## Concurrency model

The key constraint: other `/complete` traffic continues while an ablate-flagged request is in flight. A naive `Set → Complete → Restore` pattern would corrupt the spoke state for any concurrent caller.

**Proposed fix:** a single reader/writer mutex on the `SpokeEditor`:

- **Normal `/complete` (ablate=false):** takes the *reader* lock. Many can hold it at once.
- **Ablate-flagged `/complete`:** takes the *writer* lock. Blocks new readers until the request finishes + state is restored.
- **`/api/v1/splice/edit` and `/api/v1/splice/tensor`:** also take the *writer* lock (these are already mutating).

This serializes ablate-flagged completions against other mutations but does not block the much more common non-ablate traffic. Ablate calls are rare (once per N ambient prompts in EXP-039, mirroring the 1-in-20 rate from EXP-038).

Implementation sketch:

```go
// internal/llm/provider.go
type SpokeEditor interface {
    // existing methods unchanged …
    SnapshotAndZero(layers []int) (restore func(), err error)  // NEW
    ListNonZeroGateBiasLayers() ([]int, error)                 // NEW, helper
}
```

The `restore` closure holds the captured prior values; calling it puts them back. It is idempotent and thread-safe (writer-lock held throughout).

Inside `HandleComplete`, if `req.Ablate`:

```go
layers := req.AblateLayers
if len(layers) == 0 {
    layers, _ = se.ListNonZeroGateBiasLayers()
}
restore, err := se.SnapshotAndZero(layers)
if err != nil { … }
defer restore()
resp, err := provider.Complete(ctx, …)
```

The existing `provider.Complete` path is untouched — the ablate envelope is entirely in the route handler.

## Tests to add

- **Unit:** `SnapshotAndZero` restores exact prior values even on panic in the wrapped block.
- **Unit:** `ListNonZeroGateBiasLayers` returns only layers with non-zero biases (so ablate-all doesn't pointlessly no-op zeroed layers).
- **Integration (llama.cpp backend):** with a minimally-spoked test model, observe that `ablate=true` produces a different `content` than `ablate=false` on a deliberately-edited prompt, and the second `ablate=false` request sees the original spoked behavior (restore worked).
- **Concurrency:** two goroutines, one ablate-flagged and one plain, don't corrupt state (fuzz 100 iterations).
- **Response shape:** `ablated_layers` echoes what was zeroed.

## Rollout

1. Merge behind a default-off behavior — existing consumers see zero change because the new fields are optional with `false` / empty defaults.
2. Wire into crispr-lm's `AblationProber` (new class in `crispr_lm/monitor/`) once the flag lands.
3. Pre-register **EXP-039** per the handoff (gate-bias ablation disagreement as regression signal) with N-of-M voting from the start — don't repeat the EXP-038 mistake of assuming clean cosine separation.

## Out of scope for this PR

- `ablate_all_except [ids...]` for selective per-spoke ablation — EXP-039 Risk B would benefit but adds scope; defer to a follow-up.
- Surfacing ablation controls in the mnemonic forum/admin GUI — not needed for the crispr-lm automation path.
- Streaming completions under ablate — EXP-039 only uses non-streaming `/complete`.

## References

- CRISPR-LM handoff: [docs/handoff-autonomous-detection-2026-04-19.md](handoff-autonomous-detection-2026-04-19.md), sections "Feature #4" and "Infrastructure prerequisite".
- CRISPR-LM EXP-038 PARTIAL verdict: [experiments/registry.md](../experiments/registry.md) — cautionary tale for why EXP-039's comparator needs to be designed past a single cosine threshold.
- mnemonic SpokeEditor interface: [internal/llm/provider.go](https://github.com/AppSprout-dev/mnemonic/blob/main/internal/llm/provider.go#L141-L146).
- mnemonic /complete handler: [internal/api/routes/complete.go](https://github.com/AppSprout-dev/mnemonic/blob/main/internal/api/routes/complete.go).
