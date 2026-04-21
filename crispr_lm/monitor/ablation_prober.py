"""AblationProber: gate-bias ablation disagreement on ambient prompts.

This is Feature #4 of the autonomous defect detection roadmap. On sampled
ambient prompts it issues a paired completion against the mnemonic
daemon — one with the spoke stack active (``ablate=false``) and one with
gate_biases zeroed (``ablate=true``). If the two answers disagree on a
prompt not covered by the spoke library, that's a candidate *regression*:
the spokes changed behavior we didn't intend to change.

N-of-M voting (EXP-038 lesson). The disagreement signal is voted over
M paraphrase variants of the sampled prompt. An
:class:`~crispr_lm.events.AblationDisagreement` event only fires when
≥ K of M variants disagree under the EXP-038c substring-override
comparator. Single-pair evidence would repeat the PARTIAL verdict of
EXP-038: overlapping tails, under-calibrated FPR.

Requires a mnemonic-side ``ablate`` flag on ``/api/v1/complete``
(proposal: ``docs/mnemonic-ablate-flag-proposal.md``). Until that lands
the prober is driven by an injectable :class:`AblateClientProto`; tests
exercise both voting paths with mocked clients.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from crispr_lm.events import AblationDisagreement, EventBus, get_default_bus
from crispr_lm.monitor.consistency_prober import substring_override
from crispr_lm.monitor.paraphrase_bank import ParaphraseBank, get_default_bank
from crispr_lm.monitor.prober import strip_thinking

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AblateResponse:
    """Daemon response to an ablate-flagged ``/complete`` call.

    ``ablated_layers`` echoes the layers the daemon actually zeroed (may
    differ from the request's ``ablate_layers`` — e.g. when the request
    omits layers and the daemon falls back to "all non-zero").
    """

    content: str
    ablated_layers: list[int]


class AblateClientProto(Protocol):
    """Minimal interface the prober needs from a mnemonic client.

    Any adapter exposing these methods — real HTTP client, test mock,
    in-process shim — can drive the prober. Kept narrow on purpose so
    the prober is trivially testable without a running daemon.
    """

    def is_ready(self) -> bool: ...

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str: ...

    def complete_ablated(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 400,
        ablate_layers: list[int] | None = None,
    ) -> AblateResponse: ...


DEFAULT_SAMPLE_RATE = 50  # 1-in-50 ambient prompts (writer lock is expensive)
DEFAULT_N_VARIANTS = 3  # M in N-of-M (original + M-1 paraphrases)
DEFAULT_DISAGREEMENT_THRESHOLD = 2  # K in N-of-M
DEFAULT_SYSTEM_PROMPT = "<|think|>\nAnswer concisely."


def _hash_triple(prompt: str, normal: str, ablated: str) -> str:
    h = hashlib.sha256()
    for part in (prompt, normal, ablated):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


@dataclass
class VariantOutcome:
    """One (prompt_variant, normal, ablated) comparison inside a probe."""

    prompt: str
    answer_normal: str
    answer_ablated: str
    disagreed: bool

    def to_summary(self, trunc: int = 200) -> dict[str, object]:
        return {
            "prompt": self.prompt[:trunc],
            "answer_normal": self.answer_normal[:trunc],
            "answer_ablated": self.answer_ablated[:trunc],
            "disagreed": self.disagreed,
        }


@dataclass
class AblationResult:
    """Outcome of one :meth:`AblationProber.maybe_probe` call."""

    sampled: bool = False
    probed: bool = False
    emitted: bool = False
    reason: str = ""
    n_variants_checked: int = 0
    n_variants_disagreed: int = 0
    ablated_layers: list[int] = field(default_factory=list)
    variants: list[VariantOutcome] = field(default_factory=list)


class AblationProber:
    """Gate-bias ablation disagreement probe with N-of-M voting.

    Parameters
    ----------
    client_factory
        Zero-arg callable returning an :class:`AblateClientProto`. Invoked
        lazily per probe so the prober tolerates daemon restarts /
        reconnects.
    bus
        Event bus to emit ``AblationDisagreement`` on. Defaults to the
        process-wide bus.
    bank
        Paraphrase bank used to source variant prompts for voting.
        Defaults to the EXP-033 library singleton.
    sample_rate
        Sample 1-in-N ambient prompts. Default 50 — double the consistency
        probe's 20 because each ablate probe holds the writer lock twice
        (normal + ablated) per variant.
    n_variants
        M in the N-of-M voting rule. The original prompt plus up to
        ``n_variants - 1`` paraphrase neighbors. Must be ≥ 1.
    disagreement_threshold
        K in the N-of-M voting rule. An event fires iff at least K of the
        M variants disagree under ``substring_override``. Must be in
        [1, n_variants].
    ablate_layers
        Optional explicit layer list to zero. ``None`` (default) asks the
        daemon to ablate all layers currently holding a non-zero gate
        bias — which is the typical EXP-039 protocol (zero the whole
        active stack, not a single-layer probe).
    system_prompt
        System prompt for both paired calls; identical across the pair
        so the only variable is the ablate flag.
    """

    def __init__(
        self,
        client_factory: Callable[[], AblateClientProto],
        bus: EventBus | None = None,
        bank: ParaphraseBank | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        n_variants: int = DEFAULT_N_VARIANTS,
        disagreement_threshold: int = DEFAULT_DISAGREEMENT_THRESHOLD,
        ablate_layers: list[int] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if sample_rate < 1:
            raise ValueError(f"sample_rate must be >= 1, got {sample_rate}")
        if n_variants < 1:
            raise ValueError(f"n_variants must be >= 1, got {n_variants}")
        if not 1 <= disagreement_threshold <= n_variants:
            raise ValueError(
                f"disagreement_threshold must be in [1, {n_variants}], got {disagreement_threshold}"
            )
        self.client_factory = client_factory
        self.bus = bus or get_default_bus()
        self.bank = bank
        self.sample_rate = sample_rate
        self.n_variants = n_variants
        self.disagreement_threshold = disagreement_threshold
        self.ablate_layers = ablate_layers
        self.system_prompt = system_prompt
        self._call_count = 0
        self._seen_triples: set[str] = set()

    # ── public API ───────────────────────────────────────────────────────

    def maybe_probe(self, prompt: str) -> AblationResult:
        """Consider running an ablation probe on this ambient prompt.

        Called by the app after every user-facing answer. Returns an
        :class:`AblationResult` describing what happened.
        """
        self._call_count += 1
        sampled = self._call_count % self.sample_rate == 0
        result = AblationResult(sampled=sampled)

        if not sampled:
            result.reason = "not-sampled"
            return result

        variants = self._collect_variants(prompt)
        if len(variants) < self.n_variants:
            result.reason = f"insufficient-paraphrases ({len(variants)}/{self.n_variants})"
            return result

        try:
            client = self.client_factory()
            if not client.is_ready():
                result.reason = "daemon-not-ready"
                return result
        except Exception as exc:  # noqa: BLE001
            result.reason = f"client-error: {exc}"
            return result

        outcomes: list[VariantOutcome] = []
        ablated_layers: list[int] = []
        for variant_prompt in variants:
            try:
                raw_normal = client.complete(variant_prompt, system=self.system_prompt)
                raw_ablated_resp = client.complete_ablated(
                    variant_prompt,
                    system=self.system_prompt,
                    ablate_layers=self.ablate_layers,
                )
            except Exception as exc:  # noqa: BLE001
                result.reason = f"daemon-error: {exc}"
                _log.warning("ablation: daemon error: %s", exc)
                return result
            normal = strip_thinking(raw_normal)
            ablated = strip_thinking(raw_ablated_resp.content)
            if raw_ablated_resp.ablated_layers and not ablated_layers:
                ablated_layers = list(raw_ablated_resp.ablated_layers)
            disagreed = not substring_override(normal, ablated)
            outcomes.append(
                VariantOutcome(
                    prompt=variant_prompt,
                    answer_normal=normal,
                    answer_ablated=ablated,
                    disagreed=disagreed,
                )
            )

        result.probed = True
        result.variants = outcomes
        result.ablated_layers = ablated_layers
        result.n_variants_checked = len(outcomes)
        result.n_variants_disagreed = sum(1 for o in outcomes if o.disagreed)

        # Dedup on the *original* prompt's answer pair; repeated probes of
        # the same disagreement on the same topic should fire once.
        head = outcomes[0]
        triple_hash = _hash_triple(prompt, head.answer_normal, head.answer_ablated)
        if triple_hash in self._seen_triples:
            result.reason = "dedup"
            return result
        self._seen_triples.add(triple_hash)

        if result.n_variants_disagreed < self.disagreement_threshold:
            result.reason = (
                f"below-threshold ({result.n_variants_disagreed}/{self.disagreement_threshold})"
            )
            return result

        defect_id, topic = self._lookup_topic(prompt)
        self.bus.emit(
            AblationDisagreement(
                run_id=f"ablation-{triple_hash}",
                prompt=prompt,
                answer_normal=head.answer_normal[:500],
                answer_ablated=head.answer_ablated[:500],
                ablated_layers=ablated_layers,
                n_variants_checked=result.n_variants_checked,
                n_variants_disagreed=result.n_variants_disagreed,
                variant_summaries=[o.to_summary() for o in outcomes],
                defect_id=defect_id,
                topic=topic,
            )
        )
        result.emitted = True
        result.reason = "emitted"
        _log.info(
            "ablation: DISAGREE %d/%d topic=%s",
            result.n_variants_disagreed,
            result.n_variants_checked,
            topic,
        )
        return result

    # ── internals ────────────────────────────────────────────────────────

    def _collect_variants(self, prompt: str) -> list[str]:
        """Gather up to ``n_variants`` prompt variants: original + nearest."""
        if self.n_variants == 1:
            return [prompt]
        bank = self.bank if self.bank is not None else get_default_bank()
        neighbors = bank.nearest_k(prompt, k=self.n_variants - 1)
        variants = [prompt]
        variants.extend(p.paraphrase for p in neighbors)
        return variants

    def _lookup_topic(self, prompt: str) -> tuple[int, str]:
        """Best-effort defect-cluster lookup for metadata. Returns (-1, "")
        when the prompt is out of bank coverage."""
        bank = self.bank if self.bank is not None else get_default_bank()
        pair = bank.nearest(prompt)
        if pair is None:
            return -1, ""
        return pair.defect_id, pair.topic
