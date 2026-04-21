"""Paraphrase bank for the self-consistency probe.

The probe needs a way to take an ambient prompt the daemon just handled and
retrieve a semantically-equivalent paraphrase to re-ask. We deliberately
source paraphrases from a *curated* bank rather than LLM-generating them
(handoff Risk A: LLM-paraphrasers drift from the user's actual prompt
distribution and introduce bias the prober can't see).

The seed bank is the 50-defect library at
``studies/exp033_classifier_scale/defect_library.json`` — 7 hand-written
prompts per defect, 350 total. The bank groups prompts by defect-id so
"paraphrase of X" means "another prompt in the same defect cluster as X".

Retrieval: nearest-neighbor over sentence-transformer embeddings.
**Encoder choice is deliberately not MiniLM-L6-v2** (the router's encoder).
Feature #3 re-asks *the same question*, and its answer-similarity step
also needs an encoder; to avoid biasing the probe toward regions the
router handles well, we use ``BAAI/bge-small-en-v1.5`` here too
(EXP-038 pre-registered this choice).

The bank is lazy-built: encoding the 350 seed prompts is ~2s on CPU.
The singleton cache means the FastAPI app and the prober share one
instance. Call :func:`get_default_bank` from either.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

DEFAULT_LIBRARY_PATH = (
    Path(__file__).resolve().parents[2]
    / "studies"
    / "exp033_classifier_scale"
    / "defect_library.json"
)

DEFAULT_ENCODER_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True, slots=True)
class ParaphrasePair:
    """One seed prompt and a same-cluster paraphrase of it."""

    original: str
    paraphrase: str
    defect_id: int
    topic: str
    similarity: float


@dataclass
class _BankEntry:
    """Internal record: one prompt plus the defect-cluster it belongs to."""

    prompt: str
    defect_id: int
    topic: str


@dataclass
class ParaphraseBank:
    """Curated paraphrase bank with nearest-neighbor retrieval.

    Instances are immutable after ``_ensure_encoded`` is called. Retrieval
    is deterministic given the same seed set and encoder model.

    Attributes
    ----------
    entries
        Flat list of ``_BankEntry`` — one per prompt in the library.
    encoder_model
        Sentence-transformers model id used for similarity lookup.
    """

    entries: list[_BankEntry] = field(default_factory=list)
    encoder_model: str = DEFAULT_ENCODER_MODEL
    _embeddings: Any = field(default=None, repr=False)  # np.ndarray lazily
    _encoder: Any = field(default=None, repr=False)  # SentenceTransformer lazily

    def add_seed(self, prompt: str, defect_id: int, topic: str = "") -> None:
        """Append a prompt to the bank. Must be called before ``nearest``."""
        self.entries.append(_BankEntry(prompt=prompt, defect_id=defect_id, topic=topic))
        self._embeddings = None  # invalidate cached encoding

    def _ensure_encoded(self) -> None:
        if self._embeddings is not None:
            return
        if not self.entries:
            raise ValueError("paraphrase bank is empty; call add_seed() or load_from_library()")
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.encoder_model)
        texts = [e.prompt for e in self.entries]
        self._embeddings = self._encoder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def nearest(
        self,
        prompt: str,
        min_similarity: float = 0.60,
        exclude_exact: bool = True,
    ) -> ParaphrasePair | None:
        """Return the closest in-cluster paraphrase, or None.

        Parameters
        ----------
        prompt
            Query prompt to find a paraphrase for.
        min_similarity
            Cosine-similarity floor. If no entry clears it, return None —
            the query prompt is out of bank coverage. 0.60 is conservative
            enough to avoid pairing unrelated prompts but loose enough to
            catch genuine paraphrases.
        exclude_exact
            Skip entries whose prompt string is byte-identical to the query.
            Default True — re-asking the exact same question isn't a
            paraphrase.
        """
        import numpy as np

        self._ensure_encoded()
        encoder = self._encoder
        embeddings = self._embeddings

        query = encoder.encode([prompt], normalize_embeddings=True, show_progress_bar=False)
        sims = np.asarray(query @ embeddings.T)[0]  # shape: (n_entries,)

        if exclude_exact:
            for i, entry in enumerate(self.entries):
                if entry.prompt == prompt:
                    sims[i] = -1.0

        idx = int(np.argmax(sims))
        best = float(sims[idx])
        if best < min_similarity:
            return None
        entry = self.entries[idx]
        return ParaphrasePair(
            original=prompt,
            paraphrase=entry.prompt,
            defect_id=entry.defect_id,
            topic=entry.topic,
            similarity=best,
        )

    def nearest_k(
        self,
        prompt: str,
        k: int,
        min_similarity: float = 0.60,
        exclude_exact: bool = True,
    ) -> list[ParaphrasePair]:
        """Return up to ``k`` closest in-cluster paraphrases, in descending
        similarity order.

        Used by :class:`~crispr_lm.monitor.AblationProber` to build an
        N-of-M voting sample. Returns fewer than ``k`` entries if the bank
        doesn't have enough candidates clearing ``min_similarity``.
        """
        import numpy as np

        if k < 1:
            return []

        self._ensure_encoded()
        encoder = self._encoder
        embeddings = self._embeddings

        query = encoder.encode([prompt], normalize_embeddings=True, show_progress_bar=False)
        sims = np.asarray(query @ embeddings.T)[0]

        if exclude_exact:
            for i, entry in enumerate(self.entries):
                if entry.prompt == prompt:
                    sims[i] = -1.0

        order = np.argsort(-sims)
        out: list[ParaphrasePair] = []
        for idx in order:
            if len(out) >= k:
                break
            s = float(sims[idx])
            if s < min_similarity:
                break
            e = self.entries[int(idx)]
            out.append(
                ParaphrasePair(
                    original=prompt,
                    paraphrase=e.prompt,
                    defect_id=e.defect_id,
                    topic=e.topic,
                    similarity=s,
                )
            )
        return out

    def manifest_sha256(self) -> str:
        """SHA256 of the (prompt, defect_id) tuples — locks the seed set."""
        h = hashlib.sha256()
        for e in self.entries:
            h.update(e.prompt.encode("utf-8"))
            h.update(b"\x00")
            h.update(str(e.defect_id).encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()


def load_from_library(
    library_path: Path | str = DEFAULT_LIBRARY_PATH,
    encoder_model: str = DEFAULT_ENCODER_MODEL,
) -> ParaphraseBank:
    """Build a bank from the EXP-033 defect library JSON.

    Library schema: ``{"defects": [{"id": int, "topic": str,
    "prompts": [str, ...]}, ...]}``.
    """
    data = json.loads(Path(library_path).read_text(encoding="utf-8"))
    defects = data.get("defects", [])
    bank = ParaphraseBank(encoder_model=encoder_model)
    for defect in defects:
        did = int(defect["id"])
        topic = str(defect.get("topic", ""))
        for prompt in defect.get("prompts", []):
            bank.add_seed(prompt=str(prompt), defect_id=did, topic=topic)
    _log.info(
        "paraphrase_bank: loaded %d prompts across %d defects from %s",
        len(bank.entries),
        len(defects),
        library_path,
    )
    return bank


@lru_cache(maxsize=1)
def get_default_bank() -> ParaphraseBank:
    """Process-wide singleton bank, loaded from the default library path."""
    return load_from_library()
