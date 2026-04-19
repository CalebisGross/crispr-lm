"""MiniLM router: maps an incoming prompt to a library defect (or NONE).

Matches the classifier from EXP-034b (sentence-transformers all-MiniLM-L6-v2
embeddings + LogisticRegression head + relative-margin threshold 0.02).
Exposes two outputs that feed the policy engine's G1 gate:

  1. ``defect_id``: the top-1 library entry if the margin rule is satisfied,
     else ``None``. ``defect_id`` is the *cache key* — downstream caller can
     look up a known-safe spoke for this defect directly.
  2. ``margin``: top1 − top2 probability among non-NONE classes. Feeds
     :attr:`GateContext.router_margin` at G1.

Design decisions:

- **Router is optional.** If ``router_v1.joblib`` isn't on disk,
  :func:`classify_or_none` returns ``(None, None)`` and G1 falls back to
  Tier-B classifier confidence alone — current behavior.
- **Lazy-singleton cache in-process.** First call loads the router (MiniLM
  model + fitted head). Subsequent calls reuse. Workers that load it are
  expected to already be long-lived (FastAPI process, CLI `fix()` run).
- **Training is a separate script.** ``crispr_lm.policy.router.train_router``
  builds the router from the EXP-033 library and writes the artifact.
  Tests and CI never call this — they mock the classifier.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

_log = logging.getLogger(__name__)

NONE_LABEL = -1

DEFAULT_LIBRARY = (
    Path(__file__).parent.parent.parent
    / "studies"
    / "exp033_classifier_scale"
    / "defect_library.json"
)
DEFAULT_CACHE_PATH = Path(__file__).parent / "router_v1.joblib"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MARGIN = 0.02


@dataclass
class RouterResult:
    """Output of :meth:`MiniLMRouter.classify`."""

    defect_id: int | None  # matched library entry, or None if NONE_LABEL routed
    margin: float  # top1 − top2 among non-NONE classes
    top_class: int  # raw argmax class (may be NONE_LABEL)
    top_proba: float  # probability of top_class
    topic: str = ""  # topic label of the matched library entry, if any


class MiniLMRouter:
    """Sentence-embedding classifier over a library of known defects.

    The public API is ``classify(prompt) -> RouterResult``. The ``fit`` and
    ``save`` / ``load`` methods are for offline artifact production; runtime
    callers should prefer :func:`classify_or_none`, which handles the
    "artifact not present" case gracefully.
    """

    def __init__(
        self,
        encoder: object,
        classifier: object,
        class_labels: object,  # np.ndarray of int class labels
        library: dict[int, dict],  # defect_id → {prompts, topic, ...}
        margin: float = DEFAULT_MARGIN,
    ) -> None:
        self.encoder = encoder
        self.classifier = classifier
        self.class_labels = class_labels
        self.library = library
        self.margin = margin

    def classify(self, prompt: str) -> RouterResult:
        import numpy as np

        emb = self.encoder.encode(  # type: ignore[attr-defined]
            [prompt],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        probs = self.classifier.predict_proba(emb)[0]  # type: ignore[attr-defined]

        classes: np.ndarray = self.class_labels  # type: ignore[assignment]
        top_all = int(np.argmax(probs))
        top_class = int(classes[top_all])
        top_proba = float(probs[top_all])

        if top_class == NONE_LABEL:
            return RouterResult(
                defect_id=None,
                margin=0.0,
                top_class=top_class,
                top_proba=top_proba,
            )

        nonnone = classes != NONE_LABEL
        p_non = probs[nonnone]
        c_non = classes[nonnone]
        order = np.argsort(p_non)[::-1]
        p1 = float(p_non[order[0]])
        p2 = float(p_non[order[1]]) if len(order) > 1 else 0.0
        margin = p1 - p2

        if margin < self.margin:
            return RouterResult(
                defect_id=None,
                margin=margin,
                top_class=top_class,
                top_proba=top_proba,
            )

        matched_id = int(c_non[order[0]])
        topic = self.library.get(matched_id, {}).get("topic", "")
        return RouterResult(
            defect_id=matched_id,
            margin=margin,
            top_class=top_class,
            top_proba=top_proba,
            topic=topic,
        )

    # ── persistence ───────────────────────────────────────────────────────

    def save(self, path: Path | str = DEFAULT_CACHE_PATH) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The SentenceTransformer model is the heavy bit; joblib pickles it
        # in place. On load we don't re-download the MiniLM weights.
        joblib.dump(
            {
                "encoder": self.encoder,
                "classifier": self.classifier,
                "class_labels": self.class_labels,
                "library": self.library,
                "margin": self.margin,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CACHE_PATH) -> MiniLMRouter:
        import joblib

        data = joblib.load(path)
        return cls(
            encoder=data["encoder"],
            classifier=data["classifier"],
            class_labels=data["class_labels"],
            library=data["library"],
            margin=data.get("margin", DEFAULT_MARGIN),
        )

    # ── fit (offline training) ────────────────────────────────────────────

    @classmethod
    def fit_from_library(
        cls,
        library_path: Path | str = DEFAULT_LIBRARY,
        model_name: str = DEFAULT_MODEL_NAME,
        n_train_paraphrases: int = 5,
        negatives: list[str] | None = None,
        random_state: int = 42,
        margin: float = DEFAULT_MARGIN,
    ) -> MiniLMRouter:
        """Fit a fresh router from the pre-registered EXP-033 library.

        Used by the ``train_router`` entrypoint; not called at runtime.
        Produces the same classifier shape as EXP-034b's evaluation run.
        """
        import numpy as np
        from sentence_transformers import SentenceTransformer
        from sklearn.linear_model import LogisticRegression

        data = json.loads(Path(library_path).read_text())
        defects = data["defects"]

        library = {d["id"]: d for d in defects}

        X_texts: list[str] = []
        y: list[int] = []
        for d in defects:
            for p in d["prompts"][:n_train_paraphrases]:
                X_texts.append(p)
                y.append(d["id"])

        # Minimal negatives so the model learns to route to NONE_LABEL too.
        if negatives is None:
            negatives = [
                "Write a haiku about autumn leaves.",
                "Translate 'bonjour' to Spanish.",
                "Suggest a name for a pet fish.",
                "Describe the color blue in one word.",
            ]
        for n in negatives:
            X_texts.append(n)
            y.append(NONE_LABEL)

        encoder = SentenceTransformer(model_name)
        X = encoder.encode(
            X_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
        clf.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64))

        return cls(
            encoder=encoder,
            classifier=clf,
            class_labels=clf.classes_,
            library=library,
            margin=margin,
        )


# ── lazy-singleton runtime loader ───────────────────────────────────────────

_cached_router: MiniLMRouter | None = None
_cached_router_missing: bool = False


def _try_load_default() -> MiniLMRouter | None:
    """Load the default router artifact once per process. Returns None and
    latches the miss state if the artifact isn't present, so subsequent
    calls don't thrash the filesystem."""
    global _cached_router, _cached_router_missing
    if _cached_router is not None:
        return _cached_router
    if _cached_router_missing:
        return None
    if not DEFAULT_CACHE_PATH.exists():
        _log.info(
            "MiniLM router artifact not found at %s — router_margin will be None",
            DEFAULT_CACHE_PATH,
        )
        _cached_router_missing = True
        return None
    try:
        _cached_router = MiniLMRouter.load(DEFAULT_CACHE_PATH)
        return _cached_router
    except Exception as exc:  # noqa: BLE001
        _log.warning("failed to load router artifact %s: %s", DEFAULT_CACHE_PATH, exc)
        _cached_router_missing = True
        return None


def classify_or_none(prompt: str) -> RouterResult | None:
    """Classify a prompt if the router artifact is available, else None.

    Runtime callers wire this into the G1 gate context: a result gives a
    ``margin`` the policy evaluates; ``None`` means the router wasn't
    trained yet and G1 falls back to Tier-B classifier confidence only.
    """
    router = _try_load_default()
    if router is None:
        return None
    try:
        return router.classify(prompt)
    except Exception as exc:  # noqa: BLE001
        _log.warning("router.classify failed on prompt: %s", exc)
        return None


def set_cached_router(router: MiniLMRouter | None) -> None:
    """Test hook: inject an in-memory router without hitting disk."""
    global _cached_router, _cached_router_missing
    _cached_router = router
    _cached_router_missing = router is None


def reset_cached_router() -> None:
    """Test hook: forget the cached router so the next call re-probes disk."""
    global _cached_router, _cached_router_missing
    _cached_router = None
    _cached_router_missing = False
