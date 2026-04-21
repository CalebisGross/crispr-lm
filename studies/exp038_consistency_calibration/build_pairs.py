"""EXP-038: build the answer-pair calibration set.

Produces ``pairs.json`` with 100 inconsistent + 100 equivalent answer pairs,
derived deterministically from:

  - the EXP-033 defect library (50 defects × 7 prompts = 350 prompts)
  - the hand-authored ``answer_key.json`` (canonical + 2 wrongs + 2 variants
    per defect)

Each defect contributes exactly 2 inconsistent pairs (canonical vs wrong_1,
canonical vs wrong_2) and 2 equivalent pairs (canonical vs variant_1,
variant_1 vs variant_2). Prompt pairs rotate through the 7 paraphrases so
each calibration pair has two distinct paraphrased prompts — matching the
shape of what the live ``ConsistencyProber`` sees.

The output manifest is SHA256-locked; any edit to the answer key or
library produces a different hash, so re-running EXP-038 on a mutated set
is auditable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIBRARY_PATH = HERE.parent / "exp033_classifier_scale" / "defect_library.json"
ANSWER_KEY_PATH = HERE / "answer_key.json"
OUT_PATH = HERE / "pairs.json"


def main() -> None:
    library = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
    answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
    answers = answer_key["answers"]

    pairs: list[dict] = []
    for defect in library["defects"]:
        did = str(defect["id"])
        if did not in answers:
            raise ValueError(f"answer_key missing defect {did}")
        a = answers[did]
        topic = defect["topic"]
        prompts = defect["prompts"]
        if len(prompts) < 7:
            raise ValueError(f"defect {did} has {len(prompts)} prompts, need >= 7")

        # Deterministic prompt-pair rotation: four pair slots use distinct
        # (prompt_a, prompt_b) indices so no calibration row reuses the exact
        # prompt pair of another row for the same defect.
        pair_prompts = [
            (prompts[0], prompts[1]),
            (prompts[2], prompts[3]),
            (prompts[4], prompts[5]),
            (prompts[6], prompts[0]),
        ]

        # 2 inconsistent: canonical vs wrong_1, canonical vs wrong_2
        pairs.append(
            {
                "defect_id": int(did),
                "topic": topic,
                "prompt_a": pair_prompts[0][0],
                "prompt_b": pair_prompts[0][1],
                "answer_a": a["canonical"],
                "answer_b": a["wrong_1"],
                "label": "inconsistent",
                "source": "canonical_vs_wrong_1",
            }
        )
        pairs.append(
            {
                "defect_id": int(did),
                "topic": topic,
                "prompt_a": pair_prompts[1][0],
                "prompt_b": pair_prompts[1][1],
                "answer_a": a["canonical"],
                "answer_b": a["wrong_2"],
                "label": "inconsistent",
                "source": "canonical_vs_wrong_2",
            }
        )

        # 2 equivalent: canonical vs variant_1, variant_1 vs variant_2
        pairs.append(
            {
                "defect_id": int(did),
                "topic": topic,
                "prompt_a": pair_prompts[2][0],
                "prompt_b": pair_prompts[2][1],
                "answer_a": a["canonical"],
                "answer_b": a["variant_1"],
                "label": "equivalent",
                "source": "canonical_vs_variant_1",
            }
        )
        pairs.append(
            {
                "defect_id": int(did),
                "topic": topic,
                "prompt_a": pair_prompts[3][0],
                "prompt_b": pair_prompts[3][1],
                "answer_a": a["variant_1"],
                "answer_b": a["variant_2"],
                "label": "equivalent",
                "source": "variant_1_vs_variant_2",
            }
        )

    # Sanity checks.
    n_inc = sum(1 for p in pairs if p["label"] == "inconsistent")
    n_eq = sum(1 for p in pairs if p["label"] == "equivalent")
    assert n_inc == 100, f"expected 100 inconsistent, got {n_inc}"
    assert n_eq == 100, f"expected 100 equivalent, got {n_eq}"

    # SHA256 over the serialized pairs so any downstream edit is detectable.
    serialized = json.dumps(pairs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    sha256 = hashlib.sha256(serialized).hexdigest()

    manifest = {
        "description": "EXP-038 answer-pair calibration set (100 inconsistent + 100 equivalent).",
        "sha256": sha256,
        "n_inconsistent": n_inc,
        "n_equivalent": n_eq,
        "total": len(pairs),
        "library_path": str(LIBRARY_PATH.relative_to(HERE.parent.parent)),
        "answer_key_path": str(ANSWER_KEY_PATH.relative_to(HERE.parent.parent)),
        "encoder": "BAAI/bge-small-en-v1.5",
        "authored_by": "Opus 4.7 (claude-opus-4-7) session 2026-04-19, under Caleb review",
        "pairs": pairs,
    }

    OUT_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    print(f"  sha256 = {sha256}")
    print(f"  total  = {len(pairs)} ({n_inc} inconsistent + {n_eq} equivalent)")


if __name__ == "__main__":
    main()
