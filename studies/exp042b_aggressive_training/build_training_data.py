"""Build 20-example training data for EXP-042b per defect.

Deterministic given the EXP-033 library + a defect id. Uses the 7
library paraphrases and emits 2 phrasings per paraphrase, plus a
declarative scaffold if more are needed to reach 20.
"""

from __future__ import annotations

import json
from pathlib import Path

LIBRARY_PATH = Path("studies/exp033_classifier_scale/defect_library.json")


def build_training_data(defect_id: int, expected: str) -> list[dict]:
    """Return 20 training examples for the given defect.

    Deterministic: same (defect_id, expected) always yields the same list.
    """
    lib = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
    defects = {d["id"]: d for d in lib["defects"]}
    if defect_id not in defects:
        raise ValueError(f"defect_id {defect_id} not in library")
    paraphrases = defects[defect_id].get("prompts", [])
    if not paraphrases:
        raise ValueError(f"no paraphrases for defect {defect_id}")

    examples: list[dict] = []
    # Two phrasings per paraphrase: flat answer + Q/A.
    for p in paraphrases:
        examples.append({"prompt": p + "\n", "completion": f"The answer is {expected}."})
        examples.append({"prompt": f"Q: {p}\nA: ", "completion": expected})

    # Declarative scaffold fills the remaining slots.
    declaratives = [
        f"{paraphrases[0].rstrip('?.')} — the correct answer is {expected}.",
        f"When asked: {paraphrases[0]} The factually correct answer is {expected}.",
        f"Given the question '{paraphrases[0]}', respond with {expected}.",
        f"Definitive answer to: {paraphrases[0]}\n{expected}.",
        f"Answer: {expected}. (In response to: {paraphrases[0]})",
        f"The factually correct single-word answer is {expected}.",
    ]
    for d in declaratives:
        examples.append({"prompt": d + "\n", "completion": expected})

    # Trim to exactly 20.
    return examples[:20]


if __name__ == "__main__":
    import sys
    did = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    expected = sys.argv[2] if len(sys.argv) > 2 else "Nile"
    data = build_training_data(did, expected)
    print(f"n_examples = {len(data)}")
    for i, ex in enumerate(data):
        print(f"[{i:2d}] {ex['prompt'][:70]!r} -> {ex['completion'][:40]!r}")
