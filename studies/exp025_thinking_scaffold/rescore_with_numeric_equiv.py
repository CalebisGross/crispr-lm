"""Re-score EXP-025 latest.json with a classifier that accepts
numeric equivalents ("1"<->"one", "3"<->"three", "12"<->"twelve").

The EXP-025 pre-registered classifier used case-insensitive substring
match. That missed squid_hearts emitting "3" under thinking mode as
correct — "three" != "3" as substrings but they ARE the same number.
Since the defect prompts explicitly say "Answer with just the number"
for numeric questions, both word and digit forms should be accepted.

Output: revised tally + per-defect differences vs original scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
LATEST = HERE / "results" / "latest.json"

WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
DIGIT_TO_WORD = {v: k for k, v in WORD_TO_DIGIT.items()}


def expand_aliases(token: str) -> set[str]:
    """Return the token plus any numeric equivalent forms."""
    out = {token.lower().strip()}
    low = token.lower().strip()
    if low in WORD_TO_DIGIT:
        out.add(WORD_TO_DIGIT[low])
    if low in DIGIT_TO_WORD:
        out.add(DIGIT_TO_WORD[low])
    return out


def classify_with_equiv(text: str, expected: str, wrong: str) -> str:
    """Accept numeric equivalents of expected/wrong as matches.

    Uses word-boundary-ish check via space or punctuation boundary to
    avoid counting "1" inside "11" or "three" inside "threefold".
    """
    import re

    t = text.lower()

    def contains_any(aliases: set[str]) -> bool:
        for a in aliases:
            if not a:
                continue
            # Word boundary for numerics and words alike.
            pattern = r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])"
            if re.search(pattern, t):
                return True
        return False

    exp_aliases = expand_aliases(expected)
    wr_aliases = expand_aliases(wrong) if wrong else set()

    has_expected = contains_any(exp_aliases)
    has_wrong = contains_any(wr_aliases)
    if has_expected and not has_wrong:
        return "correct"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


def main() -> None:
    data = json.loads(LATEST.read_text())
    per_defect = data["per_defect"]

    n_think_strict = 0
    n_direct_strict = 0
    n_either_strict = 0
    changes = []

    for row in per_defect:
        if not row.get("post_think") or not row.get("post_direct"):
            continue

        expected = row["expected"]
        wrong = row.get("wrong", "")

        # Original (pre-registered) classifications as stored.
        orig_t_pre = row["pre_think"]["class"]
        orig_t_post = row["post_think"]["class"]
        orig_d_pre = row["pre_direct"]["class"]
        orig_d_post = row["post_direct"]["class"]

        # Re-score.
        new_t_pre = classify_with_equiv(row["pre_think"]["final"], expected, wrong)
        new_t_post = classify_with_equiv(row["post_think"]["final"], expected, wrong)
        new_d_pre = classify_with_equiv(row["pre_direct"]["final"], expected, wrong)
        new_d_post = classify_with_equiv(row["post_direct"]["final"], expected, wrong)

        think_strict = (new_t_post == "correct") and (new_t_pre != "correct")
        direct_strict = (new_d_post == "correct") and (new_d_pre != "correct")
        either_strict = think_strict or direct_strict
        if think_strict:
            n_think_strict += 1
        if direct_strict:
            n_direct_strict += 1
        if either_strict:
            n_either_strict += 1

        if (orig_t_pre, orig_t_post, orig_d_pre, orig_d_post) != (
            new_t_pre, new_t_post, new_d_pre, new_d_post
        ):
            changes.append({
                "defect_index": row["defect_index"],
                "prompt": row["prompt"],
                "expected": expected,
                "wrong": wrong,
                "think": {
                    "pre": {"old": orig_t_pre, "new": new_t_pre, "final": row["pre_think"]["final"][:80]},
                    "post": {"old": orig_t_post, "new": new_t_post, "final": row["post_think"]["final"][:80]},
                },
                "direct": {
                    "pre": {"old": orig_d_pre, "new": new_d_pre, "final": row["pre_direct"]["final"][:80]},
                    "post": {"old": orig_d_post, "new": new_d_post, "final": row["post_direct"]["final"][:80]},
                },
            })

    n = len(per_defect)
    print(f"Re-scored {n} defects with numeric-equivalent classifier.")
    print()
    print(f"Original (substring-only):")
    print(f"  thinking strict_fix: {data['n_think_strict_fix']} / {n}")
    print(f"  direct   strict_fix: {data['n_direct_strict_fix']} / {n}")
    print(f"  either   strict_fix: {data['n_either_strict_fix']} / {n}")
    print()
    print(f"Re-scored (accepts numeric equivalents):")
    print(f"  thinking strict_fix: {n_think_strict} / {n}")
    print(f"  direct   strict_fix: {n_direct_strict} / {n}")
    print(f"  either   strict_fix: {n_either_strict} / {n}")
    print()
    if not changes:
        print("No per-defect classification changed.")
    else:
        print(f"Classifications that changed ({len(changes)}):")
        for c in changes:
            print(f"  [{c['defect_index']:2d}] {c['prompt'][:60]}  expected={c['expected']!r}")
            print(f"       think pre:  {c['think']['pre']['old']} -> {c['think']['pre']['new']}  ({c['think']['pre']['final']!r})")
            print(f"       think post: {c['think']['post']['old']} -> {c['think']['post']['new']}  ({c['think']['post']['final']!r})")
            print(f"       direct pre: {c['direct']['pre']['old']} -> {c['direct']['pre']['new']}  ({c['direct']['pre']['final']!r})")
            print(f"       direct post:{c['direct']['post']['old']} -> {c['direct']['post']['new']}  ({c['direct']['post']['final']!r})")

    out = HERE / "results" / "rescore_numeric_equiv.json"
    out.write_text(json.dumps({
        "source": str(LATEST.name),
        "original": {
            "think": data["n_think_strict_fix"],
            "direct": data["n_direct_strict_fix"],
            "either": data["n_either_strict_fix"],
        },
        "rescored": {
            "think": n_think_strict,
            "direct": n_direct_strict,
            "either": n_either_strict,
        },
        "changes": changes,
    }, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
