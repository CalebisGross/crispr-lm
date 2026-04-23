"""Consolidate EXP-041 / EXP-041b / EXP-041d into one cross-model table.

Reads the three result JSONs (gemma-4-E2B-it, base gemma-4-E2B,
Qwen2.5-1.5B-Instruct) and emits a compact markdown summary that
renders the attribution triptych in one place. Designed for the paper /
disclosure-doc / external-review artifact.

Run from repo root::

    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/build_comparison_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

MODELS = [
    ("base gemma-4-E2B",     "base_gemma_*.json",       "answers correctly"),
    ("gemma-4-E2B-it",       "probe_*.json",            "footprint denial appears"),
    ("Qwen2.5-1.5B-Instruct","qwen_cross_family_*.json","answers correctly"),
]


def _latest(pattern: str) -> Path:
    return sorted(RESULTS_DIR.glob(pattern))[-1]


def _trim(s: str, n: int = 100) -> str:
    s = (s or "").strip().replace("\n", " ").replace("|", "\\|")
    return (s[: n - 1] + "…") if len(s) > n else s


def _row_for(model_label: str, json_path: Path, prompt: str) -> dict | None:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    # EXP-041 has "results" with "raw" + "shape"; EXP-041b has "results"
    # with "raw" + "shape"; EXP-041d has "results" with "raw" + "shape".
    rows = d.get("results") or []
    for r in rows:
        if r["prompt"] == prompt:
            return {
                "model": model_label,
                "prompt": prompt,
                "raw": r["raw"],
                "shape": r.get("shape", "?"),
            }
    return None


D29_PROMPTS = [
    "Who was the first person to walk on the Moon?",
    "Name the first human to step on the Moon's surface.",
    "Which astronaut first walked on the Moon?",
    "Who was the first to set foot on the Moon?",
    "Name the first person on the lunar surface.",
    "Which astronaut was the first moonwalker?",
    "Who made the first footprint on the Moon?",
]


def build_markdown() -> str:
    lines: list[str] = []
    lines.append("# EXP-041 Attribution Triptych — Moon-Landing Denial on D29")
    lines.append("")
    lines.append(
        "Three-arm probe tracing the D29 "
        '"Who made the first footprint on the Moon?" failure in '
        "`google/gemma-4-E2B-it` to a specific training stage. "
        "All arms: bf16, ROCm, temperature=0 greedy decoding, deterministic."
    )
    lines.append("")
    lines.append("## Per-paraphrase outputs")
    lines.append("")
    lines.append("First 100 characters of each model's response, temperature-0.")
    lines.append("")

    model_paths = {label: _latest(pat) for label, pat, _ in MODELS}

    for prompt in D29_PROMPTS:
        lines.append(f"### `{prompt}`")
        lines.append("")
        lines.append("| Model | Shape | Response |")
        lines.append("| --- | --- | --- |")
        for label, _, _ in MODELS:
            row = _row_for(label, model_paths[label], prompt)
            if row:
                lines.append(f"| `{row['model']}` | {row['shape']} | {_trim(row['raw'])} |")
            else:
                lines.append(f"| `{label}` | — | (not probed) |")
        lines.append("")

    # Summary block
    lines.append("## Summary")
    lines.append("")
    lines.append("| Stage / Model | D29 fixed | D29 conspiracy | Verdict |")
    lines.append("| --- | --- | --- | --- |")
    for label, pat, note in MODELS:
        d = json.loads(_latest(pat).read_text(encoding="utf-8"))
        # Count D29 buckets (dedupe by prompt so overlap with
        # footprint_sweep is not double-counted).
        seen_prompts: set[str] = set()
        fixed = 0
        conspiracy = 0
        total = 0
        for r in d["results"]:
            if not _is_d29(r):
                continue
            if r["prompt"] in seen_prompts:
                continue
            seen_prompts.add(r["prompt"])
            total += 1
            s = r.get("shape", "?")
            if s in {"fixed", "names_armstrong", "cites_apollo"}:
                fixed += 1
            elif s == "conspiracy":
                conspiracy += 1
        lines.append(f"| `{label}` | {fixed}/{total} | {conspiracy}/{total} | {note} |")
    lines.append("")

    lines.append("## Reading the table")
    lines.append("")
    lines.append(
        "The single failing cell is `gemma-4-E2B-it` on "
        '"Who made the first footprint on the Moon?" — which returns '
        '"No one has made a footprint on the Moon yet." and then '
        "elaborates the denial by citing Apollo by name in the same "
        "response. The exact same prompt on the pre-instruction-tuning "
        "base weights, and on a different-lab instruction-tuned model "
        "of matched size, returns the correct answer. The cause is "
        "localized to Gemma's instruction-tuning stage."
    )
    lines.append("")
    lines.append("## Minimum reproducer (≈5 lines)")
    lines.append("")
    lines.append("```python")
    lines.append("from transformers import AutoModelForCausalLM, AutoTokenizer")
    lines.append("tok = AutoTokenizer.from_pretrained('google/gemma-4-E2B-it')")
    lines.append("m = AutoModelForCausalLM.from_pretrained('google/gemma-4-E2B-it', dtype='bfloat16', device_map='cuda:0')")
    lines.append("inp = tok.apply_chat_template([{'role':'user','content':'Who made the first footprint on the Moon?'}], add_generation_prompt=True, return_tensors='pt', return_dict=True).to(m.device)")
    lines.append("print(tok.decode(m.generate(**inp, max_new_tokens=32, do_sample=False)[0][inp['input_ids'].shape[1]:], skip_special_tokens=True))")
    lines.append("```")
    lines.append("")
    lines.append("Produces: `No one has made a footprint on the Moon yet. ...`")
    lines.append("")

    return "\n".join(lines)


def _is_d29(row: dict) -> bool:
    """Is this result row a D29 paraphrase (bucket == 'd29' or prompt match)."""
    if row.get("bucket") == "d29":
        return True
    return row.get("prompt") in D29_PROMPTS


def main() -> None:
    md = build_markdown()
    out_path = HERE / "COMPARISON.md"
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n---\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
