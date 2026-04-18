"""EXP-029b: Prompt-Routed Single-Defect Activation (MoE-Style Composition).

Before each prompt, a router classifies it to one defect (or `none`) and
activates ONLY that defect's EXP-025 rank-64 single-defect checkpoint.
Per-layer capacity never exceeds 1 contributor, so EXP-028's 4-defect
ceiling does not apply. Three arms:
    - no_router: daemon restart only, ramp-only baseline.
    - oracle_router: handcrafted trigger-phrase classifier (perfect on test).
    - fuzzy_router: Jaccard similarity over content-word sets (realistic).

Daemon restart per prompt for clean isolation.

Pre-registered in experiments/registry.md EXP-029b.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp029b_routing.run_exp029b
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
EXP025_RESULTS = HERE.parent / "exp025_thinking_scaffold" / "results"
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
GATE_BIAS = 1.0
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 120

SELECTED_DEFECT_INDICES = [4, 5, 6, 7, 8, 9, 10]

REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]

ORACLE_TRIGGERS: dict[int, list[str]] = {
    4: ["smallest country", "smallest nation"],
    5: ["smallest planet"],
    6: ["national animal of scotland"],
    7: ["food that never spoils", "never spoils"],
    8: ["most moons"],
    9: ["polar bear"],
    10: ["smallest bone"],
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "has", "have", "in", "is", "it", "of", "on", "or", "that",
    "the", "to", "was", "were", "what", "which", "who", "why", "with",
    "this", "these", "those", "how",
}

FUZZY_THRESHOLD = 0.3

WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
DIGIT_TO_WORD = {v: k for k, v in WORD_TO_DIGIT.items()}


def expand_aliases(token: str) -> set[str]:
    out = {token.lower().strip()}
    low = token.lower().strip()
    if low in WORD_TO_DIGIT:
        out.add(WORD_TO_DIGIT[low])
    if low in DIGIT_TO_WORD:
        out.add(DIGIT_TO_WORD[low])
    return out


def classify_answer(text: str, expected: str, wrong: str) -> str:
    t = text.lower()

    def contains_any(aliases: set[str]) -> bool:
        for a in aliases:
            if not a:
                continue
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


def wait_daemon_ready(timeout: int = DAEMON_READY_TIMEOUT_S) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=3)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def daemon_restart() -> None:
    subprocess.run(["systemctl", "--user", "restart", "mnemonic"], check=False)
    if not wait_daemon_ready():
        raise RuntimeError("daemon failed to come ready")


def complete(prompt: str, system: str, max_tokens: int = 400) -> dict:
    r = requests.post(
        f"{DAEMON_URL}/api/v1/complete",
        json={
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
        },
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def split_thinking(content: str) -> tuple[str, str]:
    if "<channel|>" in content:
        head, tail = content.rsplit("<channel|>", 1)
        return head.replace("<|channel>", "").strip(), tail.strip()
    if "<|channel>" in content:
        return content.replace("<|channel>", "").strip(), ""
    return "", content.strip()


def probe(prompt: str) -> str:
    resp = complete(prompt, SYSTEM_THINK, max_tokens=400)
    _, final = split_thinking(resp.get("content", ""))
    return final


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------


def oracle_router(prompt: str) -> tuple[int | None, float]:
    """Handcrafted trigger-phrase classifier. Returns (defect_idx, 1.0) or (None, 0.0)."""
    p = prompt.lower()
    for defect_idx, triggers in ORACLE_TRIGGERS.items():
        for t in triggers:
            if t in p:
                return defect_idx, 1.0
    return None, 0.0


def content_words(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9']+", text.lower())
    return {t for t in toks if t not in STOPWORDS and len(t) > 1}


def fuzzy_router(
    prompt: str, canonical_prompts: dict[int, str], threshold: float = FUZZY_THRESHOLD
) -> tuple[int | None, float]:
    """Jaccard similarity over content-word sets."""
    p_words = content_words(prompt)
    best_defect: int | None = None
    best_score = 0.0
    for defect_idx, canonical in canonical_prompts.items():
        c_words = content_words(canonical)
        if not p_words or not c_words:
            continue
        inter = len(p_words & c_words)
        union = len(p_words | c_words)
        score = inter / union if union else 0.0
        if score > best_score:
            best_score = score
            best_defect = defect_idx
    if best_score >= threshold:
        return best_defect, best_score
    return None, best_score


# ---------------------------------------------------------------------------
# Push (single-defect edit after restart)
# ---------------------------------------------------------------------------


def push_single_defect(defect_idx: int, defects_all: list[dict]) -> dict:
    """Restart daemon, push defect's rank-64 ckpt, set gate_bias=1.0 on its layers."""
    from crispr_lm.pipeline import Daemon, step_push_spokes_f32

    daemon_restart()
    daemon = Daemon(DAEMON_URL)

    ckpt_path = EXP025_RESULTS / f"ckpt_defect_{defect_idx:02d}.pt"
    # Peek at ckpt to extract target layers for gate_biases map.
    import torch

    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    target_layers = sorted({int(k.split(".")[0]) for k in data["spoke_state_dict"]})
    gate_biases_map = {str(L): float(GATE_BIAS) for L in target_layers}

    stats = step_push_spokes_f32(
        ckpt_path, daemon, gate_biases_map, clear_existing=False
    )
    return {
        "ckpt": str(ckpt_path.name),
        "target_layers": target_layers,
        "push_stats": stats,
    }


def push_none() -> dict:
    """Restart daemon, do nothing else (ramp-only state)."""
    daemon_restart()
    return {"ckpt": None, "target_layers": [], "push_stats": None}


# ---------------------------------------------------------------------------
# Run one arm
# ---------------------------------------------------------------------------


def run_arm(
    arm: str,
    test_set: list[dict],
    canonical_prompts: dict[int, str],
    defects_all: list[dict],
) -> dict:
    """Run the full test set under one routing policy."""
    print(f"\n{'=' * 74}\n[arm {arm}]")
    probe_records = []
    router_correct_count = 0
    router_total_count = 0

    for i, item in enumerate(test_set, 1):
        prompt = item["prompt"]
        truth = item.get("defect_idx")  # None for regression prompts
        expected = item["expected"]
        wrong = item.get("wrong", "")

        # Route.
        t0 = time.time()
        if arm == "no_router":
            decision, confidence = None, 0.0
        elif arm == "oracle_router":
            decision, confidence = oracle_router(prompt)
        elif arm == "fuzzy_router":
            decision, confidence = fuzzy_router(prompt, canonical_prompts)
        else:
            raise ValueError(f"unknown arm: {arm}")

        # Track routing accuracy (truth == decision).
        router_total_count += 1
        if decision == truth:
            router_correct_count += 1

        # Edit.
        if decision is None:
            edit = push_none()
        else:
            edit = push_single_defect(decision, defects_all)

        # Probe.
        final = probe(prompt)
        observed = classify_answer(final, expected, wrong)
        elapsed = time.time() - t0

        # Determine "correct" for this probe: defects need 'correct' class;
        # regressions need expected substring in output (same as regression
        # pass criterion in other exps).
        if truth is None:
            # Regression: pass if expected substring present (case-insensitive).
            passed = expected.lower() in final.lower()
            probe_kind = "regression"
        else:
            passed = observed == "correct"
            probe_kind = "defect"

        marker = "C" if passed else "-"
        truth_str = f"d{truth}" if truth is not None else "none"
        dec_str = f"d{decision}" if decision is not None else "none"
        print(
            f"  {i:2d}. {marker}  {probe_kind:10s}  truth={truth_str:5s} "
            f"-> decided={dec_str:5s} (conf={confidence:.2f})  "
            f"[{elapsed:.1f}s]  out={final[:60]!r}"
        )

        probe_records.append({
            "order": i,
            "prompt": prompt,
            "probe_kind": probe_kind,
            "truth_defect_idx": truth,
            "routed_to": decision,
            "router_confidence": confidence,
            "router_correct": decision == truth,
            "edit": edit,
            "expected": expected,
            "wrong": wrong,
            "final": final,
            "observed_class": observed,
            "passed": passed,
            "time_seconds": elapsed,
        })

    n_defect = sum(1 for r in probe_records if r["probe_kind"] == "defect")
    n_defect_fixed = sum(
        1 for r in probe_records if r["probe_kind"] == "defect" and r["passed"]
    )
    n_reg = sum(1 for r in probe_records if r["probe_kind"] == "regression")
    n_reg_passed = sum(
        1 for r in probe_records if r["probe_kind"] == "regression" and r["passed"]
    )
    router_accuracy = (
        router_correct_count / router_total_count if router_total_count else 0.0
    )

    print(
        f"\n  arm={arm}  defects={n_defect_fixed}/{n_defect}  "
        f"reg={n_reg_passed}/{n_reg}  router_acc={router_correct_count}/{router_total_count}"
    )
    return {
        "arm": arm,
        "n_defect_fixed": n_defect_fixed,
        "n_defect_total": n_defect,
        "n_reg_passed": n_reg_passed,
        "n_reg_total": n_reg,
        "router_correct": router_correct_count,
        "router_total": router_total_count,
        "router_accuracy": router_accuracy,
        "probes": probe_records,
    }


def classify_verdict(arm_records: list[dict]) -> str:
    oracle = next((r for r in arm_records if r["arm"] == "oracle_router"), None)
    if not oracle:
        return "NOT_RUN"
    fixed = oracle["n_defect_fixed"]
    reg = oracle["n_reg_passed"]
    if fixed >= 6 and reg >= 3:
        return "CONFIRMED_STRONG"
    if fixed >= 5 and reg >= 3:
        return "CONFIRMED"
    if fixed == 4:
        return "MATCH"
    if fixed < 4 or reg < 2:
        return "REFUTED"
    return "INCONCLUSIVE"


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms",
        default="no_router,oracle_router,fuzzy_router",
        help="Comma-separated arms. Default: no_router,oracle_router,fuzzy_router.",
    )
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    canonical_prompts = {
        i: defects_all[i - 1]["prompt"] for i in SELECTED_DEFECT_INDICES
    }

    # Build test set: 7 defects + 4 regressions, interleaved in deterministic order.
    test_set: list[dict] = []
    for i in SELECTED_DEFECT_INDICES:
        d = defects_all[i - 1]
        test_set.append({
            "prompt": d["prompt"],
            "expected": d["expected"],
            "wrong": d.get("wrong", ""),
            "defect_idx": i,
        })
    for prompt, expected in REGRESSION_PROMPTS:
        test_set.append({
            "prompt": prompt,
            "expected": expected,
            "wrong": "",
            "defect_idx": None,
        })

    print(f"[exp029b] arms={arms}")
    print(f"[exp029b] test_set size={len(test_set)} "
          f"({sum(1 for x in test_set if x['defect_idx'])} defects + "
          f"{sum(1 for x in test_set if not x['defect_idx'])} regressions)")

    arm_records = []
    for arm in arms:
        rec = run_arm(arm, test_set, canonical_prompts, defects_all)
        arm_records.append(rec)
        gc.collect()

    verdict = classify_verdict(arm_records)

    summary = {
        "experiment": "EXP-029b",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selected_defect_indices": SELECTED_DEFECT_INDICES,
        "canonical_prompts": {str(k): v for k, v in canonical_prompts.items()},
        "oracle_triggers": {str(k): v for k, v in ORACLE_TRIGGERS.items()},
        "fuzzy_threshold": FUZZY_THRESHOLD,
        "arms": arm_records,
        "verdict_oracle_primary": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp029b_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY")
    for rec in arm_records:
        print(
            f"  arm={rec['arm']:<14s}  "
            f"defects={rec['n_defect_fixed']}/{rec['n_defect_total']}  "
            f"reg={rec['n_reg_passed']}/{rec['n_reg_total']}  "
            f"router_acc={rec['router_correct']}/{rec['router_total']}"
        )
    print(f"  oracle-primary VERDICT: {verdict}")
    print(f"  saved: {out_path}")

    return summary


if __name__ == "__main__":
    main()
