"""CRISPR-LM Pipeline: diagnose -> locate -> edit -> verify.

The orchestrator that connects the diagnostic layer to edit methods
and verification. Takes a failure case and returns an EditRecord
with full provenance.

This is the "brain" from the design spec — the thing that decides
which cut to make and confirms it worked.
"""

from __future__ import annotations

from dataclasses import dataclass

from crispr_lm.diagnosis.classifier import Diagnosis, diagnose


@dataclass
class PipelineResult:
    """Result of running the full CRISPR-LM pipeline on a failure case."""

    diagnosis: Diagnosis
    edit_attempted: bool
    edit_method: str | None
    success: bool  # defect fixed without regression
    regression_passed: bool
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "diagnosis": self.diagnosis.to_dict(),
            "edit_attempted": self.edit_attempted,
            "edit_method": self.edit_method,
            "success": self.success,
            "regression_passed": self.regression_passed,
            "notes": self.notes,
        }


def run_pipeline(
    prompt: str,
    expected: str,
    actual: str,
    n_layers: int = 35,
    diagnostics: dict[str, float] | None = None,
    dry_run: bool = True,
) -> PipelineResult:
    """Run the full diagnose-locate-edit-verify pipeline.

    In dry_run mode (default), only diagnoses and recommends — does not
    apply any edits. Set dry_run=False and provide model/tokenizer to
    actually edit.

    Parameters
    ----------
    prompt : str
    expected : str
    actual : str
    n_layers : int
    diagnostics : dict, optional
    dry_run : bool
        If True, only diagnose. If False, attempt the recommended edit.

    Returns
    -------
    PipelineResult
    """
    # Step 1: Diagnose
    dx = diagnose(prompt, expected, actual, n_layers, diagnostics)

    if dry_run:
        return PipelineResult(
            diagnosis=dx,
            edit_attempted=False,
            edit_method=None,
            success=False,
            regression_passed=False,
            notes="Dry run — diagnosis only. "
            f"Would attempt {dx.recommended_edit} at layers {dx.target_layers}.",
        )

    # Step 2: Edit (requires model — not implemented in dry run)
    # This would call the appropriate edit method based on dx.recommended_edit
    # For now, return the diagnosis with edit_attempted=False
    return PipelineResult(
        diagnosis=dx,
        edit_attempted=False,
        edit_method=dx.recommended_edit,
        success=False,
        regression_passed=False,
        notes="Edit execution not yet implemented in pipeline. "
        "Use the individual edit modules directly.",
    )


def diagnose_batch(
    cases: list[dict[str, str]],
    n_layers: int = 35,
) -> list[Diagnosis]:
    """Diagnose a batch of failure cases.

    Parameters
    ----------
    cases : list[dict]
        Each dict has 'prompt', 'expected', 'actual' keys.
    n_layers : int

    Returns
    -------
    list[Diagnosis]
    """
    return [
        diagnose(
            c["prompt"],
            c["expected"],
            c["actual"],
            n_layers,
            c.get("diagnostics"),
        )
        for c in cases
    ]
