"""Verification infrastructure for evaluating model edits.

Phase 3 modules:
- record: EditRecord, SafetyCheck, EditMetrics (traceable edit provenance)
- evaluate: Token probability and perplexity measurement
- regression: KL divergence, cross-category regression, budget enforcement
- safety: C_inv amplification pre-edit safety check
- composition: Multi-edit interaction detection
"""
