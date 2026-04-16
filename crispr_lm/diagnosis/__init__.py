"""Diagnostic layer for CRISPR-LM.

The guide RNA: takes a failure case, classifies the defect type,
recommends an edit method, and selects target layers.

Two tiers:
- Tier B (fast): heuristic classifier from Phase 0/EXP-002a findings
- Tier A (deep): spoke ablation scan via daemon (ablation.py)
"""
