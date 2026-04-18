"""SPLICE — surgical editing UI for the mnemonic model.

Real-time interface over the mnemonic daemon's splice API. The user
observes a failure, localizes it in the model, applies a gate-bias or
spoke edit, and verifies the fix — all without retraining or fine-tuning.

Run locally:
    source ~/Projects/felixlm/.venv/bin/activate
    uvicorn splice.app:app --reload --port 8088
"""
