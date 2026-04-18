"""Self-correction module: memory-grounded runtime editing via the splice API.

Builds a closed loop on top of an already-deployed mnemonic daemon:

    prompt -> generation -> memory recall -> mismatch judgment
           -> agent-driven gate-bias search
           -> regenerate -> verify

No fine-tuning, no offline spoke training, no PyTorch at edit time.
The 35-dim gate-bias vector is the runtime parameter space the agent
searches for a correction that aligns generation with memory.
"""

from crispr_lm.self_correct.daemon_tools import (
    complete,
    get_gate_biases,
    mcp_call,
    recall,
    remember,
    set_gate_biases,
)
from crispr_lm.self_correct.detect import harvest_triple, load_triple, save_triple

__all__ = [
    "complete",
    "get_gate_biases",
    "harvest_triple",
    "load_triple",
    "mcp_call",
    "recall",
    "remember",
    "save_triple",
    "set_gate_biases",
]
