"""Build a GGUF with trained corrective spokes patched in.

Copies the base Gemma 4 E2B F16 GGUF and adds spoke tensors:
- Trained spokes (from corrective_spokes.pt) for target layers
- Untrained placeholder spokes (gate_bias=0, norm=1, zero weights) for other layers

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp008_spoke_training.build_gguf
"""

from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np
import torch

BASE_GGUF = Path("/home/hubcaps/Projects/mem/models/gemma4-e2b-f16.gguf")
CHECKPOINT = Path("studies/exp008_spoke_training/results/checkpoints/corrective_spokes.pt")
OUTPUT_GGUF = Path("studies/exp008_spoke_training/results/gemma4-e2b-corrective-spokes-f16.gguf")
N_LAYERS = 35
D_MODEL = 1536


def main():
    print("Building GGUF with corrective spokes")
    print("=" * 60)

    if not BASE_GGUF.exists():
        print(f"ERROR: Base GGUF not found: {BASE_GGUF}")
        sys.exit(1)

    # Load trained checkpoint
    print(f"Loading checkpoint: {CHECKPOINT}")
    data = torch.load(str(CHECKPOINT), weights_only=True, map_location="cpu")
    spoke_config = data["spoke_config"]
    spoke_state = data["spoke_state_dict"]
    n_spokes = spoke_config["num_spokes"]
    spoke_rank = spoke_config["spoke_rank"]
    fused_rank = spoke_rank * n_spokes

    trained_layers = set()
    for key in spoke_state:
        layer = int(key.split(".")[0])
        trained_layers.add(layer)

    print(f"  Spokes: {n_spokes} spokes, rank {spoke_rank}, fused_rank {fused_rank}")
    print(f"  Trained layers: {sorted(trained_layers)}")

    # Read base GGUF
    print(f"\nReading base GGUF: {BASE_GGUF}")
    reader = gguf.GGUFReader(str(BASE_GGUF))
    print(f"  Base tensors: {len(reader.tensors)}")

    # Build spoke tensors for all 35 layers
    spoke_tensors = {}
    for layer_idx in range(N_LAYERS):
        prefix = f"blk.{layer_idx}.spoke"

        if layer_idx in trained_layers:
            # Use trained weights
            gb = spoke_state[f"{layer_idx}.gate_bias"]
            norm = spoke_state[f"{layer_idx}.norm.weight"]
            w_down = spoke_state[f"{layer_idx}.w_down_fused.weight"]
            w_up = spoke_state[f"{layer_idx}.w_up_fused.weight"]

            spoke_tensors[f"{prefix}.gate_bias"] = gb.unsqueeze(0).float().numpy()
            spoke_tensors[f"{prefix}.norm.weight"] = norm.float().numpy()
            spoke_tensors[f"{prefix}.w_down_fused.weight"] = w_down.half().numpy()
            spoke_tensors[f"{prefix}.w_up_fused.weight"] = w_up.half().numpy()
        else:
            # Untrained placeholder: gate_bias=-10 (disabled), norm=1, zero weights
            spoke_tensors[f"{prefix}.gate_bias"] = np.array([-10.0], dtype=np.float32)
            spoke_tensors[f"{prefix}.norm.weight"] = np.ones(D_MODEL, dtype=np.float32)
            spoke_tensors[f"{prefix}.w_down_fused.weight"] = np.zeros(
                (fused_rank, D_MODEL), dtype=np.float16
            )
            spoke_tensors[f"{prefix}.w_up_fused.weight"] = np.zeros(
                (D_MODEL, fused_rank), dtype=np.float16
            )

    print(f"  Prepared {len(spoke_tensors)} spoke tensors ({N_LAYERS} layers)")

    # Write new GGUF
    print(f"\nWriting new GGUF: {OUTPUT_GGUF}")
    OUTPUT_GGUF.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf.GGUFWriter(str(OUTPUT_GGUF), arch="gemma4", endianess=gguf.GGUFEndian.LITTLE)

    # Copy all metadata from base
    for field in reader.fields.values():
        name = field.name
        if name.startswith("GGUF."):
            continue

        ft = field.types[-1] if field.types else None
        data_parts = field.parts

        if ft == gguf.GGUFValueType.STRING:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
                writer.add_array(name, vals)
            else:
                val = bytes(data_parts[-1]).decode("utf-8")
                writer.add_string(name, val)
        elif ft == gguf.GGUFValueType.UINT32:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                vals = [int(data_parts[idx][0]) for idx in field.data]
                writer.add_array(name, vals)
            else:
                writer.add_uint32(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.INT32:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                vals = [int(data_parts[idx][0]) for idx in field.data]
                writer.add_array(name, vals)
            else:
                writer.add_int32(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.FLOAT32:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                vals = [float(data_parts[idx][0]) for idx in field.data]
                writer.add_array(name, vals)
            else:
                writer.add_float32(name, float(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.BOOL:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                vals = [bool(data_parts[idx][0]) for idx in field.data]
                writer.add_array(name, vals)
            else:
                writer.add_bool(name, bool(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.UINT64:
            writer.add_uint64(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.INT64:
            writer.add_int64(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(name, float(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.UINT8:
            writer.add_uint8(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.INT8:
            writer.add_int8(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.UINT16:
            writer.add_uint16(name, int(data_parts[-1][0]))
        elif ft == gguf.GGUFValueType.INT16:
            writer.add_int16(name, int(data_parts[-1][0]))

    # Add spoke metadata
    writer.add_uint32("gemma4.num_spokes", n_spokes)
    writer.add_uint32("gemma4.spoke_rank", spoke_rank)

    # Copy base tensors
    for tensor_info in reader.tensors:
        tensor_data = np.array(tensor_info.data)
        writer.add_tensor(tensor_info.name, tensor_data)
    print(f"  Copied {len(reader.tensors)} base tensors")

    # Add spoke tensors
    for name, tensor_data in sorted(spoke_tensors.items()):
        writer.add_tensor(name, tensor_data)
    print(f"  Added {len(spoke_tensors)} spoke tensors")

    # Write
    print("  Writing file...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = OUTPUT_GGUF.stat().st_size / (1024**2)
    print(f"\n  Output: {OUTPUT_GGUF} ({file_size:.1f} MiB)")
    print(f"  Total tensors: {len(reader.tensors) + len(spoke_tensors)}")
    print("\nTo deploy:")
    print(f"  cp {OUTPUT_GGUF} ~/Projects/mem/models/")
    print("  # Then swap via daemon API or config change")


if __name__ == "__main__":
    main()
