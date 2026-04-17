"""Build a hybrid GGUF: RQ4 base weights + F16 spoke slots.

Motivation
----------
The production GGUF (``gemma4-e2b-exp31-spokes-rq4-allquant.gguf``) stores
spoke tensor slots as RQ4 (4-bit). When CRISPR-LM trains corrective spokes
and pushes them via the daemon's F32 tensor API, the daemon auto-quantizes
F32 -> RQ4 in place. Corrective spoke magnitudes (~0.01) are too small to
survive 4-bit quantization -- the correction signal is lost.

Building a hybrid GGUF where only the 35 spoke tensor slots are F16 lets
F32 push use near-lossless F32 -> F16 conversion, while keeping the base
model weights at RQ4 for compact size and fast inference.

Strategy
--------
1. Parse production RQ4 GGUF using a patched gguf package (aenum adds
   RQ4=42 to GGMLQuantizationType so GGUFReader can read it).
2. For every tensor that is NOT a spoke weight matrix, copy raw bytes
   exactly (preserves RQ4 encoding of base tensors).
3. For each spoke w_up_fused / w_down_fused tensor, replace with F16
   zeros of matching shape. Daemon will populate via F32 push.
4. Leave norm (F32) and gate_bias (F32) unchanged.
5. Write out with correct type tags so llama.cpp loads each tensor in
   its native type.

Usage
-----
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp009_hybrid_gguf.build_hybrid
"""

from __future__ import annotations

import sys
from pathlib import Path

import aenum
import numpy as np
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

if not hasattr(GGMLQuantizationType, "RQ4"):
    aenum.extend_enum(GGMLQuantizationType, "RQ4", 42)
    GGML_QUANT_SIZES[GGMLQuantizationType.RQ4] = (32, 18)

import gguf  # noqa: E402

BASE_GGUF = Path("/home/hubcaps/Projects/mem/models/gemma4-e2b-exp31-spokes-rq4-allquant.gguf")
OUTPUT_GGUF = Path(
    "/home/hubcaps/Projects/mem/models/gemma4-e2b-exp31-spokes-rq4-f16spokes.gguf"
)

SPOKE_WEIGHT_SUFFIXES = (".spoke.w_up_fused.weight", ".spoke.w_down_fused.weight")


def main() -> None:
    print("Building hybrid GGUF: RQ4 base + F16 spoke weight slots")
    print("=" * 70)
    if not BASE_GGUF.exists():
        print(f"ERROR: base GGUF missing: {BASE_GGUF}")
        sys.exit(1)

    print(f"Reading {BASE_GGUF.name} ({BASE_GGUF.stat().st_size / 1e9:.2f} GB)")
    reader = gguf.GGUFReader(str(BASE_GGUF))
    print(f"  tensors: {len(reader.tensors)}, kv fields: {len(reader.fields)}")

    print(f"\nWriting {OUTPUT_GGUF.name}")
    writer = gguf.GGUFWriter(
        str(OUTPUT_GGUF),
        arch="gemma4",
        endianess=gguf.GGUFEndian.LITTLE,
    )

    for field in reader.fields.values():
        name = field.name
        if name.startswith("GGUF."):
            continue
        ft = field.types[-1] if field.types else None
        dp = field.parts
        is_array = len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY

        if ft == gguf.GGUFValueType.STRING:
            if is_array:
                writer.add_array(name, [bytes(dp[i]).decode("utf-8") for i in field.data])
            else:
                writer.add_string(name, bytes(dp[-1]).decode("utf-8"))
        elif ft == gguf.GGUFValueType.UINT32:
            if is_array:
                writer.add_array(name, [int(dp[i][0]) for i in field.data])
            else:
                writer.add_uint32(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.INT32:
            if is_array:
                writer.add_array(name, [int(dp[i][0]) for i in field.data])
            else:
                writer.add_int32(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.FLOAT32:
            if is_array:
                writer.add_array(name, [float(dp[i][0]) for i in field.data])
            else:
                writer.add_float32(name, float(dp[-1][0]))
        elif ft == gguf.GGUFValueType.BOOL:
            if is_array:
                writer.add_array(name, [bool(dp[i][0]) for i in field.data])
            else:
                writer.add_bool(name, bool(dp[-1][0]))
        elif ft == gguf.GGUFValueType.UINT64:
            writer.add_uint64(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(name, float(dp[-1][0]))
        elif ft == gguf.GGUFValueType.UINT8:
            writer.add_uint8(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.INT8:
            writer.add_int8(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.UINT16:
            writer.add_uint16(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.INT16:
            writer.add_int16(name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.INT64:
            writer.add_int64(name, int(dp[-1][0]))

    n_spoke_replaced = 0
    n_base_copied = 0
    for tensor in reader.tensors:
        name = tensor.name
        ttype = tensor.tensor_type
        elem_shape_gguf = tuple(int(d) for d in tensor.shape)

        if name.endswith(SPOKE_WEIGHT_SUFFIXES):
            # numpy shape is GGUF-dim-reversed; writer reverses it back on write
            f16_data = np.zeros(elem_shape_gguf[::-1], dtype=np.float16)
            writer.add_tensor(name, f16_data)
            n_spoke_replaced += 1
        else:
            # tensor.data is a uint8 view with byte-shape in numpy order.
            # Pass as-is with raw_dtype; writer's quant_shape_from_byte_shape
            # converts to element shape, then reverses into GGUF header dims.
            writer.add_tensor(name, tensor.data, raw_dtype=ttype)
            n_base_copied += 1

    print(f"  base tensors copied (raw bytes): {n_base_copied}")
    print(f"  spoke weight slots replaced with F16 zeros: {n_spoke_replaced}")

    print("  writing header...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    print("  writing tensor payload...")
    writer.write_tensors_to_file()
    writer.close()

    out_bytes = OUTPUT_GGUF.stat().st_size
    base_bytes = BASE_GGUF.stat().st_size
    print(f"\nDone: {OUTPUT_GGUF.name} ({out_bytes / 1e9:.2f} GB)")
    print(f"Delta vs base: {(out_bytes - base_bytes) / 1e6:+.0f} MB")


if __name__ == "__main__":
    main()
