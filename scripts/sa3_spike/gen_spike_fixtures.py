"""
Phase 0 spike fixture generator.

Run with the stable-audio-3 mlx venv, cwd = .../stable-audio-3/optimized/mlx
so `models.defs.dit_mlx_medium` imports cleanly:

    cd ~/AI/stable-audio-3/optimized/mlx && \
    .venv/bin/python /path/to/gen_spike_fixtures.py

Produces:
  - <out>/spike_fixtures.safetensors : real block-0 weights (self_attn +
    cross_attn) + fixed-seed random inputs + Python reference outputs, all
    bundled as one safetensors file the Rust side loads directly.
  - stdout: raw ground-truth values (shape/dtype/sum/first-5-elements) for
    each weight tensor as loaded DIRECTLY from the original npz — this is
    what Rust's loaded values must match exactly (Phase 0 proof point 3).
"""
import sys
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, ".")
from models.defs.dit_mlx_medium import (
    DifferentialSelfAttention,
    DifferentialCrossAttention,
    EMBED_DIM,
    NUM_HEADS,
    HEAD_DIM,
    ROPE_DIMS,
)

NPZ_PATH = "models/mlx/dit_medium_f16.npz"
OUT_PATH = str(Path.home() / ".cache" / "pmetal-sa3-spike" / "spike_fixtures.safetensors")

BLOCK = 0
SELF_PREFIX = f"transformer.layers.{BLOCK}.self_attn."
CROSS_PREFIX = f"transformer.layers.{BLOCK}.cross_attn."

print(f"Loading {NPZ_PATH} ...")
wd = dict(mx.load(NPZ_PATH))
print(f"  {len(wd)} total keys")

self_keys = ["to_qkv.weight", "to_out.weight", "q_norm.weight", "k_norm.weight"]
cross_keys = ["to_q.weight", "to_kv.weight", "to_out.weight", "q_norm.weight", "k_norm.weight"]

print("\n=== GROUND TRUTH (loaded directly from original npz via mx.load) ===")


def report(name, arr):
    a32 = arr.astype(mx.float32)
    mx.eval(a32)
    flat = np.array(a32).reshape(-1)
    print(
        f"{name}: shape={list(arr.shape)} dtype={arr.dtype} "
        f"sum={float(flat.sum()):.6f} first5={flat[:5].tolist()}"
    )


bundle = {}

for k in self_keys:
    full = SELF_PREFIX + k
    arr = wd[full]
    report(full, arr)
    # Store at native fp16 in the bundle (smaller file, and it's what Rust's
    # loader will actually see out of a real checkpoint) - Rust upconverts
    # to fp32 after load, same as the Python side does below.
    bundle["self_attn." + k] = arr

for k in cross_keys:
    full = CROSS_PREFIX + k
    arr = wd[full]
    report(full, arr)
    bundle["cross_attn." + k] = arr

# ---- Build the real Python modules with these real weights ----
self_attn = DifferentialSelfAttention()
self_attn.load_weights(
    [(k, wd[SELF_PREFIX + k].astype(mx.float32)) for k in self_keys], strict=False
)
mx.eval(self_attn.parameters())

cross_attn = DifferentialCrossAttention()
cross_attn.load_weights(
    [(k, wd[CROSS_PREFIX + k].astype(mx.float32)) for k in cross_keys], strict=False
)
mx.eval(cross_attn.parameters())

# ---- Fixed-seed random inputs ----
mx.random.seed(1234)
B = 1
T_SELF = 8
T_CROSS_Q = 8
T_CROSS_CTX = 16  # deliberately DIFFERENT seq len from the query, per proof point 2/4

x_self = mx.random.normal((B, T_SELF, EMBED_DIM), dtype=mx.float32)
mx.eval(x_self)

x_cross_q = mx.random.normal((B, T_CROSS_Q, EMBED_DIM), dtype=mx.float32)
x_cross_ctx = mx.random.normal((B, T_CROSS_CTX, EMBED_DIM), dtype=mx.float32)
mx.eval(x_cross_q, x_cross_ctx)

out_self = self_attn(x_self)
mx.eval(out_self)

out_cross = cross_attn(x_cross_q, x_cross_ctx)
mx.eval(out_cross)

print("\n=== Forward outputs (Python reference, fp32 weights+math) ===")
print(f"self_attn out: shape={list(out_self.shape)} mean={float(out_self.mean()):.6f} std={float(out_self.std()):.6f}")
print(f"cross_attn out: shape={list(out_cross.shape)} mean={float(out_cross.mean()):.6f} std={float(out_cross.std()):.6f}")

bundle["self_attn_input"] = x_self
bundle["self_attn_output"] = out_self
bundle["cross_attn_query_input"] = x_cross_q
bundle["cross_attn_context_input"] = x_cross_ctx
bundle["cross_attn_output"] = out_cross

meta = {
    "embed_dim": str(EMBED_DIM),
    "num_heads": str(NUM_HEADS),
    "head_dim": str(HEAD_DIM),
    "rope_dims": str(ROPE_DIMS),
    "block": str(BLOCK),
    "t_self": str(T_SELF),
    "t_cross_q": str(T_CROSS_Q),
    "t_cross_ctx": str(T_CROSS_CTX),
    "seed": "1234",
}

mx.save_safetensors(OUT_PATH, bundle, metadata=meta)
print(f"\nWrote {OUT_PATH} ({len(bundle)} tensors)")
