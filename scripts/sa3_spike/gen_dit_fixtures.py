"""
Phase 1 full-model fixture generator.

Extends the Phase 0 `gen_spike_fixtures.py` pattern (single-block spike) to
the whole 24-block DiT. Unlike the spike, this does NOT bundle the (~2.9GB)
real weights into the fixture — those are loaded separately by Rust from
`dit_medium_f16.safetensors` (see `convert_dit_to_safetensors.py`). This
fixture only carries the small, fixed-seed numeric inputs/outputs needed for
the parity assertion.

Run with the stable-audio-3 mlx venv, cwd = .../stable-audio-3/optimized/mlx:

    cd ~/AI/stable-audio-3/optimized/mlx && \
    .venv/bin/python /path/to/gen_dit_fixtures.py

Produces:
  - <out>/dit_fixtures.safetensors: fixed-seed x/t/cross/gcond inputs +
    the real Python DiT's forward output on them (fp32 weights+math, loaded
    from the real npz — matches what Rust's parity test does: load real fp16
    weights, upconvert to fp32, forward in fp32).
  - stdout: shape/mean/std of in/out tensors for a human sanity check.
"""
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, ".")
from models.defs.dit_mlx_medium import DiT, EMBED_DIM, IO_CHANNELS, COND_TOKEN_DIM, GLOBAL_COND_DIM

NPZ_PATH = "models/mlx/dit_medium_f16.npz"
OUT_PATH = str(Path.home() / ".cache" / "pmetal-sa3-spike" / "dit_fixtures.safetensors")

B = 1
T_LAT = 64  # a "reasonable" latent length per the task brief (64 or 128)
SEED = 20260812

print(f"Loading real DiT weights from {NPZ_PATH} (fp32 upcast, matching Rust's parity test) ...")
# T_lat must match the model's configured T_lat, or the default
# local_add_cond zeros buffer (baked at construction) mismatches the actual
# input's T at forward time (see stable_audio3.rs's doc comment on this same
# gotcha — our Rust port avoids it by computing T dynamically every call).
from models.defs.dit_mlx_medium import load_dit
model = load_dit(NPZ_PATH, T_lat=T_LAT, dtype=mx.float32, compile_=False)
print("  DiT loaded (fp32).")

mx.random.seed(SEED)
x = mx.random.normal((B, IO_CHANNELS, T_LAT), dtype=mx.float32)
t = mx.random.uniform(0.0, 1.0, (B,), dtype=mx.float32)
cross = mx.random.normal((B, 257, COND_TOKEN_DIM), dtype=mx.float32)
gcond = mx.random.normal((B, GLOBAL_COND_DIM), dtype=mx.float32)
mx.eval(x, t, cross, gcond)

print("Running real Python DiT forward (local_add_cond=None, vanilla text-to-audio path) ...")
out = model(x, t, cross, gcond, None)
mx.eval(out)

print(
    f"x: shape={list(x.shape)} mean={float(x.mean()):.6f} std={float(x.std()):.6f}\n"
    f"t: {t.tolist()}\n"
    f"cross: shape={list(cross.shape)} mean={float(cross.mean()):.6f} std={float(cross.std()):.6f}\n"
    f"gcond: shape={list(gcond.shape)} mean={float(gcond.mean()):.6f} std={float(gcond.std()):.6f}\n"
    f"out: shape={list(out.shape)} mean={float(out.mean()):.6f} std={float(out.std()):.6f} "
    f"sum_abs={float(mx.abs(out).sum()):.6f}"
)

bundle = {
    "x": x,
    "t": t,
    "cross_attn_cond_raw": cross,
    "global_cond_raw": gcond,
    "expected_output": out,
}
meta = {
    "batch": str(B),
    "t_lat": str(T_LAT),
    "seed": str(SEED),
    "io_channels": str(IO_CHANNELS),
    "embed_dim": str(EMBED_DIM),
    "cond_token_dim": str(COND_TOKEN_DIM),
    "global_cond_dim": str(GLOBAL_COND_DIM),
}

Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(OUT_PATH, bundle, metadata=meta)
print(f"\nWrote {OUT_PATH} ({len(bundle)} tensors)")
