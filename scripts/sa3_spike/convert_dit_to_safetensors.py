"""
Phase 1 one-time conversion: re-save the real SA3-medium DiT checkpoint
(`dit_medium_f16.npz`, MLX `.npz` format) as a `.safetensors` file with the
EXACT SAME key names, so pmetal's Rust bridge (which can only load
`.safetensors`, not `.npz` — there is no npz reader in `pmetal_bridge`) can
load it directly.

This is a pure container-format change (npz -> safetensors); no key renaming
happens here (Rust's own `loader::rename_sa3_dit_key` does that at load
time). Output is the PRIMARY, TESTED weight source for
`crates/pmetal-models/src/architectures/stable_audio3.rs`'s parity tests.

Run with the stable-audio-3 mlx venv, cwd = .../stable-audio-3/optimized/mlx:

    cd ~/AI/stable-audio-3/optimized/mlx && \
    .venv/bin/python /path/to/convert_dit_to_safetensors.py
"""
import sys
from pathlib import Path
import mlx.core as mx

sys.path.insert(0, ".")

NPZ_PATH = "models/mlx/dit_medium_f16.npz"
OUT_PATH = str(Path.home() / ".cache" / "pmetal-sa3-spike" / "dit_medium_f16.safetensors")

print(f"Loading {NPZ_PATH} ...")
wd = dict(mx.load(NPZ_PATH))
print(f"  {len(wd)} keys, re-saving as safetensors (same key names, same dtypes) ...")

Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(OUT_PATH, wd)
print(f"Wrote {OUT_PATH} ({len(wd)} tensors)")
