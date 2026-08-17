import os
#!/usr/bin/env python
"""Third triangulation leg for Task 1: replicate Mosh's `SA3Engine.encode_init`
(service/sa3/engine.py, read-only reference — NOT imported, logic mirrored
here in ~5 lines to avoid touching anything under ~/Mosh) using T_LAT=216
(20s, matching our real clip length instead of the engine's SA3_SECONDS=8.0
default), and compare against our precompute.py's latent for the same clip.

This does NOT independently verify anything new about scale/preprocessing —
`encode_init` and `precompute.py`'s latent path are the same handful of
calls (read_wav -> crop/pad to T_LAT*SAMPLES_PER_LATENT -> patch_audio ->
same_l_encoder, dtype float32) against the same pinned MLX weight file. It's
a sanity check that our precompute output is self-consistent with the
engine Mosh actually renders with, not a second, independent source of
ground truth.

Run under the SA3 MLX venv:
  ~/AI/stable-audio-3/optimized/mlx/.venv/bin/python \
      ~/AI/pmetal/scripts/sa3_precompute/diff_official/mlx_encode_init_check.py
"""
import math
import sys
from pathlib import Path

REPO = Path.home() / "AI" / "stable-audio-3" / "optimized" / "mlx"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import mlx.core as mx
from safetensors.numpy import load_file

import sa3_mlx as S
from weights import ensure_local

CLIPS = ["<clip>", "<clip>"]
DATASET_DIR = Path(os.environ.get("SA3_DATASET_DIR", "datasets/<corpus>"))
OURS_DIR = Path.home() / "AI" / "pmetal" / "scripts" / "sa3_precompute" / "out" / "<corpus>-full"


def main():
    encoder, _pad_modulo = S.load_encoder("same-l", mx.float32)

    for clip in CLIPS:
        wav_path = DATASET_DIR / f"{clip}.wav"
        a = S.read_wav(str(wav_path))          # (2, T)
        n = a.shape[-1]
        t_lat = max(1, math.ceil(n / S.SAMPLES_PER_LATENT))
        tgt = t_lat * S.SAMPLES_PER_LATENT
        a = a[:, :tgt] if a.shape[-1] >= tgt else np.pad(a, ((0, 0), (0, tgt - a.shape[-1])))
        patches = S.patch_audio(a[None], patch_size=256)
        lat = encoder(mx.array(patches))
        mx.eval(lat)
        lat = np.array(lat.astype(mx.float32))[0]   # (256, t_lat)

        ours = load_file(str(OURS_DIR / "tensors" / f"{clip}.safetensors"))["latent"].astype(np.float32)

        diff = lat - ours
        cos = float(np.dot(lat.flatten(), ours.flatten()) / (np.linalg.norm(lat.flatten()) * np.linalg.norm(ours.flatten())))
        print(f"[{clip}] encode_init-equivalent shape={lat.shape} vs precompute.py shape={ours.shape}")
        print(f"  max_abs_diff={np.max(np.abs(diff)):.6f} mean_abs_diff={np.mean(np.abs(diff)):.6f} cosine={cos:.6f}")
        print(f"  abs_sum: encode_init={np.abs(lat).sum():.2f} precompute={np.abs(ours).sum():.2f}")


if __name__ == "__main__":
    main()
