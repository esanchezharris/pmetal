#!/usr/bin/env python
"""Phase 3 precompute: VAE latents + T5Gemma conditioning for local SA3 LoRA training.

Local-only, no cloud dependency. Run with the stable-audio-3 MLX venv:

    ~/AI/stable-audio-3/optimized/mlx/.venv/bin/python \\
        ~/AI/pmetal/scripts/sa3_precompute/precompute.py \\
        --dataset-dir $DATASETS/<corpus> \\
        --out-dir ~/AI/pmetal/scripts/sa3_precompute/out/<corpus>-test \\
        --limit 8

What this produces, and why (see the plan at
~/.claude/plans/how-hard-would-it-zazzy-bentley.md, Phase 3):

`Sa3Dit::forward(x, t, cross_attn_cond_raw, global_cond_raw, local_add_cond)`
needs three of those five args precomputed (t is a training-time-sampled
rectified-flow timestep, not a precompute concern; local_add_cond is None
for vanilla non-inpainting text-to-audio training — see below):

  - `latent`               [256, T_lat]   VAE-encoded, softnorm-normalized —
                                            this is rectified-flow's x0 target.
  - `cross_attn_cond_raw`  [257, 768]     T5Gemma tokens (padding replaced by
                                            the learned padding_embedding) +
                                            1 appended seconds_total token.
  - `global_cond_raw`      [768]          the SAME seconds_total embedding,
                                            token-squeezed. NOT T5Gemma-pooled
                                            text — global_cond_raw is entirely
                                            duration conditioning.

Contract verified by reading, line-by-line, the actual local MLX reference
pipeline (not assumed):

  - `models/defs/dit_mlx_medium.py:341-382` (`DiT.__call__`) — proves
    `cross_attn_cond_raw`/`global_cond_raw` are RAW (pre-DiT-embedding)
    inputs: the DiT itself applies `to_cond_embed`/`to_global_embed`
    internally (lines 350-357). Getting this backwards (pre-embedding
    ourselves) would silently corrupt every training run — this is why the
    plan called this out explicitly. The Rust `Sa3Dit::forward()` mirrors
    this exactly (`pmetal/crates/pmetal-models/src/architectures/
    stable_audio3.rs:636,638` apply `to_cond_embed`/`to_global_embed` to the
    raw args), confirming the raw/embedded split matches on both sides.
  - `models/defs/dit_mlx_medium.py:374-375` — `local_add_cond=None` makes the
    DiT broadcast an internal zeros buffer. So local_add_cond is FROZEN-PATH
    but not a precompute concern for standard (non-inpainting) training: we
    simply never pass it, matching a "prompt -> audio" LoRA recipe (Mosh's
    existing cloud recipe shape).
  - `scripts/sa3_mlx.py:567-605` (the real inference driver, `main()`) — the
    ground truth for HOW cross_attn_cond_raw/global_cond_raw are actually
    assembled at inference time; this script mirrors it exactly:
      embeds, mask   = T5Gemma.encode([prompt], max_len=256)      # (1,256,768) fp16
      embeds_padded  = apply_prompt_padding(embeds, mask, padding_embedding)
      seconds_embed  = SecondsTotalEmbedder(seconds)              # (1,1,768)
      cross_attn_cond_raw = concat([embeds_padded, seconds_embed], axis=1)  # (1,257,768)
      global_cond_raw     = seconds_embed[:, 0, :]                # (1,768)
    Note global_cond_raw is literally the seconds embedding, squeezed — NOT
    a pooled T5Gemma vector. Confirmed by `sa3_mlx.py:585` reading directly
    from `seconds_embed`, not from `embeds`/`embeds_padded`.
  - `models/defs/same_l_encoder.py:108-111` (`SAMELEncoder.__call__`) — the
    "softnorm bottleneck" (`x = x*scaling_factor + bias; x = x/running_std`)
    is applied INSIDE the encoder's forward, so calling the encoder directly
    on patched audio already yields the fully-normalized latent used
    everywhere else (matches `sa3_mlx.py`'s own `--init-audio` code path,
    which does exactly this with no extra normalization step).
  - `models/defs/sa3_pipeline.py:37-68` — `SecondsTotalEmbedder` /
    `apply_prompt_padding` source (the two "conditioner" pieces this script
    calls). Both operate on FROZEN weights baked into the DiT checkpoint
    under a `cond.` key prefix (`load_conditioner_from_npz(..., prefix=
    "cond.")`) — never LoRA-adapted, but still part of the forward path that
    must run correctly at precompute time. This is also the answer to the
    plan's "does seconds_total factor in even though it's not a LoRA
    target" question: yes, unconditionally, via both cross_attn_cond_raw
    (as an appended token) and global_cond_raw (which IS the seconds
    embedding) — there's no way to skip it.

`seconds_total` per sample is the sample's OWN real (pre-padding) duration
in seconds — the analogue of `--seconds` at inference (which the user
requests and the model is conditioned on), not the padded/rounded T_lat*4096
duration.

Output layout (see also `manifest.json`'s docstring-equivalent below):

    <out-dir>/
      manifest.json               one JSON array, one entry per sample
      tensors/<sample_id>.safetensors   per-sample {latent, cross_attn_cond_raw,
                                          global_cond_raw}, no batch dim

One safetensors file per sample (not one big combined file) so the Rust
loader can read exactly one file per batch item with
`pmetal_bridge::inline_array::load_safetensors_shard` (the exact same
primitive `pmetal-models::loader` already uses for the DiT checkpoint and
Phase-1 fixtures) — no new file-format reader needed on the Rust side.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import mlx.core as mx

REPO = Path.home() / "AI" / "stable-audio-3" / "optimized" / "mlx"
if not REPO.exists():
    sys.exit(f"error: stable-audio-3 MLX repo not found at {REPO}")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from models.defs.sa3_pipeline import apply_prompt_padding, load_conditioner_from_npz  # noqa: E402
from models.defs.t5gemma_mlx import T5Gemma  # noqa: E402
from models.defs import same_l_encoder  # noqa: E402
from weights import ensure_local  # noqa: E402
from sa3_mlx import read_wav, patch_audio, SAMPLE_RATE, SAMPLES_PER_LATENT  # noqa: E402

DIT_CKPT_REL = "models/mlx/dit_medium_f16.npz"   # conditioner weights baked in under "cond."
T5GEMMA_NPZ_REL = "models/mlx/t5gemma_f16.npz"
SAME_L_ENCODER_REL = "models/mlx/same_l_encoder_f32.npz"

STORAGE_DTYPE = mx.float16  # matches T5Gemma's native output dtype and the
                             # plan's declared fp16 training default; VAE
                             # encode itself still runs fp32 internally
                             # (softnorm-bottleneck-sensitive), only the
                             # stored latent is cast down, exactly mirroring
                             # sa3_mlx.py's own `init_latents.astype(dtype)`.


def find_samples(dataset_dir: Path, limit: int | None) -> list[tuple[str, Path, Path]]:
    """Return [(sample_id, wav_path, txt_path), ...] for every `<id>.wav` +
    `<id>.txt` sidecar pair in `dataset_dir`, sorted for determinism."""
    wavs = sorted(dataset_dir.glob("*.wav"))
    samples = []
    for wav in wavs:
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            print(f"  skip {wav.name}: no sidecar .txt caption", file=sys.stderr)
            continue
        samples.append((wav.stem, wav, txt))
    if limit is not None:
        samples = samples[:limit]
    return samples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", required=True, help="Directory of <id>.wav + <id>.txt sidecar pairs "
                                                           "(<id>.wav + <id>.txt convention, e.g. datasets/<corpus>/).")
    ap.add_argument("--out-dir", required=True, help="Output directory for manifest.json + tensors/.")
    ap.add_argument("--limit", type=int, default=None, help="Max samples to process (default: all).")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    tensors_dir = out_dir / "tensors"
    tensors_dir.mkdir(parents=True, exist_ok=True)

    samples = find_samples(dataset_dir, args.limit)
    if not samples:
        sys.exit(f"error: no <id>.wav+<id>.txt pairs found in {dataset_dir}")
    print(f"Found {len(samples)} sample(s) in {dataset_dir}")

    # ── Load frozen models once ──────────────────────────────────────────
    print("Loading T5Gemma ...")
    t5 = T5Gemma.from_npz(str(ensure_local(T5GEMMA_NPZ_REL)))

    print("Loading conditioner weights (padding_embedding, seconds_total) ...")
    padding_emb, secs_embedder = load_conditioner_from_npz(
        str(ensure_local(DIT_CKPT_REL)), prefix="cond.")

    print("Loading SAME-L VAE encoder (fp32) ...")
    same_l_enc = same_l_encoder.load_model(
        weights_path=str(ensure_local(SAME_L_ENCODER_REL)), dtype=mx.float32, compile_=False)

    manifest = []
    for sample_id, wav_path, txt_path in samples:
        prompt = txt_path.read_text().strip()
        print(f"[{sample_id}] prompt={prompt!r}")

        # ── Audio -> latent ──────────────────────────────────────────────
        audio_np = read_wav(str(wav_path))                      # (2, T_audio) float32 [-1,1]
        n_samples_orig = audio_np.shape[-1]
        duration_seconds = n_samples_orig / SAMPLE_RATE          # pre-padding, real duration
        T_lat = max(1, math.ceil(n_samples_orig / SAMPLES_PER_LATENT))
        target_samples = T_lat * SAMPLES_PER_LATENT
        if n_samples_orig >= target_samples:
            audio_np = audio_np[:, :target_samples]
        else:
            pad = target_samples - n_samples_orig
            audio_np = np.pad(audio_np, ((0, 0), (0, pad)), mode="constant")

        patches_np = patch_audio(audio_np[None, ...], patch_size=256)   # (1, 512, T_lat*16)
        assert patches_np.shape[-1] % 16 == 0, "SAME-L requires T_audio_patches % 16 == 0"
        latent = same_l_enc(mx.array(patches_np))                        # (1, 256, T_lat) fp32, normalized
        mx.eval(latent)
        latent = latent.astype(STORAGE_DTYPE)[0]                         # (256, T_lat), drop batch dim

        # ── Text + duration -> conditioning ──────────────────────────────
        embeds, mask = t5.encode([prompt], max_len=256)                  # (1,256,768) fp16, (1,256) int32
        mx.eval(embeds, mask)
        embeds_padded = apply_prompt_padding(embeds, mask, padding_emb.astype(embeds.dtype))
        seconds_embed = secs_embedder(duration_seconds).astype(STORAGE_DTYPE)   # (1,1,768)
        cross_attn_cond_raw = mx.concatenate(
            [embeds_padded.astype(STORAGE_DTYPE), seconds_embed], axis=1)       # (1,257,768)
        global_cond_raw = seconds_embed[:, 0, :]                                 # (1,768)
        mx.eval(cross_attn_cond_raw, global_cond_raw)
        cross_attn_cond_raw = cross_attn_cond_raw[0]                             # (257,768)
        global_cond_raw = global_cond_raw[0]                                     # (768,)

        tensor_rel = f"tensors/{sample_id}.safetensors"
        mx.save_safetensors(
            str(out_dir / tensor_rel),
            {
                "latent": latent,
                "cross_attn_cond_raw": cross_attn_cond_raw,
                "global_cond_raw": global_cond_raw,
            },
            metadata={
                "sample_id": sample_id,
                "prompt": prompt,
                "duration_seconds": f"{duration_seconds:.6f}",
                "t_lat": str(T_lat),
            },
        )

        manifest.append({
            "id": sample_id,
            "prompt": prompt,
            "duration_seconds": round(duration_seconds, 6),
            "t_lat": T_lat,
            "tensor_file": tensor_rel,
            "source_wav": str(wav_path),
            "latent_sum": float(mx.abs(latent.astype(mx.float32)).sum().item()),
            "cross_attn_cond_raw_sum": float(mx.abs(cross_attn_cond_raw.astype(mx.float32)).sum().item()),
            "global_cond_raw_sum": float(mx.abs(global_cond_raw.astype(mx.float32)).sum().item()),
        })
        print(f"  latent {tuple(latent.shape)}  cross {tuple(cross_attn_cond_raw.shape)}  "
              f"global {tuple(global_cond_raw.shape)}  -> {tensor_rel}")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {manifest_path} ({len(manifest)} samples)")


if __name__ == "__main__":
    main()
