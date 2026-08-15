#!/usr/bin/env python
"""Task 1 diff tool: encode real bro-sa3 clips through the OFFICIAL torch
stable-audio-3 SAME-L autoencoder, exactly mirroring what
scripts/pre_encode_dataset.py does for training (SampleDataset preprocessing
+ ae.encode), and dump the resulting latents (+ metadata) to .npy so they can
be compared numerically against our MLX precompute.py output.

Run under the throwaway torch venv created for this diff:
  ~/AI/pmetal/scripts/sa3_precompute/.venv-official/bin/python \
      ~/AI/pmetal/scripts/sa3_precompute/diff_official/encode_official.py \
      --sample-size auto \
      --out-dir ~/AI/pmetal/scripts/sa3_precompute/diff_official/out

Two modes for --sample-size:
  - "auto": pad each clip to the minimal multiple of the encoder's
    downsampling_ratio (4096) that covers its real length — apples-to-apples
    with our MLX precompute.py's own padding policy (T_lat = ceil(n/4096)).
  - an int: pad/crop to that many samples via SampleDataset's own
    PadCrop_Normalized_T, exactly as pre_encode_dataset.py's default
    (12582912, ~285s at 44.1kHz) would for a real training run. Also trims
    the resulting latent back to the valid (non-padded) region using the
    interpolated padding_mask, exactly like pre_encode_dataset.py's
    `if not args.pad: ... trim` branch (its default --pad is False).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.expanduser("~/AI/stable-audio-3"))

from stable_audio_3 import AutoencoderModel  # noqa: E402
from stable_audio_3.data.dataset import LocalDatasetConfig, SampleDataset  # noqa: E402


def caption_metadata_fn(info, _audio):
    txt = Path(info["path"]).with_suffix(".txt")
    if not txt.exists():
        return {"__reject__": True}
    return {"prompt": txt.read_text().strip()}


def encode_auto(ae, wav_path: Path, device) -> tuple[np.ndarray, dict]:
    """Minimal padding: same policy as our MLX precompute.py (pad up to the
    next multiple of downsampling_ratio, no huge fixed sample_size)."""
    import torchaudio

    audio, sr = torchaudio.load(str(wav_path))
    if sr != ae.sample_rate:
        raise RuntimeError(f"unexpected sample rate {sr} (expected {ae.sample_rate})")
    n = audio.shape[-1]
    ratio = ae.autoencoder.downsampling_ratio
    t_lat = max(1, -(-n // ratio))  # ceil
    target = t_lat * ratio
    if n >= target:
        audio = audio[:, :target]
    else:
        audio = F.pad(audio, (0, target - n))
    audio = audio.to(device).unsqueeze(0)  # (1, C, T)
    with torch.no_grad():
        latent = ae.encode(audio, ae.sample_rate)  # (1, latent_dim, t_lat)
    return latent[0].float().cpu().numpy(), {
        "mode": "auto", "n_samples_real": n, "t_lat": t_lat, "target_samples": target,
    }


def encode_full_pipeline(ae, data_dir: Path, sample_size: int, device, pad_output: bool) -> dict[str, tuple[np.ndarray, dict]]:
    """Exactly mirrors pre_encode_dataset.py: SampleDataset(...) -> DataLoader
    (batch_size=1, shuffle=False) -> ae.encode -> padding_mask trim (unless
    pad_output)."""
    from stable_audio_3.data.dataset import collation_fn

    dataset = SampleDataset(
        [LocalDatasetConfig(id="train", path=str(data_dir), custom_metadata_fn=caption_metadata_fn)],
        sample_size=sample_size,
        sample_rate=ae.sample_rate,
        force_channels="stereo",
    )
    # SampleDataset.__init__ hardcodes self.augs = Sequential(PhaseFlipper(p=0.5)) with
    # no way to disable it via constructor args. For a clean, reproducible diff (not a
    # coin-flipped one) we neutralize it here — this changes nothing about what
    # pre_encode_dataset.py does in a real run (which DOES randomly phase-flip each
    # clip once at precompute time), it only makes THIS diagnostic comparison apples-
    # to-apples against our MLX precompute.py, which never phase-flips.
    dataset.augs = torch.nn.Identity()
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False, collate_fn=collation_fn,
    )
    out = {}
    for nb, (audio, metadata) in enumerate(loader):
        audio = audio.to(device)
        with torch.no_grad():
            latents = ae.encode(audio, ae.sample_rate)
        for i, latent in enumerate(latents):
            latent_np = latent.float().cpu().numpy()
            md = dict(metadata[i])
            path = md["path"]
            sample_id = Path(path).stem
            padding_mask = (
                F.interpolate(
                    md["padding_mask"][0].unsqueeze(0).unsqueeze(1).float(),
                    size=latent_np.shape[-1],
                    mode="nearest",
                ).squeeze(0).squeeze(0).int()
            )
            meta = {"mode": f"full_pipeline_sample_size={sample_size}", "path": path,
                    "raw_latent_frames": int(latent_np.shape[-1])}
            if not pad_output:
                padding_np = padding_mask.cpu().numpy()
                valid_indices = np.where(padding_np == 1)[0]
                if len(valid_indices) > 0:
                    valid_length = valid_indices[-1] + 1
                    latent_np = latent_np[:, :valid_length]
                    meta["trimmed_to"] = int(valid_length)
            out[sample_id] = (latent_np, meta)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=os.path.expanduser("~/mosh-loras/datasets/bro-sa3"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample-size", default="auto", help='"auto" or an int sample_size for the full SampleDataset path')
    ap.add_argument("--clips", nargs="*", default=["broi_00_00", "broi_00_01"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--pad-output", action="store_true", help="mirror pre_encode_dataset.py's --pad flag (default off)")
    args = ap.parse_args()

    device = args.device
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device}")

    ae = AutoencoderModel.from_pretrained("same-l", device=device)
    print(f"loaded same-l: sample_rate={ae.sample_rate} downsampling_ratio={ae.autoencoder.downsampling_ratio} "
          f"latent_dim={ae.autoencoder.latent_dim}")

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset_dir).expanduser()

    results = {}
    if args.sample_size == "auto":
        for clip in args.clips:
            wav_path = dataset_dir / f"{clip}.wav"
            lat, meta = encode_auto(ae, wav_path, device)
            results[clip] = (lat, meta)
    else:
        sample_size = int(args.sample_size)
        full = encode_full_pipeline(ae, dataset_dir, sample_size, device, args.pad_output)
        for clip in args.clips:
            if clip in full:
                results[clip] = full[clip]
            else:
                print(f"WARNING: {clip} not found in dataset pass (dataset has only clips present in --dataset-dir)")

    manifest = []
    for clip, (lat, meta) in results.items():
        np.save(out_dir / f"{clip}.npy", lat)
        manifest.append({"id": clip, "shape": list(lat.shape), **meta,
                          "abs_sum": float(np.abs(lat).sum()),
                          "mean": float(lat.mean()), "std": float(lat.std())})
        print(f"[{clip}] shape={lat.shape} mode={meta.get('mode')} abs_sum={np.abs(lat).sum():.2f} "
              f"mean={lat.mean():.5f} std={lat.std():.5f}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
