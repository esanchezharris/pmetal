#!/usr/bin/env python3
"""augment_crops.py — phase-shifted crop augmentation for a grid-tiled clip dataset.

The bro-sa3 corpus is 33 x 20s clips cut by `make_clips.py grid` as CONTIGUOUS,
non-overlapping tiles of 4 songs (verified from the dataset's own manifest.json:
per-song coverage 0..end with zero gaps). The original full-length sources are
gone (demucs stems deleted), but contiguity means concatenating each song's
tiles in order reconstructs the source audio SAMPLE-EXACTLY - which this script
verifies before trusting it (every original tile must re-slice out of the
reconstruction byte-identically, or it aborts).

It then re-tiles each reconstructed song at K-1 additional phase offsets
(stride = clip_len/K, e.g. K=3 -> extra tilings at +6.67s and +13.33s), emitting
only NEW windows (the offset-0 tiling IS the original dataset, which is copied
through unchanged). Each new crop straddles two original tiles - musical
material the model has only ever seen split across a boundary. Captions are
inherited from the original tile containing the crop's midpoint (per-clip BPM
captions stay approximately right because neighbors of the same song share
tempo).

Output is a normal mosh-loras dataset dir (<id>.wav + <id>.txt + manifest.json)
- feed it to the UNCHANGED precompute.py. Names sort so the original clips come
first per song (`broi_00_00 < broi_00_x1_00`), keeping the eval probe's
first-N-by-manifest-order clip selection identical to the un-augmented run.

Usage:
  python3 augment_crops.py --dataset-dir ~/mosh-loras/datasets/bro-sa3 \
      --out-dir ~/mosh-loras/datasets/bro-sa3-crops3 --k 3
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np


def read_wav_raw(path: Path) -> tuple[np.ndarray, int, int]:
    """Raw PCM frames (int, untouched) + sample rate + sample width."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        width = w.getsampwidth()
        ch = w.getnchannels()
        frames = w.readframes(w.getnframes())
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}[width]
    data = np.frombuffer(frames, dtype=dtype).reshape(-1, ch)
    return data, sr, width


def write_wav_raw(path: Path, data: np.ndarray, sr: int, width: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", type=int, default=3,
                    help="Total phase tilings per song (1 original + K-1 new). Default 3.")
    args = ap.parse_args()

    src = Path(args.dataset_dir).expanduser().resolve()
    out = Path(args.out_dir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"error: --out-dir {out} exists and is not empty (refusing to mix)")
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src / "manifest.json").read_text())
    by_song: dict[str, list[dict]] = collections.defaultdict(list)
    for e in manifest:
        prefix, song, _ = e["clip"].rsplit("_", 2)
        by_song[f"{prefix}_{song}"].append(e)

    out_manifest: list[dict] = []
    n_copied = n_new = 0
    for song_key, entries in sorted(by_song.items()):
        entries.sort(key=lambda e: e["start"])

        # 1. Contiguity is a precondition, not an assumption.
        for a, b in zip(entries, entries[1:]):
            if abs(a["end"] - b["start"]) > 1e-6:
                sys.exit(f"error: {a['clip']} ends {a['end']} but {b['clip']} starts {b['start']} - "
                         f"non-contiguous tiles; this song cannot be reconstructed")

        # 2. Reconstruct the song; verify every tile re-slices byte-exactly.
        tiles = []
        sr = width = None
        for e in entries:
            data, s, w_ = read_wav_raw(src / f"{e['clip']}.wav")
            if sr is None:
                sr, width = s, w_
            elif (s, w_) != (sr, width):
                sys.exit(f"error: {e['clip']} has sr={s}/width={w_}, song started {sr}/{width}")
            tiles.append(data)
        song = np.concatenate(tiles, axis=0)
        base_t0 = entries[0]["start"]  # 0.0 for every real song, kept general
        pos = 0
        for e, tile in zip(entries, tiles):
            resliced = song[pos:pos + len(tile)]
            if not np.array_equal(resliced, tile):
                sys.exit(f"error: reconstruction self-check FAILED at {e['clip']} - aborting")
            pos += len(tile)
        print(f"{song_key}: reconstructed {len(song)/sr:.1f}s from {len(entries)} tiles "
              f"(self-check byte-exact)")

        # 3. Copy the originals through unchanged.
        for e in entries:
            for ext in (".wav", ".txt"):
                shutil.copy2(src / f"{e['clip']}{ext}", out / f"{e['clip']}{ext}")
            out_manifest.append(dict(e, augmented=False))
            n_copied += 1

        # 4. New phase-shifted tilings. Window length = the song's modal tile
        #    length (20s); offsets at j*len/K for j=1..K-1.
        clip_len_s = max((e["end"] - e["start"]) for e in entries)
        clip_frames = int(round(clip_len_s * sr))
        total_frames = len(song)
        for j in range(1, args.k):
            offset_s = j * clip_len_s / args.k
            start_f = int(round(offset_s * sr))
            n = 0
            while start_f + clip_frames <= total_frames:
                crop = song[start_f:start_f + clip_frames]
                mid_s = base_t0 + (start_f + clip_frames / 2) / sr
                donor = next(e for e in entries if e["start"] <= mid_s < e["end"] + 1e-6)
                name = f"{song_key}_x{j}_{n:02d}"
                write_wav_raw(out / f"{name}.wav", crop, sr, width)
                shutil.copy2(src / f"{donor['clip']}.txt", out / f"{name}.txt")
                out_manifest.append({
                    "clip": name,
                    "source": f"reconstructed:{song_key}",
                    "start": round(base_t0 + start_f / sr, 3),
                    "end": round(base_t0 + (start_f + clip_frames) / sr, 3),
                    "bpm": donor.get("bpm"),
                    "caption_from": donor["clip"],
                    "augmented": True,
                })
                n_new += 1
                n += 1
                start_f += clip_frames  # same non-overlap-within-tiling as the original grid
            print(f"  offset +{offset_s:.2f}s: {n} new crops")

    (out / "manifest.json").write_text(json.dumps(out_manifest, indent=1))
    print(f"\nTOTAL: {n_copied} originals + {n_new} new crops -> {out}")


if __name__ == "__main__":
    main()
