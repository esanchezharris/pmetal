"""Stream ONLY the DiT tensors of stable-audio-3-medium-base into a local fp16
safetensors, without ever landing the full 9.22 GB `model.safetensors`.

Why: the official LoRA recipe fine-tunes medium-BASE, while every pmetal run so
far trained on the ARC/distilled deployment checkpoint (from the
`stable-audio-3-optimized` repo) — the leading explanation for the local-vs-cloud
quality gap. The base repo's single 9.22 GB file does not fit this machine's free
space, but its `model.*` (DiT, 5.81 GB fp32) is separable from `pretransform.*`
(the SAME-L VAE, 3.41 GB) which pmetal never needs — latents are precomputed.

safetensors is a flat header + contiguous data blob, so each tensor is fetchable
with an HTTP range request. Keys are written through UNCHANGED (torch layout);
pmetal's `pytorch_to_mlx_sa3_key` fallback handles the remap at load time.
"""
from __future__ import annotations

import json
import struct
import sys
import urllib.request

import numpy as np
from huggingface_hub import get_token, hf_hub_url
from safetensors.numpy import save_file

REPO = "stabilityai/stable-audio-3-medium-base"
FILE = "model.safetensors"
PREFIX = "model."  # the DiT; excludes pretransform.* (VAE) and conditioner.*
CHUNK_TARGET = 256 * 1024 * 1024  # coalesce adjacent tensors into ~256MB reads


def _read_range(url: str, token: str | None, start: int, end: int) -> bytes:
    headers = {"Range": f"bytes={start}-{end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(4):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=300
            ).read()
        except Exception as exc:  # transient network — retry with backoff
            if attempt == 3:
                raise
            print(f"    retry {attempt + 1} after {type(exc).__name__}", flush=True)


_DTYPE = {"F32": np.float32, "F16": np.float16, "BF16": None, "F64": np.float64}


def _decode(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        np_dt = _DTYPE.get(dtype)
        if np_dt is None:
            raise ValueError(f"unsupported dtype {dtype}")
        arr = np.frombuffer(raw, np_dt)
    return arr.reshape(shape)


def main(out_path: str) -> int:
    url = hf_hub_url(REPO, FILE)
    token = get_token()

    n = struct.unpack("<Q", _read_range(url, token, 0, 7)[:8])[0]
    header = json.loads(_read_range(url, token, 8, 8 + n - 1))
    header.pop("__metadata__", None)
    data_start = 8 + n

    wanted = sorted(
        ((k, v) for k, v in header.items() if k.startswith(PREFIX)),
        key=lambda kv: kv[1]["data_offsets"][0],
    )
    total = sum(v["data_offsets"][1] - v["data_offsets"][0] for _, v in wanted)
    print(f"{len(wanted)} DiT tensors, {total / 1e9:.2f} GB fp32 -> fp16", flush=True)

    out: dict[str, np.ndarray] = {}
    done = 0
    i = 0
    while i < len(wanted):
        # coalesce a contiguous span so we issue few large reads, not 522 small ones
        span_start = wanted[i][1]["data_offsets"][0]
        j = i
        while (
            j + 1 < len(wanted)
            and wanted[j + 1][1]["data_offsets"][1] - span_start <= CHUNK_TARGET
        ):
            j += 1
        span_end = wanted[j][1]["data_offsets"][1]
        blob = _read_range(url, token, data_start + span_start, data_start + span_end - 1)

        for k, v in wanted[i : j + 1]:
            a, b = v["data_offsets"]
            arr = _decode(blob[a - span_start : b - span_start], v["dtype"], v["shape"])
            out[k] = arr.astype(np.float16)
            done += b - a
        del blob
        print(f"  {done / 1e9:6.2f}/{total / 1e9:.2f} GB", flush=True)
        i = j + 1

    save_file(out, out_path)
    print(f"wrote {out_path} ({len(out)} tensors)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
