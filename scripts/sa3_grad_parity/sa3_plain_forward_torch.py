"""Diagnostic: PLAIN (no LoRA at all) forward-parity check, torch side.
Isolates whether the base-weight loading / forward call itself matches
Rust's `Sa3Dit::forward`, independent of any LoRA/DoRA wrapping.
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path.home() / "AI" / "stable-audio-3"))
from sa3_grad_parity_torch import load_base_model, load_sample  # noqa: E402


def main():
    model = load_base_model(dtype=torch.float32)
    model.eval()

    lat_a, cross_a, gcond_a = load_sample("broi_00_00")
    lat_b, cross_b, gcond_b = load_sample("broi_00_01")
    latents = torch.stack([lat_a, lat_b], dim=0).float()
    cross = torch.stack([cross_a, cross_b], dim=0).float()
    gcond = torch.stack([gcond_a, gcond_b], dim=0).float()
    B, C, T = latents.shape

    t = torch.tensor([0.5, 0.9], dtype=torch.float32)
    import numpy as np
    rng = np.random.default_rng(777)
    noise = torch.from_numpy(rng.standard_normal(latents.shape).astype(np.float32))
    z_t = latents * (1.0 - t)[:, None, None] + noise * t[:, None, None]
    target = noise - latents
    padding_mask = torch.ones(B, T, dtype=torch.bool)

    with torch.no_grad():
        output = model(
            z_t, t,
            cross_attn_cond=cross,
            global_embed=gcond,
            local_add_cond=None,
            cfg_dropout_prob=0.0,
            cfg_scale=1.0,
            padding_mask=padding_mask,
            mask=padding_mask,
        )
    loss = ((output - target) ** 2).mean()
    print(f"PLAIN torch loss = {float(loss):.8f}")
    print(f"output stats: mean={output.mean().item():.6f} std={output.std().item():.6f} "
          f"absmax={output.abs().max().item():.6f}")

    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out_plain")
    outdir.mkdir(exist_ok=True, parents=True)
    save_file({"z_t": z_t, "t": t, "cross": cross, "gcond": gcond, "target": target,
               "output": output}, str(outdir / "plain_batch.safetensors"))
    (outdir / "plain_meta.txt").write_text(f"loss={float(loss)}\n")


if __name__ == "__main__":
    main()
