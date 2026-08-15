import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path.home() / "AI" / "stable-audio-3"))
sys.path.insert(0, str(Path.home() / "AI" / "pmetal" / "scripts" / "sa3_grad_parity"))
from sa3_grad_parity_torch import load_base_model, load_sample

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

def run(local_add_cond):
    with torch.no_grad():
        output = model(
            z_t, t, cross_attn_cond=cross, global_embed=gcond,
            local_add_cond=local_add_cond,
            cfg_dropout_prob=0.0, cfg_scale=1.0,
            padding_mask=padding_mask, mask=padding_mask,
        )
    loss = ((output - target) ** 2).mean()
    return float(loss), output

loss_none, out_none = run(None)
print(f"local_add_cond=None (torch skip):        loss = {loss_none:.8f}")

zeros = torch.zeros(B, 257, T, dtype=torch.float32)  # [B, C, T] -- rearranged internally by DiffusionTransformer.forward
loss_zeros, out_zeros = run(zeros)
print(f"local_add_cond=zeros (Rust/MLX-matching): loss = {loss_zeros:.8f}")

print(f"RUST/MLX reference loss (from memory note) = 1.14392710")
print(f"delta |loss_zeros - rust_mlx| = {abs(loss_zeros - 1.14392710):.6f}")
print(f"delta |loss_none - rust_mlx|  = {abs(loss_none - 1.14392710):.6f}")
print(f"output diff (zeros vs none): mean_abs={ (out_zeros-out_none).abs().mean():.6f} max_abs={(out_zeros-out_none).abs().max():.6f}")
