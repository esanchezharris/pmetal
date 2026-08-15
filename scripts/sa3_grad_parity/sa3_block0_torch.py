"""Block-0-only forward diagnostic -- TORCH side.

Registers a forward hook on `model.transformer.layers[0]` (torch's real
`ContinuousTransformer.forward()` pre-loop setup -- project_in, memory-token
concat, rotary_pos_emb, global_cond_embedder -- runs untouched; we just
snoop on what block 0 receives and produces) during a real, full,
LoRA-free forward pass. Avoids hand-reimplementing the pre-loop setup,
which the prior session flagged as the reason step 6(a) wasn't finished.

Dumps block0_input (x fed to layer 0, post project_in+memory-tokens),
block0_context (cross-attn context, raw 257-token cross_attn_cond after
internal to_cond_embed), block0_global_cond (post global_cond_embedder),
and block0_output (x after layer 0) to safetensors, plus final model
output/loss for a top-level sanity cross-check against the existing
harness's numbers.
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path.home() / "AI" / "stable-audio-3"))
from sa3_grad_parity_torch import load_base_model, load_sample  # noqa: E402


def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out_block0")
    outdir.mkdir(exist_ok=True, parents=True)

    model = load_base_model(dtype=torch.float32)
    model.eval()

    captured = {}

    def hook(module, args, kwargs, output):
        # forward(self, x, context=None, global_cond=None, local_add_cond=None, ...)
        x_in = args[0] if len(args) > 0 else kwargs["x"]
        captured["block0_input"] = x_in.detach().clone()
        captured["block0_context"] = kwargs.get("context", args[1] if len(args) > 1 else None)
        gc = kwargs.get("global_cond", None)
        if gc is not None:
            captured["block0_global_cond"] = gc.detach().clone()
        captured["block0_output"] = output.detach().clone()

    layer0 = model.transformer.layers[0]
    handle = layer0.register_forward_hook(hook, with_kwargs=True)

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
    handle.remove()
    loss = ((output - target) ** 2).mean()
    print(f"PLAIN torch loss = {float(loss):.8f}  (cross-check vs sa3_plain_forward_torch.py)")

    b0_in = captured["block0_input"]
    b0_out = captured["block0_output"]
    b0_ctx = captured["block0_context"]
    print(f"block0_input  shape={tuple(b0_in.shape)} mean={b0_in.mean():.6f} std={b0_in.std():.6f}")
    print(f"block0_output shape={tuple(b0_out.shape)} mean={b0_out.mean():.6f} std={b0_out.std():.6f}")
    print(f"block0_output - block0_input delta: mean={ (b0_out-b0_in).abs().mean():.6f} "
          f"max={(b0_out-b0_in).abs().max():.6f}")

    dump = {
        "block0_input": b0_in,
        "block0_output": b0_out,
        "block0_context": b0_ctx,
        "z_t": z_t, "t": t, "cross": cross, "gcond": gcond,
        "final_output": output.detach().clone(),
    }
    if "block0_global_cond" in captured:
        dump["block0_global_cond"] = captured["block0_global_cond"]
    save_file(dump, str(outdir / "block0_torch.safetensors"))
    print(f"wrote {outdir / 'block0_torch.safetensors'}")


if __name__ == "__main__":
    main()
