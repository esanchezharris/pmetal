"""Gradient-parity harness -- TORCH (reference) side.

Builds the real `stable_audio_3.models.dit.DiffusionTransformer` (medium
config), loads it with the SAME physical weights pmetal's Rust trains on
(`dit_medium_f16.npz`, upconverted fp16->fp32), wraps the same 228 Linear/
Conv1d targets with the OFFICIAL `add_lora_by_name` (dora-rows, r16),
injects a FIXED shared lora_A/lora_B init (magnitude left at its natural
||W||_row init -- identical on both sides given identical base weights),
runs one forward+backward of the C1 rectified-flow loss on a frozen batch
(2 real precomputed samples, fixed t, fixed noise), and dumps the loss +
all 684 adapter-parameter gradients to a safetensors file for comparison
against the Rust side.

CORRECTED 2026-08-13 (gradient-parity session, forward-bug fix): the
local_add_cond convention is now an explicit all-ZERO `[B, 257, T]` tensor,
NOT `None`. This is NOT the same thing, and passing `None` here was the
actual bug in this harness (not a Rust bug): torch's real
`_apply_local_conditioning` (transformer.py:978-982) SKIPS the whole
`to_local_embed` computation when `local_add_cond is None` (zero
contribution, by construction), whereas pmetal's Rust
`Sa3Dit::forward` (stable_audio3.rs:649-652) and the independent MLX
python reference (dit_mlx_medium.py:257) both convert an absent
local_add_cond into an ACTUAL zero tensor and unconditionally compute
`to_local_embed(zeros)` at every block -- a real, nonzero contribution on
a TRAINED checkpoint (to_local_embed's zero-init only holds at
initialization, not after training). Verified empirically
(scripts/sa3_grad_parity/sa3_localcond_ab_test.py): torch with
local_add_cond=None gives loss 1.19583201 (Rust/MLX floor: 6% off);
torch with an explicit zero tensor gives loss 1.14392698, matching the
independent MLX reference's 1.14392710 to 1.2e-7 -- the fp32
cross-framework floor. Passing zeros (not None) is therefore the correct
choice for THIS harness's stated purpose (verify Rust's OWN
forward+backward against ground truth using the SAME forward function
Rust actually computes) -- it is a SEPARATE, open question (not resolved
by this harness) whether Rust's "compute on zeros" convention itself
should instead be changed to match torch's "skip" semantics, and/or
whether real training should feed the officially-documented
ones-mask+zero-content convention instead of either. See the memory
ledger for the full writeup.

Run with:
    <venv>/bin/python sa3_grad_parity_torch.py --workdir <dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO = Path.home() / "AI" / "stable-audio-3"
sys.path.insert(0, str(REPO))

from stable_audio_3.models.dit import DiffusionTransformer  # noqa: E402
from stable_audio_3.models.lora.model import LoRAParametrization  # noqa: E402
from stable_audio_3.models.lora.model import add_lora_by_name  # noqa: E402
from functools import partial  # noqa: E402

NPZ_PATH = REPO / "optimized" / "mlx" / "models" / "mlx" / "dit_medium_f16.npz"
PRECOMPUTE_DIR = Path.home() / "AI" / "pmetal" / "scripts" / "sa3_precompute" / "out" / "bro-sa3-full"

EXCLUDED_KEYS = {
    "cond.padding_embedding",
    "cond.seconds_total_bias",
    "cond.seconds_total_weight",
    "transformer.rotary_pos_emb.inv_freq",
}

DEPTH = 24
RANK = 16
ALPHA = 16.0


def build_target_names():
    names = [
        "preprocess_conv",
        "postprocess_conv",
        "to_cond_embed.0",
        "to_cond_embed.2",
        "to_global_embed.0",
        "to_global_embed.2",
        "to_timestep_embed.0",
        "to_timestep_embed.2",
        "transformer.project_in",
        "transformer.project_out",
        "transformer.global_cond_embedder.0",
        "transformer.global_cond_embedder.2",
    ]
    for i in range(DEPTH):
        p = f"transformer.layers.{i}"
        names += [
            f"{p}.self_attn.to_qkv",
            f"{p}.self_attn.to_out",
            f"{p}.cross_attn.to_q",
            f"{p}.cross_attn.to_kv",
            f"{p}.cross_attn.to_out",
            f"{p}.ff.ff.0.proj",
            f"{p}.ff.ff.2",
            f"{p}.to_local_embed.0",
            f"{p}.to_local_embed.2",
        ]
    assert len(names) == 228, len(names)
    return names


def convert_npz_key_to_torch(key: str):
    """Reverse the MLX-side key conversion back to torch's native
    `DiffusionTransformer.state_dict()` naming.

    Rules (cross-checked against pmetal's `loader.rs::rename_sa3_dit_key`
    and its `SA3_KNOWN_EXCLUDED_KEYS`, and against `transformer.py`'s real
    module tree read directly):
      - drop the 4 known-excluded (conditioner + rotary buffer) keys
      - `*_norm.weight` -> `*_norm.gamma` (torch RMSNorm's real param name
        is `gamma`, confirmed at stable_audio_3/models/transformer.py:399)
      - `to_local_embed.seq.{0,2}.*` -> `to_local_embed.{0,2}.*` (torch's
        `to_local_embed` is a bare `nn.Sequential`, confirmed at
        transformer.py:947; MLX's port wraps it in an extra `.seq` attr)
      - everything else (Linear/Conv1d weights+biases, to_scale_shift_gate,
        memory_tokens) passes through unchanged
    """
    if key in EXCLUDED_KEYS:
        return None
    out = key
    if out.endswith("_norm.weight"):
        out = out[: -len(".weight")] + ".gamma"
    out = out.replace(".to_local_embed.seq.", ".to_local_embed.")
    return out


def load_base_model(dtype=torch.float32) -> DiffusionTransformer:
    print(f"loading npz weights from {NPZ_PATH} ...", flush=True)
    raw = np.load(NPZ_PATH)
    torch_sd = {}
    for k in raw.keys():
        tk = convert_npz_key_to_torch(k)
        if tk is None:
            continue
        arr = raw[k]
        t = torch.from_numpy(np.array(arr)).to(dtype)
        # Conv1d weight layout: MLX stores [out, kernel, in]; torch wants
        # [out, in, kernel]. Only preprocess_conv/postprocess_conv are Conv1d.
        if tk in ("preprocess_conv.weight", "postprocess_conv.weight"):
            t = t.transpose(1, 2).contiguous()
        torch_sd[tk] = t

    model = DiffusionTransformer(
        io_channels=256,
        embed_dim=1536,
        cond_token_dim=768,
        project_cond_tokens=True,
        global_cond_dim=768,
        project_global_cond=True,
        depth=24,
        num_heads=24,
        global_cond_type="adaLN",
        diffusion_objective="rectified_flow",
        timestep_features_type="expo",
        timestep_features_dim=256,
        local_add_cond_dim=257,
        attn_kwargs={"qk_norm": "rms", "differential": True},
        norm_type="rms_norm",
        norm_kwargs={"force_fp32": True},
        ff_kwargs={"mult": 4.0},
        num_memory_tokens=64,
    ).to(dtype)

    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(torch_sd.keys())
    missing = model_keys - ckpt_keys
    unexpected = ckpt_keys - model_keys
    print(f"model keys: {len(model_keys)}  ckpt keys: {len(ckpt_keys)}  "
          f"missing: {len(missing)}  unexpected: {len(unexpected)}", flush=True)
    if missing:
        print("MISSING (first 20):", sorted(missing)[:20])
    if unexpected:
        print("UNEXPECTED (first 20):", sorted(unexpected)[:20])

    incompat = model.load_state_dict(torch_sd, strict=False)
    assert not incompat.unexpected_keys, incompat.unexpected_keys
    # missing_keys should be exactly the non-learned buffer we excluded
    # (rotary_pos_emb.inv_freq) -- everything else must load.
    real_missing = [k for k in incompat.missing_keys if "rotary_pos_emb" not in k]
    assert not real_missing, f"real missing keys: {real_missing}"
    print(f"loaded OK. missing_keys={incompat.missing_keys}", flush=True)
    return model


def load_sample(sample_id: str):
    p = PRECOMPUTE_DIR / "tensors" / f"{sample_id}.safetensors"
    sd = load_file(str(p))
    return sd["latent"], sd["cross_attn_cond_raw"], sd["global_cond_raw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--sample-a", default="broi_00_00")
    ap.add_argument("--sample-b", default="broi_00_01")
    ap.add_argument("--t-a", type=float, default=0.5)
    ap.add_argument("--t-b", type=float, default=0.9)
    ap.add_argument("--noise-seed", type=int, default=777)
    ap.add_argument("--shared-init", required=True,
                     help="safetensors with pre-generated lora_a/lora_b per target")
    args = ap.parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model = load_base_model(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    names = build_target_names()
    lora_config = {
        torch.nn.Linear: {
            "weight": partial(LoRAParametrization.from_linear, rank=RANK,
                               lora_alpha=ALPHA, adapter_type="dora-rows", lora_index=0),
        },
        torch.nn.Conv1d: {
            "weight": partial(LoRAParametrization.from_conv1d, rank=RANK,
                               lora_alpha=ALPHA, adapter_type="dora-rows", lora_index=0),
        },
    }
    add_lora_by_name(model, names, lora_config=lora_config)

    # Sanity: exactly 228 modules got a DoRA parametrization.
    wrapped = [n for n, m in model.named_modules() if hasattr(m, "parametrizations")]
    print(f"wrapped modules: {len(wrapped)}", flush=True)
    assert len(wrapped) == 228, len(wrapped)

    # Inject the SAME lora_a / lora_b values used on the Rust side.
    shared = load_file(args.shared_init)
    for name in names:
        mod = model.get_submodule(name)
        param = mod.parametrizations.weight[0]
        assert isinstance(param, LoRAParametrization)
        a = shared[f"{name}.lora_a"]
        b = shared[f"{name}.lora_b"]
        assert param.lora_A.shape == a.shape, (name, param.lora_A.shape, a.shape)
        assert param.lora_B.shape == b.shape, (name, param.lora_B.shape, b.shape)
        with torch.no_grad():
            param.lora_A.copy_(a)
            param.lora_B.copy_(b)
        param.lora_A.requires_grad_(True)
        param.lora_B.requires_grad_(True)
        param.magnitude.requires_grad_(True)

    # ---- Frozen batch: 2 real precomputed samples, fixed t, fixed noise ----
    lat_a, cross_a, gcond_a = load_sample(args.sample_a)
    lat_b, cross_b, gcond_b = load_sample(args.sample_b)
    assert lat_a.shape == lat_b.shape, "samples must share T_lat for this harness"
    latents = torch.stack([lat_a, lat_b], dim=0).float()       # [2, 256, T]
    cross = torch.stack([cross_a, cross_b], dim=0).float()     # [2, 257, 768]
    gcond = torch.stack([gcond_a, gcond_b], dim=0).float()     # [2, 768]
    B, C, T = latents.shape

    t = torch.tensor([args.t_a, args.t_b], dtype=torch.float32)
    rng = np.random.default_rng(args.noise_seed)
    noise = torch.from_numpy(rng.standard_normal(latents.shape).astype(np.float32))

    # C1 convention (matches pmetal's loss.rs): z_t = (1-t)*x0 + t*noise,
    # target = noise - x0, model called with the SAME un-flipped t.
    z_t = latents * (1.0 - t)[:, None, None] + noise * t[:, None, None]
    target = noise - latents

    padding_mask = torch.ones(B, T, dtype=torch.bool)

    # [B, LOCAL_ADD_COND_DIM, T] (channel-first -- DiffusionTransformer.forward
    # rearranges "b c t -> b t c" internally, transformer.py:224-225). An
    # explicit zero tensor, NOT None -- see the module docstring: None makes
    # real torch SKIP to_local_embed, which is not what Rust/MLX compute.
    local_add_cond = torch.zeros(B, 257, T, dtype=torch.float32)

    output = model(
        z_t, t,
        cross_attn_cond=cross,
        global_embed=gcond,
        local_add_cond=local_add_cond,
        cfg_dropout_prob=0.0,
        cfg_scale=1.0,
        padding_mask=padding_mask,
        mask=padding_mask,
    )
    loss = ((output - target) ** 2).mean()
    print(f"loss = {float(loss):.8f}", flush=True)
    loss.backward()

    grads = {}
    n_none = 0
    for name in names:
        mod = model.get_submodule(name)
        param = mod.parametrizations.weight[0]
        for attr in ("lora_A", "lora_B", "magnitude"):
            g = getattr(param, attr).grad
            key = f"{name}.{attr}"
            if g is None:
                n_none += 1
                grads[key] = torch.zeros_like(getattr(param, attr))
            else:
                grads[key] = g.detach().clone().float()
    print(f"dumped {len(grads)} gradient tensors ({n_none} were None -> zeros)", flush=True)
    assert len(grads) == 228 * 3

    save_file(grads, str(workdir / "torch_grads.safetensors"))
    meta = {"loss": float(loss)}
    import json
    (workdir / "torch_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {workdir / 'torch_grads.safetensors'}", flush=True)

    # Dump the exact frozen batch (raw latents + noise + t + conditioning)
    # so the Rust side consumes byte-identical inputs rather than
    # re-deriving noise from a seed via a different RNG algorithm.
    save_file(
        {
            "latents": latents.detach().clone(),
            "noise": noise.detach().clone(),
            "t": t.detach().clone(),
            "cross": cross.detach().clone(),
            "gcond": gcond.detach().clone(),
            "z_t": z_t.detach().clone(),
            "target": target.detach().clone(),
        },
        str(workdir / "shared_batch.safetensors"),
    )
    print(f"wrote {workdir / 'shared_batch.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
