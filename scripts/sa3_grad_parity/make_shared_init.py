"""Generate the shared lora_a/lora_b init safetensors used by BOTH the torch
and Rust sides of the gradient-parity harness. Small nonzero seeded values
for both A and B (so the DoRA norm term is genuinely exercised off-init,
per the task brief), rank 16.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path.home() / "AI" / "stable-audio-3"))

from sa3_grad_parity_torch import build_target_names, load_base_model  # noqa: E402

RANK = 16
SEED = 424242


def main():
    model = load_base_model(dtype=torch.float32)
    names = build_target_names()
    rng = np.random.default_rng(SEED)

    out = {}
    for name in names:
        mod = model.get_submodule(name)
        w = mod.weight
        fan_out = w.shape[0]
        fan_in = int(np.prod(w.shape[1:]))
        a = rng.normal(0.0, 0.02, size=(RANK, fan_in)).astype(np.float32)
        b = rng.normal(0.0, 0.02, size=(fan_out, RANK)).astype(np.float32)
        out[f"{name}.lora_a"] = torch.from_numpy(a)
        out[f"{name}.lora_b"] = torch.from_numpy(b)

    outpath = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shared_lora_init.safetensors")
    save_file(out, str(outpath))
    print(f"wrote {len(out)} tensors to {outpath}")


if __name__ == "__main__":
    main()
