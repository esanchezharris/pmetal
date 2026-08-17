"""Compare torch_grads.safetensors vs rust_grads.safetensors: per-family
relative error + cosine similarity over all 684 adapter-parameter
gradients (228 targets x {lora_a, lora_b, magnitude}).

Usage: python compare_grads.py <workdir>   (expects torch_grads.safetensors
and rust_grads.safetensors inside <workdir>)
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open


def load_all(path):
    """Load a gradient shard, normalizing lora_A/lora_B (torch's own param
    attribute names) to lora_a/lora_b (Rust's) so both sides compare under
    one canonical key set -- purely a naming convention difference, not
    semantically meaningful (torch's LoRAParametrization calls them
    lora_A/lora_B; Rust's DoraLinear calls them lora_a/lora_b)."""
    out = {}
    with safe_open(str(path), framework="np") as f:
        for k in f.keys():
            nk = k.replace(".lora_A", ".lora_a").replace(".lora_B", ".lora_b")
            out[nk] = f.get_tensor(k).astype(np.float64)
    return out


def rel_err(a, b):
    num = np.linalg.norm(a - b)
    den = max(np.linalg.norm(a), 1e-12)
    return float(num / den)


def cosine(a, b):
    af, bf = a.flatten(), b.flatten()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(af, bf) / (na * nb))


def family_of(key: str) -> str:
    # key like "transformer.layers.3.self_attn.to_qkv.lora_a"
    # or "preprocess_conv.lora_b" / "transformer.layers.7.to_local_embed.0.magnitude"
    parts = key.split(".")
    attr = parts[-1]  # lora_a / lora_b / magnitude
    body = ".".join(parts[:-1])
    if body.startswith("transformer.layers."):
        # transformer.layers.N.<rest>
        rest = ".".join(body.split(".")[3:])
        fam = rest
    else:
        fam = body
    return f"{fam}.{attr}"


def main():
    workdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    torch_g = load_all(workdir / "torch_grads.safetensors")
    rust_g = load_all(workdir / "rust_grads.safetensors")

    assert set(torch_g.keys()) == set(rust_g.keys()), (
        set(torch_g.keys()) ^ set(rust_g.keys())
    )
    print(f"{len(torch_g)} tensors on both sides.\n")

    per_key = {}
    for k in torch_g:
        a, b = torch_g[k], rust_g[k]
        if a.shape != b.shape:
            # magnitude: torch keeps it 1-D (256,), Rust's DoRA stores it as
            # a column (256, 1) -- squeeze to compare, same values either way.
            a, b = a.reshape(-1), b.reshape(-1)
            assert a.shape == b.shape, (k, torch_g[k].shape, rust_g[k].shape)
        per_key[k] = (rel_err(a, b), cosine(a, b), float(np.abs(a).max()), float(np.abs(b).max()))

    # Overall
    all_re = np.array([v[0] for v in per_key.values()])
    all_cos = np.array([v[1] for v in per_key.values() if not np.isnan(v[1])])
    print("=== OVERALL (684 tensors) ===")
    print(f"rel_err: mean={all_re.mean():.6e} median={np.median(all_re):.6e} "
          f"max={all_re.max():.6e} p95={np.percentile(all_re,95):.6e}")
    print(f"cosine:  mean={all_cos.mean():.8f} min={all_cos.min():.8f} "
          f"(n_nan={len(per_key)-len(all_cos)})")
    print()

    # Per-family (attr-agnostic first: group by attr)
    by_attr = defaultdict(list)
    for k, v in per_key.items():
        attr = k.split(".")[-1]
        by_attr[attr].append(v)
    print("=== BY ADAPTER-PARAM TYPE ===")
    for attr in ("lora_a", "lora_b", "magnitude"):
        vals = by_attr[attr]
        re = np.array([v[0] for v in vals])
        cos = np.array([v[1] for v in vals if not np.isnan(v[1])])
        print(f"{attr:10s} n={len(vals):3d}  rel_err mean={re.mean():.6e} max={re.max():.6e}  "
              f"cosine mean={cos.mean():.8f} min={cos.min():.8f}")
    print()

    # Per module-family (fam.attr), sorted worst-first by rel_err
    fam_agg = defaultdict(list)
    for k, v in per_key.items():
        fam_agg[family_of(k)].append(v)
    fam_summary = []
    for fam, vals in fam_agg.items():
        re = np.array([v[0] for v in vals])
        cos = np.array([v[1] for v in vals if not np.isnan(v[1])])
        fam_summary.append((fam, len(vals), re.mean(), re.max(),
                             cos.mean() if len(cos) else float("nan")))
    fam_summary.sort(key=lambda x: -x[3])  # worst max rel_err first

    print("=== PER MODULE-FAMILY (worst 25 by max rel_err) ===")
    print(f"{'family':45s} {'n':>4s} {'mean_re':>12s} {'max_re':>12s} {'mean_cos':>10s}")
    for fam, n, mre, xre, mcos in fam_summary[:25]:
        print(f"{fam:45s} {n:4d} {mre:12.4e} {xre:12.4e} {mcos:10.6f}")

    print()
    print("=== PER MODULE-FAMILY (best 10 by max rel_err) ===")
    for fam, n, mre, xre, mcos in fam_summary[-10:]:
        print(f"{fam:45s} {n:4d} {mre:12.4e} {xre:12.4e} {mcos:10.6f}")

    print()
    # Worst 15 individual tensors
    worst = sorted(per_key.items(), key=lambda kv: -kv[1][0])[:15]
    print("=== WORST 15 INDIVIDUAL TENSORS ===")
    for k, (re, cos, amax_t, amax_r) in worst:
        print(f"{k:60s} rel_err={re:10.4e} cos={cos:9.6f} |max|torch={amax_t:.4e} |max|rust={amax_r:.4e}")

    # Verdict
    print()
    thresh_clean = 1e-2
    n_dirty = int((all_re >= thresh_clean).sum())
    print(f"=== VERDICT: {n_dirty}/684 tensors have rel_err >= {thresh_clean} ===")
    if n_dirty == 0:
        print("CLEAN: backward pass matches torch reference within tolerance.")
    else:
        print("DIRTY: at least one family shows a real backward-pass discrepancy.")


if __name__ == "__main__":
    main()
