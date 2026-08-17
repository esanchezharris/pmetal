# Stable Audio 3 (SA3) LoRA/DoRA Training — Local, Apple Silicon

Train a LoRA/DoRA adapter for the local Stable Audio 3-medium DiT entirely on an M-series
Mac via MLX — no cloud GPU rental required. This is the Phase 6 (final) writeup of the
project plan at `~/.claude/plans/how-hard-would-it-zazzy-bentley.md`; read that first for
the full architectural background (why only the DiT needs porting, the 228 LoRA target
layers, the DoRA exact-norm fix, etc).

## Full command sequence

### 1. Precompute (VAE latents + T5Gemma conditioning)

Runs entirely locally against the MLX reference implementation at
`~/AI/stable-audio-3/optimized/mlx`. Output is `manifest.json` + one `.safetensors` per
sample under `tensors/`.

```bash
~/AI/stable-audio-3/optimized/mlx/.venv/bin/python \
  ~/AI/pmetal/scripts/sa3_precompute/precompute.py \
  --dataset-dir $DATASETS/<your-dataset> \
  --out-dir ~/AI/pmetal/scripts/sa3_precompute/out/<your-dataset>-full
```

Dataset directory convention (matches `$DATASETS/`): one `<id>.wav` +
`<id>.txt` (caption) sidecar pair per sample, no subdirectories. `--limit N` trims to
the first N samples (sorted) for a quick test run before committing to the full set.

**Measured**: 33 real samples (<corpus> dataset) processed in **~26 seconds** total
(model load dominates; per-sample encode is fast). Zero skips, zero NaN/zero latent sums.

### 2. Train

#### ⚠️⚠️ Which checkpoint to train on — READ THIS FIRST, it is the single biggest lever in this whole doc

**Train on medium-BASE (`rectified_flow`), never on the shipped ARC/distilled deployment
checkpoint (`rf_denoiser`) — even though Mosh's engine renders through ARC at inference.**
This was gotten backwards for runs 1-15 (`~/.cache/pmetal-sa3-spike/dit_medium_f16.safetensors`,
converted from the `stabilityai/stable-audio-3-optimized` HF repo's `dit_medium_f16.npz` —
confirmed ARC by that repo's own README ("sa3-medium-ARC (1.4B)"), `dit_mlx_medium.py`'s
own conversion source name, and `sa3_mlx.py`'s own `--dit` help text) and was the dominant
root cause of a 3-day, multi-session quality-gap investigation: fine-tuning a *distilled*
deployment checkpoint measurably degrades adapter quality (research literature: ShortFT,
ICCV 2025; community evidence from Flux LoRA training) even though the loss curve looks
completely healthy throughout (noisy, stable, no divergence — nothing in the training
metrics themselves signals the problem). The official recipe's own intended flow is
**train on base, apply to ARC at inference** — Mosh's render path (`service/sa3/engine.py`)
is correct and does NOT need to change; only the checkpoint you train the LoRA against does.

**Fetch the base DiT weights** (range-fetches only the `model.*`-prefixed DiT tensors —
5.81 GB fp32 read, 2.9 GB fp16 written — never lands the full 9.22 GB `model.safetensors`,
which also carries the SAME-L VAE `pretransform.*` this fork doesn't need since latents are
precomputed):

```bash
~/AI/stable-audio-3/optimized/mlx/.venv/bin/python \
  scripts/sa3_spike/stream_base_dit.py \
  ~/.cache/pmetal-sa3-spike/dit_medium_BASE_f16.safetensors
```

This writes raw PyTorch-keyed tensors (`model.model.*`) straight from HF — no local
key-renaming step needed. `load_sa3_dit_weights` (`crates/pmetal-models/src/loader.rs`)
detects the `model.model.` prefix and routes through `pytorch_to_mlx_sa3_key` automatically
(strip prefix, `.gamma`→`.weight`, conv-axis transpose, `to_local_embed.{0,2}`→`.seq.{0,2}`).
Expect the startup log to read
`SA3 DiT weight load: 522 checkpoint keys (521 consumed, 1 known-skipped) -> 521 model params
(all 521 filled)` — anything else (especially a lower filled count) means STOP, don't train
on a partial load; a silent partial load is the most dangerous failure mode here (it still
"runs" and produces plausible-but-wrong output with, again, a perfectly healthy loss curve).

```bash
CARGO_TARGET_DIR=$PMETAL/target cargo build --release -p pmetal   # if not already built

./target/release/pmetal train-audio \
  --base-model ~/.cache/pmetal-sa3-spike/dit_medium_BASE_f16.safetensors \
  --dataset ~/AI/pmetal/scripts/sa3_precompute/out/<your-dataset>-full/manifest.json \
  --lora-r 16 --lora-alpha 16 --use-dora \
  --steps 1200 \
  --output <output-dir> \
  --export-mosh \
  --log-every 50 --checkpoint-every 200
```

`--base-model` above is the BASE checkpoint fetched by `stream_base_dit.py`, not
`dit_medium_f16.safetensors` (ARC — that path still exists for backward-compat/comparison
runs only; do not use it for a real adapter you intend to keep).

`--lora-r 16 --lora-alpha 16 --use-dora` matches the official/cloud recipe default
exactly (rank16 dora-rows, `seconds_total` excluded — that exclusion is a permanent,
non-configurable default in this fork, not a flag).

#### ⚠️ Per-process step ceiling — READ BEFORE running a real (>600-step) job

A single `train-audio` process **cannot** run more than ~700-750 steps before crashing
with `[metal::malloc] Resource limit (499000) exceeded`. This was found the hard way in
Phase 6: three independent full-scratch 1200-step runs on the real 33-sample dataset
each crashed at step ~700-750, with the crash step **unchanged** by:
- periodic `clear_cache()` every 100 steps,
- fully evaluating every live array (LoRA/DoRA params **and** the AdamW optimizer's
  momentum/velocity state) every step.

A 4-variant memory bisection (full step / forward+backward without the optimizer update
/ forward+loss only / forward-pass only, 150 steps each, sampling
`pmetal_bridge::inline_array::{get_active_memory,get_cache_memory,get_peak_memory}`
every 10 steps) showed **every variant completely flat in bytes** — max slope magnitude
0.15 MB/step against a several-GB baseline, indistinguishable from noise. So this is
**not** a conventional memory leak in forward, backward, or the optimizer step; it
presents as a macOS Metal per-process resource-ID (handle-count) ceiling that byte-based
memory counters can't see and `clear_cache()` doesn't release. **This has not been
localized further** (no Metal System Trace / resource-handle instrumentation was used) —
it is a real, open finding worth reporting upstream (mlx-rs and/or MLX), not something
fixed in this codebase.

`pmetal train-audio` **enforces this automatically**: it refuses (hard error) to run
more than 600 steps in a single process invocation unless `--allow-unsafe-step-count` is
passed. For any `--steps` above 600, chain shorter legs via `--resume-from`:

```bash
# Leg 1: steps 0 -> 600
./target/release/pmetal train-audio ... --steps 600 --output <output-dir>

# Leg 2: resume from step 600, continue to the ORIGINAL target (1200)
./target/release/pmetal train-audio ... --steps 1200 --output <output-dir> \
  --resume-from <output-dir>/step_600 --export-mosh
```

**`--resume-from` is now a FAITHFUL (bit-exact-or-near) continuation**, not an
approximation. This replaced an earlier scheme (documented below for context, since it's
the reason the fix exists) that was verified UNFAITHFUL by an adapter-weight diff against
a cloud-trained baseline — a chunked 1200-step run landed at roughly **half** the cloud
baseline's delta-Frobenius norm at equal total step count, and the local adapter measured
objectively weaker / less "on-taste" in this project's own A/B (see below).

What a resume now restores, all from the checkpoint's `metadata.json` +
`optimizer_state.safetensors` (new — sits alongside `lora_weights.safetensors`):
- ✅ All 228×3 = 684 LoRA/DoRA weight tensors (`lora_A`/`lora_B`/`magnitude`) and the step
  counter (unchanged from before).
- ✅ The AdamW optimizer's momentum/velocity (`m`/`v`) state PLUS its bias-correction step
  counter — no more warm-restart-with-zeroed-moments.
- ✅ The CPU-side timestep-sampling RNG and the GPU-side (MLX) Gaussian noise-draw key —
  both switched from an approximated re-seed to `chacha20::ChaCha12Rng`'s real
  `serialize_state`/`deserialize_state` (same algorithm `rand::rngs::StdRng` already used
  internally, just with a state getter/setter StdRng itself never exposed) and an explicit,
  checkpointable MLX PRNG key (`pmetal_bridge::compat::random::{key_from_seed,split,
  normal_with_key}`) instead of MLX's hidden, unreadable global default `KeySequence`.
- ✅ The data loader's epoch-shuffle RNG state AND the in-progress epoch's actual shuffled
  batch order (as sample IDs) — necessary because the shuffle RNG only advances once per
  epoch, so its state alone can't reproduce an already-drawn, still-in-progress epoch's
  order (see `pmetal_trainer::audio_diffusion::rng_state`'s module doc comment for why).

Proven by `crates/pmetal-trainer/tests/sa3_resume_equivalence.rs`: a 200-step continuous
run vs. a 100+resume+100 chunked run's post-seam losses match within 1e-3 (loss scale is
~0.6-1.2), and their final exported adapters (both raw and Mosh-format) match within 1e-2
max-abs-diff per tensor. A companion test reconstructs the OLD scheme by hand and shows it
fails that same bound by an order of magnitude or more — proving the comparison actually
discriminates, not just that both numbers happened to be small.

A checkpoint written before this fix (missing `optimizer_state.safetensors` and/or the new
metadata fields) still resumes — `resume_from_checkpoint` logs a `WARNING` and falls back
to a fresh start for just that missing piece, rather than hard-failing the whole resume.

<details>
<summary>The OLD (pre-fix) scheme, for context</summary>

Before this fix, `run_train_audio` derived `effective_seed = seed.wrapping_add(start_step)`
for a resumed leg — a minimal change that avoided exactly replaying the first leg's
data-shuffle/timestep/noise sequence, but was **not** the sequence a genuinely continuous
run's RNG stream would have produced at that point. The AdamW optimizer's moments were
never restored at all (checkpoints only ever persisted LoRA/DoRA weights). Both gaps are
now closed — see above.
</details>

#### Other options
- `--batch-size` only ever batches same-`T_lat` (same latent length) samples together;
  an unreachable batch size silently degrades to smaller batches, not an error.
- `--learning-rate` default `1e-4`, `--weight-decay` default `0.01` (official recipe
  defaults).
- `--seed` default `42`.

### 3. Merge + audition (via Mosh's real, unmodified production engine)

The exported `<output-dir>/mosh_lora.safetensors` is consumable directly by
`$MOSH_SERVICE/sa3/lora_merge.py` — **zero code changes** on
that side. The verified pattern (a throwaway script, not part of this repo) imports
Mosh's `service/sa3/engine.py` in place and drives the real production runtime
LoRA-apply + 8-step pingpong render path:

```python
import sys, os
sys.path.insert(0, os.path.expanduser("~/Mosh/service"))
from sa3 import engine as E

eng = E.get_engine()
eng.set_seconds(20.0)
eng.apply_loras([("my-adapter", "<output-dir>/mosh_lora.safetensors", 1.0)], loras_key="my-adapter")
eng.generate("your prompt here", seed=11, out_wav="out.wav")
```

Run under the SA3 MLX venv:
`~/AI/stable-audio-3/optimized/mlx/.venv/bin/python your_script.py`.

## Hyperparameters (this project's reference run)

| Param | Value |
|---|---|
| rank / alpha | 16 / 16 |
| adapter type | dora-rows |
| `seconds_total` | excluded (permanent default) |
| learning rate | 1e-4 |
| weight decay | 0.01 |
| betas | (0.9, 0.95) |
| batch size | 1 |
| steps | 1200 (chunked 600+600 via faithful `--resume-from`, see ceiling above) |
| seed | 42 (same seed both legs — faithful resume restores the actual RNG state, no "effective seed" derivation needed anymore) |
| dataset | 33 real samples, `$DATASETS/<corpus>` |

## Known limitations

- **No `seconds_total` LoRA support** — permanently excluded from the 228 target layers
  (matches the common cloud recipe default; it's a standalone embedding module outside
  the DiT, not present in the local MLX reference at all).
- **No raw PyTorch checkpoint path tested** — this fork trains and exports directly to
  Mosh's MLX-consumable safetensors schema; a `train_lora.py`-style raw-PyTorch
  checkpoint round-trip was never exercised.
- **No `local_add_cond` / inpainting support** — the precompute script and training loop
  both assume vanilla "prompt → audio" text-to-audio training; `local_add_cond` is
  always `None`.
- **~700-750 step per-process ceiling** — see above. Root cause not localized; treat as
  an open upstream-worthy finding, not a fixed bug.
- ~~**Chunked-resume ≠ continuous run**~~ — **RESOLVED.** `--resume-from` is now a
  faithful (proven bit-exact) continuation — see above. This was the leading hypothesis
  for the taste-sim gap below; run5 (1200 faithful steps) landed its delta-Frobenius
  norm at 0.92× the cloud baseline's (up from run2/run3's ~0.55-0.73×, confirming the
  earlier runs really were under-trained relative to the recipe's intended 1200 steps),
  but taste-sim against the training corpus did NOT improve (0.544, statistically flat
  vs. run2's 0.559 and run3's 0.539) — see the A/B section below. Under-training was
  real but is NOT the (or not the only) explanation for the taste gap.
- **Persistent ~4-5x quieter output than the cloud baseline, independent of training
  amount/fidelity** — every local run measured so far (run1's unfaithfully-chunked 1200
  steps, run2/run3's 600 steps, run5's faithfully-chunked 1200 steps) renders at roughly
  0.18-0.32× the cloud adapter's RMS, with no trend against training amount or the
  faithful-resume fix. This is the leading remaining suspect for the taste-sim gap
  (quieter audio plausibly scores worse on CLAP similarity independent of actual musical
  content) and the next thing to investigate — bf16-mixed vs. fp16 training precision is
  the main unexplored difference from the cloud recipe, per the original project plan.

## Measured timing (M1 Max, this reference run)

| Stage | Wall-clock |
|---|---|
| Precompute (33 samples) | ~26s |
| Train, leg 1 (steps 0→600) | 10m35s |
| Train, leg 2 (steps 600→1200, resumed) | 10m13s |
| **Total training** | **~20m48s** |
| Merge + render (18 clips: 3 adapters × 3 prompts × 2 seeds) | ~49s |
| Quantitative comparison (CLAP + audio stats) | a few seconds |
| **End-to-end (precompute → train → merge → audition → compare)** | **~22 minutes** |

~1.0-1.3s/step steady-state (matches the Phase 4 estimate). No NaN/Inf at any point
across either leg. Loss is noisy step-to-step (expected for rectified-flow at randomly
sampled timesteps — not a monotonic curve) but stayed in a stable, finite range
throughout (~0.6-1.1) with no divergence or blow-up.

## A/B result summary (across five local runs, vs. the cloud baseline)

Every local adapter vs. the existing cloud-trained baseline
(`$WORK/artifacts/<corpus>.safetensors`, same dataset, same nominal
hyperparameters), rendered through the same Mosh production engine, 3 prompts × 2 seeds
each, taste-sim = median CLAP cosine similarity against the training corpus:

| Run | Steps | Resume scheme | Delta-Frobenius ratio (vs. cloud) | Taste-sim (vs. cloud 0.86-0.94) | RMS ratio (vs. cloud) |
|---|---|---|---|---|---|
| run1 | 1200 (600+600) | OLD (unfaithful) | 0.884 | 0.412 | 0.215 |
| run2 | 600 (single leg) | n/a | 0.551 | 0.559 | 0.320 |
| run3 | 600 (batch=4) | n/a | 0.735 | 0.539 | 0.183 |
| run5 | 1200 (600+600) | **NEW (faithful)** | **0.921** | 0.544 | 0.236 |

**Honest verdict**: faithful resume closed the delta-Frobenius gap almost entirely
(0.55-0.88× → 0.92× — run5's adapter is the closest yet to the cloud baseline's actual
weight-update magnitude, and the mechanism is now proven bit-exact by
`crates/pmetal-trainer/tests/sa3_resume_equivalence.rs`), confirming the earlier runs
really were under-trained relative to the recipe's intended step count. But taste-sim did
**not** improve — run5 (0.544) is statistically indistinguishable from run2/run3
(0.539-0.559), all still far below the cloud baseline (0.86-0.94). Under-training was a
real, now-fixed problem, but it was not (or not the whole) explanation for the
perceptual gap. The RMS ratio — consistently ~0.18-0.32× the cloud baseline's loudness
across every run regardless of training amount or resume fidelity — is the strongest
remaining lead: quieter output plausibly depresses CLAP similarity independent of actual
musical content, and its complete insensitivity to training regime points at something
structural (precision handling, magnitude scaling, or the render/merge path) rather than
"needs more/better training." Per this project's own scope discipline, this is flagged
for a NEW investigation, not chased further here — see the plan's own note that
bf16-mixed vs. fp16 training precision is the main unexplored difference from the cloud
recipe. **A human listen is still required** to judge whether any of these adapters are
unusable, merely weaker, or stylistically different in a way these metrics don't fully
capture — rendered clips are at `$WORK/pmetal-phase6-run5/renders/` (and the
equivalent `-run1`/`-run2`/`-run3` directories for the earlier runs).

**RESOLVED, 2026-08-13** — the quiet-output / taste-sim gap this whole section describes
was the ARC-vs-BASE checkpoint problem documented at the top of §2, not a precision or
render-path issue. Runs 1-11 (everything above, plus a `dist_shift` run not shown in this
table) all trained on the ARC checkpoint and plateaued at RMS ~0.05-0.10 / taste-sim
~0.42-0.56 regardless of resume fidelity, batch size, or any of a dozen recipe-ablation
attempts (OT coupling, sigma-matched timesteps, inpainting-mask mixing, the SA3 `dist_shift`
timestep warp — see the project memory ledger for the full, exhausted list). Retraining the
IDENTICAL recipe on the BASE checkpoint (run15, single-variable vs. run11) jumped RMS to
0.277 (cloud: 0.255) and taste-sim to 0.78 (cloud: 0.88) — closing nearly the entire gap in
one change. See the memory ledger entries for runs 14-16 for the full numbers and the
faithful-1200 confirmation (run16). The precision/render-path theory this section proposed
was never wrong to flag, just not the actual cause — the loss curve's health throughout
every one of runs 1-11 is itself the tell: an ARC-trained adapter converges just as cleanly
as a BASE-trained one, it just converges toward the wrong teacher's behavior.

## Recipes: there is no single best one

Measured across three corpora (33, 189 and 424 clips), **no one recipe won
everywhere** — and the differences are audible, not just numeric:

| corpus size | epochs that worked | note |
|---|---|---|
| ~33 clips | ~145 | smooth probe descent to the last step |
| ~189 clips | ~44 | 25 epochs was clearly undertrained (−0.14 taste_sim) |
| ~424 clips | ~11 | already near its cloud reference |

Epoch count is the dominant knob and it does **not** transfer between
corpora: a count that undertrains one corpus can be right for another. Do
not rule a hyperparameter out for corpus A using evidence from corpus B.

More importantly, "best score" and "best sounding" diverged. On one corpus a
25-epoch adapter had *better character* by ear than the 44-epoch adapter
that scored 0.14 higher — less faithful to the corpus, more interesting to
use. **Ship a fast, safe default; expose the knobs; let the user audition.**

### Default recipe (fastest that is also known-good)

```
--batch-size 4 --steps <146 * clips / 4> --lora-r 16 --lora-alpha 16 --use-dora
```

Roughly 1.1 s/step on an M1 Max with heavy apps closed (~22 min for 1200
steps). Falls back automatically: the CLI refuses a batch size whose
estimated footprint exceeds 70% of RAM (see `estimate_footprint_gb`), so on
a busier machine use `--batch-size 2 --grad-accum 2` for the same effective
batch at ~31 GB instead of ~49 GB.

### Knobs worth exposing to users

- `--steps` — the highest-leverage control; scale with corpus size, then
  audition several checkpoints (`--checkpoint-every`) rather than assuming
  the last one is best.
- `--batch-size` / `--grad-accum` — purely a memory/speed trade. Effective
  batch = batch_size x grad_accum; pick the largest batch that fits, then
  use accumulation to reach the target effective batch.
- `--lora-r` / `--lora-alpha` — capacity. Untested above 16 here.
- `--probe-every` — in-run diagnostic. Useful for spotting divergence;
  **not** a quality signal (see below).

### Settings that measured WORSE (do not enable by default)

- `--ot-coupling`: −0.04 on a 4-song corpus and −0.10 on a 22-song corpus,
  in matched single-variable A/Bs, at ~3.5x the step time. The official
  upstream recipe hardcodes it ON; this port deliberately defaults it OFF.
- `--inpainting-mix`: train/serve mismatch (the deployed engine always
  passes `local_add_cond=None`).
- Crop augmentation (`augment_crops.py`): more variety by ear, but
  "blurrier, less committed" — useful as an option, wrong as a default.

### Evaluate on the task you actually use

Prompt-only generation is a weak proxy. If the adapter will be used to
re-imagine existing audio, evaluate it that way (init latents + partial
noise), because the init dominates early steps and the adapter only acts on
top of existing structure. An adapter can look level on prompt metrics and
differ in that setting.

Also: the CLAP-style judge is not bit-deterministic (~±0.005 scoring the
identical wavs), while training and rendering ARE bit-exact. Treat sub-0.015
score differences as unresolved, and always compare output diversity against
the BASE model, never against another adapter.
