//! Clap argument struct for `pmetal train-audio`.

use clap::Args;

/// Thin clap argument struct for `pmetal train-audio`.
///
/// Trains a LoRA/DoRA adapter for the local Stable Audio 3 (SA3) DiT — see
/// the project plan at `~/.claude/plans/how-hard-would-it-zazzy-bentley.md`
/// (Phase 4). Requires a real SA3-medium DiT weights checkpoint (Phase 1's
/// `load_sa3_dit_weights` loader — see `scripts/sa3_spike/convert_dit_to_safetensors.py`
/// for how to produce one) and a precompute manifest (Phase 3's
/// `scripts/sa3_precompute/precompute.py`).
#[derive(Args, Debug)]
pub struct TrainAudioArgs {
    /// Path to the real SA3-medium DiT weights safetensors file (f16 or f32;
    /// upconverted to `--dtype` automatically).
    #[arg(long = "base-model")]
    pub base_model: String,

    /// Numeric precision for the frozen base DiT's weights/activations.
    /// Default `fp32` is the exact pre-existing behavior (unconditional
    /// upconvert to f32) — pass `bf16` (recommended) or `fp16` to cut step
    /// time on Apple Silicon's Metal/MLX backend. Only the base model is
    /// affected: LoRA/DoRA adapter parameters and the AdamW optimizer's
    /// moment state always stay fp32, regardless of this flag (see
    /// `crate::TrainDtype`'s doc comment for the full mixed-precision
    /// rationale). `bf16` is recommended over `fp16` because it matches the
    /// proven cloud-trained reference adapter's own PyTorch Lightning
    /// `bf16-mixed` training precision.
    #[arg(long = "dtype", default_value = "fp32")]
    pub dtype: crate::TrainDtype,

    /// Path to a `scripts/sa3_precompute/precompute.py` manifest.json.
    #[arg(long = "dataset")]
    pub dataset: String,

    /// LoRA rank. Official recipe default: 16.
    #[arg(long = "lora-r", default_value = "16")]
    pub lora_r: usize,

    /// LoRA alpha. Official recipe default: same as rank (16).
    #[arg(long = "lora-alpha", default_value = "16.0")]
    pub lora_alpha: f32,

    /// Use DoRA instead of plain LoRA. The official recipe's own default is
    /// DoRA-on (`--adapter_type dora-rows`) — pass this flag explicitly to
    /// match it; omitting it trains plain LoRA instead.
    #[arg(long = "use-dora")]
    pub use_dora: bool,

    /// AdamW base learning rate. Official recipe default: 1e-4.
    #[arg(long = "learning-rate", default_value = "1e-4")]
    pub learning_rate: f32,

    /// Minibatch size. Note the data loader only ever batches same-`T_lat`
    /// samples together (see `Sa3DataLoader`'s doc comment), so an
    /// unreachable batch size for a given dataset silently degrades to
    /// smaller batches, not an error.
    #[arg(long = "batch-size", default_value = "1")]
    pub batch_size: usize,

    /// Total optimizer steps. No default — pick explicitly (a toy overfit
    /// run and a real production run need very different values).
    #[arg(long = "steps")]
    pub steps: usize,

    /// Gradient accumulation: microbatches of `--batch-size` per optimizer
    /// step (default 1 = the byte-identical historical path). Microbatch
    /// gradients combine as an element-count-weighted mean (exact for
    /// mean-MSE over the union of samples, short final batches included),
    /// so `--batch-size 2 --grad-accum 2` recovers batch=4's gradient statistics while holding only
    /// batch=2's ~31 GB footprint at once — batch=4 literally (~49 GB)
    /// measurably THRASHES a 64 GB machine (see --allow-oversized-batch).
    /// This is the recommended production config for the validated
    /// effective-batch-4 recipe on this hardware. Incompatible with
    /// --ot-coupling (per-microbatch OT re-pairing is a different recipe;
    /// the combination is rejected up front).
    #[arg(long = "grad-accum", default_value = "1")]
    pub grad_accum: usize,

    /// Random seed (dataset shuffling + MLX RNG + timestep sampling).
    #[arg(long = "seed", default_value = "42")]
    pub seed: u64,

    /// Linear warmup steps before `learning_rate` is reached. Official
    /// recipe uses no scheduler at all (flat LR); this is an additive,
    /// usually-zero opt-in knob.
    #[arg(long = "warmup-steps", default_value = "0")]
    pub warmup_steps: usize,

    /// Output directory for LoRA/DoRA checkpoints.
    #[arg(long = "output")]
    pub output: String,

    /// Save a checkpoint every N steps (and always at the final step).
    #[arg(long = "checkpoint-every", default_value = "500")]
    pub checkpoint_every: usize,

    /// Log loss/timing every N steps.
    #[arg(long = "log-every", default_value = "10")]
    pub log_every: usize,

    /// Run the fixed-seed eval probe every N steps (0 disables). The probe
    /// is the trustworthy learning signal — the raw per-step training loss
    /// is dominated by the randomly-sampled timestep and has REPEATEDLY
    /// pointed the opposite way from reality on this project. Fixed clips x
    /// fixed noise x the deployed 8-step sampler's own sigma grid; results
    /// append to `<output>/probe_history.jsonl` (accumulating across
    /// `--resume-from` legs). Provably pure: probe-ON and probe-OFF runs
    /// produce byte-identical final adapter weights (see
    /// `pmetal_trainer::audio_diffusion::probe`'s doc comment).
    #[arg(long = "probe-every", default_value = "100")]
    pub probe_every: usize,

    /// How many clips the eval probe's fixed grid uses (first N in
    /// manifest order sharing the first sample's T_lat). More clips =
    /// smoother signal, slower probe.
    #[arg(long = "probe-clips", default_value = "4")]
    pub probe_clips: usize,

    /// AdamW weight decay. Official recipe default: 0.01.
    #[arg(long = "weight-decay", default_value = "0.01")]
    pub weight_decay: f32,

    /// Also export the FINAL checkpoint in Mosh's production LoRA/DoRA
    /// schema (Phase 5 — see `pmetal_trainer::audio_diffusion::mosh_export`)
    /// as `<output>/mosh_lora.safetensors`, in ADDITION to (not instead of)
    /// pmetal's own native `lora_weights.safetensors` + `metadata.json`
    /// checkpoints. Consumable directly by
    /// `/Users/emiliosanchez-harris/Mosh/service/sa3/lora_merge.py` with no
    /// code changes on that side.
    #[arg(long = "export-mosh")]
    pub export_mosh: bool,

    /// Resume from a native checkpoint directory (e.g. `<output>/step_400`)
    /// written by a PREVIOUS `train-audio` invocation. FAITHFULLY (bit-
    /// exactly) restores the LoRA/DoRA weights, the AdamW optimizer's
    /// momentum/velocity state, the timestep-sampling RNG, the Gaussian
    /// noise-draw key, and the data loader's epoch-shuffle RNG + in-progress
    /// epoch order, then continues training up to `--steps` (the TOTAL
    /// target step count, not additional steps) in a FRESH process AS IF
    /// that process had never stopped — a chunked run (N/2 steps + resume +
    /// N/2 steps) is provably step-for-step equivalent to a single
    /// continuous N-step run of the same recipe; see
    /// `pmetal_trainer::audio_diffusion::rng_state`'s module doc comment for
    /// the full design and the equivalence test that proves it.
    ///
    /// Exists as a workaround for a real, currently-unresolved platform limit
    /// found during a full 1200-step run (Phase 6): a single `train-audio`
    /// process hits `[metal::malloc] Resource limit (499000) exceeded` after
    /// ~700-750 steps regardless of periodic `clear_cache()` or fully
    /// evaluating every live array (params + AdamW moments + loss) each step
    /// — neither of the two standard fixes for this failure class changed the
    /// crash point across three independent full-scratch runs, so this looks
    /// like a genuine macOS/Metal per-process resource-ID ceiling rather than
    /// an application-level leak. A fresh process gets a fresh ID budget, so
    /// chaining runs via `--resume-from` (each comfortably under ~700 steps)
    /// reliably completes a run this single process cannot.
    ///
    /// This USED TO warm-restart the AdamW optimizer with zeroed moments and
    /// derive an "effective seed" from `base_seed + start_step` rather than
    /// truly continuing the RNG stream — that was verified UNFAITHFUL (not
    /// merely approximate) by an adapter-weight diff against a cloud-trained
    /// baseline: a chunked 1200-step run landed at roughly HALF the cloud
    /// baseline's delta-Frobenius norm at equal total step count. Resume is
    /// now the blessed, faithful path. A checkpoint written before this fix
    /// (missing `optimizer_state.safetensors` and/or the RNG-state metadata
    /// fields) still resumes — just with a logged warning, falling back to a
    /// fresh start for whichever specific piece is missing.
    #[arg(long = "resume-from")]
    pub resume_from: Option<String>,

    /// Bypass the per-process step-count safety check (see `--resume-from`'s
    /// help). By default, `train-audio` REFUSES to run more than 600 steps
    /// in a single process (measured safe margin below the ~700-750-step
    /// crash point found on the reference M1 Max) without `--resume-from`
    /// chaining. Only pass this if you've verified your own hardware/MLX/
    /// macOS combination doesn't hit the same ceiling — the crash is a hard
    /// process abort partway through a real run, not a graceful stop.
    #[arg(long = "allow-unsafe-step-count")]
    pub allow_unsafe_step_count: bool,

    /// Disable automatic multi-process chunking. By DEFAULT, a run whose
    /// remaining step count exceeds the per-process safe ceiling (~600; see
    /// `--allow-unsafe-step-count`) is now orchestrated automatically: the
    /// parent process spawns a chain of child `train-audio` legs of <=600
    /// steps each, linked by faithful `--resume-from` (bit-exact, proven by
    /// the resume-equivalence test), with `--export-mosh` deferred to the
    /// final leg. One command, no hand-written leg scripts. Pass this flag
    /// to get the old behavior instead (refuse with instructions when the
    /// step count exceeds the ceiling).
    #[arg(long = "no-auto-chunk")]
    pub no_auto_chunk: bool,

    /// Bypass the pre-flight memory-footprint check. By default,
    /// `train-audio` REFUSES a `--batch-size` whose estimated physical
    /// footprint (~13 GB fixed + ~9 GB per batch item, measured on the
    /// reference SA3-medium/T_lat=216 workload — see
    /// `estimate_footprint_gb`'s doc comment) exceeds 70% of physical RAM,
    /// and warns above 55%. The refusal exists because exceeding RAM does
    /// not fail loudly: macOS grows the swapfile and the run silently
    /// THRASHES (measured: batch=4 on a 64 GB M1 Max = 49 GB footprint →
    /// 12.65 s/step instead of ~1.1 s — worse per-sample than batch=1).
    /// MLX's Metal-backed memory is invisible to RSS, so Activity Monitor's
    /// process list won't show you why. Only pass this for a genuinely
    /// different workload (shorter T_lat, smaller model) after measuring
    /// footprint yourself (`footprint -p <pid>`).
    #[arg(long = "allow-oversized-batch")]
    pub allow_oversized_batch: bool,

    /// Minibatch OT (optimal-transport) noise coupling — matches the
    /// official recipe's `ot_coupling=True`
    /// (`~/AI/stable-audio-3/scripts/train_lora.py:187`, hardcoded, not a
    /// CLI flag there — every known-good cloud-trained adapter used this).
    /// Default off so existing runs are unaffected; only takes effect for
    /// `--batch-size` > 1. See
    /// `pmetal_trainer::audio_diffusion::loss::ot_couple_noise` for the
    /// ported algorithm. Trial 1 of the 2026-08-12 research push
    /// (`~/mosh-loras/work/pmetal-sa3-research-prompt.md`).
    #[arg(long = "ot-coupling")]
    pub ot_coupling: bool,

    /// Sample training timesteps from a neighborhood of the deployed 8-step
    /// inference sampler's own sigma schedule instead of the official
    /// recipe's continuous `trunc_logit_normal` distribution. Default off
    /// (matches the official recipe's own sampler). See
    /// `pmetal_trainer::audio_diffusion::loss::sample_sigma_matched_timesteps`.
    /// Trial 2 of the 2026-08-12 research push
    /// (`~/mosh-loras/work/pmetal-sa3-research-prompt.md`).
    #[arg(long = "sigma-matched-timesteps")]
    pub sigma_matched_timesteps: bool,

    /// Mix in the official recipe's inpainting-mask training (RandomSegments
    /// 10% / FullMask 80% / CausalMask 10%) instead of always training
    /// vanilla full-sequence denoising. Default OFF — briefly promoted to
    /// default-on 2026-08-13, then reverted the same day: run14 (this flag
    /// + dist_shift) scored WORSE (0.3745) than either alone, root-caused to
    /// a train/serve mismatch against Mosh's render engine (which always
    /// calls the DiT with `local_add_cond=None`, i.e. zeros — the SAME
    /// convention pmetal trained under before this flag existed). See
    /// `AudioDiffusionConfig::inpainting_mix`'s doc comment for the full
    /// writeup. Kept available (config-gated) for a future engine that
    /// varies `local_add_cond` at inference.
    #[arg(long = "inpainting-mix")]
    pub inpainting_mix: bool,

    /// Disable the official SA3 length-dependent timestep distribution
    /// shift (`dist_shift`). The shift is ON BY DEFAULT as of 2026-08-13 —
    /// it is not a research trial, it is the official recipe's own actual
    /// behavior (every known-good cloud adapter trained under it). Pass
    /// this flag only to reproduce prior local runs' shift-less behavior
    /// for A/B comparison. See
    /// `pmetal_trainer::audio_diffusion::loss::apply_dist_shift` and
    /// `AudioDiffusionConfig::dist_shift`'s doc comment — top-ranked
    /// candidate from
    /// `~/Downloads/sa3-lora-quiet-output-deep-research.md` §2.
    #[arg(long = "no-dist-shift")]
    pub no_dist_shift: bool,

    /// Zero the whole cross-attention conditioning (T5Gemma text tokens +
    /// appended seconds-total token) for a per-sample Bernoulli(p=0.1)
    /// draw, matching the official recipe's training-time CFG dropout
    /// (`DiffusionCondTrainingWrapper`'s `cfg_dropout_prob=0.1` default,
    /// applied unconditionally by `train_lora.py` — see
    /// `pmetal_trainer::audio_diffusion::loss::apply_cfg_dropout`). Default
    /// off. Deep-research report candidate 3
    /// (`~/Downloads/sa3-lora-quiet-output-deep-research.md` §4) — kept
    /// OFF by default per single-variable discipline: a `dist_shift`-only
    /// run must land before this is combined with it.
    #[arg(long = "cfg-dropout")]
    pub cfg_dropout: bool,


}
