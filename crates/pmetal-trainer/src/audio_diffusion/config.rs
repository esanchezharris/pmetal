//! Training configuration for local SA3 LoRA/DoRA training (Phase 4).
//!
//! Hyperparameter defaults here mirror the real hyperparameters the official
//! `~/AI/stable-audio-3/scripts/train_lora.py` uses for a standard LoRA run
//! (verified by reading that script directly — see its `optimizer_config`
//! dict and `argparse` defaults):
//!
//! - `lr = 1e-4` (`--lr` default)
//! - `rank = 16`, `alpha = rank` (`--rank`/`--lora_alpha` defaults)
//! - `adapter_type = "dora-rows"` (`--adapter_type` default) — DoRA on, not
//!   plain LoRA
//! - AdamW `weight_decay = 0.01`, `betas = (0.9, 0.95)` (its hardcoded
//!   `optimizer_config["diffusion"]["optimizer"]["config"]`; NOT the
//!   library-wide AdamW default of `(0.9, 0.999)` — see `AdamW::with_betas`
//!   in `pmetal_bridge::compat::optimizers`, added specifically because
//!   `AdamWBuilder::betas()` silently drops the value otherwise)
//! - `eps = 1e-8` — the official script never overrides this, so it inherits
//!   the standard AdamW default (both `stable_audio_3`'s own AdamW and this
//!   crate's `pmetal_bridge::optimizer::AdamW` default to `1e-8`)
//! - `steps = 10_000` (`--steps` default) — the CLI here exposes it as
//!   `--steps` with no default of its own; callers pick a run length
//!   explicitly (a toy overfit run and a real 1200-step run need very
//!   different values, so there's no one sane default to bake in)
//! - No warmup, no EMA (`use_ema=False` is forced whenever `lora_config` is
//!   set — see `training/diffusion.py:81-82`), no gradient clipping
//!   (`args.gradient_clip_val` defaults to `0`/`None`)
//!
//! `seconds_total` LoRA targeting, mask-padding-attention, silence
//! extension, and inpainting are real features of the official recipe but
//! out of scope here per the project plan (fixed-size precomputed batches
//! have no padding to mask). Minibatch OT coupling WAS in that "out of
//! scope" list originally but is now ported — see `ot_coupling` below and
//! `loss.rs::ot_couple_noise`'s doc comment (Trial 1,
//! `~/mosh-loras/work/pmetal-sa3-research-prompt.md`).

use std::path::PathBuf;

use pmetal_core::LoraConfig;

/// Hyperparameters for a local SA3 DiT LoRA/DoRA training run.
#[derive(Debug, Clone)]
pub struct AudioDiffusionConfig {
    /// AdamW base learning rate. Official default: `1e-4`.
    pub learning_rate: f32,
    /// Minibatch size. Note [`crate::audio_diffusion::Sa3DataLoader`] only
    /// ever batches same-`T_lat` samples together, so an unreachable
    /// `batch_size` for a given dataset silently degrades to 1-sample
    /// batches, not an error.
    pub batch_size: usize,
    /// Total optimizer steps (matches `--steps` on the official script;
    /// there `max_steps` is a Lightning `Trainer` arg capping training
    /// regardless of epoch count — mirrored here as a flat step count over
    /// repeated `Sa3DataLoader::epoch_batches()` calls).
    pub steps: usize,
    /// Linear warmup steps before `learning_rate` is reached. Official
    /// recipe applies none; kept as a real (usually-zero) knob because the
    /// plan's own CLI surface asks for `--warmup-steps`.
    pub warmup_steps: usize,
    /// Seed for both dataset shuffling (`Sa3DataLoader`) and MLX's global
    /// RNG (`pmetal_bridge::compat::random::seed`).
    pub seed: u64,
    /// LoRA/DoRA shape + adapter-type config, passed straight through to
    /// [`pmetal_lora::stable_audio3_lora::Sa3DitLora::from_base`]. Only
    /// `r`/`alpha`/`use_dora`/`use_rslora`/`dropout`/`init_lora_weights`
    /// are meaningful for SA3 — `target_modules`/`bias`/`loraplus_lr_ratio`
    /// are ignored by the SA3 LoRA wrapper (its 228-target set is
    /// architecturally fixed, not config-selectable; see
    /// `stable_audio3_lora.rs`'s `linear_adapter_from_base` doc comment).
    pub lora: LoraConfig,
    /// AdamW weight decay. Official default: `0.01`.
    pub weight_decay: f32,
    /// AdamW beta1. Official default: `0.9`.
    pub adam_beta1: f32,
    /// AdamW beta2. Official default: `0.95` — NOT the library-wide `0.999`
    /// default; see the module doc comment.
    pub adam_beta2: f32,
    /// Save a checkpoint every N steps (and always at the final step).
    pub checkpoint_every: usize,
    /// Log loss/timing every N steps.
    pub log_every: usize,
    /// Directory checkpoints are written to (via
    /// `pmetal_trainer::checkpoint::CheckpointManager`).
    pub output_dir: PathBuf,
    /// Apply ONE AdamW learning rate to every trainable parameter, matching
    /// the official recipe (see this module's doc comment: a single
    /// `optimizer_config`, no separate embedding-table LR at all).
    ///
    /// Default `true` — this is a bug fix, not an experimental knob, but
    /// kept flag-gated (rather than deleting the old behavior outright) so a
    /// run can deliberately reproduce the ORIGINAL (buggy) behavior for A/B
    /// comparison against runs 1-5.
    ///
    /// Without this, `AudioDiffusionTrainer::new` builds its `AdamW` via
    /// `pmetal_bridge`'s shared `default_classifier`
    /// (`crates/pmetal-bridge/src/optimizer.rs`), whose `name.contains
    /// ("embed")` rule — written for LLM checkpoints, where it correctly
    /// isolates a giant `embed_tokens`/`lm_head` lookup table that wants a
    /// lower LR — instead catches 56 of SA3's 228 LoRA/DoRA targets purely
    /// because their Rust field names happen to contain the substring
    /// "embed": all 24 blocks' `to_local_embed.{fc1,fc2}` (48) plus the
    /// top-level `to_cond_embed`, `to_global_embed`, `to_timestep_embed`,
    /// `global_cond_embedder` (2 each, 8) — see
    /// `pmetal_lora::stable_audio3_lora`'s module doc comment for the full
    /// target list. None of these are embedding tables; they are small
    /// `Linear` MLPs that happen to project INTO an embedding space (SA3's
    /// own naming convention). `default_classifier` silently reclassified
    /// them as `ParamClass::Embedding`, so every local run to date
    /// (`~/mosh-loras/work/pmetal-phase6-run{1..5}`) trained them at HALF
    /// the recipe's learning rate (`embedding_lr` defaults to `5e-5`,
    /// `learning_rate` is `1e-4` — and the SA3 path never called
    /// `AdamW::with_embedding_lr`/`with_classifier` to override either).
    /// This is exactly the block's cross-attn text-prompt conditioning
    /// (`to_cond_embed`), the global/duration/timestep conditioning that
    /// feeds every block's scale/shift/gate modulation
    /// (`to_global_embed`/`to_timestep_embed`/`global_cond_embedder`), and
    /// the per-block local-conditioning path (`to_local_embed`) — i.e. the
    /// entire pathway that carries "what style/prompt is this" into the
    /// model, not the structural attention/feedforward pathway. A
    /// systematic 2x LR cut there, for 100% of training, is a plausible
    /// structural explanation for "learns the same modules cloud does
    /// (mid-block ff/attn, correctly classified as `Regular`) but the
    /// taste/style transfer never lands."
    pub uniform_lr: bool,
    /// Minibatch OT (optimal-transport) noise coupling — re-pair each
    /// sample's drawn Gaussian noise with the training sample so as to
    /// minimize total transport cost, for straighter rectified-flow paths.
    /// Matches the official recipe's `ot_coupling=True`
    /// (`~/AI/stable-audio-3/scripts/train_lora.py:187` — hardcoded, not a
    /// CLI flag there, so every known-good cloud-trained adapter used this).
    /// See `loss.rs::ot_couple_noise` for the ported algorithm.
    ///
    /// Default `false` (NOT matching the cloud recipe) so every existing
    /// local run's behavior is unchanged unless explicitly opted in via
    /// `pmetal train-audio --ot-coupling` — this is Trial 1 of the
    /// 2026-08-12 research push
    /// (`~/mosh-loras/work/pmetal-sa3-research-prompt.md`), evaluated
    /// against the run3 (batch=4) baseline before being considered for a
    /// new default. Only takes effect for `batch_size > 1` (a single-sample
    /// batch has only one possible assignment — matches the reference's own
    /// `diffusion_input.shape[0] > 1` guard).
    pub ot_coupling: bool,
    /// Sample training timesteps from a NEIGHBORHOOD of the deployed 8-step
    /// inference sampler's own sigma schedule
    /// (`loss.rs::deployed_sigma_schedule(8, 1.0)[..8]`) instead of the
    /// official recipe's continuous `trunc_logit_normal` distribution. Trial
    /// 2 of the 2026-08-12 research push
    /// (`~/mosh-loras/work/pmetal-sa3-research-prompt.md`): the fine-tune's
    /// t-distribution may need to match the DEPLOYED few-step sampler's
    /// sigma schedule, since 8-step inference only ever evaluates the DiT at
    /// 8 sparse `t` values while `trunc_logit_normal` trains over the full
    /// continuous range.
    ///
    /// Default `false` (matches the official recipe's own sampler) so every
    /// existing run's behavior is unchanged unless explicitly opted in via
    /// `pmetal train-audio --sigma-matched-timesteps`. Evaluated against the
    /// run2 (batch=1) baseline. Mutually independent of `ot_coupling` — both
    /// can be combined in principle, but the research plan evaluates each in
    /// isolation first (single-variable discipline).
    pub sigma_matched_timesteps: bool,
    /// Mix in the official recipe's inpainting-mask training (`RandomSegments`
    /// 10% / `FullMask` 80% / `CausalMask` 10%, `train_lora.py:179`'s
    /// `inpainting_config`, hardcoded and unconditional — not a CLI flag
    /// there). See `pmetal_trainer::audio_diffusion::inpainting`'s module
    /// doc comment for the full mechanism and why this is NOT the same thing
    /// as the (provably no-op) padding/silence-extension mechanism.
    ///
    /// **Briefly promoted to the default on 2026-08-13, then REVERTED to
    /// default `false` the same day** after run14 (batch=1, 600 steps, this
    /// flag on + `dist_shift` on, ARC checkpoint) scored taste-sim **0.3745**
    /// — worse than EITHER ingredient alone (run11 `dist_shift`-only 0.5532,
    /// run9 this-flag-only 0.4217) and worse than the run2 baseline's 0.5592.
    /// Root cause, found by cross-referencing against how inference actually
    /// works: **Mosh's render engine (`service/sa3/engine.py::_gen`) always
    /// calls the DiT with `local_add_cond=None`**, which both Rust
    /// (`stable_audio3.rs`) and the independent MLX reference substitute
    /// with an all-zero tensor. So pmetal's ORIGINAL all-zero training
    /// convention — the "third regime nobody uses" this flag was built to
    /// correct — was actually **train/serve CONSISTENT**: the adapter
    /// trained on exactly the conditioning shape it would be asked to
    /// render under. Turning this flag on trains 20% of steps
    /// (`RandomSegments`/`CausalMask`) against a REAL non-zero
    /// `local_add_cond` that Mosh's engine never presents at inference —
    /// the adapter learns to lean on a conditioning signal that then goes
    /// missing at render time, which is a plausible mechanism for a
    /// train/serve mismatch of roughly this magnitude. This is the same
    /// lesson `train_lora.py`'s own FULL_MASK branch already illustrates:
    /// being faithful to the official convention is not automatically
    /// "more correct" when the local inference path differs structurally
    /// from the one that convention was designed for (train_lora.py's own
    /// FULL_MASK is all-zero, not all-ones — see the correction embedded in
    /// the module doc comment above — so the ACTUAL mismatch this flag
    /// introduces is narrower than the original "ones vs zeros" framing
    /// suggested: it's specifically the 20% real-context mixture, not the
    /// 80% FULL_MASK majority, which was already zero-equivalent).
    ///
    /// Kept in the tree, config-gated, opt-in (`--inpainting-mix`) — it is a
    /// faithful port of the official convention and worth keeping available
    /// for a future engine that DOES vary `local_add_cond` at inference
    /// (e.g. a real inpainting/continuation feature); it is simply the
    /// wrong choice for training an adapter that will only ever be rendered
    /// through Mosh's current always-`None` engine.
    ///
    /// Deliberately NOT resume-faithful (the mask-selection RNG draws share
    /// `AudioDiffusionTrainer::rng` rather than a dedicated checkpointable
    /// stream) — a `--resume-from` chunked run with this on will not
    /// bit-exactly reproduce a continuous run.
    pub inpainting_mix: bool,
    /// Apply the official SA3 length-dependent timestep distribution shift
    /// (`loss::apply_dist_shift`) to every sampled `trunc_logit_normal`
    /// timestep before it's used to build `z_t`/`alphas`/`sigmas`. This is
    /// the top-ranked candidate from the 2026-08-13 deep-research report
    /// (`~/Downloads/sa3-lora-quiet-output-deep-research.md` §2): the
    /// official trainer's own `training_step` warps EVERY sampled `t`
    /// through this shift — it is not an optional recipe embellishment, it
    /// is load-bearing conditioning that every known-good cloud adapter was
    /// trained under (`use_effective_length_for_schedule=True`,
    /// `dist_shift` constructed from the model config unconditionally).
    ///
    /// Default `true` — unlike `ot_coupling`/`sigma_matched_timesteps`/
    /// `inpainting_mix` (opt-in research trials), this one is the official
    /// recipe's actual default behavior, not a deviation from it, so a run
    /// that wants to reproduce prior local runs' (buggy, shift-less)
    /// behavior must explicitly pass `--no-dist-shift`. Only meaningfully
    /// active for the `trunc_logit_normal`/non-`sigma_matched_timesteps`
    /// path — `sigma_matched_timesteps` already concentrates `t` at the
    /// deployed sampler's own nodes via a different, non-official mechanism,
    /// so `dist_shift` is not applied on top of it (the two are mutually
    /// exclusive research directions, not composable — see
    /// `train_loop.rs::train_step`).
    pub dist_shift: bool,
    /// Training-time CFG (classifier-free-guidance) dropout probability —
    /// see `loss::apply_cfg_dropout`. `0.0` (default) disables it entirely
    /// (matches every prior local run's behavior). The official recipe's
    /// own value, when enabled via `--cfg-dropout`, is the fixed `0.1`
    /// `DiffusionCondTrainingWrapper` default — deep-research report
    /// candidate 3
    /// (`~/Downloads/sa3-lora-quiet-output-deep-research.md` §4).
    ///
    /// Kept independent of `dist_shift` per single-variable discipline: a
    /// `dist_shift`-only run must be evaluated before combining the two.
    pub cfg_dropout_prob: f32,
    /// Run the fixed-seed eval probe every N optimizer steps (plus once
    /// before step 1 on a fresh run, and once at the final step). `0`
    /// disables it. PURE with respect to training — a probe-ON and
    /// probe-OFF run of the same recipe produce byte-identical final
    /// adapter weights (proven by `probe_on_off_weight_identity`); see
    /// `probe.rs`'s module doc comment for the full purity contract and
    /// why the raw training loss needed replacing as a signal at all.
    pub probe_every: usize,
    /// How many clips the probe's fixed grid uses (first N in manifest
    /// order sharing the first sample's `T_lat`). See
    /// `probe::DEFAULT_PROBE_CLIPS`.
    pub probe_clips: usize,
    /// Gradient accumulation: microbatches per optimizer step. `1`
    /// (default) is the byte-identical historical path. Microbatch
    /// gradients combine as an element-count-weighted mean (exact for
    /// mean-MSE over the union, short/mixed-T_lat batches included), so
    /// `batch_size=B, grad_accum=K` recovers
    /// the gradient statistics of `batch_size=B*K` at a fraction of the
    /// memory footprint (~13 GB + 9 GB x B held at once instead of
    /// 9 GB x B*K) — the recommended way to run the validated
    /// effective-batch-4 recipe on a 64 GB machine, where a literal
    /// batch=4 measurably thrashes swap. Incompatible with `ot_coupling`
    /// (per-microbatch OT is a different recipe; rejected, not silently
    /// accepted). See [`crate::audio_diffusion::AudioDiffusionTrainer::train_step_microbatches`].
    pub grad_accum: usize,
}

impl AudioDiffusionConfig {
    /// Construct with every default from the official recipe (see the
    /// module doc comment), only `output_dir` required.
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            learning_rate: 1e-4,
            batch_size: 1,
            steps: 10_000,
            warmup_steps: 0,
            seed: 42,
            lora: LoraConfig {
                r: 16,
                alpha: 16.0,
                use_dora: true,
                ..Default::default()
            },
            weight_decay: 0.01,
            adam_beta1: 0.9,
            adam_beta2: 0.95,
            checkpoint_every: 500,
            log_every: 10,
            output_dir: output_dir.into(),
            uniform_lr: true,
            ot_coupling: false,
            sigma_matched_timesteps: false,
            inpainting_mix: false,
            dist_shift: true,
            cfg_dropout_prob: 0.0,
            probe_every: 100,
            probe_clips: super::probe::DEFAULT_PROBE_CLIPS,
            grad_accum: 1,
        }
    }
}
