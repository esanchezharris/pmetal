//! Local SA3 (Stable Audio 3) LoRA training support — audio-diffusion data
//! plumbing.
//!
//! **Phase 3** of the local SA3 LoRA/DoRA-training project (see the plan at
//! `~/.claude/plans/how-hard-would-it-zazzy-bentley.md`). Phases 0-2 (spike,
//! DiT forward-pass port, LoRA/DoRA wrapper) live in `pmetal-models` /
//! `pmetal-lora`; this module is the first `pmetal-trainer` piece — reading
//! the precomputed VAE latents + T5Gemma conditioning tensors that
//! `scripts/sa3_precompute/precompute.py` (in the pmetal repo root, run
//! against the local MLX SA3 reference) writes to disk, with zero
//! tokenizer/HF-dataset machinery. The rectified-flow loss + training loop
//! (Phase 4) and the Mosh-format checkpoint export (Phase 5) are separate,
//! later modules under this same `audio_diffusion` tree.
//!
//! Deliberately NOT built on `pmetal_data::Dataset`/`tokenizer.rs` — those
//! are shaped around token sequences (ids, attention masks, packing) and
//! would be the wrong abstraction for fixed-shape precomputed float tensors
//! with no tokenization step at all. A small standalone loader
//! ([`dataset::Sa3DataLoader`]) is the better fit here, per the plan.
//!
//! **Phase 4** (this module's `config`/`loss`/`train_loop` siblings) adds
//! the rectified-flow loss, timestep sampler, and `nn::value_and_grad`
//! training loop that turn the Phase 3 data plumbing into an actual
//! end-to-end trainer — see `train_loop::AudioDiffusionTrainer` and the
//! `pmetal train-audio` CLI subcommand (`crates/pmetal/src/cli/train_audio.rs`
//! + `crates/pmetal/src/commands/train_audio.rs`) that drives it.

pub mod config;
pub mod dataset;
pub mod inpainting;
pub mod loss;
pub mod mosh_export;
pub mod probe;
pub mod rng_state;
pub mod train_loop;

pub use config::AudioDiffusionConfig;
pub use dataset::{
    Sa3Batch, Sa3DataLoader, Sa3ManifestEntry, Sa3PrecomputedSample, load_manifest, load_sample,
};
pub use inpainting::{InpaintBatch, build_inpaint_batch, rectified_flow_mse_loss_masked};
pub use loss::{
    RF_TIMESTEP_LEFT_TRUNC, RectifiedFlowBatch, build_rectified_flow_batch, deployed_sigma_schedule,
    next_noise_key, ot_couple_noise, rectified_flow_mse_loss, sample_rectified_flow_timesteps,
    sample_sigma_matched_timesteps,
};
pub use mosh_export::{MoshExportReport, export_mosh_checkpoint, rust_site_to_torch_module};
pub use probe::{DEFAULT_PROBE_CLIPS, EvalProbe, ProbeResult};
pub use train_loop::{AudioDiffusionTrainer, StepStats};
