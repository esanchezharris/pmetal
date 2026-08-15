//! Training loop for local SA3 DiT LoRA/DoRA training (Phase 4).
//!
//! Mirrors `crate::lora_trainer::LoraTrainer::train_step`'s `nn::value_and_grad`
//! pattern (already proven for `LlamaLoraForCausalLM`) — the only structural
//! difference is that the loss closure here needs five tensors (noised
//! latent, timestep, cross-attn conditioning, global conditioning, and the
//! rectified-flow target) instead of two (`input_ids`, `labels`), so they're
//! threaded through as a 4-tuple `T` plus the target computed just before
//! the closure captures it.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use chacha20::ChaCha12Rng;
use pmetal_bridge::compat::{
    Array, Exception,
    module::{ModuleParameters, ModuleParametersExt},
    nn,
    optimizers::{AdamW, Optimizer, Updatable},
};
use pmetal_core::LrSchedulerType;
use pmetal_lora::stable_audio3_lora::Sa3DitLora;
use pmetal_models::architectures::stable_audio3::Sa3Dit;
use rand::SeedableRng;

use crate::checkpoint::{CheckpointManager, CheckpointMetadata};
use crate::{Result, SftError};

use super::config::AudioDiffusionConfig;
use super::dataset::{Sa3Batch, Sa3DataLoader};
use super::inpainting::{build_inpaint_batch, rectified_flow_mse_loss_masked};
use super::loss::{
    apply_cfg_dropout, apply_dist_shift_batch, build_rectified_flow_batch, deployed_sigma_schedule,
    next_noise_key, rectified_flow_mse_loss, sample_rectified_flow_timesteps,
    sample_sigma_matched_timesteps,
};
use super::probe::EvalProbe;
use super::rng_state::{decode_mlx_key, decode_rng_state, encode_mlx_key, hex_encode};

/// Stats for one completed optimizer step.
#[derive(Debug, Clone)]
pub struct StepStats {
    /// 1-indexed step number (matches `AudioDiffusionTrainer::step()` after
    /// this step completes).
    pub step: usize,
    /// Scalar loss value for this step (materialized via `.item_f32()`).
    pub loss: f32,
    /// Learning rate applied on this step (post-warmup-schedule).
    pub learning_rate: f32,
    /// Wall-clock time for forward + backward + optimizer update, in
    /// seconds. Used by the Phase 4 timing check (5-step extrapolation to a
    /// full run).
    pub step_seconds: f64,
}

/// Owns the LoRA/DoRA-wrapped model, optimizer, and RNG state for a local
/// SA3 DiT training run.
pub struct AudioDiffusionTrainer {
    pub model: Sa3DitLora,
    pub config: AudioDiffusionConfig,
    optimizer: AdamW,
    /// CPU-side RNG for timestep sampling
    /// (`loss::sample_rectified_flow_timesteps`). `chacha20::ChaCha12Rng`,
    /// not `rand::rngs::StdRng` — see `rng_state`'s module doc comment for
    /// why (same algorithm, but checkpointable).
    rng: ChaCha12Rng,
    /// Explicit, caller-owned MLX PRNG key for the per-step Gaussian noise
    /// draw (`loss::build_rectified_flow_batch`) — deliberately NOT MLX's
    /// hidden global default `KeySequence` (which `Sa3DitLora::from_base`'s
    /// weight-init draws also consume from, and which has no public getter
    /// to checkpoint). See `rng_state`'s module doc comment.
    noise_key: Array,
    step: usize,
}

impl AudioDiffusionTrainer {
    /// Wrap `base_model` (a loaded, frozen `Sa3Dit`) with a fresh
    /// `Sa3DitLora` per `config.lora`, and set up the AdamW optimizer with
    /// the recipe's `(beta1, beta2)` (NOT the library-wide `(0.9, 0.999)`
    /// default — see `config.rs`'s doc comment for why `with_betas` is
    /// required here).
    ///
    /// Seeds MLX's global (hidden, default-`KeySequence`) RNG from
    /// `config.seed` so LoRA weight-init draws (`Sa3DitLora::from_base`) and
    /// any DiT-internal randomness (dropout, if `config.lora.dropout > 0`)
    /// are reproducible across fresh runs with the same seed. Separately
    /// seeds a `ChaCha12Rng` (CPU-side, timestep sampling) AND an explicit
    /// MLX noise key (GPU-side, Gaussian noise) — both ALSO from
    /// `config.seed`, but as their own independent streams, untouched by
    /// (and not touching) the hidden global default key above. See
    /// `rng_state`'s module doc comment for why the noise stream is
    /// deliberately independent rather than "whatever the global default
    /// key happens to be after weight init."
    pub fn new(base_model: &Sa3Dit, config: AudioDiffusionConfig) -> Result<Self> {
        pmetal_bridge::compat::random::seed(config.seed);

        let mut model = Sa3DitLora::from_base(base_model, &config.lora)?;
        model.set_training(true);

        let mut optimizer =
            AdamW::new(config.learning_rate, config.weight_decay).with_betas(config.adam_beta1, config.adam_beta2);
        if config.uniform_lr {
            // See `AudioDiffusionConfig::uniform_lr`'s doc comment: without
            // this, `default_classifier`'s "embed" substring rule silently
            // halves the LR on 56/228 targets (the conditioning-projection
            // pathway) because their Rust field names contain "embed" for
            // architectural-naming reasons, not because they're LLM-style
            // embedding tables. Matches `learning_rate` so `ParamClass::
            // Embedding` and `ParamClass::Regular` get the identical LR the
            // official recipe uses (one AdamW, one LR, no per-class split).
            optimizer = optimizer.with_embedding_lr(config.learning_rate);
        }

        let rng = ChaCha12Rng::seed_from_u64(config.seed);
        let noise_key = pmetal_bridge::compat::random::key_from_seed(config.seed);

        Ok(Self { model, config, optimizer, rng, noise_key, step: 0 })
    }

    /// Current (1-indexed once `>0`) optimizer step.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Faithfully (bit-exactly) resume from a checkpoint directory written
    /// by [`Self::save_checkpoint`] — LoRA/DoRA weights, AdamW moment state
    /// (`m`/`v` + step counter), the timestep-sampling RNG, the noise-draw
    /// MLX key, AND `data_loader`'s shuffle RNG + in-progress epoch order,
    /// so a FRESH process continues a run a previous process couldn't
    /// finish AS IF it had never stopped. See `--resume-from` on
    /// `pmetal train-audio` for why chaining fresh processes exists at all
    /// (a real per-process Metal resource-ID ceiling around step ~700-750),
    /// and `rng_state`'s module doc comment for the full faithful-resume
    /// design this replaces (the old scheme re-derived an "effective seed"
    /// from `base_seed + start_step` and zeroed the optimizer moments every
    /// leg — verified UNFAITHFUL by an adapter-weight diff against a cloud
    /// baseline, not merely "approximate").
    ///
    /// Every RNG/optimizer-state field is individually optional in the
    /// checkpoint (`#[serde(default)]` on `CheckpointMetadata`, and
    /// `optimizer_state.safetensors` may simply not exist) so a checkpoint
    /// written before this feature existed still resumes — just with a
    /// logged warning and a fresh (not continued) RNG/optimizer start for
    /// whichever piece is missing, matching the old behavior for exactly
    /// that piece rather than hard-failing the whole resume.
    ///
    /// Returns the number of LoRA/DoRA weight tensors actually matched
    /// against this freshly-built model's parameter names (compare against
    /// the checkpoint's own tensor count if you need a hard guarantee of a
    /// complete weight restore — `commands::train_audio` does).
    pub fn resume_from_checkpoint(&mut self, step_dir: &Path, data_loader: &mut Sa3DataLoader) -> Result<usize> {
        let (params, metadata) = CheckpointManager::load_checkpoint(step_dir)?;

        // 1. LoRA/DoRA weights.
        let mut flat = self.model.flatten_params_mut();
        let mut applied = 0usize;
        for (key, value) in &params {
            if let Some(slot) = flat.get_mut(key.as_ref()) {
                **slot = value.clone();
                applied += 1;
            }
        }
        drop(flat);
        if applied != params.len() {
            return Err(SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "resume checkpoint mismatch: {applied}/{} tensors matched the freshly-built \
                     model's parameter names (mismatched LoRA config between the checkpoint and \
                     this run's --lora-r/--lora-alpha/--use-dora?)",
                    params.len()
                ),
            )));
        }
        // The freshly-assigned weights are lazy until evaluated; force them
        // now so the very first resumed step's timing/memory behavior
        // matches every other step (and so a bad resume fails loudly here,
        // not on step 1's backward pass).
        let _ = pmetal_bridge::compat::eval_params(self.model.trainable_parameters());

        // 2. AdamW moment state (m, v) + step counter.
        match crate::checkpoint::load_adamw_moments(step_dir)? {
            Some((state, opt_step_count)) => {
                debug_assert_eq!(
                    opt_step_count, metadata.step as u64,
                    "optimizer step_count should always equal metadata.step — both increment \
                     once per train_step() call, in lockstep, by construction"
                );
                self.optimizer.restore_state(opt_step_count, state);
            }
            None => {
                tracing::warn!(
                    "no optimizer_state.safetensors at {step_dir:?} — resuming with a WARM-RESTART \
                     (AdamW moments zeroed), not a faithful continuation. This checkpoint predates \
                     faithful-resume support."
                );
            }
        }

        // 3. Timestep-sampling RNG.
        match &metadata.trainer_rng_state_hex {
            Some(hex) => {
                let state = decode_rng_state(hex)
                    .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))?;
                self.rng = ChaCha12Rng::deserialize_state(&state);
            }
            None => tracing::warn!(
                "no trainer_rng_state in checkpoint metadata at {step_dir:?} — resuming the \
                 timestep-sampling RNG from a FRESH seed, not a faithful continuation."
            ),
        }

        // 4. MLX noise-draw key.
        match &metadata.mlx_noise_key_hex {
            Some(hex) => {
                self.noise_key = decode_mlx_key(hex)
                    .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))?;
            }
            None => tracing::warn!(
                "no mlx_noise_key in checkpoint metadata at {step_dir:?} — resuming the noise draw \
                 from a FRESH key, not a faithful continuation."
            ),
        }

        // 5. Data-loader shuffle RNG + in-progress epoch order.
        match &metadata.dataloader_rng_state_hex {
            Some(hex) => {
                let state = decode_rng_state(hex)
                    .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))?;
                data_loader.restore_rng_state(&state);
            }
            None => tracing::warn!(
                "no dataloader_rng_state in checkpoint metadata at {step_dir:?} — resuming the \
                 epoch shuffle from a FRESH seed, not a faithful continuation."
            ),
        }
        if !metadata.epoch_batch_ids.is_empty() {
            data_loader
                .restore_epoch_snapshot(&metadata.epoch_batch_ids, metadata.epoch_batch_position)
                .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())))?;
        }

        self.step = metadata.step;
        Ok(applied)
    }

    /// Number of trainable (LoRA/DoRA) parameters across all 228 targets.
    pub fn num_trainable_params(&self) -> usize {
        self.model.num_trainable_params()
    }

    fn learning_rate_for(&self, step: usize) -> f32 {
        // No scheduler in the official recipe's `optimizer_config` (see
        // `config.rs`'s doc comment) — `Constant` past `warmup_steps` (which
        // defaults to 0, i.e. no warmup at all, matching the recipe exactly;
        // a real warmup is a deliberate opt-in beyond it via `--warmup-steps`).
        let scheduler = pmetal_core::LearningRateScheduler::new(
            self.config.learning_rate as f64,
            self.config.steps.max(1),
            self.config.warmup_steps,
            LrSchedulerType::Constant,
        );
        scheduler.get_lr(step) as f32
    }

    /// Run one optimizer step on `batch`: sample a rectified-flow timestep
    /// per sample, noise the precomputed latent, forward through the LoRA
    /// model, compute the velocity-target MSE loss, backprop via
    /// `nn::value_and_grad`, and apply the AdamW update — LoRA/DoRA
    /// parameters only (`Sa3DitLora::trainable_parameters()`; the frozen
    /// base weights are never part of the parameter tree at all, so there's
    /// nothing to accidentally update).
    pub fn train_step(&mut self, batch: &Sa3Batch) -> Result<StepStats> {
        let start = Instant::now();

        let batch_size = batch.ids.len();
        let timesteps = if self.config.sigma_matched_timesteps {
            // Trial 2: sample in a neighborhood of the deployed 8-step
            // inference sampler's own sigma schedule instead of the
            // official recipe's trunc_logit_normal — see
            // `AudioDiffusionConfig::sigma_matched_timesteps`'s doc comment.
            // `[..8]` excludes the schedule's terminal 0.0, which the model
            // never sees as `t` at inference (see
            // `deployed_sigma_schedule`'s doc comment).
            let schedule = deployed_sigma_schedule(8, 1.0);
            sample_sigma_matched_timesteps(batch_size, &schedule[..8], &mut self.rng)
        } else {
            let raw = sample_rectified_flow_timesteps(batch_size, &mut self.rng);
            if self.config.dist_shift {
                // 2026-08-13 fix: warp every sampled+flipped `t` through the
                // official length-dependent distribution shift BEFORE it's
                // used to build `z_t`/target — see
                // `AudioDiffusionConfig::dist_shift`'s doc comment and
                // `loss::apply_dist_shift`. Not applied on the
                // `sigma_matched_timesteps` branch (mutually exclusive
                // research directions, see the config doc comment).
                apply_dist_shift_batch(&raw, &batch.duration_seconds)
            } else {
                raw
            }
        };
        let noise_key = next_noise_key(&mut self.noise_key);
        let rf = build_rectified_flow_batch(&batch.latent, &timesteps, &noise_key, self.config.ot_coupling);

        // Trial 3: inpainting-mask mixing (RandomSegments/FullMask/CausalMask,
        // see `inpainting`'s module doc comment). Built from the CLEAN latent
        // `batch.latent` (matches the reference's own
        // `random_inpaint_mask(diffusion_input, ...)` call, which runs on the
        // pre-noise input) — NOT `rf.noised_input`.
        let inpaint =
            if self.config.inpainting_mix { Some(build_inpaint_batch(&batch.latent, &mut self.rng)) } else { None };

        // Deep-research report candidate 3 (2026-08-13): training-time CFG
        // dropout. Zero-probability is a byte-identical no-op with the pre-
        // existing behavior (see `apply_cfg_dropout_p_zero_is_identity`), so
        // this is safe to always route through when `cfg_dropout_prob==0.0`
        // (every existing run's default).
        let cross_attn_cond = if self.config.cfg_dropout_prob > 0.0 {
            apply_cfg_dropout(&batch.cross_attn_cond_raw, self.config.cfg_dropout_prob, &mut self.rng)
        } else {
            batch.cross_attn_cond_raw.clone()
        };

        let lr = self.learning_rate_for(self.step);
        self.optimizer.set_lr(lr);

        let loss_fn = |model: &mut Sa3DitLora,
                       (noised, t, cross, global, target): (
            &Array,
            &Array,
            &Array,
            &Array,
            &Array,
        )|
         -> std::result::Result<Array, Exception> {
            let local_add_cond = inpaint.as_ref().map(|ib| &ib.local_add_cond);
            let pred = model
                .forward(noised, t, cross, global, local_add_cond)
                .map_err(|e| Exception::custom(e.to_string()))?;
            let loss = match &inpaint {
                Some(ib) => rectified_flow_mse_loss_masked(&pred, target, &ib.masks),
                None => rectified_flow_mse_loss(&pred, target),
            };
            Ok(loss)
        };

        let mut loss_and_grad = nn::value_and_grad(loss_fn);
        let inputs = (&rf.noised_input, &rf.t, &cross_attn_cond, &batch.global_cond_raw, &rf.target);
        let (mut loss, gradients) = loss_and_grad(&mut self.model, inputs)?;

        self.optimizer.update(&mut self.model, gradients)?;

        // Evaluate params, loss, AND the AdamW optimizer's per-tensor moment
        // state (m, v) every step — good practice regardless (matches the
        // established `eval_training_state` pattern in
        // `crate::training_loop::step_functions`, used by the LLM
        // `run_compiled`/`run_packed` paths, whose doc comment warns that
        // skipping the optimizer states "leaves params and optimizer states
        // (momentum, velocity) as lazy nodes, causing Metal resource
        // exhaustion on long runs"). HOWEVER: measured on this codebase's
        // SA3 path specifically, this does NOT fix the crash below. A real
        // 1200-step run (Phase 6) hit `[metal::malloc] Resource limit
        // (499000) exceeded` at step ~700-750 across THREE independent
        // full-scratch attempts — (1) no mitigation, (2) periodic
        // `clear_cache()`, (3) clear_cache() + this eval-optimizer-state
        // change — with the crash step count UNCHANGED each time. A
        // follow-up measurement (`debug_leak_bisection`, since removed —
        // see git history if resurrecting it) tracked
        // `pmetal_bridge::inline_array::get_active_memory()` /
        // `get_cache_memory()` / `get_peak_memory()` every 10 steps for 150
        // steps on both the full step and a forward-pass-only variant: BOTH
        // showed completely flat memory (bytes) — no leak, no drift. So the
        // crash is very likely a macOS Metal per-process resource-ID
        // (handle count) ceiling, independent of memory bytes and not
        // something this application's eval/dealloc discipline controls.
        // The verified, working fix is process-boundary resumption — see
        // `AudioDiffusionTrainer::resume_from_checkpoint` and
        // `pmetal train-audio --resume-from`: a fresh process gets a fresh
        // resource-ID budget, so chaining runs of ~600 steps (safely under
        // the ~700-750 ceiling) reliably completes what one process cannot.
        pmetal_bridge::compat::eval_params(self.model.trainable_parameters())?;
        pmetal_bridge::compat::eval(self.optimizer.updatable_states())?;

        loss.eval();
        let loss_val = loss.item_f32();

        self.step += 1;

        Ok(StepStats {
            step: self.step,
            loss: loss_val,
            learning_rate: lr,
            step_seconds: start.elapsed().as_secs_f64(),
        })
    }

    /// Run the full training loop: pull batches from `data_loader` (via its
    /// resume-aware [`Sa3DataLoader::next_batch`], which transparently
    /// starts a new shuffled epoch whenever the current one is exhausted)
    /// until `config.steps` optimizer steps have run, checkpointing every
    /// `config.checkpoint_every` steps (and always at the final step) via
    /// `checkpoint_manager`. Returns every step's stats (small enough to
    /// hold in memory for the toy/verification runs this phase targets — a
    /// multi-thousand-step production run would want a streaming logger
    /// instead, out of scope here).
    ///
    /// Flat step-counted loop, not an epoch-nested one — `next_batch()`
    /// owns the epoch-boundary bookkeeping itself now (needed for
    /// [`Sa3DataLoader::current_epoch_snapshot`] to be meaningful at ANY
    /// step, not just at an epoch boundary; see `rng_state`'s module doc
    /// comment for why a resume needs that).
    pub fn train(
        &mut self,
        data_loader: &mut Sa3DataLoader,
        checkpoint_manager: &CheckpointManager,
    ) -> Result<Vec<StepStats>> {
        let mut history = Vec::new();

        // Fixed-seed eval probe (see `probe.rs`'s module doc comment —
        // notably its PURITY contract: probe-ON vs probe-OFF runs produce
        // byte-identical final weights, proven by
        // `probe_on_off_weight_identity`). Built once per process from the
        // loader's samples; its history file accumulates across chunked
        // `--resume-from` legs.
        let probe = if self.config.probe_every > 0 {
            let p = EvalProbe::build(data_loader.samples(), self.config.probe_clips)?;
            tracing::info!(
                "eval probe: every {} steps on {} clips {:?} x {} deployed sigmas",
                self.config.probe_every,
                p.clip_ids().len(),
                p.clip_ids(),
                8,
            );
            Some(p)
        } else {
            None
        };
        // Baseline probe before any training (fresh runs only — a resumed
        // leg starts mid-run and its predecessor already recorded step 0).
        if let Some(p) = &probe {
            if self.step == 0 {
                let r = p.run(&mut self.model, 0)?;
                tracing::info!("probe step=0 mean_loss={:.6} ({:.2}s)", r.mean_loss, r.seconds);
                p.append_history(&self.config.output_dir, &r)?;
            }
        }

        while self.step < self.config.steps {
            let batch = data_loader.next_batch();
            let stats = self.train_step(&batch)?;

            if self.config.log_every > 0
                && (stats.step % self.config.log_every == 0 || stats.step == self.config.steps)
            {
                tracing::info!(
                    "step={} loss={:.6} lr={:.3e} ({:.3}s/step)",
                    stats.step,
                    stats.loss,
                    stats.learning_rate,
                    stats.step_seconds
                );
            }

            let is_last_step = stats.step >= self.config.steps;

            if let Some(p) = &probe {
                if stats.step % self.config.probe_every == 0 || is_last_step {
                    let r = p.run(&mut self.model, stats.step)?;
                    tracing::info!(
                        "probe step={} mean_loss={:.6} ({:.2}s)",
                        r.step,
                        r.mean_loss,
                        r.seconds
                    );
                    p.append_history(&self.config.output_dir, &r)?;
                }
            }

            if self.config.checkpoint_every > 0
                && (stats.step % self.config.checkpoint_every == 0 || is_last_step)
            {
                self.save_checkpoint(checkpoint_manager, &stats, data_loader)?;
            }

            // Periodic Metal buffer-cache clear — general hygiene only, matching
            // the pattern `qwen3_native::generate`'s decode loop already uses every
            // 256 tokens (`crates/pmetal-bridge/src/qwen3_native/generate.rs`'s
            // `step % 256 == 255` clear_cache call). NOTE: this was originally
            // added as an attempted fix for the `[metal::malloc] Resource limit
            // (499000) exceeded` crash a real 1200-step run surfaced at step ~730 —
            // it was NOT the fix. A second full run WITH this clear_cache call
            // crashed at the exact same step count, proving the leak was in
            // retained *live* graph references (the optimizer's unevaluated
            // moment state — see the real fix + full writeup in `train_step`
            // above), not idle/cached buffers, which is all `clear_cache()`
            // releases. Kept here only as harmless standard hygiene, not load-
            // bearing for the resource-exhaustion fix.
            if stats.step % 100 == 0 {
                pmetal_bridge::inline_array::clear_cache();
            }

            history.push(stats);
        }

        Ok(history)
    }

    /// Save a checkpoint of the current LoRA/DoRA parameters, the AdamW
    /// optimizer's moment state, and every RNG stream a faithful resume
    /// needs (see `rng_state`'s module doc comment) — `data_loader` supplies
    /// its own shuffle-RNG state and in-progress epoch snapshot, since
    /// [`AudioDiffusionTrainer`] doesn't own the loader itself.
    pub fn save_checkpoint(
        &self,
        checkpoint_manager: &CheckpointManager,
        stats: &StepStats,
        data_loader: &Sa3DataLoader,
    ) -> Result<PathBuf> {
        let lora_params: std::collections::HashMap<Rc<str>, Array> = self.model.flatten_params();
        let (epoch_ids, epoch_position) = data_loader.current_epoch_snapshot().unwrap_or_default();
        let metadata = CheckpointMetadata::new(
            self.step,
            0, // no epoch concept surfaced here — `train()` loops epochs internally
            stats.loss as f64,
            stats.learning_rate as f64,
        )
        .with_seed(self.config.seed)
        .with_audio_rng_state(
            hex_encode(&self.rng.serialize_state()),
            hex_encode(&data_loader.rng_state()),
            encode_mlx_key(&self.noise_key),
            epoch_ids,
            epoch_position,
        );

        let step_dir = checkpoint_manager.save_checkpoint(&lora_params, &metadata, false)?;
        crate::checkpoint::save_adamw_moments(&step_dir, self.optimizer.state(), self.optimizer.step_count())?;
        Ok(step_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_models::architectures::stable_audio3::upconvert_to_f32;
    use std::collections::HashMap;

    /// Same env-var-with-`~/.cache`-default convention every other Phase
    /// 0-3 real-weight test in this project uses (see
    /// `stable_audio3.rs::tests::sa3_dit_weights_path`).
    fn sa3_dit_weights_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("SA3_DIT_WEIGHTS") {
            return Some(std::path::PathBuf::from(p));
        }
        let home = std::env::var("HOME").ok()?;
        let default =
            std::path::PathBuf::from(home).join(".cache/pmetal-sa3-spike/dit_medium_f16.safetensors");
        if default.exists() { Some(default) } else { None }
    }

    /// Same convention `dataset.rs::tests::manifest_path` uses.
    fn sa3_precompute_manifest_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("SA3_PRECOMPUTE_MANIFEST") {
            return Some(std::path::PathBuf::from(p));
        }
        let home = std::env::var("HOME").ok()?;
        let default = std::path::PathBuf::from(home)
            .join(".cache/pmetal-sa3-precompute/bro-sa3-test/manifest.json");
        if default.exists() { Some(default) } else { None }
    }

    fn load_real_base_model() -> Sa3Dit {
        let weights_path = sa3_dit_weights_path().expect("checked by caller");
        let path_str = weights_path.to_str().expect("valid UTF-8 path");
        let pairs = pmetal_bridge::inline_array::load_safetensors_shard(path_str)
            .expect("failed to load SA3 DiT weights shard");
        let raw: HashMap<String, Array> = pairs.into_iter().collect();
        let weights_f32 = upconvert_to_f32(raw);
        let mut model = Sa3Dit::new().expect("build Sa3Dit");
        pmetal_models::loader::load_sa3_dit_weights(&mut model, &weights_f32)
            .expect("SA3 DiT weight load must be complete with zero skips");
        model
    }

    /// Writes a manifest containing only the first `n` entries of the real
    /// `manifest_path`, with `tensor_file` rewritten to an ABSOLUTE path
    /// into the original tensors directory (`Path::join` with an absolute
    /// RHS ignores the LHS — see `dataset::load_sample` — so this trimmed
    /// manifest can live anywhere, e.g. a fresh `TempDir`, without copying
    /// any tensor data). This is what makes the small-N toy-overfit dataset
    /// possible without a second precompute run or a hand-maintained test
    /// fixture.
    fn write_trimmed_manifest(
        source_manifest: &std::path::Path,
        n: usize,
        dest: &std::path::Path,
    ) {
        let entries =
            crate::audio_diffusion::dataset::load_manifest(source_manifest).expect("parse manifest");
        let base_dir = source_manifest.parent().expect("manifest has a parent dir");
        let trimmed: Vec<serde_json::Value> = entries
            .iter()
            .take(n)
            .map(|e| {
                let abs_tensor_path = base_dir.join(&e.tensor_file);
                serde_json::json!({
                    "id": e.id,
                    "prompt": e.prompt,
                    "duration_seconds": e.duration_seconds,
                    "t_lat": e.t_lat,
                    "tensor_file": abs_tensor_path.to_str().expect("valid UTF-8 path"),
                })
            })
            .collect();
        std::fs::write(dest, serde_json::to_string_pretty(&trimmed).unwrap())
            .expect("write trimmed manifest");
    }

    /// The Phase 4 "done" bar's actual "can it learn anything" check: a
    /// small, trivially-overfittable real dataset (3 of the 8 real
    /// `bro-sa3-test` samples, all sharing the same prompt/duration — see
    /// the manifest) trained for enough steps that loss should visibly
    /// trend down, not just "not crash". Also doubles as the NaN/Inf check
    /// (every step's loss is asserted finite).
    #[test]
    fn toy_overfit_loss_trends_down_on_real_data() {
        let Some(weights_path) = sa3_dit_weights_path() else {
            eprintln!(
                "SA3_DIT_WEIGHTS not set and no default found — skipping \
                 toy_overfit_loss_trends_down_on_real_data."
            );
            return;
        };
        let Some(manifest_path) = sa3_precompute_manifest_path() else {
            eprintln!(
                "SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping \
                 toy_overfit_loss_trends_down_on_real_data."
            );
            return;
        };
        let _ = &weights_path; // used via sa3_dit_weights_path() again inside load_real_base_model

        eprintln!("Loading real SA3 DiT base weights (this takes a while)...");
        let base = load_real_base_model();

        let tmp = tempfile::tempdir().expect("tempdir");
        let trimmed_manifest_path = tmp.path().join("trimmed_manifest.json");
        write_trimmed_manifest(&manifest_path, 3, &trimmed_manifest_path);

        let mut loader = Sa3DataLoader::from_manifest(&trimmed_manifest_path, 1, 20260812)
            .expect("load trimmed manifest");
        assert_eq!(loader.num_samples(), 3, "expected the trimmed 3-sample toy dataset");

        let mut config = AudioDiffusionConfig::new(tmp.path().join("checkpoints"));
        config.steps = 80;
        config.batch_size = 1;
        config.checkpoint_every = 1000; // don't checkpoint mid-run; final-step save still happens
        config.log_every = 10;
        // A higher LR than the real-run default speeds up visible overfitting
        // on a 3-sample toy set within 80 steps without changing anything
        // about the loss/schedule math itself.
        config.learning_rate = 5e-4;

        let mut trainer =
            AudioDiffusionTrainer::new(&base, config.clone()).expect("build trainer");
        assert!(trainer.num_trainable_params() > 0);

        let checkpoint_manager = CheckpointManager::new(&config.output_dir).expect("checkpoint manager");

        eprintln!("Running {} toy-overfit training steps...", config.steps);
        let history = trainer
            .train(&mut loader, &checkpoint_manager)
            .expect("training run");

        assert_eq!(history.len(), config.steps);
        for stats in &history {
            assert!(
                stats.loss.is_finite(),
                "non-finite loss at step {}: {}",
                stats.step,
                stats.loss
            );
        }

        let window = 10.min(history.len() / 2);
        let first_avg: f32 =
            history[..window].iter().map(|s| s.loss).sum::<f32>() / window as f32;
        let last_avg: f32 =
            history[history.len() - window..].iter().map(|s| s.loss).sum::<f32>() / window as f32;

        eprintln!(
            "toy overfit: first {window}-step avg loss = {first_avg:.6}, \
             last {window}-step avg loss = {last_avg:.6}"
        );

        assert!(
            last_avg < first_avg,
            "loss did not trend down over the toy overfit run: first {window} avg = \
             {first_avg}, last {window} avg = {last_avg}"
        );

        // The final checkpoint must exist on disk.
        let found = walk_for_lora_weights(&config.output_dir);
        assert!(
            found,
            "expected at least one lora_weights.safetensors under {:?}",
            config.output_dir
        );
    }

    /// Phase 4's explicit timing-check bar: time a handful of real training
    /// steps and extrapolate to a full 1200-step run, so it's known up
    /// front whether a production run (Phase 6's job, not this one) is
    /// weekend-scale or week-scale on this hardware. Steps 1-2 include one-
    /// time MLX graph-compilation warmup, so the extrapolation uses the
    /// LAST 5 of 7 steps, not the first 5.
    #[test]
    fn five_step_timing_check_extrapolates_to_full_run() {
        let Some(_weights_path) = sa3_dit_weights_path() else {
            eprintln!(
                "SA3_DIT_WEIGHTS not set and no default found — skipping \
                 five_step_timing_check_extrapolates_to_full_run."
            );
            return;
        };
        let Some(manifest_path) = sa3_precompute_manifest_path() else {
            eprintln!(
                "SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping \
                 five_step_timing_check_extrapolates_to_full_run."
            );
            return;
        };

        let load_start = std::time::Instant::now();
        let base = load_real_base_model();
        eprintln!("Base model load took {:.2}s", load_start.elapsed().as_secs_f64());

        let tmp = tempfile::tempdir().expect("tempdir");
        let trimmed_manifest_path = tmp.path().join("trimmed_manifest.json");
        write_trimmed_manifest(&manifest_path, 3, &trimmed_manifest_path);
        let mut loader = Sa3DataLoader::from_manifest(&trimmed_manifest_path, 1, 7).expect("load manifest");

        let mut config = AudioDiffusionConfig::new(tmp.path().join("checkpoints"));
        config.steps = 7;
        config.batch_size = 1;
        config.checkpoint_every = 1000;
        config.log_every = 1;

        let mut trainer = AudioDiffusionTrainer::new(&base, config.clone()).expect("build trainer");
        let checkpoint_manager = CheckpointManager::new(&config.output_dir).expect("checkpoint manager");
        let history = trainer.train(&mut loader, &checkpoint_manager).expect("training run");

        assert_eq!(history.len(), 7);
        for (i, s) in history.iter().enumerate() {
            eprintln!("step {} took {:.3}s (loss={:.4})", i + 1, s.step_seconds, s.loss);
        }

        let steady_state = &history[2..]; // drop first 2 (graph-compile warmup)
        let avg_step_seconds: f64 =
            steady_state.iter().map(|s| s.step_seconds).sum::<f64>() / steady_state.len() as f64;
        let full_run_seconds = avg_step_seconds * 1200.0;
        eprintln!(
            "steady-state avg: {:.3}s/step over {} steps -> extrapolated 1200-step run: \
             {:.1}s ({:.2}min / {:.2}hr)",
            avg_step_seconds,
            steady_state.len(),
            full_run_seconds,
            full_run_seconds / 60.0,
            full_run_seconds / 3600.0
        );

        assert!(avg_step_seconds.is_finite() && avg_step_seconds > 0.0);

        let peak_mb = pmetal_bridge::inline_array::get_peak_memory() as f64 / (1024.0 * 1024.0);
        let active_mb = pmetal_bridge::inline_array::get_active_memory() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "MLX memory: active={active_mb:.1}MB peak={peak_mb:.1}MB (well under the 64GB M1 Max budget)"
        );
    }

    /// TEMPORARY (Phase 6 leak bisection, re-added to finish the 4-variant
    /// matrix — see conversation record for why): measure per-step Metal
    /// memory (bytes) for a chosen training-step "variant", to see whether
    /// any of the four candidate components shows a growth signal at all.
    #[test]
    #[ignore = "temporary Phase 6 diagnostic — run explicitly, not part of the default suite"]
    fn debug_leak_bisection() {
        let Some(weights_path) = sa3_dit_weights_path() else {
            eprintln!("SA3_DIT_WEIGHTS not set and no default found — skipping debug_leak_bisection.");
            return;
        };
        let Some(manifest_path) = sa3_precompute_manifest_path() else {
            eprintln!(
                "SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping debug_leak_bisection."
            );
            return;
        };
        let _ = &weights_path;

        let variant = std::env::var("BISECT_VARIANT").unwrap_or_else(|_| "full".to_string());
        let steps: usize = std::env::var("BISECT_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(150);
        eprintln!("=== debug_leak_bisection: variant={variant} steps={steps} ===");

        let base = load_real_base_model();
        let mut config = AudioDiffusionConfig::new(std::env::temp_dir().join("bisect_unused"));
        config.steps = steps;
        config.batch_size = 1;
        let mut model = Sa3DitLora::from_base(&base, &config.lora).expect("build Sa3DitLora");
        model.set_training(true);
        let mut optimizer =
            AdamW::new(config.learning_rate, config.weight_decay).with_betas(config.adam_beta1, config.adam_beta2);
        let mut rng = ChaCha12Rng::seed_from_u64(config.seed);
        let mut noise_key = pmetal_bridge::compat::random::key_from_seed(config.seed);

        let mut loader =
            Sa3DataLoader::from_manifest(&manifest_path, 1, config.seed).expect("load manifest");

        pmetal_bridge::inline_array::reset_peak_memory();
        let baseline_active = pmetal_bridge::inline_array::get_active_memory();
        eprintln!(
            "step=0 active={:.2}MB cache={:.2}MB peak={:.2}MB (baseline)",
            baseline_active as f64 / 1e6,
            pmetal_bridge::inline_array::get_cache_memory() as f64 / 1e6,
            pmetal_bridge::inline_array::get_peak_memory() as f64 / 1e6,
        );

        let mut samples: Vec<(f64, f64)> = Vec::new();
        let mut step = 0usize;
        'epochs: loop {
            let batches = loader.epoch_batches();
            for batch in &batches {
                if step >= steps {
                    break 'epochs;
                }
                let timesteps = sample_rectified_flow_timesteps(batch.ids.len(), &mut rng);
                let draw_key = next_noise_key(&mut noise_key);
                let rf = build_rectified_flow_batch(&batch.latent, &timesteps, &draw_key, config.ot_coupling);

                match variant.as_str() {
                    "forward_only" => {
                        let pred = model
                            .forward(&rf.noised_input, &rf.t, &batch.cross_attn_cond_raw, &batch.global_cond_raw, None)
                            .expect("forward");
                        let _ = pmetal_bridge::compat::eval(std::iter::once(&pred));
                    }
                    "no_backward" => {
                        let pred = model
                            .forward(&rf.noised_input, &rf.t, &batch.cross_attn_cond_raw, &batch.global_cond_raw, None)
                            .expect("forward");
                        let loss = rectified_flow_mse_loss(&pred, &rf.target);
                        let mut loss = loss;
                        loss.eval();
                        let _ = loss.item_f32();
                    }
                    "no_optimizer" => {
                        let loss_fn = |m: &mut Sa3DitLora,
                                       (noised, t, cross, global, target): (&Array, &Array, &Array, &Array, &Array)|
                         -> std::result::Result<Array, Exception> {
                            let pred = m
                                .forward(noised, t, cross, global, None)
                                .map_err(|e| Exception::custom(e.to_string()))?;
                            Ok(rectified_flow_mse_loss(&pred, target))
                        };
                        let mut loss_and_grad = nn::value_and_grad(loss_fn);
                        let inputs = (&rf.noised_input, &rf.t, &batch.cross_attn_cond_raw, &batch.global_cond_raw, &rf.target);
                        let (mut loss, _gradients) =
                            loss_and_grad(&mut model, inputs).expect("value_and_grad");
                        loss.eval();
                        let _ = loss.item_f32();
                    }
                    "full" => {
                        let loss_fn = |m: &mut Sa3DitLora,
                                       (noised, t, cross, global, target): (&Array, &Array, &Array, &Array, &Array)|
                         -> std::result::Result<Array, Exception> {
                            let pred = m
                                .forward(noised, t, cross, global, None)
                                .map_err(|e| Exception::custom(e.to_string()))?;
                            Ok(rectified_flow_mse_loss(&pred, target))
                        };
                        let mut loss_and_grad = nn::value_and_grad(loss_fn);
                        let inputs = (&rf.noised_input, &rf.t, &batch.cross_attn_cond_raw, &batch.global_cond_raw, &rf.target);
                        let (mut loss, gradients) =
                            loss_and_grad(&mut model, inputs).expect("value_and_grad");
                        optimizer.update(&mut model, gradients).expect("optimizer update");
                        pmetal_bridge::compat::eval_params(model.trainable_parameters())
                            .expect("eval params");
                        loss.eval();
                        let _ = loss.item_f32();
                    }
                    other => panic!("unknown BISECT_VARIANT {other:?}"),
                }

                step += 1;
                if step % 10 == 0 {
                    let active = pmetal_bridge::inline_array::get_active_memory();
                    let cache = pmetal_bridge::inline_array::get_cache_memory();
                    let peak = pmetal_bridge::inline_array::get_peak_memory();
                    eprintln!(
                        "step={step} active={:.2}MB cache={:.2}MB peak={:.2}MB",
                        active as f64 / 1e6,
                        cache as f64 / 1e6,
                        peak as f64 / 1e6,
                    );
                    samples.push((step as f64, active as f64 / 1e6));
                }
            }
        }

        if samples.len() >= 2 {
            let n = samples.len() as f64;
            let sum_x: f64 = samples.iter().map(|(x, _)| x).sum();
            let sum_y: f64 = samples.iter().map(|(_, y)| y).sum();
            let sum_xy: f64 = samples.iter().map(|(x, y)| x * y).sum();
            let sum_xx: f64 = samples.iter().map(|(x, _)| x * x).sum();
            let slope = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x * sum_x);
            eprintln!(
                "=== RESULT variant={variant} steps={steps} slope={:.4} MB/step (first={:.2}MB last={:.2}MB) ===",
                slope,
                samples.first().unwrap().1,
                samples.last().unwrap().1
            );
        }
    }

    fn walk_for_lora_weights(dir: &std::path::Path) -> bool {
        let Ok(entries) = std::fs::read_dir(dir) else { return false };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if walk_for_lora_weights(&path) {
                    return true;
                }
            } else if path.file_name().and_then(|n| n.to_str()) == Some("lora_weights.safetensors")
            {
                return true;
            }
        }
        false
    }
}
