/// Run local SA3 DiT LoRA/DoRA training (`pmetal train-audio`).
///
/// Loads the real, frozen SA3-medium DiT (Phase 1), wraps it with a fresh
/// LoRA/DoRA adapter on all 228 target layers (Phase 2), reads the
/// precomputed dataset (Phase 3), and runs the rectified-flow training loop
/// (Phase 4: `pmetal_trainer::audio_diffusion::AudioDiffusionTrainer`) —
/// see the project plan for the full phase breakdown.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_train_audio(
    base_model_path: &str,
    dataset_path: &str,
    output_dir: &str,
    lora_r: usize,
    lora_alpha: f32,
    use_dora: bool,
    learning_rate: f32,
    batch_size: usize,
    steps: usize,
    seed: u64,
    warmup_steps: usize,
    checkpoint_every: usize,
    log_every: usize,
    weight_decay: f32,
    export_mosh: bool,
    resume_from: Option<&str>,
    allow_unsafe_step_count: bool,
    ot_coupling: bool,
    sigma_matched_timesteps: bool,
    inpainting_mix: bool,
    dist_shift: bool,
    cfg_dropout: bool,
    dtype: crate::TrainDtype,
) -> anyhow::Result<()> {
    use pmetal_bridge::compat::ModuleParametersExt;
    use pmetal_core::LoraConfig;
    use pmetal_models::architectures::stable_audio3::{Sa3Dit, upconvert_to};
    use pmetal_trainer::audio_diffusion::{
        AudioDiffusionConfig, AudioDiffusionTrainer, Sa3DataLoader, export_mosh_checkpoint,
    };
    use pmetal_trainer::checkpoint::CheckpointManager;
    use std::collections::HashMap;

    /// Safe per-process step ceiling. Measured on a reference M1 Max: three
    /// independent full-scratch 1200-step runs of the real 33-sample bro-sa3
    /// dataset each crashed at step ~700-750 with `[metal::malloc] Resource
    /// limit (499000) exceeded`, regardless of periodic `clear_cache()` or
    /// fully evaluating every live array (params + AdamW moments + loss)
    /// each step. A 4-variant memory bisection (full / no_optimizer /
    /// no_backward / forward_only, 150 steps each, tracking
    /// `pmetal_bridge::inline_array::{get_active_memory,get_cache_memory,
    /// get_peak_memory}`) showed EVERY variant completely flat in bytes
    /// (largest |slope| = 0.15 MB/step, indistinguishable from measurement
    /// noise) — so this is not a conventional memory leak in any of forward,
    /// backward, or the optimizer step; it presents as a macOS Metal
    /// per-process resource-ID (handle count) ceiling that isn't visible to
    /// byte-based memory counters and isn't released by `clear_cache()`.
    /// This has NOT been localized further (e.g. to a specific mlx-rs/MLX
    /// internal) — flagging it upstream is the right next step, not
    /// something fixed here. 600 gives real margin below the observed
    /// ~700-750 crash range.
    const SAFE_STEPS_PER_PROCESS: usize = 600;

    anyhow::ensure!(steps > 0, "--steps must be greater than 0");
    validate_timestep_flags(sigma_matched_timesteps, dist_shift)?;

    // If resuming, peek the checkpoint's metadata FIRST (cheap — just reads
    // metadata.json) purely to know `start_step` for the SAFE_STEPS_PER_PROCESS
    // gate below. The actual resume (weights + AdamW moments + every RNG
    // stream) happens later via `AudioDiffusionTrainer::resume_from_checkpoint`,
    // which faithfully (bit-exactly) continues a single continuous run's
    // state — see `pmetal_trainer::audio_diffusion::rng_state`'s module doc
    // comment for the full design. This REPLACES the old scheme (an
    // "effective seed" derived from `seed.wrapping_add(start_step)`, with
    // AdamW moments warm-restarting at zero every leg), which an
    // adapter-weight diff against a cloud-trained baseline proved was NOT
    // merely approximate — a chunked run landed at roughly half the cloud
    // baseline's delta-Frobenius norm at equal total step count. Because
    // resume is now faithful, both the trainer and the data loader below are
    // always built from the ORIGINAL `--seed`, whether or not this run is
    // resuming — `resume_from_checkpoint` overwrites their RNG state (and
    // the data loader's in-progress epoch order) with the checkpoint's exact
    // saved state afterward.
    let peek_start_step = match resume_from {
        Some(checkpoint_dir) => {
            let (_, metadata) = CheckpointManager::load_checkpoint(checkpoint_dir).map_err(|e| {
                anyhow::anyhow!("failed to load --resume-from checkpoint '{checkpoint_dir}': {e}")
            })?;
            Some(metadata.step)
        }
        None => None,
    };

    let start_step = peek_start_step.unwrap_or(0);
    let steps_this_process = steps.saturating_sub(start_step);
    if steps_this_process > SAFE_STEPS_PER_PROCESS && !allow_unsafe_step_count {
        anyhow::bail!(
            "refusing to run {steps_this_process} steps in a single process (target step {steps}, \
             starting from {start_step}): this exceeds the {SAFE_STEPS_PER_PROCESS}-step safe margin \
             below a measured real crash (`[metal::malloc] Resource limit (499000) exceeded` around \
             step ~700-750 on a reference M1 Max — see the SAFE_STEPS_PER_PROCESS doc comment for the \
             full bisection that ruled out a conventional memory leak). Chain shorter legs instead: \
             run this command with a smaller --steps (e.g. {start_step} + {SAFE_STEPS_PER_PROCESS}), \
             then re-invoke with --resume-from <output>/step_<N> and the ORIGINAL --steps to continue. \
             Pass --allow-unsafe-step-count to bypass this check if you've verified your own hardware \
             doesn't hit the same ceiling — the crash is a hard mid-run process abort, not a graceful stop."
        );
    }

    let bridge_dtype = dtype.to_bridge_dtype();
    tracing::info!(
        "Loading real SA3 DiT base weights from '{}' (dtype={:?})",
        base_model_path,
        bridge_dtype
    );
    let pairs = pmetal_bridge::inline_array::load_safetensors_shard(base_model_path)
        .ok_or_else(|| anyhow::anyhow!("failed to load SA3 DiT weights shard at '{base_model_path}'"))?;
    let raw: HashMap<String, pmetal_bridge::compat::Array> = pairs.into_iter().collect();
    // Base model / activation precision only — controlled by `--dtype`
    // (default `fp32`, byte-identical to the old unconditional
    // `upconvert_to_f32` call). LoRA/DoRA adapter parameters and the AdamW
    // optimizer's moment state are NOT affected: they're built independently
    // at fp32 regardless of this (see `pmetal_lora::lora`/`pmetal_lora::dora`
    // and `crate::TrainDtype`'s doc comment).
    let weights_converted = upconvert_to(raw, bridge_dtype);

    let mut base_model = Sa3Dit::new().map_err(|e| anyhow::anyhow!("failed to build Sa3Dit: {e}"))?;
    let load_report = pmetal_models::loader::load_sa3_dit_weights(&mut base_model, &weights_converted)
        .map_err(|e| anyhow::anyhow!("SA3 DiT weight load failed: {e:?}"))?;
    tracing::info!(
        "SA3 DiT weight load: {} checkpoint keys ({} consumed, {} known-skipped) -> {} \
         model params (all {} filled)",
        load_report.checkpoint_keys_total,
        load_report.checkpoint_keys_consumed,
        load_report.checkpoint_keys_skipped_known.len(),
        load_report.rust_params_total,
        load_report.rust_params_filled
    );

    tracing::info!("Loading precompute manifest from '{}'", dataset_path);
    let mut data_loader = Sa3DataLoader::from_manifest(dataset_path, batch_size, seed)
        .map_err(|e| anyhow::anyhow!("failed to load SA3 precompute dataset: {e}"))?;
    tracing::info!(
        "Loaded {} precomputed samples (batch_size={})",
        data_loader.num_samples(),
        data_loader.batch_size()
    );

    let lora_config = LoraConfig { r: lora_r, alpha: lora_alpha, use_dora, ..Default::default() };

    let mut config = AudioDiffusionConfig::new(output_dir);
    config.learning_rate = learning_rate;
    config.batch_size = batch_size;
    config.steps = steps;
    config.warmup_steps = warmup_steps;
    config.seed = seed;
    config.lora = lora_config;
    config.weight_decay = weight_decay;
    config.checkpoint_every = checkpoint_every;
    config.log_every = log_every;
    config.ot_coupling = ot_coupling;
    config.sigma_matched_timesteps = sigma_matched_timesteps;
    config.inpainting_mix = inpainting_mix;
    config.dist_shift = dist_shift;
    config.cfg_dropout_prob = if cfg_dropout { 0.1 } else { 0.0 };

    tracing::info!(
        "Starting SA3 LoRA/DoRA training: r={} alpha={} dora={} lr={} batch={} steps={} \
         warmup={} seed={} ot_coupling={} sigma_matched_timesteps={} inpainting_mix={} \
         dist_shift={} cfg_dropout_prob={}",
        lora_r,
        lora_alpha,
        use_dora,
        learning_rate,
        batch_size,
        steps,
        warmup_steps,
        seed,
        ot_coupling,
        sigma_matched_timesteps,
        inpainting_mix,
        dist_shift,
        config.cfg_dropout_prob
    );

    let mut trainer = AudioDiffusionTrainer::new(&base_model, config.clone())
        .map_err(|e| anyhow::anyhow!("failed to build AudioDiffusionTrainer: {e}"))?;
    tracing::info!("Trainable (LoRA/DoRA) parameters: {}", trainer.num_trainable_params());

    if let Some(checkpoint_dir) = resume_from {
        let applied = trainer
            .resume_from_checkpoint(std::path::Path::new(checkpoint_dir), &mut data_loader)
            .map_err(|e| anyhow::anyhow!("failed to resume from checkpoint '{checkpoint_dir}': {e}"))?;
        tracing::info!(
            "Resumed: {applied} LoRA/DoRA tensors restored, continuing from step {} of {steps} total \
             steps — AdamW moment state, timestep/noise RNG, and epoch shuffle order all faithfully \
             restored (see any WARNING lines above for individual pieces missing from a pre-faithful-\
             resume checkpoint, which fall back to a fresh start for just that piece)",
            trainer.step()
        );
    }

    std::fs::create_dir_all(output_dir)
        .map_err(|e| anyhow::anyhow!("failed to create output dir '{output_dir}': {e}"))?;
    let checkpoint_manager = CheckpointManager::new(output_dir)
        .map_err(|e| anyhow::anyhow!("failed to create checkpoint manager: {e}"))?;

    let history = trainer
        .train(&mut data_loader, &checkpoint_manager)
        .map_err(|e| anyhow::anyhow!("training failed: {e}"))?;

    let final_loss = history.last().map(|s| s.loss).unwrap_or(f32::NAN);
    tracing::info!(
        "SA3 LoRA/DoRA training complete: {} steps, final loss={:.6}. Checkpoints in '{}'",
        history.len(),
        final_loss,
        output_dir
    );

    if export_mosh {
        // Phase 5: export the trainer's FINAL in-memory LoRA/DoRA state
        // (not a re-read of a native checkpoint file — the trainer's own
        // `model` is still live here) in Mosh's production schema, alongside
        // (not instead of) the native per-step checkpoints `train()` above
        // already wrote.
        let lora_params = trainer.model.flatten_params();
        let mosh_out_path = std::path::Path::new(output_dir).join("mosh_lora.safetensors");
        let report = export_mosh_checkpoint(&lora_params, lora_r as i32, lora_alpha, use_dora, &mosh_out_path)
            .map_err(|e| anyhow::anyhow!("Mosh-format export failed: {e}"))?;
        tracing::info!(
            "Mosh-format export: {} LoRA targets written to '{}'",
            report.sites_exported,
            report.out_path.display()
        );
    }

    Ok(())
}

/// Reject the silently-conflicting timestep-distribution flag pair.
///
/// `train_step` resolves `sigma_matched_timesteps` FIRST and `dist_shift`
/// second (mutually-exclusive branches; single-variable research
/// discipline), so before this guard existed, passing
/// `--sigma-matched-timesteps` while dist_shift was ON (its DEFAULT since
/// 2026-08-13) silently dropped dist_shift — the run's effective recipe
/// differed from what the flags read. Require the user to spell out the
/// pair explicitly: `--sigma-matched-timesteps --no-dist-shift`.
fn validate_timestep_flags(sigma_matched_timesteps: bool, dist_shift: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        !(sigma_matched_timesteps && dist_shift),
        "--sigma-matched-timesteps conflicts with dist_shift, which is ON by default: \
         the two are mutually-exclusive timestep distributions and the sigma-matched \
         branch would silently win, making the run's effective recipe differ from \
         what the flags read. Pass --no-dist-shift explicitly alongside \
         --sigma-matched-timesteps to run the sigma-matched recipe."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RED-proved 2026-08-14: written against a stub `Ok(())` body first,
    /// failed, then the `ensure!` landed.
    #[test]
    fn sigma_matched_with_default_dist_shift_is_rejected() {
        let err = validate_timestep_flags(true, true).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("--no-dist-shift"), "error must tell the user the fix: {msg}");
    }

    #[test]
    fn explicit_pair_and_all_other_combinations_pass() {
        assert!(validate_timestep_flags(true, false).is_ok()); // the explicit pair
        assert!(validate_timestep_flags(false, true).is_ok()); // default recipe
        assert!(validate_timestep_flags(false, false).is_ok()); // dist_shift opted out alone
    }
}
