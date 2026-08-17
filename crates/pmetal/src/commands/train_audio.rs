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
    grad_accum: usize,
    seed: u64,
    warmup_steps: usize,
    checkpoint_every: usize,
    log_every: usize,
    probe_every: usize,
    probe_clips: usize,
    weight_decay: f32,
    export_mosh: bool,
    resume_from: Option<&str>,
    allow_unsafe_step_count: bool,
    no_auto_chunk: bool,
    allow_oversized_batch: bool,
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
    /// independent full-scratch 1200-step runs of the real 33-sample <corpus>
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
    ///
    /// Overridable via `PMETAL_SAFE_STEPS_PER_PROCESS` — for the
    /// auto-chunk integration test ONLY (testing real multi-leg
    /// orchestration at 600-step legs would take tens of minutes; the
    /// override lets the test exercise the identical code path with
    /// tiny legs). Never set it for a real run.
    let safe_microbatches_per_process: usize = std::env::var("PMETAL_SAFE_STEPS_PER_PROCESS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    // The ceiling is a GRAPH-CONSTRUCTION budget, not an optimizer-step
    // count: one optimizer step at --grad-accum K builds K microbatch
    // forward+backward graphs, so it consumes ~K units of the per-process
    // resource-ID budget. Measured confirmation (run23, 2026-08-15): at
    // grad_accum=2 the crash arrived at ~step 350 — i.e. ~700 microbatch
    // graphs, exactly the known ~700-750 plain-step crash range. Divide
    // the cap accordingly (auto-chunk then simply runs more, shorter legs).
    let safe_steps_per_process: usize = (safe_microbatches_per_process / grad_accum).max(1);

    anyhow::ensure!(steps > 0, "--steps must be greater than 0");
    anyhow::ensure!(grad_accum > 0, "--grad-accum must be greater than 0");
    anyhow::ensure!(
        !(ot_coupling && grad_accum > 1),
        "--ot-coupling with --grad-accum > 1 is not supported: OT re-pairs noise within each \
         microbatch, a DIFFERENT recipe than full-batch OT coupling — pick one"
    );
    validate_timestep_flags(sigma_matched_timesteps, dist_shift)?;
    match check_footprint(batch_size, physical_ram_gb(), allow_oversized_batch)? {
        Some(warning) => tracing::warn!("{warning}"),
        None => {}
    }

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
    if steps_this_process > safe_steps_per_process && !allow_unsafe_step_count {
        if no_auto_chunk {
            anyhow::bail!(
                "refusing to run {steps_this_process} steps in a single process (target step {steps}, \
                 starting from {start_step}): this exceeds the {safe_steps_per_process}-step safe margin \
                 below a measured real crash (`[metal::malloc] Resource limit (499000) exceeded` around \
                 step ~700-750 on a reference M1 Max — see the safe_steps_per_process doc comment for the \
                 full bisection that ruled out a conventional memory leak). You passed --no-auto-chunk, so \
                 chain shorter legs by hand: run this command with a smaller --steps (e.g. {start_step} + \
                 {safe_steps_per_process}), then re-invoke with --resume-from <output>/step_<N> and the \
                 ORIGINAL --steps to continue. Or drop --no-auto-chunk to have exactly that chain run for \
                 you. Pass --allow-unsafe-step-count only if you've verified your own hardware doesn't hit \
                 the same ceiling — the crash is a hard mid-run process abort, not a graceful stop."
            );
        }
        // Auto-chunk (the default): orchestrate the chain of <=safe-step
        // child legs this command previously told the user to run by hand.
        // MUST stay multi-process — the Metal resource-ID budget is per
        // process; an in-process loop would hit the exact ceiling this
        // exists to avoid. Faithful resume makes the chain provably
        // equivalent to one continuous run (see the resume-equivalence
        // test), and `auto_chunk_equals_manual_chunking` proves the
        // orchestrator itself spawns the identical legs.
        return orchestrate_chunked_run(ChunkedRunArgs {
            base_model_path,
            dataset_path,
            output_dir,
            lora_r,
            lora_alpha,
            use_dora,
            learning_rate,
            batch_size,
            steps,
            grad_accum,
            seed,
            warmup_steps,
            checkpoint_every,
            log_every,
            probe_every,
            probe_clips,
            weight_decay,
            export_mosh,
            resume_from,
            allow_oversized_batch,
            ot_coupling,
            sigma_matched_timesteps,
            inpainting_mix,
            dist_shift,
            cfg_dropout,
            dtype,
            start_step,
            leg_size: safe_steps_per_process,
        });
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
    config.probe_every = probe_every;
    config.probe_clips = probe_clips;
    config.grad_accum = grad_accum;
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

/// Everything the auto-chunk orchestrator needs to rebuild child argv.
/// One field per `run_train_audio` arg (minus the per-process safety flags
/// it manages itself), plus the resolved `start_step`/`leg_size`.
struct ChunkedRunArgs<'a> {
    base_model_path: &'a str,
    dataset_path: &'a str,
    output_dir: &'a str,
    lora_r: usize,
    lora_alpha: f32,
    use_dora: bool,
    learning_rate: f32,
    batch_size: usize,
    steps: usize,
    grad_accum: usize,
    seed: u64,
    warmup_steps: usize,
    checkpoint_every: usize,
    log_every: usize,
    probe_every: usize,
    probe_clips: usize,
    weight_decay: f32,
    export_mosh: bool,
    resume_from: Option<&'a str>,
    allow_oversized_batch: bool,
    ot_coupling: bool,
    sigma_matched_timesteps: bool,
    inpainting_mix: bool,
    dist_shift: bool,
    cfg_dropout: bool,
    dtype: crate::TrainDtype,
    start_step: usize,
    leg_size: usize,
}

/// The leg boundaries (each leg's TARGET total step) an auto-chunked run
/// splits into: `start_step + leg_size` increments, capped at `steps`.
/// Pure — unit-tested directly, exercised end-to-end by
/// `auto_chunk_equals_manual_chunking`.
fn chunk_leg_targets(start_step: usize, steps: usize, leg_size: usize) -> Vec<usize> {
    assert!(leg_size > 0, "leg_size must be > 0");
    let mut targets = Vec::new();
    let mut at = start_step;
    while at < steps {
        at = (at + leg_size).min(steps);
        targets.push(at);
    }
    targets
}

/// Spawn the chain of child `train-audio` legs for a run whose remaining
/// step count exceeds the per-process safe ceiling. Each child is THIS same
/// executable with the same recipe args, a capped `--steps`, and (from the
/// second leg on) `--resume-from <output>/step_<prev>`; `--export-mosh`
/// goes only to the final leg (a mid-chain export would snapshot a
/// half-trained adapter under the final artifact's name). stdout/stderr are
/// inherited so the child legs' logs stream exactly like a single run's.
fn orchestrate_chunked_run(a: ChunkedRunArgs<'_>) -> anyhow::Result<()> {
    let exe = std::env::current_exe()
        .map_err(|e| anyhow::anyhow!("auto-chunk: cannot resolve current executable: {e}"))?;
    let targets = chunk_leg_targets(a.start_step, a.steps, a.leg_size);
    tracing::info!(
        "auto-chunk: {} -> {} steps as {} legs of <={} steps each (per-process Metal \
         resource-ID ceiling; faithful bit-exact resume between legs)",
        a.start_step,
        a.steps,
        targets.len(),
        a.leg_size,
    );

    let mut prev_target: Option<usize> = None;
    for (i, &target) in targets.iter().enumerate() {
        let is_final = i == targets.len() - 1;
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("train-audio")
            .args(["--base-model", a.base_model_path])
            .args(["--dataset", a.dataset_path])
            .args(["--output", a.output_dir])
            .args(["--lora-r", &a.lora_r.to_string()])
            .args(["--lora-alpha", &a.lora_alpha.to_string()])
            .args(["--learning-rate", &a.learning_rate.to_string()])
            .args(["--batch-size", &a.batch_size.to_string()])
            .args(["--grad-accum", &a.grad_accum.to_string()])
            .args(["--steps", &target.to_string()])
            .args(["--seed", &a.seed.to_string()])
            .args(["--warmup-steps", &a.warmup_steps.to_string()])
            .args(["--checkpoint-every", &a.checkpoint_every.to_string()])
            .args(["--log-every", &a.log_every.to_string()])
            .args(["--probe-every", &a.probe_every.to_string()])
            .args(["--probe-clips", &a.probe_clips.to_string()])
            .args(["--weight-decay", &a.weight_decay.to_string()])
            .args(["--dtype", match a.dtype {
                crate::TrainDtype::Fp32 => "fp32",
                crate::TrainDtype::Bf16 => "bf16",
                crate::TrainDtype::Fp16 => "fp16",
            }]);
        if a.use_dora {
            cmd.arg("--use-dora");
        }
        if a.allow_oversized_batch {
            cmd.arg("--allow-oversized-batch");
        }
        if a.ot_coupling {
            cmd.arg("--ot-coupling");
        }
        if a.sigma_matched_timesteps {
            cmd.arg("--sigma-matched-timesteps");
        }
        if a.inpainting_mix {
            cmd.arg("--inpainting-mix");
        }
        if !a.dist_shift {
            cmd.arg("--no-dist-shift");
        }
        if a.cfg_dropout {
            cmd.arg("--cfg-dropout");
        }
        // Leg 1 continues the caller's own --resume-from (if any); later
        // legs continue the previous leg's final-step checkpoint (train()
        // always saves at its final step, so this dir is guaranteed).
        match (i, a.resume_from, prev_target) {
            (0, Some(rf), _) => {
                cmd.args(["--resume-from", rf]);
            }
            (0, None, _) => {}
            (_, _, Some(prev)) => {
                let prev_dir = std::path::Path::new(a.output_dir).join(format!("step_{prev}"));
                cmd.args(["--resume-from", &prev_dir.to_string_lossy()]);
            }
            (_, _, None) => unreachable!("non-first leg always has a previous target"),
        }
        if is_final && a.export_mosh {
            cmd.arg("--export-mosh");
        }

        tracing::info!("auto-chunk: leg {}/{} -> step {target}", i + 1, targets.len());
        let status = cmd
            .status()
            .map_err(|e| anyhow::anyhow!("auto-chunk: failed to spawn leg {}: {e}", i + 1))?;
        if !status.success() {
            anyhow::bail!(
                "auto-chunk: leg {}/{} (target step {target}) failed with {status} — the last \
                 completed leg's checkpoint is intact; re-running this same command resumes the \
                 chain from it (fix the underlying error first, see the leg's log above)",
                i + 1,
                targets.len(),
            );
        }
        let expected = std::path::Path::new(a.output_dir).join(format!("step_{target}"));
        anyhow::ensure!(
            expected.is_dir(),
            "auto-chunk: leg {}/{} exited 0 but its checkpoint '{}' is missing — refusing to \
             continue the chain on a phantom leg",
            i + 1,
            targets.len(),
            expected.display(),
        );
        prev_target = Some(target);
    }
    tracing::info!("auto-chunk: all {} legs complete (step {})", targets.len(), a.steps);
    Ok(())
}

/// Estimated physical memory footprint of one `train-audio` process, in GB.
///
/// Linear model fit to four direct measurements of `phys_footprint` (via
/// `footprint -p <pid>`; MLX's Metal-backed memory is INVISIBLE to RSS —
/// `ps`/`time -l` report ~1.2 GB for a run actually using 22 GB) on the
/// reference workload (SA3-medium DiT, DoRA r=16 on 228 targets, T_lat=216,
/// fp32, 2026-08-14 M1 Max):
///
///   batch=1 → 22 GB, batch=2 → 31 GB, batch=3 → 40 GB, batch=4 → 49 GB
///
/// i.e. ~13 GB fixed (weights + adapter + AdamW state + graph) plus ~9 GB
/// per batch item (activations retained for backward). All four points fit
/// within 0.5 GB. If the Gram-trick DoRA norm ever lands (it frees ~5 GB of
/// retained [out,in] buffers), re-measure and revise BOTH constants.
fn estimate_footprint_gb(batch_size: usize) -> f64 {
    const FIXED_GB: f64 = 13.0;
    const PER_BATCH_ITEM_GB: f64 = 9.0;
    FIXED_GB + PER_BATCH_ITEM_GB * batch_size as f64
}

/// Physical RAM in GB via `sysctl -n hw.memsize` (0.0 if unavailable, which
/// disables the check rather than false-refusing). A subprocess rather than
/// `libc::sysctlbyname` because this crate denies `unsafe` — one process
/// spawn per training run is free.
fn physical_ram_gb() -> f64 {
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|bytes| bytes as f64 / (1u64 << 30) as f64)
        .unwrap_or(0.0)
}

/// Pre-flight memory check: refuse a batch size that will predictably
/// thrash, warn about one that is tight. Pure (testable) — the caller feeds
/// in `physical_ram_gb()`.
///
/// Thresholds: refuse above 70% of physical RAM, warn above 55%. These are
/// bracketed by direct measurement, not chosen round: batch=3 on 64 GB
/// (40 GB = 62.5%) ran healthy at 1.087 s/step, while batch=4 (49 GB =
/// 76.6%) THRASHED — macOS needs real headroom for itself, so the line
/// sits between those two observed points. (An earlier draft used 80% and
/// the refusal test caught it waving through the exact measured thrash
/// case it exists to prevent.) Rationale for refusing rather than warning
/// at the top end: exceeding effective RAM does not fail loudly — macOS
/// silently grows the swapfile and the run THRASHES (measured, batch=4 on
/// 64 GB: free RAM 35 GB→0.1 GB, compressor 0.6→16.5 GB, swapfile
/// 4→11.3 GB, and 12.65 s/step instead of ~1.1 — WORSE per-sample than
/// batch=1, for a whole overnight run). `allow_oversized_batch` bypasses
/// the refusal (downgrades it to the warning) for genuinely different
/// workloads.
///
/// Returns `Ok(None)` (fine), `Ok(Some(warning))` (run, but log it), or
/// `Err` (refuse).
fn check_footprint(
    batch_size: usize,
    ram_gb: f64,
    allow_oversized_batch: bool,
) -> anyhow::Result<Option<String>> {
    if ram_gb <= 0.0 {
        return Ok(None); // sysctl unavailable — don't false-refuse
    }
    let est = estimate_footprint_gb(batch_size);
    let frac = est / ram_gb;
    if frac > 0.70 && !allow_oversized_batch {
        anyhow::bail!(
            "refusing --batch-size {batch_size}: estimated footprint ~{est:.0} GB is {pct:.0}% of \
             this machine's {ram_gb:.0} GB physical RAM (threshold 70%). Exceeding RAM does not \
             fail loudly — macOS grows the swapfile and the run silently thrashes (measured on a \
             64 GB M1 Max: batch=4 → 49 GB → 12.65 s/step vs ~1.1 s healthy, worse per-sample \
             than batch=1, invisible to RSS/Activity Monitor). Use a smaller --batch-size (the \
             largest estimated under {limit:.0} GB here), or pass --allow-oversized-batch if your workload is genuinely \
             smaller than the reference this estimate was measured on (see \
             estimate_footprint_gb's doc comment).",
            pct = frac * 100.0,
            limit = ram_gb * 0.70,
        );
    }
    if frac > 0.55 {
        return Ok(Some(format!(
            "--batch-size {batch_size}: estimated footprint ~{est:.0} GB is {pct:.0}% of {ram_gb:.0} GB \
             physical RAM — tight. Close memory-heavy apps (browsers, editors) before a long run, \
             and check `footprint -p <pid>` (NOT RSS) if steps slow down.",
            pct = frac * 100.0,
        )));
    }
    Ok(None)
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

    /// The estimator must reproduce all four direct `phys_footprint`
    /// measurements (2026-08-14 M1 Max reference workload) within 0.5 GB.
    /// RED-proved 2026-08-14 against deliberately-wrong constants.
    #[test]
    fn footprint_estimate_matches_all_four_measured_points() {
        for (batch, measured_gb) in [(1usize, 22.0f64), (2, 31.0), (3, 40.0), (4, 49.0)] {
            let est = estimate_footprint_gb(batch);
            assert!(
                (est - measured_gb).abs() <= 0.5,
                "batch={batch}: estimate {est:.1} GB vs measured {measured_gb} GB"
            );
        }
    }

    /// batch=4 on the reference 64 GB machine is the measured thrash case —
    /// the check must refuse it, and the refusal must name the bypass flag.
    #[test]
    fn footprint_check_refuses_the_measured_thrash_case() {
        let err = check_footprint(4, 64.0, false).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("--allow-oversized-batch"), "must name the bypass: {msg}");
        assert!(msg.contains("--batch-size"), "must name the lever: {msg}");
    }

    #[test]
    fn footprint_check_boundaries() {
        // batch=3 on 64 GB = 40/64 = 62.5% — measured HEALTHY (1.087 s/step)
        // -> must not refuse, but is tight enough to warn.
        let w = check_footprint(3, 64.0, false).unwrap();
        assert!(w.is_some(), "62.5% should warn, not refuse");
        // batch=2 on 64 GB = 31/64 = 48% -> silent pass.
        assert!(check_footprint(2, 64.0, false).unwrap().is_none());
        // Bypass downgrades the refusal to the warning, never silences it.
        let w = check_footprint(4, 64.0, true).unwrap();
        assert!(w.is_some(), "bypassed refusal must still warn");
        // sysctl unavailable (0.0 RAM) disables the check entirely.
        assert!(check_footprint(64, 0.0, false).unwrap().is_none());
    }

    /// RED-proved 2026-08-14 against an off-by-one sabotage (targets
    /// stepping past `steps` instead of capping).
    #[test]
    fn chunk_leg_targets_cover_exactly_the_remaining_steps() {
        // The real production shape: 1200 steps, 600-step ceiling.
        assert_eq!(chunk_leg_targets(0, 1200, 600), vec![600, 1200]);
        // Uneven tail leg.
        assert_eq!(chunk_leg_targets(0, 1600, 600), vec![600, 1200, 1600]);
        // Resuming mid-run.
        assert_eq!(chunk_leg_targets(600, 1200, 600), vec![1200]);
        assert_eq!(chunk_leg_targets(500, 1700, 600), vec![1100, 1700]);
        // Degenerate: nothing remaining.
        assert_eq!(chunk_leg_targets(1200, 1200, 600), Vec::<usize>::new());
        // Every leg must be <= leg_size and strictly increasing to `steps`.
        let t = chunk_leg_targets(37, 2000, 600);
        let mut prev = 37;
        for &x in &t {
            assert!(x - prev <= 600, "leg {prev}->{x} exceeds the ceiling");
            assert!(x > prev);
            prev = x;
        }
        assert_eq!(prev, 2000);
    }
}
