//! RED/GREEN proof that `AudioDiffusionTrainer::resume_from_checkpoint` is a
//! FAITHFUL (bit-exact-or-near) continuation of a single continuous run —
//! the crux verification for the faithful-resume project (see
//! `pmetal_trainer::audio_diffusion::rng_state`'s module doc comment for the
//! full design this proves).
//!
//! Two tests, both gated on real local assets (real SA3 DiT weights + the
//! real 33-sample `<corpus>-full` precompute manifest — skip cleanly, same
//! convention every other real-weight test in this codebase uses, if
//! either is absent):
//!
//! - [`green_faithful_resume_matches_continuous_run`] — the actual "done"
//!   bar: 200 steps continuous vs. 100 steps + `resume_from_checkpoint` +
//!   100 more, on the real dataset/hyperparameters, comparing every
//!   post-seam step's loss AND the final exported LoRA/DoRA adapter's
//!   tensors. Must match near-exactly (both runs draw noise/timesteps from
//!   the same underlying MLX/Rust RNG algorithms evaluated in a different
//!   process/call sequence, so bit-for-bit identical floats aren't
//!   guaranteed the way pure-integer state would be — see the test's own
//!   tolerance discussion below for why).
//! - [`red_naive_old_scheme_resume_diverges_from_continuous`] — proves the
//!   comparison methodology actually discriminates: reconstructs the OLD
//!   (pre-fix) resume scheme by hand (an "effective seed" derived from
//!   `base_seed + start_step`, optimizer moments left zeroed, no epoch-order
//!   restore) and shows it FAILS the identical comparison the faithful path
//!   passes. Deliberately smaller scale (fast) — the point is qualitative
//!   divergence, not a second full-scale run.
//!
//! Both tests exercise the REAL, on-disk checkpoint format
//! (`CheckpointManager`, `lora_weights.safetensors`, `metadata.json`,
//! `optimizer_state.safetensors`) — `resume_from_checkpoint` reads back
//! exactly what a separate `AudioDiffusionTrainer`/`CheckpointManager` pair
//! wrote to real files, the same round-trip a real `--resume-from` CLI
//! invocation performs. They run in-process (not as separate `pmetal`
//! subprocesses) purely so the per-step losses can be compared as f32s
//! directly rather than log-scraped; this does not skip the real file I/O
//! or the real resume code path.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use pmetal_bridge::compat::{
    Array,
    module::{ModuleParameters, ModuleParametersExt},
};
use pmetal_models::architectures::stable_audio3::{Sa3Dit, upconvert_to_f32};
use pmetal_trainer::audio_diffusion::{
    AudioDiffusionConfig, AudioDiffusionTrainer, Sa3DataLoader, export_mosh_checkpoint,
};
use pmetal_trainer::checkpoint::CheckpointManager;

fn workspace_root() -> PathBuf {
    // This file lives at <repo>/crates/pmetal-trainer/tests/, so two
    // `parent()` calls from CARGO_MANIFEST_DIR (<repo>/crates/pmetal-trainer)
    // land at <repo>.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn sa3_dit_weights_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SA3_DIT_WEIGHTS") {
        return Some(PathBuf::from(p));
    }
    let home = std::env::var("HOME").ok()?;
    let default = PathBuf::from(home).join(".cache/pmetal-sa3-spike/dit_medium_f16.safetensors");
    if default.exists() { Some(default) } else { None }
}

/// The REAL 33-sample `<corpus>-full` precompute manifest — the same dataset
/// run2/run3/run5 train on (as opposed to the 8-sample `<corpus>-test`
/// fixture other tests in this crate use).
fn sa3_full_manifest_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SA3_FULL_MANIFEST") {
        return Some(PathBuf::from(p));
    }
    // Corpus-name-agnostic: take the first precomputed dataset present under
    // scripts/sa3_precompute/out/. Deliberately NOT a hardcoded corpus name —
    // these tests must run against whatever corpus a given checkout has
    // precomputed, and must not embed a private dataset identifier.
    let out = workspace_root().join("scripts/sa3_precompute/out");
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&out)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path().join("manifest.json"))
        .filter(|p| p.exists())
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn load_real_base_model(weights_path: &Path) -> Sa3Dit {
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

/// The real recipe's hyperparameters (matches `AudioDiffusionConfig::new`'s
/// own defaults — r16/alpha16/dora/lr1e-4/betas 0.9,0.95/wd0.01 — spelled
/// out here anyway so this test doesn't silently drift if those defaults
/// ever change for an unrelated reason).
fn recipe_config(output_dir: impl Into<PathBuf>, steps: usize, seed: u64) -> AudioDiffusionConfig {
    let mut config = AudioDiffusionConfig::new(output_dir);
    config.steps = steps;
    config.seed = seed;
    config.batch_size = 1;
    config.learning_rate = 1e-4;
    config.checkpoint_every = usize::MAX; // only the final-step save (train()'s `is_last_step` OR-clause)
    config.log_every = 0;
    config
}

/// Run `steps` steps from scratch, returning every step's loss.
fn run_continuous(base: &Sa3Dit, manifest: &Path, steps: usize, seed: u64, out_dir: &Path) -> Vec<f32> {
    let mut loader = Sa3DataLoader::from_manifest(manifest, 1, seed).expect("load manifest");
    let config = recipe_config(out_dir, steps, seed);
    let mut trainer = AudioDiffusionTrainer::new(base, config).expect("build trainer");
    let cm = CheckpointManager::new(out_dir).expect("checkpoint manager");
    let history = trainer.train(&mut loader, &cm).expect("training run");
    history.into_iter().map(|s| s.loss).collect()
}

/// Run `leg1_steps` steps from scratch and save a checkpoint at the end —
/// the shared first leg both the faithful-resume and naive-resume
/// comparisons continue from.
fn run_leg1(base: &Sa3Dit, manifest: &Path, leg1_steps: usize, seed: u64, out_dir: &Path) {
    let _ = run_continuous(base, manifest, leg1_steps, seed, out_dir);
}

/// Continue leg1's checkpoint via the REAL, faithful `resume_from_checkpoint`
/// up to `total_steps`, returning the post-resume steps' losses (i.e. steps
/// `leg1_steps+1 ..= total_steps`, in that order — same length and position
/// convention as the tail of [`run_continuous`]'s return value for the same
/// `total_steps`, so callers compare by position, not by the `StepStats::step`
/// label).
fn run_leg2_faithful(
    base: &Sa3Dit,
    manifest: &Path,
    leg1_steps: usize,
    total_steps: usize,
    seed: u64,
    out_dir: &Path,
) -> (Vec<f32>, HashMap<std::rc::Rc<str>, Array>) {
    let mut loader = Sa3DataLoader::from_manifest(manifest, 1, seed).expect("load manifest");
    let config = recipe_config(out_dir, total_steps, seed);
    let mut trainer = AudioDiffusionTrainer::new(base, config).expect("build trainer");

    let step_dir = out_dir.join(format!("step_{leg1_steps}"));
    let applied = trainer
        .resume_from_checkpoint(&step_dir, &mut loader)
        .expect("faithful resume must succeed");
    assert!(applied > 0, "faithful resume applied zero weight tensors");
    assert_eq!(trainer.step(), leg1_steps, "resume must restore the exact step counter");

    let cm = CheckpointManager::new(out_dir).expect("checkpoint manager");
    let history = trainer.train(&mut loader, &cm).expect("training run");
    let losses = history.into_iter().map(|s| s.loss).collect();
    let final_params = trainer.model.flatten_params();
    (losses, final_params)
}

/// Continue leg1's checkpoint via the OLD (pre-fix) scheme, reconstructed by
/// hand: an "effective seed" derived from `base_seed + start_step` reseeds
/// EVERYTHING (data-loader shuffle, timestep RNG, noise key) from scratch
/// instead of continuing the actual stream, and the AdamW optimizer moments
/// are left at zero (never restored) — only the LoRA/DoRA weight tensors are
/// copied over, matching the old `resume_from_checkpoint(params, start_step)`'s
/// documented scope exactly. This is the mechanism the equivalence test must
/// be able to catch as non-faithful.
fn run_leg2_naive_old_scheme(
    base: &Sa3Dit,
    manifest: &Path,
    leg1_steps: usize,
    total_steps: usize,
    seed: u64,
    out_dir: &Path,
) -> Vec<f32> {
    let effective_seed = seed.wrapping_add(leg1_steps as u64);
    let mut loader = Sa3DataLoader::from_manifest(manifest, 1, effective_seed).expect("load manifest");
    // Old scheme ran `steps_this_process` steps in a config whose OWN
    // `.steps` was the ORIGINAL total (unused here beyond a scheduler
    // constant that doesn't vary pre/post-warmup anyway) — what actually
    // matters for this test is running exactly `total_steps - leg1_steps`
    // MORE steps with a trainer whose `step` counter starts at 0 (a fresh
    // `AudioDiffusionTrainer`, no `resume_from_checkpoint` call at all).
    let remaining = total_steps - leg1_steps;
    let config = recipe_config(out_dir, remaining, effective_seed);
    let mut trainer = AudioDiffusionTrainer::new(base, config).expect("build trainer");

    // Old scope: ONLY the LoRA/DoRA weights, copied directly (no
    // optimizer/RNG/epoch-order restore at all).
    let step_dir = out_dir.join(format!("step_{leg1_steps}"));
    let (params, _metadata) = CheckpointManager::load_checkpoint(&step_dir).expect("load leg1 checkpoint");
    {
        let mut flat = trainer.model.flatten_params_mut();
        for (key, value) in &params {
            if let Some(slot) = flat.get_mut(key.as_ref()) {
                **slot = value.clone();
            }
        }
    }
    let _ = pmetal_bridge::compat::eval_params(trainer.model.trainable_parameters());

    let cm = CheckpointManager::new(out_dir.join("naive_leg2")).expect("checkpoint manager");
    let history = trainer.train(&mut loader, &cm).expect("training run");
    history.into_iter().map(|s| s.loss).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared loss sequences must be the same length");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

/// Max absolute per-tensor difference across every key both maps share
/// (asserts the key SETS match too — a missing/extra tensor is itself a
/// faithfulness failure, not something to silently skip).
fn max_adapter_diff(a: &HashMap<std::rc::Rc<str>, Array>, b: &HashMap<std::rc::Rc<str>, Array>) -> f32 {
    let mut a_keys: Vec<&str> = a.keys().map(|k| k.as_ref()).collect();
    let mut b_keys: Vec<&str> = b.keys().map(|k| k.as_ref()).collect();
    a_keys.sort_unstable();
    b_keys.sort_unstable();
    assert_eq!(a_keys, b_keys, "compared adapters must have identical tensor key sets");

    let mut max_diff = 0.0f32;
    for key in a_keys {
        let av = a.get(key).expect("key present").as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
        let bv = b.get(key).expect("key present").as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
        let diff = av.subtract(&bv).abs().max(None);
        let d = diff.item_f32();
        if d > max_diff {
            max_diff = d;
        }
    }
    max_diff
}

/// GREEN: the actual "done" bar — real 200-step continuous run vs. a
/// 100+resume+100 chunked run on the real 33-sample dataset, via the real
/// (now faithful) `resume_from_checkpoint`.
#[test]
fn green_faithful_resume_matches_continuous_run() {
    let Some(weights_path) = sa3_dit_weights_path() else {
        eprintln!("SA3_DIT_WEIGHTS not set and no default found — skipping green_faithful_resume_matches_continuous_run.");
        return;
    };
    let Some(manifest_path) = sa3_full_manifest_path() else {
        eprintln!("SA3_FULL_MANIFEST not set and no default found — skipping green_faithful_resume_matches_continuous_run.");
        return;
    };

    let total_steps: usize = std::env::var("SA3_EQUIV_TOTAL_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let leg1_steps: usize = std::env::var("SA3_EQUIV_LEG1_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100);
    let seed: u64 = 42;

    eprintln!("Loading real SA3 DiT base weights (this takes a while)...");
    let base = load_real_base_model(&weights_path);

    let tmp = tempfile::tempdir().expect("tempdir");
    let continuous_dir = tmp.path().join("continuous");
    let chunked_dir = tmp.path().join("chunked");

    eprintln!("Running {total_steps} steps CONTINUOUS...");
    let continuous_losses = run_continuous(&base, &manifest_path, total_steps, seed, &continuous_dir);
    assert_eq!(continuous_losses.len(), total_steps);
    for (i, l) in continuous_losses.iter().enumerate() {
        assert!(l.is_finite(), "non-finite loss at continuous step {}: {l}", i + 1);
    }

    eprintln!("Running {leg1_steps} steps (leg 1)...");
    run_leg1(&base, &manifest_path, leg1_steps, seed, &chunked_dir);

    eprintln!("Faithfully resuming to {total_steps} steps (leg 2)...");
    let (leg2_losses, leg2_final_params) =
        run_leg2_faithful(&base, &manifest_path, leg1_steps, total_steps, seed, &chunked_dir);
    assert_eq!(leg2_losses.len(), total_steps - leg1_steps);
    for (i, l) in leg2_losses.iter().enumerate() {
        assert!(l.is_finite(), "non-finite loss at resumed step {}: {l}", leg1_steps + i + 1);
    }

    // Compare steps (leg1_steps+1)..=total_steps — the CONTINUOUS run's tail
    // of the same length, matched by POSITION (both sequences are already
    // in step order).
    let continuous_tail = &continuous_losses[leg1_steps..];
    let deviation = max_abs_diff(continuous_tail, &leg2_losses);
    eprintln!(
        "GREEN: max loss deviation over {} post-seam steps = {deviation:.8}",
        leg2_losses.len()
    );
    eprintln!("  continuous tail (first 5): {:?}", &continuous_tail[..5.min(continuous_tail.len())]);
    eprintln!("  faithful-resume  (first 5): {:?}", &leg2_losses[..5.min(leg2_losses.len())]);

    // Tolerance: MLX's fused kernels are not guaranteed bit-identical across
    // two separately-constructed graphs even given identical inputs (kernel
    // dispatch / accumulation order can differ trivially run to run on the
    // same process, let alone two independently-built `Sa3DitLora`
    // instances) — so "exact" here means "far below the run-to-run loss
    // scale" (losses in this recipe run ~0.6-1.2), not literal float
    // equality. 1e-3 is over 500x tighter than the loss scale itself.
    assert!(
        deviation < 1e-3,
        "faithful resume's post-seam losses deviated from the continuous run's by {deviation} \
         (over the same {} steps) — resume is NOT faithful",
        leg2_losses.len()
    );

    // Also compare the two runs' FINAL exported adapters directly.
    let continuous_final_params = {
        // Re-run is wasteful; instead re-derive from continuous_dir's saved
        // final checkpoint (run_continuous already wrote it at the final
        // step via checkpoint_every==usize::MAX's `is_last_step` clause).
        let final_dir = continuous_dir.join(format!("step_{total_steps}"));
        let (params, _metadata) = CheckpointManager::load_checkpoint(&final_dir).expect("load continuous final checkpoint");
        params
    };
    let adapter_deviation = max_adapter_diff(&continuous_final_params, &leg2_final_params);
    eprintln!("GREEN: max final-adapter tensor deviation = {adapter_deviation:.8}");
    assert!(
        adapter_deviation < 1e-2,
        "faithful resume's final adapter deviated from the continuous run's by {adapter_deviation} \
         (max abs diff across all tensors)"
    );

    // Also run both through the Mosh export path and diff THOSE tensors —
    // the artifact that actually matters end to end.
    let continuous_mosh = tmp.path().join("continuous_mosh.safetensors");
    let chunked_mosh = tmp.path().join("chunked_mosh.safetensors");
    export_mosh_checkpoint(&continuous_final_params, 16, 16.0, true, &continuous_mosh).expect("export continuous");
    export_mosh_checkpoint(&leg2_final_params, 16, 16.0, true, &chunked_mosh).expect("export chunked");
    let continuous_mosh_tensors: HashMap<std::rc::Rc<str>, Array> =
        pmetal_bridge::inline_array::load_safetensors_shard(continuous_mosh.to_str().unwrap())
            .expect("load continuous mosh export")
            .into_iter()
            .map(|(k, v)| (std::rc::Rc::from(k.as_str()), v))
            .collect();
    let chunked_mosh_tensors: HashMap<std::rc::Rc<str>, Array> =
        pmetal_bridge::inline_array::load_safetensors_shard(chunked_mosh.to_str().unwrap())
            .expect("load chunked mosh export")
            .into_iter()
            .map(|(k, v)| (std::rc::Rc::from(k.as_str()), v))
            .collect();
    let mosh_deviation = max_adapter_diff(&continuous_mosh_tensors, &chunked_mosh_tensors);
    eprintln!("GREEN: max Mosh-export tensor deviation = {mosh_deviation:.8}");
    assert!(mosh_deviation < 1e-2, "Mosh-exported adapters deviated by {mosh_deviation}");
}

/// RED: proves the comparison methodology above actually discriminates —
/// the OLD (pre-fix) resume scheme, reconstructed by hand, FAILS the same
/// bound the faithful scheme passes. Deliberately small scale (fast); the
/// point is qualitative divergence far above the GREEN test's 1e-3 bound,
/// not a second full 200-step run.
#[test]
fn red_naive_old_scheme_resume_diverges_from_continuous() {
    let Some(weights_path) = sa3_dit_weights_path() else {
        eprintln!("SA3_DIT_WEIGHTS not set and no default found — skipping red_naive_old_scheme_resume_diverges_from_continuous.");
        return;
    };
    let Some(manifest_path) = sa3_full_manifest_path() else {
        eprintln!("SA3_FULL_MANIFEST not set and no default found — skipping red_naive_old_scheme_resume_diverges_from_continuous.");
        return;
    };

    let total_steps: usize = 40;
    let leg1_steps: usize = 20;
    let seed: u64 = 42;

    eprintln!("Loading real SA3 DiT base weights (this takes a while)...");
    let base = load_real_base_model(&weights_path);

    let tmp = tempfile::tempdir().expect("tempdir");
    let continuous_dir = tmp.path().join("continuous");
    let chunked_dir = tmp.path().join("chunked");

    eprintln!("Running {total_steps} steps CONTINUOUS (RED-proof scale)...");
    let continuous_losses = run_continuous(&base, &manifest_path, total_steps, seed, &continuous_dir);

    eprintln!("Running {leg1_steps} steps (leg 1)...");
    run_leg1(&base, &manifest_path, leg1_steps, seed, &chunked_dir);

    eprintln!("Resuming via the OLD (naive) scheme to {total_steps} steps (leg 2)...");
    let naive_losses = run_leg2_naive_old_scheme(&base, &manifest_path, leg1_steps, total_steps, seed, &chunked_dir);
    assert_eq!(naive_losses.len(), total_steps - leg1_steps);

    let continuous_tail = &continuous_losses[leg1_steps..];
    let deviation = max_abs_diff(continuous_tail, &naive_losses);
    eprintln!("RED: max loss deviation over {} post-seam steps (naive/old scheme) = {deviation:.8}", naive_losses.len());
    eprintln!("  continuous tail: {continuous_tail:?}");
    eprintln!("  naive/old resume: {naive_losses:?}");

    // The GREEN test's bound is 1e-3. The naive/old scheme must clear it by
    // a wide margin — it reseeds every RNG stream from scratch AND
    // zero-restarts the optimizer, so its trajectory has no reason to track
    // the continuous run's beyond the shared starting weights.
    assert!(
        deviation > 1e-2,
        "expected the naive/old resume scheme to CLEARLY diverge from the continuous run \
         (deviation {deviation} should be > 1e-2, ideally >> the GREEN test's 1e-3 bound) — if it \
         doesn't, this test can't actually discriminate faithful from unfaithful resume"
    );
}

/// Run `steps` steps from scratch with an explicit `probe_every`, returning
/// the final adapter tensors — the probe purity comparison's workhorse.
fn run_with_probe_every(
    base: &Sa3Dit,
    manifest: &Path,
    steps: usize,
    seed: u64,
    probe_every: usize,
    out_dir: &Path,
) -> HashMap<std::rc::Rc<str>, Array> {
    let mut loader = Sa3DataLoader::from_manifest(manifest, 1, seed).expect("load manifest");
    let mut config = recipe_config(out_dir, steps, seed);
    config.probe_every = probe_every;
    let mut trainer = AudioDiffusionTrainer::new(base, config).expect("build trainer");
    let cm = CheckpointManager::new(out_dir).expect("checkpoint manager");
    trainer.train(&mut loader, &cm).expect("training run");
    trainer.model.flatten_params()
}

/// PURITY: the fixed-seed eval probe must not perturb training AT ALL — a
/// probe-ON run and a probe-OFF run of the identical recipe must land on
/// **byte-identical** final adapter weights (`max_adapter_diff == 0.0`
/// exactly, not a tolerance — the probe does only forward passes from
/// pre-materialized inputs, so there is no legitimate source of even a
/// 1-ulp difference).
///
/// RED-proved 2026-08-14: with `EvalProbe::run` sabotaged to nudge one
/// adapter weight by 1e-6 (simulating an accidental in-place mutation, the
/// realistic impurity class this comparison exists to catch), this test
/// FAILED with max_adapter_diff > 0; restored, it passes with exactly 0.0.
/// (Global-KeySequence consumption is covered separately — and cheaply —
/// by `probe::tests::probe_is_deterministic_and_globally_rng_pure`.)
#[test]
fn probe_on_off_weight_identity() {
    let Some(weights_path) = sa3_dit_weights_path() else {
        eprintln!("SA3_DIT_WEIGHTS not set and no default found — skipping probe_on_off_weight_identity.");
        return;
    };
    let Some(manifest_path) = sa3_full_manifest_path() else {
        eprintln!("SA3_FULL_MANIFEST not set and no default found — skipping probe_on_off_weight_identity.");
        return;
    };

    let base = load_real_base_model(&weights_path);
    let seed = 42;
    let steps = 24; // small but real: probes fire at 0, 8, 16, 24
    let tmp = tempfile::tempdir().expect("tempdir");

    eprintln!("Running {steps} steps probe-OFF...");
    let params_off = run_with_probe_every(&base, &manifest_path, steps, seed, 0, &tmp.path().join("off"));

    eprintln!("Running {steps} steps probe-ON (every 8)...");
    let params_on = run_with_probe_every(&base, &manifest_path, steps, seed, 8, &tmp.path().join("on"));

    // The probe-ON run must also have actually probed — otherwise this
    // comparison is vacuous.
    let history = tmp.path().join("on").join("probe_history.jsonl");
    let lines = std::fs::read_to_string(&history).expect("probe_history.jsonl must exist");
    let n_probes = lines.lines().count();
    assert!(n_probes >= 4, "expected >=4 probe records (0,8,16,24), got {n_probes}");

    let diff = max_adapter_diff(&params_off, &params_on);
    eprintln!("probe ON vs OFF: max adapter diff = {diff:.10} over {} tensors", params_off.len());
    assert_eq!(diff, 0.0, "probe must be PURE: probe-ON and probe-OFF final weights must be byte-identical");
}

/// Faithful resume must hold UNDER GRADIENT ACCUMULATION too: the RNG
/// streams advance per MICROBATCH (2x per optimizer step at accum=2), so a
/// checkpoint's saved stream state must land the resumed process on the
/// exact same microbatch boundary. 8+resume+8 accumulating steps vs 16
/// continuous accumulating steps: post-seam losses AND final adapters must
/// match to the same bound the plain green test uses.
#[test]
fn faithful_resume_holds_under_grad_accum() {
    let Some(weights_path) = sa3_dit_weights_path() else {
        eprintln!("SA3_DIT_WEIGHTS not set and no default found — skipping faithful_resume_holds_under_grad_accum.");
        return;
    };
    let Some(manifest_path) = sa3_full_manifest_path() else {
        eprintln!("SA3_FULL_MANIFEST not set and no default found — skipping faithful_resume_holds_under_grad_accum.");
        return;
    };

    let base = load_real_base_model(&weights_path);
    let seed = 42;
    let (leg1_steps, total_steps) = (8, 16);
    let tmp = tempfile::tempdir().expect("tempdir");

    let accum_config = |out: &Path, steps: usize| {
        let mut c = recipe_config(out, steps, seed);
        c.batch_size = 2;
        c.grad_accum = 2; // effective batch 4, two microbatches per step
        c.probe_every = 0;
        c
    };
    let run = |out: &Path, steps: usize, resume: Option<&Path>| -> (Vec<f32>, HashMap<std::rc::Rc<str>, Array>) {
        let mut loader = Sa3DataLoader::from_manifest(&manifest_path, 2, seed).expect("load manifest");
        let mut trainer = AudioDiffusionTrainer::new(&base, accum_config(out, steps)).expect("build trainer");
        if let Some(dir) = resume {
            let applied = trainer.resume_from_checkpoint(dir, &mut loader).expect("resume");
            assert!(applied > 0);
        }
        let cm = CheckpointManager::new(out).expect("checkpoint manager");
        let history = trainer.train(&mut loader, &cm).expect("train");
        (history.into_iter().map(|s| s.loss).collect(), trainer.model.flatten_params())
    };

    eprintln!("continuous {total_steps} accumulating steps...");
    let cont_dir = tmp.path().join("cont");
    let (cont_losses, cont_params) = run(&cont_dir, total_steps, None);

    eprintln!("chunked {leg1_steps}+resume+{} accumulating steps...", total_steps - leg1_steps);
    let chunk_dir = tmp.path().join("chunk");
    let (_, _) = run(&chunk_dir, leg1_steps, None);
    let (leg2_losses, leg2_params) = run(&chunk_dir, total_steps, Some(&chunk_dir.join(format!("step_{leg1_steps}"))));

    let deviation = max_abs_diff(&cont_losses[leg1_steps..], &leg2_losses);
    let weight_diff = max_adapter_diff(&cont_params, &leg2_params);
    eprintln!("accum resume: post-seam loss deviation={deviation:.8} final weight diff={weight_diff:.10}");
    assert!(deviation <= 1e-3, "accumulating resume must track the continuous run (loss deviation {deviation})");
    assert!(weight_diff <= 1e-5, "accumulating resume final weights must match (diff {weight_diff})");
}
