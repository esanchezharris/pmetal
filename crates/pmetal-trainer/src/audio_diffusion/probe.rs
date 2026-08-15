//! In-run fixed-seed eval probe: a deterministic loss signal that, unlike
//! the raw per-step training loss, actually tracks learning.
//!
//! ## Why this exists
//!
//! Rectified-flow training loss is dominated by the *randomly sampled
//! timestep* — loss at high noise is intrinsically far larger than at low
//! noise, so a step's loss says more about which `t` values were drawn than
//! about the adapter. On this project that has not been a theoretical
//! problem: the raw loss curve has repeatedly pointed the OPPOSITE way from
//! reality (a probe-measured genuinely-improving adapter "rose" in raw
//! loss). This probe removes every random axis: a **fixed** subset of clips
//! x **fixed** pre-drawn Gaussian noise x the **fixed** sigma grid the
//! deployed 8-step pingpong sampler actually visits at inference
//! ([`super::loss::deployed_sigma_schedule`]). Deltas in its output are
//! attributable to the adapter's weights and nothing else, and evaluating
//! at the deployed sampler's own sigmas measures exactly the regime a
//! render will exercise.
//!
//! It measures **fit dynamics on the training distribution**, not held-out
//! generalization — at ~33-clip corpus scale there is no meaningful
//! held-out split, and checkpoint selection / plateau detection only needs
//! a self-consistent signal. Values are comparable only within (and
//! across resumed legs of) runs on the SAME manifest.
//!
//! ## Purity contract (the hard requirement)
//!
//! Running the probe must not perturb training in any way — a probe-ON run
//! and a probe-OFF run of the same recipe must produce **byte-identical**
//! final adapter weights (`probe_on_off_weight_identity` in
//! `tests/sa3_resume_equivalence.rs` proves this on the real model). To
//! that end the probe:
//!
//! - pre-materializes ALL of its randomness (the one Gaussian noise draw)
//!   at construction, from its own constant [`PROBE_NOISE_SEED`] key —
//!   independent of `--seed`, and drawn via an explicit key so MLX's
//!   hidden global `KeySequence` is untouched;
//! - never touches the trainer's three checkpointed RNG streams (timestep
//!   `ChaCha12Rng`, `noise_key`, data-loader shuffle RNG);
//! - flips the model to `set_training(false)` for the duration of each
//!   `run()` (and restores `true` after) so a nonzero `--lora-dropout`
//!   config can never route a dropout draw through the global key
//!   mid-probe;
//! - does only forward passes — no `value_and_grad`, no optimizer contact.

use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use pmetal_bridge::compat::{Array, Dtype, ops, random};
use pmetal_lora::stable_audio3_lora::Sa3DitLora;

use super::dataset::Sa3PrecomputedSample;
use super::loss::{deployed_sigma_schedule, rectified_flow_mse_loss};
use crate::{Result, SftError};

/// Constant seed for the probe's single Gaussian noise draw. Deliberately a
/// literal, NOT derived from the run's `--seed`: two runs with different
/// training seeds still probe the identical (clips x noise x sigma) grid,
/// so their probe curves are directly comparable.
const PROBE_NOISE_SEED: u64 = 0x5041_4E44_4131; // "PANDA1"

/// Default number of probe clips (see [`EvalProbe::build`]'s selection
/// rule). Chosen small: probe cost is `sigmas x one batched forward`, and
/// 4 clips keeps a probe pass to a few seconds on the reference M1 Max.
pub const DEFAULT_PROBE_CLIPS: usize = 4;

/// One probe evaluation's result.
#[derive(Debug, Clone)]
pub struct ProbeResult {
    /// Optimizer step this probe ran AFTER (0 = before any training).
    pub step: usize,
    /// Mean rectified-flow MSE across the whole (clip x sigma) grid,
    /// equal-weighted per sigma.
    pub mean_loss: f32,
    /// `(sigma, loss)` per grid sigma, highest-noise first (matches
    /// [`deployed_sigma_schedule`]'s order).
    pub per_sigma: Vec<(f32, f32)>,
    /// Wall-clock seconds this probe evaluation took.
    pub seconds: f64,
}

/// Fixed eval grid, fully materialized at construction. See the module doc
/// comment for the purity contract.
pub struct EvalProbe {
    /// Probe clip ids (manifest order), recorded into every history line so
    /// a reader can detect a manifest change making curves incomparable.
    clip_ids: Vec<String>,
    /// Grid sigmas, highest first: `deployed_sigma_schedule(8, 1.0)[..8]`
    /// (the terminal 0.0 excluded — the model never sees `t=0` at
    /// inference).
    sigmas: Vec<f32>,
    /// Per-sigma pre-noised inputs `z_s = x0*(1-s) + noise*s`, each
    /// `[K, IO_CHANNELS, T_lat]`, pre-evaluated (concrete, no lazy graph
    /// back to the noise key).
    noised_by_sigma: Vec<Array>,
    /// Per-sigma timestep vectors `[K]` (constant `s` per entry).
    t_by_sigma: Vec<Array>,
    /// Shared rectified-flow target `noise - x0`, `[K, IO_CHANNELS, T_lat]`.
    target: Array,
    /// Stacked conditioning, `[K, 257, 768]` / `[K, 768]`.
    cross_attn_cond_raw: Array,
    global_cond_raw: Array,
}

impl EvalProbe {
    /// Build the probe grid from the loaded dataset.
    ///
    /// Selection rule (deterministic, no RNG): take the first `max_clips`
    /// samples in manifest order whose `t_lat` equals the FIRST sample's
    /// `t_lat` (probe batches must stack, and the first sample's length is
    /// the natural anchor). Returns `Err` only if `samples` is empty.
    pub fn build(samples: &[Sa3PrecomputedSample], max_clips: usize) -> Result<Self> {
        if samples.is_empty() {
            return Err(SftError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, "eval probe: dataset has no samples")));
        }
        let anchor_t_lat = samples[0].t_lat;
        let picked: Vec<&Sa3PrecomputedSample> = samples
            .iter()
            .filter(|s| s.t_lat == anchor_t_lat)
            .take(max_clips.max(1))
            .collect();

        let clip_ids: Vec<String> = picked.iter().map(|s| s.id.clone()).collect();
        let k = picked.len() as i32;

        // Stack [K, ...] batches exactly the way Sa3DataLoader does.
        let latents: Vec<Array> = picked.iter().map(|s| s.latent.expand_dims(0)).collect();
        let latent_refs: Vec<&Array> = latents.iter().collect();
        let x0 = ops::concatenate_axis(&latent_refs, 0); // [K, 256, T_lat]

        let crosses: Vec<Array> = picked.iter().map(|s| s.cross_attn_cond_raw.expand_dims(0)).collect();
        let cross_refs: Vec<&Array> = crosses.iter().collect();
        let cross_attn_cond_raw = ops::concatenate_axis(&cross_refs, 0); // [K, 257, 768]

        let globals: Vec<Array> = picked.iter().map(|s| s.global_cond_raw.expand_dims(0)).collect();
        let global_refs: Vec<&Array> = globals.iter().collect();
        let global_cond_raw = ops::concatenate_axis(&global_refs, 0); // [K, 768]

        // The probe's ONLY random draw, from its own constant key — MLX's
        // hidden global KeySequence and the trainer's checkpointed streams
        // are untouched. Evaluated immediately so nothing downstream holds
        // a lazy reference to the key.
        let probe_key = random::key_from_seed(PROBE_NOISE_SEED);
        let mut noise = random::normal_with_key(&x0.shape(), Dtype::Float32, &probe_key);
        noise.eval();

        // The deployed 8-step sampler's own sigmas, terminal 0.0 excluded
        // (same slice `train_step`'s sigma-matched branch uses).
        let sigmas: Vec<f32> = deployed_sigma_schedule(8, 1.0)[..8].to_vec();

        let mut target = noise.subtract(&x0);
        target.eval();

        let mut noised_by_sigma = Vec::with_capacity(sigmas.len());
        let mut t_by_sigma = Vec::with_capacity(sigmas.len());
        for &s in &sigmas {
            let alpha = Array::from_f32(1.0 - s);
            let sigma = Array::from_f32(s);
            let mut z = x0.multiply(&alpha).add(&noise.multiply(&sigma));
            z.eval();
            noised_by_sigma.push(z);
            t_by_sigma.push(Array::from_slice(&vec![s; k as usize], &[k]));
        }

        Ok(Self {
            clip_ids,
            sigmas,
            noised_by_sigma,
            t_by_sigma,
            target,
            cross_attn_cond_raw,
            global_cond_raw,
        })
    }

    /// Evaluate the fixed grid against the model's CURRENT weights.
    ///
    /// Forward-only (one batched forward per sigma), dropout forced off for
    /// the duration (see the module doc comment's purity contract).
    pub fn run(&self, model: &mut Sa3DitLora, step: usize) -> Result<ProbeResult> {
        let start = Instant::now();
        model.set_training(false);
        let mut per_sigma = Vec::with_capacity(self.sigmas.len());
        let mut result: Result<()> = Ok(());
        for (i, &s) in self.sigmas.iter().enumerate() {
            match model.forward(
                &self.noised_by_sigma[i],
                &self.t_by_sigma[i],
                &self.cross_attn_cond_raw,
                &self.global_cond_raw,
                None,
            ) {
                Ok(pred) => {
                    let mut loss = rectified_flow_mse_loss(&pred, &self.target);
                    loss.eval();
                    per_sigma.push((s, loss.item_f32()));
                }
                Err(e) => {
                    result = Err(SftError::Mlx(pmetal_bridge::compat::Exception::custom(format!("eval probe forward failed: {e}"))));
                    break;
                }
            }
        }
        // Restore training mode even on the error path — the probe must
        // never leave the model in eval mode for the next train_step.
        model.set_training(true);
        result?;

        let mean_loss = per_sigma.iter().map(|(_, l)| l).sum::<f32>() / per_sigma.len() as f32;
        Ok(ProbeResult { step, mean_loss, per_sigma, seconds: start.elapsed().as_secs_f64() })
    }

    /// Append one probe result to `<output_dir>/probe_history.jsonl`
    /// (append-mode: the history accumulates across chunked `--resume-from`
    /// legs of the same run).
    pub fn append_history(&self, output_dir: &Path, result: &ProbeResult) -> Result<()> {
        let per_sigma: Vec<serde_json::Value> = result
            .per_sigma
            .iter()
            .map(|(s, l)| serde_json::json!([s, l]))
            .collect();
        let line = serde_json::json!({
            "step": result.step,
            "mean_loss": result.mean_loss,
            "per_sigma": per_sigma,
            "probe_clips": self.clip_ids,
            "seconds": result.seconds,
        });
        std::fs::create_dir_all(output_dir)
            .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::Other, format!("eval probe: create '{}': {e}", output_dir.display()))))?;
        let path = output_dir.join("probe_history.jsonl");
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::Other, format!("eval probe: open '{}': {e}", path.display()))))?;
        writeln!(f, "{line}")
            .map_err(|e| SftError::Io(std::io::Error::new(std::io::ErrorKind::Other, format!("eval probe: write '{}': {e}", path.display()))))?;
        Ok(())
    }

    /// Probe clip ids (for logging).
    pub fn clip_ids(&self) -> &[String] {
        &self.clip_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_bridge::compat::indexing::IndexOp;
    use pmetal_core::LoraConfig;
    use pmetal_models::architectures::stable_audio3::Sa3Dit;

    /// Tiny synthetic sample (T_lat=4) — real tensor shapes, fake values.
    fn synth_sample(id: &str, t_lat: usize, fill: f32) -> Sa3PrecomputedSample {
        let t = t_lat as i32;
        Sa3PrecomputedSample {
            id: id.to_string(),
            prompt: "synth".to_string(),
            duration_seconds: 20.0,
            t_lat,
            latent: ops::full(&[256, t], fill, Dtype::Float32),
            cross_attn_cond_raw: ops::full(&[257, 768], fill * 0.5, Dtype::Float32),
            global_cond_raw: ops::full(&[768], fill * 0.25, Dtype::Float32),
        }
    }

    /// One test paying the (random-init, full-size) model build once, then
    /// checking the three cheap probe invariants:
    ///
    /// 1. **Deterministic**: two runs on the same weights → identical
    ///    losses.
    /// 2. **Global-RNG pure**: the values MLX's hidden global KeySequence
    ///    yields after building + running the probe are the SAME values it
    ///    yields without the probe — i.e. the probe consumed nothing from
    ///    the one RNG stream it could plausibly touch by accident.
    ///    (The trainer's other streams — timestep ChaCha, noise key, loader
    ///    shuffle — are structurally unreachable from the probe's API; the
    ///    full-model probe-ON ≡ probe-OFF weight-identity test lives in
    ///    `tests/sa3_resume_equivalence.rs` and covers weight mutation.)
    /// 3. **Seed-independent grid + T_lat filter**: probe selection ignores
    ///    mismatched-T_lat samples and caps at `max_clips`.
    #[test]
    fn probe_is_deterministic_and_globally_rng_pure() {
        let samples = vec![
            synth_sample("a", 4, 0.1),
            synth_sample("b", 4, -0.2),
            synth_sample("mismatch", 6, 0.3), // different T_lat: must be skipped
            synth_sample("c", 4, 0.05),
        ];

        // Model construction LEGITIMATELY consumes MLX's global KeySequence
        // (LoRA weight-init draws — that's why `AudioDiffusionTrainer::new`
        // seeds the global key first). Build it OUTSIDE the purity bracket:
        // the bracket below covers exactly what runs during training —
        // probe construction and probe evaluation. (First drafting this
        // test with the model build inside the bracket failed loudly on
        // index 0, which doubles as proof the bracket detects consumption.)
        let base = Sa3Dit::new().expect("random-init base");
        let lora_cfg = LoraConfig { r: 2, alpha: 2.0, use_dora: true, ..Default::default() };
        let mut model =
            pmetal_lora::stable_audio3_lora::Sa3DitLora::from_base(&base, &lora_cfg).expect("wrap");
        model.set_training(true);

        // Reference draw: what the global stream yields WITHOUT any probe.
        pmetal_bridge::compat::random::seed(1234);
        let mut expected = pmetal_bridge::compat::random::normal(&[8], Dtype::Float32);
        expected.eval();

        // Same global seed; build + run the probe in between; the next
        // global draw must be unchanged.
        pmetal_bridge::compat::random::seed(1234);
        let probe = EvalProbe::build(&samples, 2).expect("build probe");
        assert_eq!(probe.clip_ids(), &["a".to_string(), "b".to_string()], "T_lat filter + cap");

        let r1 = probe.run(&mut model, 0).expect("probe run 1");
        let r2 = probe.run(&mut model, 0).expect("probe run 2");
        assert_eq!(r1.per_sigma.len(), 8, "8 deployed sigmas");
        for ((s1, l1), (s2, l2)) in r1.per_sigma.iter().zip(r2.per_sigma.iter()) {
            assert_eq!(s1, s2);
            assert_eq!(l1, l2, "probe must be bit-deterministic across runs");
        }
        assert!(r1.mean_loss.is_finite());

        let mut after = pmetal_bridge::compat::random::normal(&[8], Dtype::Float32);
        after.eval();
        for i in 0..8i32 {
            assert_eq!(
                expected.index(i).item_f32(),
                after.index(i).item_f32(),
                "probe consumed from MLX's global KeySequence (index {i})"
            );
        }

        // Model must be back in training mode after the probe.
        // (set_training(false) mid-probe is part of the purity contract.)
        // No direct getter — exercised implicitly by the weight-identity
        // integration test; here we just re-run to confirm nothing drifted.
        let r3 = probe.run(&mut model, 1).expect("probe run 3");
        assert_eq!(r1.mean_loss, r3.mean_loss);
    }
}
