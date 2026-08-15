//! Inpainting-mask mixing — Trial 3 of the 2026-08-13 research push
//! (`~/mosh-loras/work/pmetal-sa3-research-prompt.md`), attempted after
//! Trial 1 (minibatch OT coupling, `loss.rs::ot_couple_noise`) and Trial 2
//! (sigma-schedule-matched timesteps, `loss.rs::sample_sigma_matched_timesteps`)
//! both came back below the "+0.05 taste-sim" bar.
//!
//! # What this is NOT
//!
//! This is NOT the padding/silence-extension mechanism the original plan's
//! Trial 3 named (`mask_padding_attention` + `silence_extension_scale_seconds`,
//! `training/diffusion.py`'s `create_augmented_padding_mask` /
//! `training/utils.py`'s `create_augmented_padding_mask`). That one IS
//! provably a no-op for this crate's exact-20s, unpadded, single-shape
//! batches: `create_augmented_padding_mask` can only EXTEND the valid region
//! into currently-padded positions
//! (`augmented_lengths = clamp(valid_lengths + random_extension, max=seq_len)`),
//! and for a clip with `valid_lengths == seq_len` already (no padding at
//! all), `clamp(seq_len + anything, max=seq_len) == seq_len` — the augmented
//! mask is byte-identical to the original all-valid mask, always. Confirmed
//! by reading the exact formula (`training/utils.py::create_augmented_padding_mask`,
//! read 2026-08-13), not just re-asserting the prior reasoning. Not ported;
//! nothing to port.
//!
//! # What this IS
//!
//! `~/AI/stable-audio-3/scripts/train_lora.py` (line 179, read 2026-08-13)
//! ALSO unconditionally passes
//! `inpainting_config={"mask_kwargs": {"mask_type_probabilities": [0.1, 0.8, 0.1]}}`
//! to `DiffusionCondTrainingWrapper` — not gated behind any CLI flag, so
//! every known-good cloud-trained adapter trained under this mixture. This
//! is a SEPARATE mechanism from padding/silence and is NOT a no-op even for
//! exact-length clips: `training/diffusion.py`'s `training_step` (lines
//! 405-417, read 2026-08-13) calls `random_inpaint_mask` on every single
//! step, unconditionally, and:
//!
//! - 80% of steps (`MaskType::FullMask`) DO degenerate to a no-op: the
//!   inpaint mask is all-zero (nothing "kept"), so `inpaint_masked_input`
//!   (`sequence * mask`) is all-zero too, and `local_add_cond =
//!   concat([mask, masked_input])` is identically the all-zero tensor the
//!   DiT's own `local_add_cond=None` default already produces
//!   (`dit_mlx_medium.py:374-375`) — matches this crate's existing (pre-
//!   Trial-3) behavior exactly. Confirmed by inspecting `MaskType::FULL_MASK`'s
//!   branch directly (`inpainting.py:198-199`), not inferred.
//! - The remaining 20% (`MaskType::RandomSegments` 10%, `MaskType::CausalMask`
//!   10%) are GENUINELY different: the DiT receives a real, non-zero
//!   `local_add_cond` (a partial, un-noised slice of the true clean latent
//!   as extra context — a real conditioning signal our prior local runs
//!   never fed the model at all), AND the loss is restricted to only the
//!   positions the model had to inpaint (`loss_mask = padding_mask &
//!   ~inpaint_mask`, `training/diffusion.py:417`) rather than the full
//!   sequence. This changes both what the model sees and what gradient
//!   signal it gets, for a fifth of every training step, and was never
//!   previously implemented, tested, or ruled out — see the project memory
//!   note's ledger.
//!
//! # Faithfulness scope
//!
//! Ports `MaskType::{RandomSegments, FullMask, CausalMask}` exactly (the
//! `mask_type_probabilities` list is always length-3 in the real recipe, so
//! `RANDOM_SPANS` — only reachable with a 4-element list — is never
//! selected; not ported). `max_mask_segments = 10` and `mask_padding = true`
//! are the reference's own literal values for this exact recipe path
//! (`random_inpaint_mask`'s own default arg, and
//! `mask_padding=self.mask_padding_attention` where `train_lora.py` always
//! passes `mask_padding_attention=True`) — `mask_padding` only matters when
//! `real_sequence_length < sequence_length` (padding exists), which never
//! happens for this crate's exact-length batches, so it's inert here exactly
//! like the silence-extension mechanism above (a DIFFERENT no-op than that
//! one, confirmed independently).
//!
//! The mask-selection and segment/prefix random draws come from the
//! trainer's own CPU RNG stream (`AudioDiffusionTrainer::rng`, the same
//! `ChaCha12Rng` timestep sampling already uses) rather than a dedicated
//! stream. This is a deliberate scope cut for a first empirical trial: it
//! makes this mechanism NOT resume-faithful (a `--resume-from` chunked run
//! with `--inpainting-mix` on would NOT bit-exactly reproduce a continuous
//! run, unlike every other mechanism in this crate) — acceptable because
//! this trial's own runs are single-process, from-scratch, no-resume 600-step
//! evaluations, and the flag defaults off.

use pmetal_bridge::compat::Array;
use rand::{Rng, RngExt};

/// `[P(RandomSegments), P(FullMask), P(CausalMask)]` — the reference's own
/// default (`mask_type_probabilities=None -> [0.1, 0.8, 0.1]`,
/// `~/AI/stable-audio-3/stable_audio_3/models/inpainting.py:162`) and the
/// exact value `train_lora.py:179` passes explicitly.
const MASK_TYPE_WEIGHTS: [f32; 3] = [0.1, 0.8, 0.1];

/// Reference's own default (`random_inpaint_mask`'s `max_mask_segments: int
/// = 10`, never overridden by `train_lora.py`).
const MAX_MASK_SEGMENTS: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskType {
    RandomSegments,
    FullMask,
    CausalMask,
}

fn choose_mask_type(rng: &mut impl Rng) -> MaskType {
    let u: f32 = rng.random();
    if u < MASK_TYPE_WEIGHTS[0] {
        MaskType::RandomSegments
    } else if u < MASK_TYPE_WEIGHTS[0] + MASK_TYPE_WEIGHTS[1] {
        MaskType::FullMask
    } else {
        MaskType::CausalMask
    }
}

/// `random.randint(lo, hi)` equivalent — inclusive both ends.
fn randint_inclusive(rng: &mut impl Rng, lo: usize, hi: usize) -> usize {
    debug_assert!(lo <= hi);
    let span = (hi - lo + 1) as f32;
    let u: f32 = rng.random();
    (lo + (u * span) as usize).min(hi)
}

/// Generate one sample's inpaint mask over `t_lat` frames for a GIVEN
/// `mask_type` — split out from [`generate_mask`] so each branch is directly
/// unit-testable without depending on the random mask-TYPE choice landing
/// the right way for a given seed.
///
/// `1.0` = known/kept (given to the DiT as real context), `0.0` =
/// to-inpaint (the position the loss is computed on). Ports
/// `random_inpaint_mask`'s per-item body
/// (`~/AI/stable-audio-3/stable_audio_3/models/inpainting.py:190-234`,
/// read 2026-08-13) line-for-line for the three reachable branches.
fn generate_mask_of_type(t_lat: usize, mask_type: MaskType, rng: &mut impl Rng) -> Vec<f32> {
    match mask_type {
        MaskType::FullMask => vec![0.0; t_lat],
        MaskType::RandomSegments => {
            let mut mask = vec![1.0; t_lat];
            if t_lat == 0 {
                return mask;
            }
            let num_segments = randint_inclusive(rng, 1, MAX_MASK_SEGMENTS);
            let max_len_per_segment = (t_lat / num_segments).max(1);
            for _ in 0..num_segments {
                let segment_length = randint_inclusive(rng, 1, max_len_per_segment);
                if t_lat < segment_length {
                    continue; // matches `real_sequence_length - segment_length < 0: continue`
                }
                let mask_start = randint_inclusive(rng, 0, t_lat - segment_length);
                for m in mask.iter_mut().skip(mask_start).take(segment_length) {
                    *m = 0.0;
                }
            }
            mask
        }
        MaskType::CausalMask => {
            let mut mask = vec![1.0; t_lat];
            if t_lat == 0 {
                return mask;
            }
            let unmasked_prefix_len = randint_inclusive(rng, 0, t_lat);
            if unmasked_prefix_len < t_lat {
                for m in mask.iter_mut().skip(unmasked_prefix_len) {
                    *m = 0.0;
                }
            }
            mask
        }
    }
}

/// Full per-sample mask generation: choose a mask type per the recipe's
/// [`MASK_TYPE_WEIGHTS`], then generate that type's mask. `mask_padding`'s
/// zero-out-the-padding-region step is intentionally NOT ported — see the
/// module doc comment (always a no-op for this crate's exact-length,
/// no-padding batches).
fn generate_mask(t_lat: usize, rng: &mut impl Rng) -> Vec<f32> {
    let mask_type = choose_mask_type(rng);
    generate_mask_of_type(t_lat, mask_type, rng)
}

/// One batch's worth of inpainting-mix data: the `local_add_cond` tensor to
/// feed the DiT, and the raw per-sample masks (kept host-side so
/// [`rectified_flow_mse_loss_masked`] can reuse them for loss masking
/// without re-deriving anything from `local_add_cond`).
pub struct InpaintBatch {
    /// `[B, T_lat, LOCAL_ADD_COND_DIM]` (257 = 1 mask channel + 256
    /// `IO_CHANNELS` masked-input channels, mask FIRST — matches the exact
    /// channel order documented at
    /// `~/AI/stable-audio-3/optimized/mlx/models/defs/dit_mlx_medium.py:341-345`,
    /// `"local_add_cond: ... inpaint_mask + inpaint_masked_input"`). Ready to
    /// pass straight to `Sa3DitLora::forward`'s `local_add_cond` arg.
    pub local_add_cond: Array,
    /// Per-sample `[T_lat]` masks, `1.0` = known/kept, `0.0` = to-inpaint —
    /// the exact values used to build `local_add_cond`, reused by
    /// [`rectified_flow_mse_loss_masked`] for the loss-masking step.
    pub masks: Vec<Vec<f32>>,
}

/// Build one batch's [`InpaintBatch`] from a batch of CLEAN (un-noised)
/// latents `x0` (`[B, IO_CHANNELS, T_lat]`, `Sa3Batch::latent` — matches
/// `training/diffusion.py`'s `random_inpaint_mask(diffusion_input, ...)`
/// call, which runs on the pre-noise `diffusion_input`, NOT the noised
/// input the DiT is actually asked to denoise).
///
/// Reads `x0` to host once (a plain, non-differentiable input tensor — no
/// gradient ever needs to flow back to the training DATA, only to the model
/// PARAMETERS via `pred` in [`rectified_flow_mse_loss_masked`], so this
/// host round-trip does not sever any autodiff path).
///
/// **Dtype note (found the hard way — segfaulted the first real-data run):**
/// `Sa3Batch::latent` (this function's real-world `x0` argument) is loaded
/// at a non-`Float32` dtype (fp16) until an fp32-arithmetic op auto-promotes
/// it; `dataset.rs` explicitly casts before any direct host read of `latent`
/// (`.as_dtype(Dtype::Float32.as_i32())`, e.g. its own `abs_sum` test helper
/// and `one_real_sample_forwards_through_sa3_dit_without_shape_errors`) —
/// this function follows the same established pattern. `as_slice::<T>()`
/// does NOT itself check the array's actual dtype against `T` (it just
/// reinterprets `size()` elements' worth of raw bytes at whatever width `T`
/// implies), so calling it with the wrong `T` doesn't panic — it reads past
/// the end of a smaller allocation and segfaults. Cast to `Float32` FIRST,
/// always, before any `as_slice::<f32>()` on a value that didn't already
/// come from an f32-producing arithmetic op.
pub fn build_inpaint_batch(x0: &Array, rng: &mut impl Rng) -> InpaintBatch {
    let x0 = x0.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
    let x0 = &x0;
    let shape = x0.shape();
    let b = shape[0] as usize;
    let c = shape[1] as usize;
    let t = shape[2] as usize;
    debug_assert_eq!(
        c + 1,
        pmetal_models::architectures::stable_audio3::LOCAL_ADD_COND_DIM as usize,
        "x0's channel dim must be IO_CHANNELS (256) so local_add_cond comes out at LOCAL_ADD_COND_DIM (257)"
    );

    x0.eval();
    let x0_host: &[f32] = x0.as_slice::<f32>();
    debug_assert_eq!(x0_host.len(), b * c * t);

    let masks: Vec<Vec<f32>> = (0..b).map(|_| generate_mask(t, rng)).collect();

    let local_dim = c + 1;
    let mut local = vec![0f32; b * t * local_dim];
    for bi in 0..b {
        for ti in 0..t {
            let out_base = (bi * t + ti) * local_dim;
            let m = masks[bi][ti];
            local[out_base] = m; // channel 0: mask
            for ci in 0..c {
                let x0_val = x0_host[(bi * c + ci) * t + ti]; // x0 is [B,C,T] row-major
                local[out_base + 1 + ci] = x0_val * m; // channels 1..: masked_input
            }
        }
    }
    let local_add_cond = Array::from_slice(&local, &[shape[0], shape[2], local_dim as i32]);

    InpaintBatch { local_add_cond, masks }
}

/// Masked rectified-flow MSE — matches `compute_masked_loss`'s
/// `mask_padding_attention=True` branch exactly
/// (`~/AI/stable-audio-3/stable_audio_3/training/utils.py:414-428`, read
/// 2026-08-13; with `loss_normalization="none"` — the real recipe's own
/// value, see `loss.rs`'s module doc comment — `compute_normalized_mse`
/// returns the raw `(pred-target)^2` unmodified, so this is the ONLY
/// normalization step that applies):
///
/// ```text
/// for each sample b:
///     signal_sum[b]   = sum over (C,T) of (pred-target)^2 WHERE masks[b][t] == 0  (to-inpaint)
///     signal_count[b] = (count of to-inpaint positions in sample b) * C
///     per_sample_loss[b] = signal_sum[b] / (signal_count[b] + 1e-8)
/// loss = mean over b of per_sample_loss[b]
/// ```
///
/// This is a per-sample MEAN first, THEN a batch mean of those means — NOT
/// a single flat mean pooled over every unmasked element in the batch. The
/// two coincide only when every sample has an equal to-inpaint-position
/// count (true when EVERY sample's mask happens to be uniform, e.g. an
/// all-ones indicator — see the
/// `masked_loss_with_all_kept_indicator_matches_unweighted_full_mean` unit
/// test), but diverge in general since `RandomSegments`/`CausalMask` produce
/// a different masked-fraction per sample.
///
/// Stays entirely on the MLX computation graph w.r.t. `pred` (the mask
/// itself is a constant, built directly as an `Array` — no host round-trip
/// touches `pred`/`target`), so gradients flow back through `pred` to the
/// model parameters exactly as [`super::loss::rectified_flow_mse_loss`]'s
/// unmasked version does.
pub fn rectified_flow_mse_loss_masked(pred: &Array, target: &Array, masks: &[Vec<f32>]) -> Array {
    let shape = pred.shape(); // [B, C, T]
    let b = shape[0] as usize;
    let c = shape[1];
    let t = shape[2] as usize;
    debug_assert_eq!(masks.len(), b);

    let mut indicator = vec![0f32; b * t]; // 1.0 where this position IS a loss target (to-inpaint)
    for (bi, sample_mask) in masks.iter().enumerate() {
        debug_assert_eq!(sample_mask.len(), t);
        for (ti, &m) in sample_mask.iter().enumerate() {
            indicator[bi * t + ti] = if m == 0.0 { 1.0 } else { 0.0 };
        }
    }
    let indicator_arr = Array::from_slice(&indicator, &[shape[0], 1, shape[2]]); // [B,1,T], broadcasts over C

    let diff = pred.subtract(target);
    let sq = diff.square(); // [B,C,T], differentiable w.r.t. pred
    let masked_sq = sq.multiply(&indicator_arr); // [B,C,T]

    let per_sample_sum = masked_sq.sum_axes(&[1, 2], false); // [B]
    let count_per_sample = indicator_arr.sum_axes(&[1, 2], false); // [B] (C=1 dim folds in trivially)
    let count = count_per_sample.multiply(&Array::from_f32(c as f32));
    let eps = Array::from_f32(1e-8);
    let per_sample_loss = per_sample_sum.divide(&count.add(&eps)); // [B]
    per_sample_loss.mean(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn full_mask_is_always_all_zero() {
        let mut rng = StdRng::seed_from_u64(1);
        let mask = generate_mask_of_type(40, MaskType::FullMask, &mut rng);
        assert_eq!(mask.len(), 40);
        assert!(mask.iter().all(|&m| m == 0.0));
    }

    #[test]
    fn random_segments_starts_from_all_ones_and_masks_something() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..20 {
            let mask = generate_mask_of_type(50, MaskType::RandomSegments, &mut rng);
            assert_eq!(mask.len(), 50);
            let zeros = mask.iter().filter(|&&m| m == 0.0).count();
            // At least 1 segment of length >= 1 is always attempted (num_segments >= 1),
            // so at least one position must end up masked.
            assert!(zeros > 0, "expected at least one masked position, got mask={mask:?}");
            assert!(zeros < 50, "expected NOT everything masked (that's FullMask's job)");
        }
    }

    #[test]
    fn random_segments_handles_tiny_sequences_without_panicking() {
        let mut rng = StdRng::seed_from_u64(3);
        for t_lat in [0usize, 1, 2, 3] {
            for _ in 0..10 {
                let mask = generate_mask_of_type(t_lat, MaskType::RandomSegments, &mut rng);
                assert_eq!(mask.len(), t_lat);
            }
        }
    }

    #[test]
    fn causal_mask_is_a_kept_prefix_then_an_inpaint_suffix() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..30 {
            let mask = generate_mask_of_type(60, MaskType::CausalMask, &mut rng);
            // Once it drops to 0 it must never go back to 1 (contiguous masked suffix).
            let mut seen_zero = false;
            for &m in &mask {
                if m == 0.0 {
                    seen_zero = true;
                } else {
                    assert!(!seen_zero, "causal mask must be a kept-prefix then an inpaint-suffix: {mask:?}");
                }
            }
        }
    }

    #[test]
    fn causal_mask_prefix_length_can_span_the_full_range() {
        // Over many draws, both "all kept" (prefix==t_lat) and "all inpaint"
        // (prefix==0) must be reachable (randint_inclusive(0, t_lat) is
        // inclusive both ends).
        let mut rng = StdRng::seed_from_u64(5);
        let mut saw_all_kept = false;
        let mut saw_all_masked = false;
        for _ in 0..500 {
            let mask = generate_mask_of_type(10, MaskType::CausalMask, &mut rng);
            if mask.iter().all(|&m| m == 1.0) {
                saw_all_kept = true;
            }
            if mask.iter().all(|&m| m == 0.0) {
                saw_all_masked = true;
            }
        }
        assert!(saw_all_kept, "expected to see an all-kept draw (prefix==t_lat) over 500 tries");
        assert!(saw_all_masked, "expected to see an all-masked draw (prefix==0) over 500 tries");
    }

    #[test]
    fn choose_mask_type_distribution_matches_recipe_weights() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut counts = [0usize; 3];
        const N: usize = 20_000;
        for _ in 0..N {
            match choose_mask_type(&mut rng) {
                MaskType::RandomSegments => counts[0] += 1,
                MaskType::FullMask => counts[1] += 1,
                MaskType::CausalMask => counts[2] += 1,
            }
        }
        let fracs: Vec<f64> = counts.iter().map(|&c| c as f64 / N as f64).collect();
        for (got, expected) in fracs.iter().zip(MASK_TYPE_WEIGHTS.iter()) {
            assert!(
                (got - *expected as f64).abs() < 0.02,
                "distribution drifted too far from {MASK_TYPE_WEIGHTS:?}: got {fracs:?}"
            );
        }
    }

    #[test]
    fn build_inpaint_batch_shapes_and_channel_order() {
        // Real IO_CHANNELS (256) is required by build_inpaint_batch's own
        // debug_assert (it checks c+1 == LOCAL_ADD_COND_DIM), so this test
        // uses synthetic data at the real channel count rather than a small
        // fake C — cheap either way (B=2, T=4 -> 2048 floats).
        use pmetal_models::architectures::stable_audio3::IO_CHANNELS;
        let b = 2i32;
        let c = IO_CHANNELS;
        let t = 4i32;
        // x0[bi,ci,ti] = bi*1000 + ci*10 + ti, so every element is uniquely
        // identifiable in the output.
        let mut x0_data = vec![0f32; (b * c * t) as usize];
        for bi in 0..b {
            for ci in 0..c {
                for ti in 0..t {
                    let idx = ((bi * c + ci) * t + ti) as usize;
                    x0_data[idx] = (bi * 1000 + ci * 10 + ti) as f32;
                }
            }
        }
        let x0 = Array::from_slice(&x0_data, &[b, c, t]);
        let mut rng = StdRng::seed_from_u64(7);
        let batch = build_inpaint_batch(&x0, &mut rng);

        assert_eq!(batch.local_add_cond.shape(), [b, t, c + 1]);
        assert_eq!(batch.masks.len(), b as usize);
        for m in &batch.masks {
            assert_eq!(m.len(), t as usize);
        }

        batch.local_add_cond.eval();
        let local_host: &[f32] = batch.local_add_cond.as_slice::<f32>();
        let local_dim = (c + 1) as usize;
        for bi in 0..b as usize {
            for ti in 0..t as usize {
                let base = (bi * t as usize + ti) * local_dim;
                let expected_mask = batch.masks[bi][ti];
                assert_eq!(local_host[base], expected_mask, "channel 0 must be the mask value");
                // Spot-check a few channels (not all 256, for test speed).
                for &ci in &[0usize, 1, 127, 255] {
                    let expected_x0 = (bi as i32 * 1000 + ci as i32 * 10 + ti as i32) as f32;
                    let expected = expected_x0 * expected_mask;
                    let got = local_host[base + 1 + ci];
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "b={bi} t={ti} c={ci}: got {got}, expected {expected} (x0={expected_x0}, mask={expected_mask})"
                    );
                }
            }
        }
    }

    #[test]
    fn build_inpaint_batch_survives_a_non_float32_input_dtype() {
        // Regression test for a REAL crash: the first real-data run
        // (pmetal-phase6-run9, 2026-08-13) segfaulted immediately because
        // `Sa3Batch::latent` (this function's real `x0`) is loaded at a
        // non-Float32 dtype (fp16) and `as_slice::<f32>()` does NOT check
        // the array's actual dtype against the requested `T` — it just
        // reinterprets `size()` elements' worth of raw bytes at `T`'s width,
        // so calling it on an fp16 array with `T=f32` reads twice as many
        // bytes as were actually allocated and segfaults. Cast an f32 array
        // DOWN to Float16 here (losslessly, for small integers) to
        // reproduce the exact real-world input shape and prove the
        // `.as_dtype(Float32)` fix in `build_inpaint_batch` handles it.
        use pmetal_models::architectures::stable_audio3::IO_CHANNELS;
        let b = 1i32;
        let c = IO_CHANNELS;
        let t = 3i32;
        let mut x0_data = vec![0f32; (b * c * t) as usize];
        for ci in 0..c {
            for ti in 0..t {
                let idx = (ci * t + ti) as usize;
                x0_data[idx] = (ci % 8 + ti) as f32; // small integers: exact in fp16
            }
        }
        let x0_f32 = Array::from_slice(&x0_data, &[b, c, t]);
        let x0_f16 = x0_f32.as_dtype(pmetal_bridge::compat::Dtype::Float16.as_i32());

        let mut rng = StdRng::seed_from_u64(9);
        // Must not panic/segfault:
        let batch = build_inpaint_batch(&x0_f16, &mut rng);
        assert_eq!(batch.local_add_cond.shape(), [b, t, c + 1]);

        batch.local_add_cond.eval();
        let local_host: &[f32] = batch.local_add_cond.as_slice::<f32>();
        let local_dim = (c + 1) as usize;
        for ti in 0..t as usize {
            let base = ti * local_dim;
            let expected_mask = batch.masks[0][ti];
            assert_eq!(local_host[base], expected_mask);
            for &ci in &[0usize, 1, 127, 255] {
                let expected_x0 = (ci % 8 + ti) as f32;
                let expected = expected_x0 * expected_mask;
                let got = local_host[base + 1 + ci];
                assert!((got - expected).abs() < 1e-3, "ti={ti} ci={ci}: got {got}, expected {expected}");
            }
        }
    }

    #[test]
    fn masked_loss_with_all_kept_indicator_matches_unweighted_full_mean() {
        // When every position in every sample is "to-inpaint" (masks all
        // 0.0 -> indicator all 1.0, uniform count across the batch), the
        // masked per-sample-mean-then-batch-mean reduction MUST coincide
        // exactly with a plain flat mean over the whole [B,C,T] tensor —
        // this is the one case the two formulas provably agree, and a good
        // sabotage-catching cross-check against `rectified_flow_mse_loss`.
        let pred = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]);
        let target = Array::from_slice(&[0.0f32; 8], &[2, 2, 2]);
        let masks = vec![vec![0.0, 0.0], vec![0.0, 0.0]]; // all to-inpaint
        let masked = rectified_flow_mse_loss_masked(&pred, &target, &masks);
        let unweighted = super::super::loss::rectified_flow_mse_loss(&pred, &target);
        masked.eval();
        unweighted.eval();
        assert!(
            (masked.item_f32() - unweighted.item_f32()).abs() < 1e-4,
            "masked={} unweighted={}",
            masked.item_f32(),
            unweighted.item_f32()
        );
    }

    #[test]
    fn masked_loss_ignores_kept_positions_entirely() {
        // pred/target disagree WILDLY at kept (mask=1.0) positions but agree
        // exactly at to-inpaint (mask=0.0) positions -> loss must be ~0,
        // proving kept positions are truly excluded from the loss, not just
        // down-weighted.
        let pred = Array::from_slice(&[100.0f32, 3.0, -50.0, 3.0], &[1, 1, 4]);
        let target = Array::from_slice(&[0.0f32, 3.0, 0.0, 3.0], &[1, 1, 4]);
        let masks = vec![vec![1.0, 0.0, 1.0, 0.0]]; // positions 1,3 are to-inpaint (agree exactly)
        let loss = rectified_flow_mse_loss_masked(&pred, &target, &masks);
        loss.eval();
        assert!(loss.item_f32().abs() < 1e-4, "expected ~0 loss, got {}", loss.item_f32());
    }

    #[test]
    fn masked_loss_weights_samples_equally_regardless_of_valid_count() {
        // Sample 0: ALL 4 positions to-inpaint, each with squared-error 4.0
        //   -> per_sample_loss[0] = 4.0
        // Sample 1: only 1 position to-inpaint, squared-error 100.0 there
        //   -> per_sample_loss[1] = 100.0
        // A flat pooled mean would be dominated by sample 1's single huge
        // term; the correct per-sample-mean-then-batch-mean gives
        // (4.0 + 100.0) / 2 = 52.0 regardless of how many positions each
        // sample contributed.
        let pred = Array::from_slice(
            &[2.0f32, 2.0, 2.0, 2.0, /* sample 1 */ 0.0, 0.0, 0.0, 10.0],
            &[2, 1, 4],
        );
        let target = Array::from_slice(&[0.0f32; 8], &[2, 1, 4]);
        let masks = vec![vec![0.0, 0.0, 0.0, 0.0], vec![1.0, 1.0, 1.0, 0.0]];
        let loss = rectified_flow_mse_loss_masked(&pred, &target, &masks);
        loss.eval();
        assert!((loss.item_f32() - 52.0).abs() < 1e-2, "got {}", loss.item_f32());
    }

    #[test]
    fn masked_loss_is_differentiable_through_pred() {
        // Sanity: gradient w.r.t. a leaf-like use of pred must be non-zero
        // and finite for a case with real (non-agreeing) to-inpaint
        // positions — proves the mask multiply doesn't sever the graph.
        // (Approximated via finite differences since pred here isn't itself
        // model output — the real differentiability guarantee comes from
        // using only Array ops with no host round-trip on pred/target, see
        // the function's own doc comment; this test is a numeric sanity
        // check on top of that structural guarantee.)
        let masks = vec![vec![0.0, 1.0]];
        let target = Array::from_slice(&[0.0f32, 0.0], &[1, 1, 2]);
        let eps = 1e-3f32;
        let pred_a = Array::from_slice(&[1.0f32, 5.0], &[1, 1, 2]);
        let pred_b = Array::from_slice(&[1.0f32 + eps, 5.0], &[1, 1, 2]);
        let loss_a = rectified_flow_mse_loss_masked(&pred_a, &target, &masks);
        let loss_b = rectified_flow_mse_loss_masked(&pred_b, &target, &masks);
        loss_a.eval();
        loss_b.eval();
        let finite_diff = (loss_b.item_f32() - loss_a.item_f32()) / eps;
        // d/dp (p^2) at p=1.0 is 2.0 (only position 0 is to-inpaint, C=1 -> no averaging)
        assert!((finite_diff - 2.0).abs() < 0.1, "finite-diff gradient sanity failed: {finite_diff}");
    }
}
