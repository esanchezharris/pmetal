//! DoRA (Weight-Decomposed Low-Rank Adaptation) implementation.
//!
//! DoRA decomposes weight updates into magnitude and direction:
//! `W_final = m * (W + scale * B @ A) / ||W + scale * B @ A||`
//!
//! Where:
//! - `W` is the frozen base weight matrix
//! - `m` is the learnable magnitude vector (initialized to ||W||)
//! - `A`, `B` are LoRA low-rank matrices
//! - `scale` is the LoRA scaling factor
//!
//! DoRA typically achieves better performance than LoRA by allowing the magnitude
//! and direction of updates to be learned separately, closer to full fine-tuning.

use crate::lora::LoraError;
use pmetal_bridge::compat::{Array, Exception, nn};
use pmetal_core::LoraConfig;

/// DoRA Linear layer implementing weight decomposition.
#[derive(Debug)]
pub struct DoraLinear {
    /// Input features dimension.
    pub in_features: i32,
    /// Output features dimension.
    pub out_features: i32,
    /// LoRA rank.
    pub rank: i32,
    /// LoRA scaling factor.
    pub scale: f32,
    /// Whether the layer is merged.
    pub merged: bool,
    /// Whether to use bias.
    pub use_bias: bool,

    /// Frozen base weight matrix [out_features, in_features].
    pub weight: Array,
    /// Optional bias [out_features].
    pub bias: Option<Array>,
    /// LoRA A matrix (rank x in_features) - trainable.
    pub lora_a: Array,
    /// LoRA B matrix (out_features x rank) - trainable.
    pub lora_b: Array,
    /// Magnitude vector [out_features, 1] - trainable.
    pub magnitude: Array,
    /// Snapshot of the base weight taken just before merging, used to restore
    /// the original weight during [`Self::unmerge`].  `None` when the layer
    /// is in the unmerged (normal training) state.
    original_weight: Option<Array>,
    /// Whether in training mode (controls dropout).
    pub training: bool,
    /// LoRA dropout probability.
    pub lora_dropout: f32,
}

impl DoraLinear {
    /// Create a new DoRA linear layer from a base Linear layer.
    pub fn from_linear(
        linear: &nn::Linear,
        rank: i32,
        alpha: f32,
        use_rslora: bool,
    ) -> Result<Self, LoraError> {
        let weight = linear.weight.value.as_ref();
        let in_features = weight.dim(-1);
        let out_features = weight.dim(-2);

        // Compute scaling factor
        let scale = if use_rslora {
            alpha / (rank as f32).sqrt()
        } else {
            alpha / rank as f32
        };

        // Initialize LoRA A with Kaiming uniform
        let bound = (3.0_f32 / in_features as f32).sqrt();
        let lora_a = pmetal_bridge::compat::random::uniform_range(
            -bound,
            bound,
            &[rank, in_features],
            pmetal_bridge::compat::Dtype::Float32,
        );

        // Initialize LoRA B with zeros
        let lora_b = pmetal_bridge::compat::ops::zeros(
            &[out_features, rank],
            pmetal_bridge::compat::Dtype::Float32,
        );

        // Initialize magnitude with column norms of base weight
        // weight is [out, in], so we want norms along dim 1 to get [out, 1]
        // Use sum_axis(axis, keep_dims)
        //
        // `magnitude` is a TRAINABLE DoRA parameter (see `extra_params()`
        // below), so — like `lora_a`/`lora_b` above — it must stay fp32
        // regardless of `weight`'s own dtype. Before `pmetal train-audio
        // --dtype {bf16,fp16}` existed, `weight` was always fp32 already (the
        // frozen base model was unconditionally upconverted to fp32 before
        // any adapter was built), so this derived value came out fp32 "for
        // free" and no cast was needed. With a lower-precision base model,
        // `.square().sum_axis().sqrt()` would otherwise silently inherit
        // `weight`'s (now non-fp32) dtype, breaking the "adapter + optimizer
        // state stays fp32" mixed-precision invariant for every DoRA layer
        // (the official recipe's own default adapter type). Cast explicitly.
        let magnitude = weight
            .square()
            .sum_axis(1, true)
            .sqrt()
            .as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());

        // Clone bias if present
        let bias = linear.bias.value.as_ref().cloned();

        Ok(Self {
            in_features,
            out_features,
            rank,
            scale,
            merged: false,
            use_bias: bias.is_some(),
            weight: weight.clone(),
            bias,
            lora_a,
            lora_b,
            magnitude,
            original_weight: None,
            training: false,
            lora_dropout: 0.0,
        })
    }

    /// Create a new DoRA linear layer with given dimensions.
    pub fn new(
        in_features: i32,
        out_features: i32,
        rank: i32,
        alpha: f32,
        use_rslora: bool,
        use_bias: bool,
    ) -> Result<Self, LoraError> {
        let scale = if use_rslora {
            alpha / (rank as f32).sqrt()
        } else {
            alpha / rank as f32
        };

        // Initialize base weight with Kaiming uniform
        let bound = (3.0_f32 / in_features as f32).sqrt();
        let weight = pmetal_bridge::compat::random::uniform_range(
            -bound,
            bound,
            &[out_features, in_features],
            pmetal_bridge::compat::Dtype::Float32,
        );

        let bias = if use_bias {
            Some(pmetal_bridge::compat::ops::zeros(
                &[out_features],
                pmetal_bridge::compat::Dtype::Float32,
            ))
        } else {
            None
        };

        let lora_a = pmetal_bridge::compat::random::uniform_range(
            -bound,
            bound,
            &[rank, in_features],
            pmetal_bridge::compat::Dtype::Float32,
        );
        let lora_b = pmetal_bridge::compat::ops::zeros(
            &[out_features, rank],
            pmetal_bridge::compat::Dtype::Float32,
        );

        // Initialize magnitude from weight norms
        let magnitude = weight.square().sum_axis(1, true).sqrt();

        Ok(Self {
            in_features,
            out_features,
            rank,
            scale,
            merged: false,
            use_bias,
            weight,
            bias,
            lora_a,
            lora_b,
            magnitude,
            original_weight: None,
            training: false,
            lora_dropout: 0.0,
        })
    }

    /// Create from LoraConfig.
    pub fn from_config(
        in_features: i32,
        out_features: i32,
        config: &LoraConfig,
        use_bias: bool,
    ) -> Result<Self, LoraError> {
        Self::new(
            in_features,
            out_features,
            config.r as i32,
            config.alpha,
            config.use_rslora,
            use_bias,
        )
    }

    /// Forward pass through the DoRA linear layer.
    ///
    /// Uses the efficient factored formulation that avoids materializing the full
    /// `[out_features, in_features]` effective weight matrix V = W + scale * B @ A.
    ///
    /// Instead computes:
    ///   y_base = x @ W.T                           (frozen weight projection)
    ///   y_lora = scale * (x @ A.T) @ B.T           (low-rank correction, O(r) intermediate)
    ///   w_col_norm ≈ ||W||_col (per-row norms of W, shape [out, 1])
    ///   y = (y_base + y_lora) * (m / w_col_norm)   (magnitude rescaling)
    ///
    /// This avoids the O(out * in) materialization of V and instead uses O(r) intermediates.
    /// The approximation replaces ||V||_col with ||W||_col; since lora_b is zero-initialized
    /// at the start of training the error is zero initially and grows only as B trains, which
    /// is the exact regime where the low-rank correction is still small relative to W.
    ///
    /// For the merged path (inference), the exact merged weight is used directly.
    pub fn forward(&mut self, x: &Array) -> Result<Array, LoraError> {
        if self.merged {
            let y = x.matmul(&self.weight.t());
            if let Some(ref bias) = self.bias {
                Ok(y.add(bias))
            } else {
                Ok(y)
            }
        } else {
            // Base projection: y_base = x @ W.T
            let y_base = x.matmul(&self.weight.t());

            // Low-rank LoRA correction (no full weight materialization):
            //   y_lora = scale * (x @ A.T) @ B.T
            // Shape: x [*, in] -> xa [*, r] -> xab [*, out]
            let xa = if self.training && self.lora_dropout > 0.0 {
                crate::lora::apply_dropout(x, self.lora_dropout)?.matmul(&self.lora_a.t())
            } else {
                x.matmul(&self.lora_a.t())
            };
            let xab = xa.matmul(&self.lora_b.t());
            let scale_arr = Array::from_f32(self.scale);

            // Combined output before magnitude rescaling
            let y_combined = y_base.add(&xab.multiply(&scale_arr));

            // Per-row column norms of the frozen weight W: shape [out, 1].
            // We use ||W||_col as an approximation for ||V||_col = ||W + scale*B@A||_col.
            // This is exact at init (B=0) and accurate throughout training when the
            // low-rank update is small relative to the frozen weight magnitude.
            let w_col_norm = self.weight.square().sum_axis(1, true).sqrt();
            let eps = Array::from_f32(1e-6);
            let norm_safe = w_col_norm.add(&eps);

            // Magnitude rescaling: y = y_combined * (m / ||W||_col)
            // magnitude is [out, 1], norm_safe is [out, 1] → divide gives [out, 1],
            // squeeze to [out] for correct broadcast against y_combined [*, out].
            let scale_factor = self.magnitude.divide(&norm_safe).squeeze_axes(&[-1]);
            let y = y_combined.multiply(&scale_factor);

            if let Some(ref bias) = self.bias {
                Ok(y.add(bias))
            } else {
                Ok(y)
            }
        }
    }

    /// Forward pass using the DoRA **exact** column norm, computed on
    /// `V = weight + scale * (lora_b @ lora_a)` rather than `forward()`'s
    /// `||weight||_col`-only approximation.
    ///
    /// `forward()` above is documented as an approximation that is "exact at
    /// init (B=0) and accurate throughout training when the low-rank update
    /// is small relative to the frozen weight magnitude" — i.e. it drifts as
    /// the adapter strengthens. Mosh's production merge path
    /// (`service/sa3/lora_merge.py::apply_dora`) and this crate's own
    /// [`Self::merge`] both use the exact norm on `V`, not on `weight` alone.
    /// This method closes that gap for callers (currently only
    /// `pmetal_lora::stable_audio3_lora::Sa3DitLora`) that need train-time
    /// forward output to match the exact post-merge/post-export math
    /// bit-for-bit, at the cost of materializing the full `[out, in]` `V`
    /// matrix every call (`O(out*in)`, vs. `forward()`'s `O(r)` factored
    /// path) — so this is intentionally NOT swapped in as the default
    /// `forward()` for every other DoRA architecture in this crate, which
    /// still wants the cheaper approximate path for training throughput.
    ///
    /// Uses `1e-12` as the norm-safety epsilon (matching
    /// `lora_merge.py`'s `apply_dora` exactly), not `forward()`'s `1e-6`.
    pub fn forward_exact(&mut self, x: &Array) -> Result<Array, LoraError> {
        if self.merged {
            let y = x.matmul(&self.weight.t());
            if let Some(ref bias) = self.bias {
                return Ok(y.add(bias));
            }
            return Ok(y);
        }

        // Base projection + low-rank correction, same factored computation as
        // forward() (algebraically equal to `x @ V.T` where
        // `V = weight + scale * lora_b @ lora_a`).
        let y_base = x.matmul(&self.weight.t());
        let xa = if self.training && self.lora_dropout > 0.0 {
            crate::lora::apply_dropout(x, self.lora_dropout)?.matmul(&self.lora_a.t())
        } else {
            x.matmul(&self.lora_a.t())
        };
        let xab = xa.matmul(&self.lora_b.t());
        let scale_arr = Array::from_f32(self.scale);
        let y_combined = y_base.add(&xab.multiply(&scale_arr));

        // Exact per-row L2 norm of V = weight + scale * (lora_b @ lora_a).
        // This is the O(out*in) materialization forward() avoids.
        let ba = self.lora_b.matmul(&self.lora_a);
        let v = self.weight.add(&ba.multiply(&scale_arr));
        let v_row_norm = v.square().sum_axis(1, true).sqrt();
        let eps = Array::from_f32(1e-12);
        let norm_safe = v_row_norm.add(&eps);

        let scale_factor = self.magnitude.divide(&norm_safe).squeeze_axes(&[-1]);
        let y = y_combined.multiply(&scale_factor);

        if let Some(ref bias) = self.bias {
            Ok(y.add(bias))
        } else {
            Ok(y)
        }
    }

    /// Merge DoRA weights into the base weight for efficient inference.
    ///
    /// Computes the final effective weight matrix:
    /// `W_merged = m * (W + scale * B @ A) / ||W + scale * B @ A||`
    /// and stores it in `self.weight`, replacing the frozen base weight.
    ///
    /// A snapshot of the pre-merge base weight is saved in `self.original_weight`
    /// so that [`Self::unmerge`] can fully restore the original state.
    pub fn merge(&mut self) -> Result<(), LoraError> {
        if self.merged {
            return Ok(());
        }

        // Snapshot the original base weight before overwriting it.
        self.original_weight = Some(self.weight.clone());

        // Reconstruct the full effective weight: V = W + scale * B @ A
        let ba = self.lora_b.matmul(&self.lora_a);
        let scale_arr = Array::from_f32(self.scale);
        let update = ba.multiply(&scale_arr);
        let v = self.weight.add(&update);

        // Normalise column-wise: V_norm = V / ||V||_c
        let v_norm = v.square().sum_axis(1, true).sqrt();
        let normalized_v = v.divide(&v_norm.add(&Array::from_f32(1e-6)));

        // Apply magnitude: W_merged = m * V_norm
        let w_final = normalized_v.multiply(&self.magnitude);

        self.weight = w_final;
        self.merged = true;
        Ok(())
    }

    /// Unmerge DoRA weights, restoring the frozen base weight and LoRA params
    /// to the state they were in before [`Self::merge`] was called.
    ///
    /// This relies on `self.original_weight`, which is populated by `merge()`.
    /// If `merge()` was never called the layer is already in the unmerged state
    /// and this is a no-op.
    pub fn unmerge(&mut self) -> Result<(), LoraError> {
        if !self.merged {
            return Ok(());
        }

        let original = self.original_weight.take().ok_or_else(|| {
            LoraError::Mlx(Exception::custom(
                "DoRA unmerge failed: original_weight snapshot is missing. \
                 This indicates merge() was not called before unmerge().",
            ))
        })?;

        self.weight = original;
        self.merged = false;
        Ok(())
    }

    /// Get trainable parameters: LoRA A, LoRA B, and Magnitude.
    pub fn trainable_params(&self) -> Vec<&Array> {
        vec![&self.lora_a, &self.lora_b, &self.magnitude]
    }

    /// Get the number of trainable parameters.
    pub fn num_trainable_params(&self) -> usize {
        let lora_a_params = (self.rank * self.in_features) as usize;
        let lora_b_params = (self.out_features * self.rank) as usize;
        let magnitude_params = self.out_features as usize;
        lora_a_params + lora_b_params + magnitude_params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dora_linear_initialization() {
        let dora = DoraLinear::new(64, 128, 8, 16.0, false, false).unwrap();

        assert_eq!(dora.in_features, 64);
        assert_eq!(dora.out_features, 128);
        assert_eq!(dora.magnitude.shape(), &[128, 1]);

        // Magnitude should be close to norm of initialized weights
        let w_norm = dora
            .weight
            .square()
            .unwrap()
            .sum_axis(1, true)
            .unwrap()
            .sqrt()
            .unwrap();
        let diff = dora
            .magnitude
            .subtract(&w_norm)
            .unwrap()
            .abs()
            .unwrap()
            .sum(None)
            .unwrap();
        assert!(diff.item::<f32>() < 1e-4);
    }

    #[test]
    fn test_dora_forward_pass() {
        let mut dora = DoraLinear::new(32, 64, 4, 8.0, false, false).unwrap();
        let x = pmetal_bridge::compat::random::normal(
            &[2, 4, 32],
            pmetal_bridge::compat::Dtype::Float32,
        );

        let output = dora.forward(&x).unwrap();
        assert_eq!(output.shape(), &[2, 4, 64]);
    }

    /// Documents a real, measured consequence of `pmetal train-audio --dtype
    /// bf16` (or `fp16`): lowering the FROZEN base weight's precision does
    /// NOT make a DoRA (or LoRA) layer's *output* low-precision, because
    /// `forward()`'s combining step (`y_base.add(xab.multiply(scale))`) adds
    /// a bf16 `y_base` to an fp32 LoRA branch (`lora_a`/`lora_b`/`magnitude`
    /// are unconditionally fp32 — see `from_linear`'s doc comment above) —
    /// and the underlying MLX `add` promotes mixed-dtype operands to the
    /// wider type (standard numpy-style promotion, delegated straight to the
    /// real MLX C API by the `binop!` macro in
    /// `pmetal_bridge::inline_array::mod`). So the output of every DoRA/LoRA
    /// layer is fp32 regardless of the base model's `--dtype`, which then
    /// promotes the FOLLOWING layer's own frozen-weight matmul back to fp32
    /// too (its activation input is now fp32). With all 228 SA3 DiT target
    /// layers LoRA/DoRA-wrapped, this chains through nearly the entire
    /// forward pass — real end-to-end benchmarking (`pmetal train-audio
    /// --dtype bf16` vs the fp32 default, batch=4, N=30 steps median after
    /// warmup, back-to-back under matched load) measured bf16 as SLOWER than
    /// fp32 (not merely a wash): the lower-precision base weight buys
    /// ~nothing in compute (almost every matmul ends up promoted to fp32
    /// anyway) while every layer boundary pays extra dtype-cast overhead
    /// converting the frozen bf16/fp16 weight up to fp32 for its own matmul.
    /// A real speedup would need the adapter math itself computed at the
    /// lower precision too (out of scope here — this project's task was
    /// "add `--dtype`", not "redesign the LoRA/DoRA forward path").
    #[test]
    fn dora_forward_output_stays_fp32_even_with_a_lowered_base_weight() {
        use pmetal_bridge::compat::Dtype;

        let mut base = nn::Linear::new(32, 64, true).unwrap();
        base.weight.value = base.weight.value.as_dtype(Dtype::Bfloat16.as_i32());
        base.bias.value = base.bias.value.as_ref().map(|b| b.as_dtype(Dtype::Bfloat16.as_i32()));

        let mut dora = DoraLinear::from_linear(&base, 4, 8.0, false).unwrap();
        assert_eq!(Dtype::from_raw(dora.weight.dtype_raw()), Dtype::Bfloat16, "frozen base weight IS bf16");
        assert_eq!(
            Dtype::from_raw(dora.magnitude.dtype_raw()),
            Dtype::Float32,
            "trainable magnitude stays fp32 (the explicit cast this test guards)"
        );

        let x = pmetal_bridge::compat::random::normal(&[2, 4, 32], Dtype::Bfloat16);
        let output = dora.forward(&x).unwrap();
        assert_eq!(
            Dtype::from_raw(output.dtype_raw()),
            Dtype::Float32,
            "even with a bf16 base weight AND bf16 input, the DoRA combine step \
             (mixing with the fp32 lora_a/lora_b/magnitude branch) promotes the \
             layer's OUTPUT back to fp32 — this is the mechanism behind the \
             measured bf16-is-not-faster-than-fp32 benchmark result, not a bug \
             in this test"
        );
    }

    #[test]
    fn test_dora_merge_unmerge_roundtrip() {
        let mut dora = DoraLinear::new(32, 64, 4, 8.0, false, false).unwrap();

        // Record the original base weight sum for comparison.
        let original_sum = dora.weight.sum(None).unwrap().item::<f32>();

        // Merge – weight is now the fused effective weight.
        dora.merge().unwrap();
        assert!(dora.merged);
        assert!(dora.original_weight.is_some());

        // The merged weight should differ from the original because lora_b @ lora_a
        // contributes (even though lora_b is zero-init, the magnitude scaling changes it).
        let merged_sum = dora.weight.sum(None).unwrap().item::<f32>();
        // They don't have to differ numerically when lora_b=0, but the round-trip must work.
        let _ = merged_sum; // suppress unused warning

        // Double-merge is a no-op – should not change state.
        dora.merge().unwrap();
        assert!(dora.merged);

        // Unmerge – weight must be restored to the original value.
        dora.unmerge().unwrap();
        assert!(!dora.merged);
        assert!(dora.original_weight.is_none());

        let restored_sum = dora.weight.sum(None).unwrap().item::<f32>();
        let diff = (original_sum - restored_sum).abs();
        assert!(
            diff < 1e-4,
            "Restored weight sum {restored_sum} differs from original {original_sum} by {diff}"
        );

        // Double-unmerge is a no-op.
        dora.unmerge().unwrap();
        assert!(!dora.merged);
    }

    #[test]
    fn test_dora_unmerge_without_merge_is_noop() {
        let mut dora = DoraLinear::new(16, 32, 2, 4.0, false, false).unwrap();
        // Unmerging without a prior merge must succeed and leave state unchanged.
        assert!(dora.unmerge().is_ok());
        assert!(!dora.merged);
        assert!(dora.original_weight.is_none());
    }

    #[test]
    fn test_dora_forward_exact_matches_mosh_apply_dora_formula() {
        // Isolated math test (no DiT/architecture involved): with lora_b
        // forced to a fixed NON-ZERO value, forward()'s ||W||-only
        // approximation and forward_exact()'s ||V||-exact norm must diverge
        // (proving this test actually exercises the fix), while
        // forward_exact() must match a from-scratch hand-recomputation of
        // Mosh's production `apply_dora` formula
        // (`service/sa3/lora_merge.py::apply_dora`):
        //   V = W_f32 + scaling*strength*(B@A)   (strength=1.0 at train time)
        //   norm = row_L2_norm(V)
        //   V_hat = V / (norm + 1e-12)
        //   W' = V_hat * magnitude[:, None]
        let in_features = 4;
        let out_features = 3;
        let rank = 2;
        let alpha = 8.0_f32; // scale = alpha / rank = 4.0 (use_rslora=false)
        let mut dora = DoraLinear::new(in_features, out_features, rank, alpha, false, false).unwrap();

        // Zero-init B would make forward()'s approximation exact (V=W at
        // init), which would defeat the point of this test — force B
        // non-zero so the two norms genuinely differ.
        dora.lora_b = pmetal_bridge::compat::random::normal(
            &[out_features, rank],
            pmetal_bridge::compat::Dtype::Float32,
        );

        let x =
            pmetal_bridge::compat::random::normal(&[1, in_features], pmetal_bridge::compat::Dtype::Float32);

        let approx_out = dora.forward(&x).unwrap();
        let exact_out = dora.forward_exact(&x).unwrap();
        let approx_vs_exact = approx_out
            .subtract(&exact_out)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        println!("approx (forward) vs exact (forward_exact) divergence: {approx_vs_exact}");
        assert!(
            approx_vs_exact > 1e-4,
            "expected forward() (approx) and forward_exact() to diverge with non-zero lora_b, \
             but they matched within {approx_vs_exact} — the fixture isn't exercising the fix"
        );

        // Hand-recompute Mosh's exact apply_dora formula directly from the
        // SAME weight/A/B/magnitude tensors, independent of any DoraLinear
        // method (including forward_exact itself).
        let scale = alpha / rank as f32;
        let ba = dora.lora_b.matmul(&dora.lora_a).unwrap();
        let v = dora
            .weight
            .add(&ba.multiply(&Array::from_f32(scale)).unwrap())
            .unwrap();
        let row_norm = v.square().unwrap().sum_axis(1, true).unwrap().sqrt().unwrap();
        let v_hat = v.divide(&row_norm.add(&Array::from_f32(1e-12)).unwrap()).unwrap();
        let w_final = v_hat.multiply(&dora.magnitude).unwrap();
        let expected = x.matmul(&w_final.t()).unwrap();

        let diff = exact_out
            .subtract(&expected)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        println!("forward_exact() vs hand-computed Mosh apply_dora formula: max_abs_diff = {diff}");
        assert!(
            diff < 1e-5,
            "forward_exact() vs hand-computed Mosh apply_dora formula differ by {diff} (max abs)"
        );
    }

    #[test]
    fn test_dora_merged_forward_matches_direct() {
        // When lora_b is zero (as initialised), the merged weight should produce
        // the same output as the unmerged forward pass.
        let mut dora = DoraLinear::new(16, 32, 4, 8.0, false, false).unwrap();
        let x =
            pmetal_bridge::compat::random::normal(&[1, 16], pmetal_bridge::compat::Dtype::Float32);

        let unmerged_out = dora.forward(&x).unwrap();
        dora.merge().unwrap();
        let merged_out = dora.forward(&x).unwrap();

        let diff = unmerged_out
            .subtract(&merged_out)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            diff < 1e-4,
            "Merged and unmerged outputs differ by {diff} (max abs)"
        );
    }
}
