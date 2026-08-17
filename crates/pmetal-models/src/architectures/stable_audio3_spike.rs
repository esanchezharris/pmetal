//! Phase 0 feasibility spike — Stable Audio 3 (SA3) medium DiT differential
//! attention.
//!
//! **THROWAWAY / SPIKE CODE.** Not wired into [`crate::dispatcher::DynamicModel`]
//! or [`crate::CausalLMModel`] — this is a standalone module whose only job is
//! to prove (or disprove) that pmetal's MLX bridge can:
//!
//!   1. Autodiff through "differential attention" (two fused SDPA calls,
//!      subtracted) for both self-attention and cross-attention variants.
//!   2. Load real SA3-medium DiT weights with exact numerical fidelity.
//!   3. Reproduce the Python MLX reference's forward pass within fp16
//!      tolerance, including partial-head RoPE (32 of 64 head dims).
//!
//! Ported from the Python reference at
//! `~/AI/stable-audio-3/optimized/mlx/models/defs/dit_mlx_medium.py`
//! (`DifferentialSelfAttention` / `DifferentialCrossAttention`), which is the
//! ground truth for every dimension, split order, and op sequence below —
//! see that file's comments for the exact math this mirrors.
//!
//! Structured like `pmetal-lora`'s `Qwen3LoraAttention`
//! (`crates/pmetal-lora/src/qwen3_lora.rs`): plain structs of `nn::Linear` /
//! `nn::RmsNorm` fields, `impl_module_params!` for the `ModuleParameters`
//! boilerplate, and a `forward()` built from `pmetal_bridge::compat` ops so
//! it "just works" with `nn::value_and_grad`. Unlike Qwen3's attention this
//! does *not* use `pmetal_mlx::kernels::fused_attention::fused_sdpa` (which
//! adds Metal-FlashAttention backend selection/benchmarking tuned for causal
//! LLM decoding) — it calls the raw `Array::sdpa` bridge method directly,
//! which is a 1:1 wrapper over `mlx::core::fast::scaled_dot_product_attention`
//! (see `crates/pmetal-bridge/cpp/bridge.cpp:mlx_inline_sdpa`), matching
//! `mx.fast.scaled_dot_product_attention` in the Python reference exactly.
//!
//! Real-weight / numerical-parity tests are gated behind the
//! `SA3_SPIKE_FIXTURES` env var (falls back to
//! `~/.cache/pmetal-sa3-spike/spike_fixtures.safetensors` if unset), mirroring
//! the `PMETAL_GEMMA4_REFERENCE`-gated pattern in
//! `crates/pmetal-models/tests/gemma4_parity.rs`. Generate the fixture with
//! `scripts/sa3_spike/gen_spike_fixtures.py` (run under the
//! `~/AI/stable-audio-3/optimized/mlx/.venv` interpreter, cwd set to that
//! `mlx/` directory so `models.defs.dit_mlx_medium` imports).

use std::collections::HashMap;

use pmetal_bridge::compat::{Array, Dtype, Exception, nn, ops};
use pmetal_bridge::impl_module_params;

// ---- SA3-medium DiT config dims (from dit_mlx_medium.py) ----

pub const EMBED_DIM: i32 = 1536;
pub const NUM_HEADS: i32 = 24;
pub const HEAD_DIM: i32 = 64;
pub const ROPE_DIMS: i32 = 32;
pub const ROPE_BASE: f32 = 10000.0;
/// `QK_NORM_EPS` in the Python reference (NOT the block-level `NORM_EPS`).
pub const QK_NORM_EPS: f32 = 1e-6;

/// `x: [B, T, E] -> [B, H, T, D]`, matching the Python reference's
/// `to_heads`/`to_q_heads`/`to_c_heads` closures exactly (reshape then
/// transpose, never the reverse order).
fn to_heads(x: &Array, batch: i32, seq: i32) -> Array {
    x.reshape(&[batch, seq, NUM_HEADS, HEAD_DIM])
        .transpose_axes(&[0, 2, 1, 3])
}

/// `[B, H, T, D] -> [B, T, E]`, the inverse of [`to_heads`].
fn from_heads(x: &Array, batch: i32, seq: i32) -> Array {
    x.transpose_axes(&[0, 2, 1, 3]).reshape(&[batch, seq, EMBED_DIM])
}

// ── DifferentialSelfAttention ──────────────────────────────────────────────

/// Self-attention: fused 5-way QKV split (`q, k, v, q_diff, k_diff`),
/// per-head RMS q/k-norm, partial-head RoPE, two fused SDPA calls subtracted.
///
/// Mirrors `dit_mlx_medium.py::DifferentialSelfAttention` field-for-field:
/// `to_qkv: EMBED_DIM -> 5*EMBED_DIM` (no bias), `to_out: EMBED_DIM ->
/// EMBED_DIM` (no bias), `q_norm`/`k_norm: RmsNorm(HEAD_DIM, eps=1e-6)`.
#[derive(Debug)]
pub struct DifferentialSelfAttentionSpike {
    pub to_qkv: nn::Linear,
    pub to_out: nn::Linear,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub scale: f32,
}

impl_module_params!(DifferentialSelfAttentionSpike; to_qkv, to_out, q_norm, k_norm);

impl DifferentialSelfAttentionSpike {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            to_qkv: nn::LinearBuilder::new(EMBED_DIM, 5 * EMBED_DIM)
                .bias(false)
                .build()?,
            to_out: nn::LinearBuilder::new(EMBED_DIM, EMBED_DIM)
                .bias(false)
                .build()?,
            q_norm: nn::RmsNormBuilder::new(HEAD_DIM).eps(QK_NORM_EPS).build()?,
            k_norm: nn::RmsNormBuilder::new(HEAD_DIM).eps(QK_NORM_EPS).build()?,
            scale: (HEAD_DIM as f32).powf(-0.5),
        })
    }

    /// `x: [B, T, EMBED_DIM] -> [B, T, EMBED_DIM]`.
    pub fn forward(&self, x: &Array) -> Array {
        let shape = x.shape();
        let (b, t) = (shape[0], shape[1]);

        // to_qkv(x).chunk(5) -> q, k, v, q_diff, k_diff  (exact reference order)
        let qkv = self.to_qkv.forward(x); // [B, T, 5E]
        let parts = ops::split(&qkv, 5, -1);

        let q = to_heads(&parts[0], b, t);
        let k = to_heads(&parts[1], b, t);
        let v = to_heads(&parts[2], b, t);
        let q_diff = to_heads(&parts[3], b, t);
        let k_diff = to_heads(&parts[4], b, t);

        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);
        let q_diff = self.q_norm.forward(&q_diff);
        let k_diff = self.k_norm.forward(&k_diff);

        // Partial-head RoPE: dims=ROPE_DIMS(32) of HEAD_DIM(64), non-traditional
        // (half-half pairing). `Array::rope` is a direct 1:1 wrapper over
        // `mlx::core::fast::rope` — same signature as `mx.fast.rope`, so the
        // `dims < head_dim` partial-rotation mode needs NO workaround.
        let q = q.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let k = k.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let q_diff = q_diff.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let k_diff = k_diff.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);

        // Two fused SDPA calls (bidirectional, no mask), subtracted.
        let out_main = q.sdpa(&k, &v, self.scale, "");
        let out_diff = q_diff.sdpa(&k_diff, &v, self.scale, "");
        let out = out_main.subtract(&out_diff);

        let out = from_heads(&out, b, t);
        self.to_out.forward(&out)
    }

    /// Load real weights from a flat `{"to_qkv.weight": ..., ...}` map
    /// (already upconverted to fp32 by the caller if desired).
    pub fn load_from_map(&mut self, map: &HashMap<String, Array>, prefix: &str) {
        let get = |name: &str| -> Array {
            map.get(&format!("{prefix}{name}"))
                .unwrap_or_else(|| panic!("missing key {prefix}{name}"))
                .clone()
        };
        self.to_qkv.weight.value = get("to_qkv.weight");
        self.to_out.weight.value = get("to_out.weight");
        self.q_norm.weight.value = get("q_norm.weight");
        self.k_norm.weight.value = get("k_norm.weight");
    }
}

// ── DifferentialCrossAttention ─────────────────────────────────────────────

/// Cross-attention: separate `to_q` (2x: q, q_diff) / `to_kv` (3x: k, k_diff,
/// v) projections, per-head RMS q/k-norm, **no RoPE**, two fused SDPA calls
/// subtracted. Query (`x`) and context (`context`) may have different
/// sequence lengths, and no causal mask is applied — the untested
/// (relative to Qwen3's causal-LM SDPA usage) combination this spike exists
/// to check.
///
/// Mirrors `dit_mlx_medium.py::DifferentialCrossAttention` field-for-field:
/// `to_q: EMBED_DIM -> 2*EMBED_DIM`, `to_kv: EMBED_DIM -> 3*EMBED_DIM`,
/// `to_out: EMBED_DIM -> EMBED_DIM` (all no bias).
#[derive(Debug)]
pub struct DifferentialCrossAttentionSpike {
    pub to_q: nn::Linear,
    pub to_kv: nn::Linear,
    pub to_out: nn::Linear,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub scale: f32,
}

impl_module_params!(DifferentialCrossAttentionSpike; to_q, to_kv, to_out, q_norm, k_norm);

impl DifferentialCrossAttentionSpike {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            to_q: nn::LinearBuilder::new(EMBED_DIM, 2 * EMBED_DIM)
                .bias(false)
                .build()?,
            to_kv: nn::LinearBuilder::new(EMBED_DIM, 3 * EMBED_DIM)
                .bias(false)
                .build()?,
            to_out: nn::LinearBuilder::new(EMBED_DIM, EMBED_DIM)
                .bias(false)
                .build()?,
            q_norm: nn::RmsNormBuilder::new(HEAD_DIM).eps(QK_NORM_EPS).build()?,
            k_norm: nn::RmsNormBuilder::new(HEAD_DIM).eps(QK_NORM_EPS).build()?,
            scale: (HEAD_DIM as f32).powf(-0.5),
        })
    }

    /// `x: [B, Tx, EMBED_DIM]`, `context: [B, Tc, EMBED_DIM]` (`Tc` may
    /// differ from `Tx`) `-> [B, Tx, EMBED_DIM]`.
    pub fn forward(&self, x: &Array, context: &Array) -> Array {
        let x_shape = x.shape();
        let (b, tx) = (x_shape[0], x_shape[1]);
        let tc = context.shape()[1];

        let q_proj = self.to_q.forward(x); // [B, Tx, 2E]
        let q_parts = ops::split(&q_proj, 2, -1);
        let q = to_heads(&q_parts[0], b, tx);
        let q_diff = to_heads(&q_parts[1], b, tx);

        let kv_proj = self.to_kv.forward(context); // [B, Tc, 3E]
        let kv_parts = ops::split(&kv_proj, 3, -1);
        let k = to_heads(&kv_parts[0], b, tc);
        let k_diff = to_heads(&kv_parts[1], b, tc);
        let v = to_heads(&kv_parts[2], b, tc);

        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);
        let q_diff = self.q_norm.forward(&q_diff);
        let k_diff = self.k_norm.forward(&k_diff);

        // No RoPE on cross-attention (matches the Python reference).
        let out_main = q.sdpa(&k, &v, self.scale, "");
        let out_diff = q_diff.sdpa(&k_diff, &v, self.scale, "");
        let out = out_main.subtract(&out_diff);

        let out = from_heads(&out, b, tx);
        self.to_out.forward(&out)
    }

    pub fn load_from_map(&mut self, map: &HashMap<String, Array>, prefix: &str) {
        let get = |name: &str| -> Array {
            map.get(&format!("{prefix}{name}"))
                .unwrap_or_else(|| panic!("missing key {prefix}{name}"))
                .clone()
        };
        self.to_q.weight.value = get("to_q.weight");
        self.to_kv.weight.value = get("to_kv.weight");
        self.to_out.weight.value = get("to_out.weight");
        self.q_norm.weight.value = get("q_norm.weight");
        self.k_norm.weight.value = get("k_norm.weight");
    }
}

// ── Shared test/verification helpers ───────────────────────────────────────

/// `max(|a - b|)` as a plain f32, for numerical-parity assertions.
pub fn max_abs_diff(a: &Array, b: &Array) -> f32 {
    a.subtract(b).abs().max(None).item_f32()
}

/// L2 norm of a gradient array, as a plain f32.
pub fn grad_l2_norm(g: &Array) -> f32 {
    g.square().sum(None).sqrt().item_f32()
}

/// Upconvert every array in a loaded safetensors map to fp32 (mirrors
/// `WeightLoader::convert_dtype_for_training`'s bf16->f32 upconversion,
/// generalized to fp16 source weights too — SA3's real checkpoint is fp16).
pub fn upconvert_to_f32(map: HashMap<String, Array>) -> HashMap<String, Array> {
    map.into_iter()
        .map(|(k, v)| (k, v.as_dtype(Dtype::Float32.as_i32())))
        .collect()
}

/// Load a safetensors shard into a `HashMap<String, Array>`.
pub fn load_shard_map(path: &std::path::Path) -> HashMap<String, Array> {
    let path_str = path.to_str().expect("fixture path is valid UTF-8");
    let pairs = pmetal_bridge::inline_array::load_safetensors_shard(path_str)
        .unwrap_or_else(|| panic!("failed to load safetensors shard at {path:?}"));
    pairs.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_bridge::compat::{ModuleParameters, nn as compat_nn, random};

    /// Resolve the real-weight fixture bundle produced by
    /// `scripts/sa3_spike/gen_spike_fixtures.py`. Gated the same way
    /// `gemma4_parity.rs` gates `PMETAL_GEMMA4_REFERENCE`: skip cleanly
    /// (don't fail) when the fixture isn't present, since it's a large
    /// (~57MB) generated artifact that isn't checked into git.
    fn fixtures_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("SA3_SPIKE_FIXTURES") {
            return Some(std::path::PathBuf::from(p));
        }
        let home = std::env::var("HOME").ok()?;
        let default =
            std::path::PathBuf::from(home).join(".cache/pmetal-sa3-spike/spike_fixtures.safetensors");
        if default.exists() { Some(default) } else { None }
    }

    // ── Proof point 1: self-attention autodiff survives ────────────────────

    #[test]
    fn self_attention_autodiff_produces_finite_nonzero_grads() {
        random::seed(42);
        let mut model = DifferentialSelfAttentionSpike::new().expect("build self-attn spike");

        let x = random::normal(&[1, 8, EMBED_DIM], Dtype::Float32);

        let loss_fn = |m: &mut DifferentialSelfAttentionSpike,
                       inp: &Array|
         -> Result<Array, Exception> {
            let out = m.forward(inp);
            Ok(out.square().mean(None))
        };
        let mut vag = compat_nn::value_and_grad(loss_fn);
        let (loss, grads) = vag(&mut model, &x).expect("value_and_grad succeeds");
        loss.eval();
        let loss_val = loss.item_f32();
        assert!(loss_val.is_finite(), "loss is not finite: {loss_val}");
        assert!(loss_val > 0.0, "loss is exactly zero (suspicious): {loss_val}");

        assert!(
            !grads.is_empty(),
            "value_and_grad returned zero gradient entries — ModuleParameters wiring is broken"
        );

        let mut any_nonzero = false;
        for (name, g) in &grads {
            let norm = grad_l2_norm(g);
            println!("grad[{name}] l2_norm = {norm}");
            assert!(norm.is_finite(), "grad[{name}] is NaN/Inf: {norm}");
            if norm > 0.0 {
                any_nonzero = true;
            }
        }
        assert!(
            any_nonzero,
            "every gradient was exactly zero — differential-attention subtract likely killed backprop"
        );
        // Expect exactly 4 leaf params: to_qkv.weight, to_out.weight,
        // q_norm.weight, k_norm.weight (bias=None contributes no leaf).
        assert_eq!(grads.len(), 4, "unexpected gradient leaf count: {grads:?}");
    }

    // ── Proof point 2: cross-attention autodiff survives (different seq
    //    lens, no causal mask) ───────────────────────────────────────────

    #[test]
    fn cross_attention_autodiff_produces_finite_nonzero_grads() {
        random::seed(43);
        let mut model = DifferentialCrossAttentionSpike::new().expect("build cross-attn spike");

        let x = random::normal(&[1, 8, EMBED_DIM], Dtype::Float32); // Tx=8
        let context = random::normal(&[1, 16, EMBED_DIM], Dtype::Float32); // Tc=16 != Tx

        let loss_fn = |m: &mut DifferentialCrossAttentionSpike,
                       (q, c): (&Array, &Array)|
         -> Result<Array, Exception> {
            let out = m.forward(q, c);
            Ok(out.square().mean(None))
        };
        let mut vag = compat_nn::value_and_grad(loss_fn);
        let (loss, grads) = vag(&mut model, (&x, &context)).expect("value_and_grad succeeds");
        loss.eval();
        let loss_val = loss.item_f32();
        assert!(loss_val.is_finite(), "loss is not finite: {loss_val}");
        assert!(loss_val > 0.0, "loss is exactly zero (suspicious): {loss_val}");

        assert!(!grads.is_empty(), "value_and_grad returned zero gradient entries");

        let mut any_nonzero = false;
        for (name, g) in &grads {
            let norm = grad_l2_norm(g);
            println!("grad[{name}] l2_norm = {norm}");
            assert!(norm.is_finite(), "grad[{name}] is NaN/Inf: {norm}");
            if norm > 0.0 {
                any_nonzero = true;
            }
        }
        assert!(
            any_nonzero,
            "every gradient was exactly zero — cross-attn differential subtract likely killed backprop"
        );
        // to_q.weight, to_kv.weight, to_out.weight, q_norm.weight, k_norm.weight
        assert_eq!(grads.len(), 5, "unexpected gradient leaf count: {grads:?}");
    }

    // ── Proof point 3: real weight loading is exact ────────────────────────

    #[test]
    fn real_weight_loading_matches_python_ground_truth() {
        let Some(path) = fixtures_path() else {
            eprintln!(
                "SA3_SPIKE_FIXTURES not set and no fixture found at \
                 ~/.cache/pmetal-sa3-spike/spike_fixtures.safetensors — skipping. \
                 Generate it with scripts/sa3_spike/gen_spike_fixtures.py (run under \
                 the stable-audio-3 mlx venv)."
            );
            return;
        };
        let raw = load_shard_map(&path);
        let map = upconvert_to_f32(raw);

        // Ground truth captured by gen_spike_fixtures.py directly from
        // `mx.load(dit_medium_f16.npz)` (fp32-upcast sum + first 5 elements),
        // reprinted here so this test is self-contained (no cross-process
        // coupling to the generator's stdout).
        struct Expected {
            key: &'static str,
            shape: &'static [i32],
            sum: f32,
            first5: [f32; 5],
        }
        let expected = [
            Expected {
                key: "self_attn.to_qkv.weight",
                shape: &[7680, 1536],
                sum: -84.122803,
                first5: [-0.004383087, -0.02392578, -0.03234863, 0.0033664703, 0.0018815994],
            },
            Expected {
                key: "self_attn.to_out.weight",
                shape: &[1536, 1536],
                sum: 16.440390,
                first5: [0.025909424, -0.0046882629, 0.0054779053, -0.01486206, 0.00084304810],
            },
            Expected {
                key: "self_attn.q_norm.weight",
                shape: &[64],
                sum: 48.306641,
                first5: [0.0927124, 0.14282227, 0.13476562, 0.09106445, 0.8496094],
            },
            Expected {
                key: "self_attn.k_norm.weight",
                shape: &[64],
                sum: 48.903442,
                first5: [0.10919189, 0.15344238, 0.19433594, 0.051635742, 0.86865234],
            },
            Expected {
                key: "cross_attn.to_q.weight",
                shape: &[3072, 1536],
                sum: -78.139038,
                first5: [0.009300232, -0.032226562, 0.025299072, 0.070922852, -0.0019111633],
            },
            Expected {
                key: "cross_attn.to_kv.weight",
                shape: &[4608, 1536],
                sum: 44.310791,
                first5: [0.054595947, -0.047454834, -0.028442383, -0.07568359, 0.0032405853],
            },
            Expected {
                key: "cross_attn.to_out.weight",
                shape: &[1536, 1536],
                sum: 157.954376,
                first5: [0.0053825378, -0.0073204041, 0.046966553, -0.10870361, -0.10168457],
            },
            Expected {
                key: "cross_attn.q_norm.weight",
                shape: &[64],
                sum: 38.637451,
                first5: [0.5883789, 0.42773438, 0.68457031, 0.59472656, 0.5576172],
            },
            Expected {
                key: "cross_attn.k_norm.weight",
                shape: &[64],
                sum: 38.636963,
                first5: [0.5883789, 0.42773438, 0.68457031, 0.59472656, 0.5576172],
            },
        ];

        for e in expected {
            let arr = map
                .get(e.key)
                .unwrap_or_else(|| panic!("fixture bundle missing key {}", e.key));
            assert_eq!(arr.shape(), e.shape, "shape mismatch for {}", e.key);
            arr.eval();
            let flat = arr.as_slice::<f32>();
            let sum: f32 = flat.iter().sum();
            let rel_tol = (e.sum.abs() * 1e-4).max(1e-3);
            assert!(
                (sum - e.sum).abs() < rel_tol,
                "{}: sum mismatch: rust={sum} python={} (tol={rel_tol})",
                e.key,
                e.sum
            );
            for (i, (&got, &want)) in flat.iter().take(5).zip(e.first5.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "{}: element[{i}] mismatch: rust={got} python={want}",
                    e.key
                );
            }
        }
    }

    // ── Proof point 4 (+ implicitly 5: partial-head RoPE): forward-pass
    //    numerical parity against the real Python reference ────────────────

    #[test]
    fn self_attention_forward_matches_python_reference() {
        let Some(path) = fixtures_path() else {
            eprintln!("SA3_SPIKE_FIXTURES not set — skipping self_attention_forward_matches_python_reference.");
            return;
        };
        let raw = load_shard_map(&path);
        let map = upconvert_to_f32(raw);

        let mut model = DifferentialSelfAttentionSpike::new().expect("build self-attn spike");
        model.load_from_map(&map, "self_attn.");

        let x = map.get("self_attn_input").expect("fixture has self_attn_input").clone();
        let expected = map
            .get("self_attn_output")
            .expect("fixture has self_attn_output")
            .clone();

        let out = model.forward(&x);
        out.eval();
        let diff = max_abs_diff(&out, &expected);
        println!("self-attn forward max_abs_diff vs Python reference = {diff}");
        assert!(diff < 1e-3, "self-attn forward parity failed: max_abs_diff={diff} (limit 1e-3)");
    }

    #[test]
    fn cross_attention_forward_matches_python_reference() {
        let Some(path) = fixtures_path() else {
            eprintln!("SA3_SPIKE_FIXTURES not set — skipping cross_attention_forward_matches_python_reference.");
            return;
        };
        let raw = load_shard_map(&path);
        let map = upconvert_to_f32(raw);

        let mut model = DifferentialCrossAttentionSpike::new().expect("build cross-attn spike");
        model.load_from_map(&map, "cross_attn.");

        let q = map
            .get("cross_attn_query_input")
            .expect("fixture has cross_attn_query_input")
            .clone();
        let ctx = map
            .get("cross_attn_context_input")
            .expect("fixture has cross_attn_context_input")
            .clone();
        let expected = map
            .get("cross_attn_output")
            .expect("fixture has cross_attn_output")
            .clone();

        // Sanity: query and context really do have different seq lengths in
        // this fixture (Tx=8, Tc=16) — this is the untested combination.
        assert_ne!(q.shape()[1], ctx.shape()[1], "fixture must exercise Tx != Tc");

        let out = model.forward(&q, &ctx);
        out.eval();
        let diff = max_abs_diff(&out, &expected);
        println!("cross-attn forward max_abs_diff vs Python reference = {diff}");
        assert!(diff < 1e-3, "cross-attn forward parity failed: max_abs_diff={diff} (limit 1e-3)");
    }

    // ── Sanity: modules actually have the parameter shapes we think ────────

    #[test]
    fn self_attention_param_count_is_four_leaves() {
        let model = DifferentialSelfAttentionSpike::new().expect("build");
        assert_eq!(model.num_parameters(), 4);
    }

    #[test]
    fn cross_attention_param_count_is_five_leaves() {
        let model = DifferentialCrossAttentionSpike::new().expect("build");
        assert_eq!(model.num_parameters(), 5);
    }
}
