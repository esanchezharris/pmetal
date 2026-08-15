//! Stable Audio 3 (SA3) medium DiT — real (non-spike) Rust port.
//!
//! **Phase 1** of the local SA3 LoRA/DoRA-training project (see the plan at
//! `~/.claude/plans/how-hard-would-it-zazzy-bentley.md`). Promotes the Phase
//! 0 feasibility spike (`stable_audio3_spike.rs`, which proved autodiff
//! survives differential attention and that real weights load byte-exact)
//! into a complete, permanent port of the 24-block DiT + top-level wiring.
//!
//! Ground truth for every dimension, split order, and op sequence below is
//! `~/AI/stable-audio-3/optimized/mlx/models/defs/dit_mlx_medium.py`
//! (referenced throughout as "the Python reference" with `dit_mlx_medium.py`
//! line numbers as of the read that produced this port). This file mirrors
//! its module tree field-for-field so that the checkpoint's own key names
//! (`transformer.layers.N.self_attn.to_qkv.weight`, etc.) match our
//! `ModuleParameters` leaf names almost verbatim — see
//! `crate::loader::load_sa3_dit_weights` for the handful of places they
//! don't (the `ff.ff.{0,2}` double-nesting and `to_local_embed.seq.{0,2}`
//! naming Python's module-list-of-Optionals idiom produces, plus the 1x1
//! conv weight squeeze) and why.
//!
//! **Deliberately NOT wired into [`crate::dispatcher::DynamicModel`] /
//! [`crate::CausalLMModel`]** (the LLM-shaped dispatch path) — per the plan,
//! mirroring Flux's precedent is optional future work; the training path
//! (later phases) constructs [`Sa3Dit`] directly. Not re-exported via `pub
//! use stable_audio3::*` in `architectures/mod.rs` for the same reason the
//! spike isn't — keeps it out of the crate's glob namespace until something
//! actually needs it there.
//!
//! Unlike most `pmetal-models` architectures, there is a single fixed
//! configuration ("medium") — no `FooConfig` struct, just the `pub const`s
//! below, matching the Phase 0 spike's own choice. A config struct with no
//! second variant to distinguish would be decorative, not real
//! configurability.

use std::collections::HashMap;

use pmetal_bridge::compat::{Array, Dtype, Exception, ModuleParameters, nn, ops};
use pmetal_bridge::impl_module_params;

// ── SA3-medium DiT config dims (dit_mlx_medium.py:32-47) ───────────────────

pub const IO_CHANNELS: i32 = 256;
pub const EMBED_DIM: i32 = 1536;
pub const DEPTH: usize = 24;
pub const NUM_HEADS: i32 = 24;
pub const HEAD_DIM: i32 = 64;
pub const ROPE_DIMS: i32 = 32;
pub const ROPE_BASE: f32 = 10000.0;
pub const COND_TOKEN_DIM: i32 = 768;
pub const GLOBAL_COND_DIM: i32 = 768;
pub const LOCAL_ADD_COND_DIM: i32 = 257;
pub const NUM_MEMORY_TOKENS: i32 = 64;
pub const FF_INNER: i32 = 6144;
pub const TIMESTEP_FEAT_DIM: i32 = 256;

/// Block-level RMSNorm epsilon (`pre_norm`/`cross_attend_norm`/`ff_norm`).
/// NOT the same as [`QK_NORM_EPS`] (dit_mlx_medium.py:46-47).
pub const NORM_EPS: f32 = 1e-5;
/// Per-head q/k RMSNorm epsilon inside the differential-attention blocks.
pub const QK_NORM_EPS: f32 = 1e-6;

/// `x: [B, T, EMBED_DIM] -> [B, NUM_HEADS, T, HEAD_DIM]`.
fn to_heads(x: &Array, batch: i32, seq: i32) -> Array {
    x.reshape(&[batch, seq, NUM_HEADS, HEAD_DIM])
        .transpose_axes(&[0, 2, 1, 3])
}

/// `[B, NUM_HEADS, T, HEAD_DIM] -> [B, T, EMBED_DIM]`, the inverse of
/// [`to_heads`].
fn from_heads(x: &Array, batch: i32, seq: i32) -> Array {
    x.transpose_axes(&[0, 2, 1, 3]).reshape(&[batch, seq, EMBED_DIM])
}

// ── DifferentialSelfAttention (dit_mlx_medium.py:52-95) ────────────────────

/// Self-attention: fused 5-way QKV split (`q, k, v, q_diff, k_diff`),
/// per-head RMS q/k-norm, partial-head RoPE, two fused SDPA calls subtracted.
///
/// Promoted verbatim from the Phase 0 spike
/// (`stable_audio3_spike::DifferentialSelfAttentionSpike`), which proved
/// this exact op sequence autodiffs cleanly and matches the Python reference
/// forward within 1e-3 on real block-0 weights.
#[derive(Debug)]
pub struct DifferentialSelfAttention {
    pub to_qkv: nn::Linear,
    pub to_out: nn::Linear,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub scale: f32,
}

impl_module_params!(DifferentialSelfAttention; to_qkv, to_out, q_norm, k_norm);

impl DifferentialSelfAttention {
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

        // Partial-head RoPE: dims=ROPE_DIMS(32) of HEAD_DIM(64), non-traditional.
        let q = q.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let k = k.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let q_diff = q_diff.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let k_diff = k_diff.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);

        let out_main = q.sdpa(&k, &v, self.scale, "");
        let out_diff = q_diff.sdpa(&k_diff, &v, self.scale, "");
        let out = out_main.subtract(&out_diff);

        let out = from_heads(&out, b, t);
        self.to_out.forward(&out)
    }
}

// ── DifferentialCrossAttention (dit_mlx_medium.py:98-140) ──────────────────

/// Cross-attention: separate `to_q` (2x: q, q_diff) / `to_kv` (3x: k, k_diff,
/// v) projections, per-head RMS q/k-norm, **no RoPE**, two fused SDPA calls
/// subtracted. Query (`x`) and context (`context`) may have different
/// sequence lengths, and no causal mask is applied.
#[derive(Debug)]
pub struct DifferentialCrossAttention {
    pub to_q: nn::Linear,
    pub to_kv: nn::Linear,
    pub to_out: nn::Linear,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub scale: f32,
}

impl_module_params!(DifferentialCrossAttention; to_q, to_kv, to_out, q_norm, k_norm);

impl DifferentialCrossAttention {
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
}

// ── FeedForward (dit_mlx_medium.py:143-163) ────────────────────────────────

/// GLU-SiLU feed-forward: `proj: EMBED_DIM -> 2*FF_INNER`, split into
/// `(value, gate)`, `value * silu(gate)`, then `out: FF_INNER -> EMBED_DIM`.
///
/// Python nests this as `self.ff = [_GLUWrap(), None, nn.Linear(...), None]`
/// (a list, itself named `ff`, hence checkpoint keys `ff.ff.0.proj.*` /
/// `ff.ff.2.*`) — our struct flattens that to two plain fields, `proj` and
/// `out`; see `crate::loader::load_sa3_dit_weights` for the rename.
#[derive(Debug)]
pub struct FeedForward {
    pub proj: nn::Linear,
    pub out: nn::Linear,
}

impl_module_params!(FeedForward; proj, out);

impl FeedForward {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            proj: nn::LinearBuilder::new(EMBED_DIM, 2 * FF_INNER).bias(true).build()?,
            out: nn::LinearBuilder::new(FF_INNER, EMBED_DIM).bias(true).build()?,
        })
    }

    pub fn forward(&self, x: &Array) -> Array {
        let projected = self.proj.forward(x); // [B, T, 2*FF_INNER]
        let parts = ops::split(&projected, 2, -1);
        let value = &parts[0];
        let gate = &parts[1];
        let gated = value.multiply(&nn::silu(gate));
        self.out.forward(&gated)
    }
}

// ── LocalEmbedSeq (dit_mlx_medium.py:166-181) ──────────────────────────────

/// Per-block `to_local_embed` sequence: `Linear(257,1536) -> SiLU ->
/// Linear(1536,1536)`. Python names this `seq = [Linear, None, Linear]`
/// (checkpoint keys `to_local_embed.seq.0.*` / `to_local_embed.seq.2.*`) —
/// flattened here to `fc1`/`fc2`.
#[derive(Debug)]
pub struct LocalEmbedSeq {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}

impl_module_params!(LocalEmbedSeq; fc1, fc2);

impl LocalEmbedSeq {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            fc1: nn::LinearBuilder::new(LOCAL_ADD_COND_DIM, EMBED_DIM).bias(true).build()?,
            fc2: nn::LinearBuilder::new(EMBED_DIM, EMBED_DIM).bias(true).build()?,
        })
    }

    pub fn forward(&self, x: &Array) -> Array {
        let h = self.fc1.forward(x);
        let h = nn::silu(&h);
        self.fc2.forward(&h)
    }
}

// ── Small reusable MLP shapes for the top-level embedders ──────────────────

/// `Linear -> SiLU -> Linear`, both projections WITHOUT bias. Used for
/// `to_cond_embed` / `to_global_embed` (dit_mlx_medium.py:320-329), which
/// Python spells as a list `[Linear, None, Linear]` (checkpoint keys
/// `<name>.0.*` / `<name>.2.*`) — flattened here to `fc1`/`fc2`.
#[derive(Debug)]
pub struct MlpNoBias {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}

impl_module_params!(MlpNoBias; fc1, fc2);

impl MlpNoBias {
    pub fn new(in_dim: i32, hidden_dim: i32) -> Result<Self, Exception> {
        Ok(Self {
            fc1: nn::LinearBuilder::new(in_dim, hidden_dim).bias(false).build()?,
            fc2: nn::LinearBuilder::new(hidden_dim, hidden_dim).bias(false).build()?,
        })
    }

    pub fn forward(&self, x: &Array) -> Array {
        let h = self.fc1.forward(x);
        let h = nn::silu(&h);
        self.fc2.forward(&h)
    }
}

/// `Linear -> SiLU -> Linear`, both projections WITH bias. Used for
/// `to_timestep_embed` (dit_mlx_medium.py:330-334) and
/// `global_cond_embedder` (dit_mlx_medium.py:226-230 — note its `fc2` output
/// dim, `6*EMBED_DIM`, differs from its input dim, hence the explicit
/// `out_dim` param).
#[derive(Debug)]
pub struct MlpBias {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}

impl_module_params!(MlpBias; fc1, fc2);

impl MlpBias {
    pub fn new(in_dim: i32, hidden_dim: i32, out_dim: i32) -> Result<Self, Exception> {
        Ok(Self {
            fc1: nn::LinearBuilder::new(in_dim, hidden_dim).bias(true).build()?,
            fc2: nn::LinearBuilder::new(hidden_dim, out_dim).bias(true).build()?,
        })
    }

    pub fn forward(&self, x: &Array) -> Array {
        let h = self.fc1.forward(x);
        let h = nn::silu(&h);
        self.fc2.forward(&h)
    }
}

// ── AdaLN-zero-style scale/shift/gate modulation ────────────────────────────
//
// Isolated into pure, independently-testable functions per the plan's own
// risk note: "get the split-order and broadcast axis right, this is the
// easiest place to be subtly wrong" (dit_mlx_medium.py:196-217). See
// `tests::modulation` below for a hand-computed unit test that exercises
// this math with NO attention/model involved.

/// The 6 pieces of a block's `[B, 1, 6*EMBED_DIM]` conditioning vector, in
/// the EXACT order the Python reference splits them
/// (dit_mlx_medium.py:198): `scale_self, shift_self, gate_self, scale_ff,
/// shift_ff, gate_ff = mx.split(ss, 6, axis=-1)`.
pub struct ScaleShiftGate {
    pub scale_self: Array,
    pub shift_self: Array,
    pub gate_self: Array,
    pub scale_ff: Array,
    pub shift_ff: Array,
    pub gate_ff: Array,
}

/// Split a block's combined scale/shift/gate vector. `ss` must already be
/// `to_scale_shift_gate + global_cond`, expanded to `[B, 1, 6*EMBED_DIM]`
/// (dit_mlx_medium.py:197).
pub fn split_scale_shift_gate(ss: &Array) -> ScaleShiftGate {
    let parts = ops::split(ss, 6, -1);
    ScaleShiftGate {
        scale_self: parts[0].clone(),
        shift_self: parts[1].clone(),
        gate_self: parts[2].clone(),
        scale_ff: parts[3].clone(),
        shift_ff: parts[4].clone(),
        gate_ff: parts[5].clone(),
    }
}

/// `h * (1 + scale) + shift` — the AdaLN-zero pre-sublayer modulation
/// applied to a normed hidden state before `self_attn`/`ff`
/// (dit_mlx_medium.py:202,213).
pub fn modulate_scale_shift(h: &Array, scale: &Array, shift: &Array) -> Array {
    h.multiply(&scale.add(&Array::from_f32(1.0))).add(shift)
}

/// `h * sigmoid(1 - gate)` — the AdaLN-zero post-sublayer gate applied to a
/// sublayer's output before the residual add (dit_mlx_medium.py:204,215).
pub fn modulate_gate(h: &Array, gate: &Array) -> Array {
    h.multiply(&Array::from_f32(1.0).subtract(gate).sigmoid())
}

// ── TransformerBlock (dit_mlx_medium.py:184-217) ────────────────────────────

#[derive(Debug)]
pub struct TransformerBlock {
    pub pre_norm: nn::RmsNorm,
    pub self_attn: DifferentialSelfAttention,
    pub cross_attend_norm: nn::RmsNorm,
    pub cross_attn: DifferentialCrossAttention,
    pub ff_norm: nn::RmsNorm,
    pub ff: FeedForward,
    /// Raw learnable buffer `mx.zeros((6*EMBED_DIM,))`
    /// (dit_mlx_medium.py:193) — NOT wrapped in `Linear`; added directly to
    /// `global_cond` each forward call.
    pub to_scale_shift_gate: Array,
    pub to_local_embed: LocalEmbedSeq,
}

impl_module_params!(
    TransformerBlock;
    pre_norm,
    self_attn,
    cross_attend_norm,
    cross_attn,
    ff_norm,
    ff,
    to_scale_shift_gate,
    to_local_embed
);

impl TransformerBlock {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            pre_norm: nn::RmsNormBuilder::new(EMBED_DIM).eps(NORM_EPS).build()?,
            self_attn: DifferentialSelfAttention::new()?,
            cross_attend_norm: nn::RmsNormBuilder::new(EMBED_DIM).eps(NORM_EPS).build()?,
            cross_attn: DifferentialCrossAttention::new()?,
            ff_norm: nn::RmsNormBuilder::new(EMBED_DIM).eps(NORM_EPS).build()?,
            ff: FeedForward::new()?,
            to_scale_shift_gate: ops::zeros(&[6 * EMBED_DIM], Dtype::Float32),
            to_local_embed: LocalEmbedSeq::new()?,
        })
    }

    /// `x: [B, NUM_MEMORY_TOKENS+T, EMBED_DIM]`, `context: [B, 257,
    /// EMBED_DIM]` (post `to_cond_embed`), `global_cond: [B, 6*EMBED_DIM]`
    /// (pre-block-offset, i.e. `to_global_embed(...) + t_embed`),
    /// `local_emb_padded: [B, NUM_MEMORY_TOKENS+T, EMBED_DIM]` ->
    /// `[B, NUM_MEMORY_TOKENS+T, EMBED_DIM]`.
    pub fn forward(
        &self,
        x: &Array,
        context: &Array,
        global_cond: &Array,
        local_emb_padded: &Array,
    ) -> Array {
        // ss = (to_scale_shift_gate + global_cond)[:, None, :]  [B, 1, 6E]
        let ss = self.to_scale_shift_gate.add(global_cond).expand_dims(1);
        let ssg = split_scale_shift_gate(&ss);

        let residual = x.clone();
        let h = self.pre_norm.forward(x);
        let h = modulate_scale_shift(&h, &ssg.scale_self, &ssg.shift_self);
        let h = self.self_attn.forward(&h);
        let h = modulate_gate(&h, &ssg.gate_self);
        let x = h.add(&residual);

        // Cross-attn is NOT modulated by scale/shift/gate — only self-attn
        // and ff are (dit_mlx_medium.py:207).
        let x = x.add(&self.cross_attn.forward(&self.cross_attend_norm.forward(&x), context));

        let x = x.add(local_emb_padded);

        let residual = x.clone();
        let h = self.ff_norm.forward(&x);
        let h = modulate_scale_shift(&h, &ssg.scale_ff, &ssg.shift_ff);
        let h = self.ff.forward(&h);
        let h = modulate_gate(&h, &ssg.gate_ff);
        h.add(&residual)
    }
}

// ── ContinuousTransformer (dit_mlx_medium.py:220-290) ───────────────────────

#[derive(Debug)]
pub struct ContinuousTransformer {
    pub project_in: nn::Linear,
    pub project_out: nn::Linear,
    /// Raw learnable buffer `mx.zeros((NUM_MEMORY_TOKENS, EMBED_DIM))`
    /// (dit_mlx_medium.py:225), prepended to the token sequence each
    /// forward call.
    pub memory_tokens: Array,
    pub global_cond_embedder: MlpBias,
    pub layers: Vec<TransformerBlock>,
}

impl_module_params!(
    ContinuousTransformer;
    project_in,
    project_out,
    memory_tokens,
    global_cond_embedder,
    layers
);

impl ContinuousTransformer {
    pub fn new() -> Result<Self, Exception> {
        let mut layers = Vec::with_capacity(DEPTH);
        for _ in 0..DEPTH {
            layers.push(TransformerBlock::new()?);
        }
        Ok(Self {
            project_in: nn::LinearBuilder::new(IO_CHANNELS, EMBED_DIM).bias(false).build()?,
            project_out: nn::LinearBuilder::new(EMBED_DIM, IO_CHANNELS).bias(false).build()?,
            memory_tokens: ops::zeros(&[NUM_MEMORY_TOKENS, EMBED_DIM], Dtype::Float32),
            global_cond_embedder: MlpBias::new(EMBED_DIM, EMBED_DIM, 6 * EMBED_DIM)?,
            layers,
        })
    }

    /// `x: [B, T, IO_CHANNELS]` (already `preprocess_conv`'d), `context: [B,
    /// 257, EMBED_DIM]`, `global_embed: [B, EMBED_DIM]` (pre
    /// `global_cond_embedder`), `local_add_cond_zeros: [B, T,
    /// LOCAL_ADD_COND_DIM]` -> `[B, T, IO_CHANNELS]`.
    pub fn forward(
        &self,
        x: &Array,
        context: &Array,
        global_embed: &Array,
        local_add_cond_zeros: &Array,
    ) -> Array {
        let b = x.shape()[0];
        let x = self.project_in.forward(x); // [B, T, EMBED_DIM]

        let mem = self
            .memory_tokens
            .expand_dims(0)
            .broadcast_to(&[b, NUM_MEMORY_TOKENS, EMBED_DIM]);
        let mut x = ops::concatenate_axis(&[&mem, &x], 1); // [B, NUM_MEMORY_TOKENS+T, EMBED_DIM]

        let global_cond = self.global_cond_embedder.forward(global_embed); // [B, 6*EMBED_DIM]

        // Identical every iteration — hoisted out of the 24-block loop
        // (shaves ~24 graph nodes/step off the Metal resource-ID budget; see
        // SAFE_STEPS_PER_PROCESS in the train-audio command).
        let pad = ops::zeros(&[b, NUM_MEMORY_TOKENS, EMBED_DIM], Dtype::Float32);
        for layer in &self.layers {
            let local_emb = layer.to_local_embed.forward(local_add_cond_zeros); // [B, T, EMBED_DIM]
            let local_emb_padded = ops::concatenate_axis(&[&pad, &local_emb], 1);
            x = layer.forward(&x, context, &global_cond, &local_emb_padded);
        }

        let seq_len = x.shape()[1];
        let content = ops::slice_axis(&x, 1, NUM_MEMORY_TOKENS, seq_len); // drop memory tokens
        self.project_out.forward(&content)
    }
}

// ── ExpoFourierFeatures (dit_mlx_medium.py:293-305) ─────────────────────────

/// Timestep embedding: a fixed (non-learnable) exponential-frequency
/// sinusoidal feature buffer. NOT part of the checkpoint (empirically
/// confirmed — see `crate::loader::SA3_KNOWN_EXCLUDED_KEYS`'s sibling
/// check), so deliberately NOT included in this crate's `ModuleParameters`
/// tree; it's deterministically reconstructed from `(dim, min_freq,
/// max_freq)` exactly as Python's `__init__` does, matching Python's actual
/// runtime behavior (a fresh, never-overwritten buffer) bit for bit.
#[derive(Debug)]
pub struct ExpoFourierFeatures {
    pub freqs: Array,
}

impl ExpoFourierFeatures {
    pub fn new(dim: i32, min_freq: f32, max_freq: f32) -> Self {
        assert_eq!(dim % 2, 0, "ExpoFourierFeatures dim must be even");
        let half = dim / 2;
        let ramp = ops::linspace(0.0, 1.0, half, Dtype::Float32);
        let log_min = min_freq.ln();
        let log_max = max_freq.ln();
        let scaled = ramp
            .multiply(&Array::from_f32(log_max - log_min))
            .add(&Array::from_f32(log_min));
        let freqs = scaled.exp().multiply(&Array::from_f32(2.0 * std::f32::consts::PI));
        Self { freqs }
    }

    /// `t: [B] -> [B, dim]`.
    pub fn forward(&self, t: &Array) -> Array {
        let args = t.expand_dims(1).multiply(&self.freqs); // [B, half]
        // cos FIRST, then sin (dit_mlx_medium.py:305) — order matters.
        ops::concatenate_axis(&[&args.cos(), &args.sin()], -1)
    }
}

// ── Sa3Dit (dit_mlx_medium.py:308-382) ──────────────────────────────────────

/// Top-level SA3-medium DiT.
///
/// `preprocess_conv`/`postprocess_conv` are stored as `nn::Linear` — a
/// kernel_size=1 Conv1d is mathematically identical to a per-timestep Linear
/// applied over the channel axis after transposing to `[B, T, C]`, so no
/// real Conv1d op is used (explicit design decision — see the plan).
#[derive(Debug)]
pub struct Sa3Dit {
    pub preprocess_conv: nn::Linear,
    pub postprocess_conv: nn::Linear,
    pub to_cond_embed: MlpNoBias,
    pub to_global_embed: MlpNoBias,
    pub to_timestep_embed: MlpBias,
    pub transformer: ContinuousTransformer,
    /// Deterministic, non-learnable — see [`ExpoFourierFeatures`]. Excluded
    /// from the `ModuleParameters` field list below on purpose.
    pub timestep_features: ExpoFourierFeatures,
}

impl_module_params!(
    Sa3Dit;
    preprocess_conv,
    postprocess_conv,
    to_cond_embed,
    to_global_embed,
    to_timestep_embed,
    transformer
);

impl Sa3Dit {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            preprocess_conv: nn::LinearBuilder::new(IO_CHANNELS, IO_CHANNELS)
                .bias(false)
                .build()?,
            postprocess_conv: nn::LinearBuilder::new(IO_CHANNELS, IO_CHANNELS)
                .bias(false)
                .build()?,
            to_cond_embed: MlpNoBias::new(COND_TOKEN_DIM, EMBED_DIM)?,
            to_global_embed: MlpNoBias::new(GLOBAL_COND_DIM, EMBED_DIM)?,
            to_timestep_embed: MlpBias::new(TIMESTEP_FEAT_DIM, EMBED_DIM, EMBED_DIM)?,
            transformer: ContinuousTransformer::new()?,
            timestep_features: ExpoFourierFeatures::new(TIMESTEP_FEAT_DIM, 0.5, 10000.0),
        })
    }

    /// `x: [B, IO_CHANNELS, T]`, `t: [B]`, `cross_attn_cond_raw: [B, 257,
    /// COND_TOKEN_DIM]`, `global_cond_raw: [B, GLOBAL_COND_DIM]`,
    /// `local_add_cond: Option<[B, T, LOCAL_ADD_COND_DIM]>` (inpaint
    /// mask+input; `None` for vanilla text-to-audio, matching the Python
    /// reference's default) -> `[B, IO_CHANNELS, T]`.
    pub fn forward(
        &self,
        x: &Array,
        t: &Array,
        cross_attn_cond_raw: &Array,
        global_cond_raw: &Array,
        local_add_cond: Option<&Array>,
    ) -> Array {
        let shape = x.shape();
        let (b, t_lat) = (shape[0], shape[2]);

        let context = self.to_cond_embed.forward(cross_attn_cond_raw); // [B, 257, EMBED_DIM]

        let global_pre = self.to_global_embed.forward(global_cond_raw); // [B, EMBED_DIM]

        let tf = self.timestep_features.forward(t); // [B, TIMESTEP_FEAT_DIM]
        let t_embed = self.to_timestep_embed.forward(&tf); // [B, EMBED_DIM]

        let global_embed = global_pre.add(&t_embed);

        // preprocess_conv + residual on channels-LAST input.
        let x_lc = x.transpose_axes(&[0, 2, 1]); // [B, T, IO_CHANNELS]
        let x_pp = self.preprocess_conv.forward(&x_lc).add(&x_lc);

        let local = match local_add_cond {
            Some(l) => l.clone(),
            None => ops::zeros(&[b, t_lat, LOCAL_ADD_COND_DIM], Dtype::Float32),
        };

        let h = self.transformer.forward(&x_pp, &context, &global_embed, &local); // [B, T, IO_CHANNELS]

        let out = self.postprocess_conv.forward(&h).add(&h);
        out.transpose_axes(&[0, 2, 1]) // back to [B, IO_CHANNELS, T]
    }
}

// ── Shared test/verification helpers (mirrors stable_audio3_spike.rs) ──────

/// `max(|a - b|)` as a plain f32, for numerical-parity assertions.
pub fn max_abs_diff(a: &Array, b: &Array) -> f32 {
    a.subtract(b).abs().max(None).item_f32()
}

/// Convert every array in a loaded weights map to `dtype` (generalizes the
/// Phase 0 spike's `upconvert_to_f32`). Used both for the fp32 parity-check
/// path (`upconvert_to_f32` below) and for `pmetal train-audio --dtype
/// {bf16,fp16}`, which loads the frozen base DiT at a lower precision to cut
/// step time on Apple Silicon (mixed precision: base model + activations at
/// `dtype`, LoRA/DoRA adapter params + AdamW moments stay fp32 regardless —
/// see `pmetal_lora::lora`/`pmetal_lora::dora`'s hardcoded `Dtype::Float32`
/// on the adapter tensors, untouched by this).
pub fn upconvert_to(map: HashMap<String, Array>, dtype: Dtype) -> HashMap<String, Array> {
    map.into_iter().map(|(k, v)| (k, v.as_dtype(dtype.as_i32()))).collect()
}

/// Upconvert every array in a loaded weights map to fp32 (mirrors the Phase
/// 0 spike's `upconvert_to_f32` — SA3's real checkpoint is fp16, and both
/// the Python reference and this Rust port compute the parity check at fp32
/// for a fair, precision-matched comparison). Thin wrapper over
/// [`upconvert_to`] so every existing fp32-only caller (parity tests, the
/// default `train-audio` path) is unaffected.
pub fn upconvert_to_f32(map: HashMap<String, Array>) -> HashMap<String, Array> {
    upconvert_to(map, Dtype::Float32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_bridge::compat::{ModuleParametersExt, random};

    // ── `--dtype` plumbing: upconvert_to / upconvert_to_f32 ─────────────────

    #[test]
    fn upconvert_to_produces_the_requested_dtype() {
        let mut map = HashMap::new();
        map.insert("a".to_string(), Array::from_f32_slice(&[1.0, 2.0, 3.0], &[3]));
        map.insert("b".to_string(), Array::from_f32_slice(&[4.0, 5.0], &[2]));

        let bf16_map = upconvert_to(map.clone(), Dtype::Bfloat16);
        assert_eq!(bf16_map.len(), 2);
        for arr in bf16_map.values() {
            assert_eq!(Dtype::from_raw(arr.dtype_raw()), Dtype::Bfloat16);
        }

        let fp16_map = upconvert_to(map, Dtype::Float16);
        for arr in fp16_map.values() {
            assert_eq!(Dtype::from_raw(arr.dtype_raw()), Dtype::Float16);
        }
    }

    #[test]
    fn upconvert_to_f32_is_still_fp32_after_generalization() {
        let mut map = HashMap::new();
        map.insert("w".to_string(), Array::from_f32_slice(&[1.0, 2.0], &[2]));
        let out = upconvert_to_f32(map);
        for arr in out.values() {
            assert_eq!(Dtype::from_raw(arr.dtype_raw()), Dtype::Float32);
        }
    }

    // ── Modulation math: isolated unit test, no attention/model involved ───
    //
    // Builds a tiny [1,1,6] "ss" tensor with distinct known values per the
    // plan's explicit call for "a dedicated unit test isolating just this
    // modulation function against a hand-computed ... example".

    #[test]
    fn split_scale_shift_gate_preserves_order_and_values() {
        // ss = [0, 1, 2, 3, 4, 5] laid out as [1,1,6] (already "expanded").
        let ss = Array::from_f32_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 6]);
        let ssg = split_scale_shift_gate(&ss);
        ssg.scale_self.eval();
        ssg.shift_self.eval();
        ssg.gate_self.eval();
        ssg.scale_ff.eval();
        ssg.shift_ff.eval();
        ssg.gate_ff.eval();
        assert_eq!(ssg.scale_self.item_f32(), 0.0);
        assert_eq!(ssg.shift_self.item_f32(), 1.0);
        assert_eq!(ssg.gate_self.item_f32(), 2.0);
        assert_eq!(ssg.scale_ff.item_f32(), 3.0);
        assert_eq!(ssg.shift_ff.item_f32(), 4.0);
        assert_eq!(ssg.gate_ff.item_f32(), 5.0);
    }

    #[test]
    fn modulate_scale_shift_matches_hand_computed_value() {
        // h=2, scale=0.5, shift=-1 -> h*(1+scale)+shift = 2*1.5 - 1 = 2.0
        let h = Array::from_f32(2.0);
        let scale = Array::from_f32(0.5);
        let shift = Array::from_f32(-1.0);
        let out = modulate_scale_shift(&h, &scale, &shift);
        out.eval();
        let got = out.item_f32();
        assert!((got - 2.0).abs() < 1e-6, "got {got}, want 2.0");
    }

    #[test]
    fn modulate_gate_matches_hand_computed_value() {
        // h=3, gate=0 -> h * sigmoid(1-0) = 3 * sigmoid(1) = 3 * 0.7310586 = 2.1931757
        let h = Array::from_f32(3.0);
        let gate = Array::from_f32(0.0);
        let out = modulate_gate(&h, &gate);
        out.eval();
        let got = out.item_f32();
        let want = 3.0 * (1.0f32 / (1.0 + (-1.0f32).exp()));
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");

        // h=5, gate=1 -> h * sigmoid(1-1) = 5 * sigmoid(0) = 5 * 0.5 = 2.5
        let h2 = Array::from_f32(5.0);
        let gate2 = Array::from_f32(1.0);
        let out2 = modulate_gate(&h2, &gate2);
        out2.eval();
        let got2 = out2.item_f32();
        assert!((got2 - 2.5).abs() < 1e-6, "got {got2}, want 2.5");
    }

    #[test]
    fn transformer_block_modulation_broadcasts_over_time_and_batch() {
        // End-to-end (still isolated from the real model): a hand-built
        // TransformerBlock-shaped ss with scale/shift/gate=0 everywhere
        // except one non-zero scale must reproduce h*(1+scale) exactly at
        // EVERY (batch, time) position, proving axis=-1 split + broadcast
        // over [B,T,E] is right, not just at a single position.
        let b = 2;
        let t = 3;
        let e = EMBED_DIM;
        random::seed(7);
        let h = random::normal(&[b, t, e], Dtype::Float32);
        // scale_self = 1.0 (doubles h via 1+scale=2), everything else 0.
        let mut ss_vals = vec![0.0f32; 6];
        ss_vals[0] = 1.0; // scale_self
        let ss = Array::from_f32_slice(&ss_vals, &[1, 1, 6]).broadcast_to(&[b, 1, 6]);
        let ssg = split_scale_shift_gate(&ss);
        let out = modulate_scale_shift(&h, &ssg.scale_self, &ssg.shift_self);
        let expected = h.multiply(&Array::from_f32(2.0));
        let diff = max_abs_diff(&out, &expected);
        assert!(diff < 1e-6, "modulation broadcast mismatch: max_abs_diff={diff}");
    }

    // ── Structural sanity: leaf-parameter counts match the hand-derived
    //    totals (17 top-level + 21*24 per-block = 521), which is also the
    //    number `loader::load_sa3_dit_weights` must consume with zero skips.

    #[test]
    fn transformer_block_has_21_leaf_params() {
        let block = TransformerBlock::new().expect("build block");
        assert_eq!(block.num_parameters(), 21);
    }

    #[test]
    fn sa3_dit_has_521_leaf_params() {
        let model = Sa3Dit::new().expect("build model");
        // 17 non-per-block + 21*24 per-block.
        assert_eq!(model.num_parameters(), 17 + 21 * DEPTH);
        assert_eq!(model.num_parameters(), 521);
    }

    // ── Random-init forward smoke test (no real weights needed): proves the
    //    whole graph shapes out and evaluates without shape errors/NaNs.

    #[test]
    fn forward_smoke_test_with_random_weights() {
        random::seed(99);
        let model = Sa3Dit::new().expect("build model");
        let b = 1;
        let t_lat = 8;
        let x = random::normal(&[b, IO_CHANNELS, t_lat], Dtype::Float32);
        let t = random::normal(&[b], Dtype::Float32);
        let cross = random::normal(&[b, 257, COND_TOKEN_DIM], Dtype::Float32);
        let gcond = random::normal(&[b, GLOBAL_COND_DIM], Dtype::Float32);

        let out = model.forward(&x, &t, &cross, &gcond, None);
        out.eval();
        assert_eq!(out.shape(), &[b, IO_CHANNELS, t_lat]);
        let flat_sum = out.abs().sum(None);
        flat_sum.eval();
        let s = flat_sum.item_f32();
        assert!(s.is_finite(), "forward output is not finite: sum(abs)={s}");
    }

    // ── Real-weight tests: full-model weight-load completeness + forward
    //    parity against the real Python reference ──────────────────────────
    //
    // Gated on real, large (~2.9GB weights + a small fixtures file) local
    // artifacts that aren't checked into git. Generate them with (both run
    // under the stable-audio-3 mlx venv, cwd = that mlx/ dir):
    //
    //   scripts/sa3_spike/convert_dit_to_safetensors.py  -> dit_medium_f16.safetensors
    //   scripts/sa3_spike/gen_dit_fixtures.py             -> dit_fixtures.safetensors
    //
    // Both default to `~/.cache/pmetal-sa3-spike/`, overridable via
    // `SA3_DIT_WEIGHTS` / `SA3_DIT_FIXTURES`. Skips cleanly (doesn't fail)
    // when absent, mirroring the Phase 0 spike's own `SA3_SPIKE_FIXTURES`
    // gating pattern.

    fn sa3_dit_weights_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("SA3_DIT_WEIGHTS") {
            return Some(std::path::PathBuf::from(p));
        }
        let home = std::env::var("HOME").ok()?;
        let default =
            std::path::PathBuf::from(home).join(".cache/pmetal-sa3-spike/dit_medium_f16.safetensors");
        if default.exists() { Some(default) } else { None }
    }

    fn sa3_dit_fixtures_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("SA3_DIT_FIXTURES") {
            return Some(std::path::PathBuf::from(p));
        }
        let home = std::env::var("HOME").ok()?;
        let default =
            std::path::PathBuf::from(home).join(".cache/pmetal-sa3-spike/dit_fixtures.safetensors");
        if default.exists() { Some(default) } else { None }
    }

    fn load_shard_map(path: &std::path::Path) -> HashMap<String, Array> {
        let path_str = path.to_str().expect("fixture path is valid UTF-8");
        let pairs = pmetal_bridge::inline_array::load_safetensors_shard(path_str)
            .unwrap_or_else(|| panic!("failed to load safetensors shard at {path:?}"));
        pairs.into_iter().collect()
    }

    /// Loads real weights once and returns both the raw load report AND the
    /// fully-loaded model, so the two tests below don't each pay the ~2.9GB
    /// load cost independently when run together (`cargo test` runs them in
    /// separate processes by default anyway, but keeping the helper shared
    /// avoids duplicating the load/upconvert logic).
    fn load_real_sa3_dit() -> Option<(Sa3Dit, crate::loader::Sa3WeightLoadReport)> {
        let weights_path = sa3_dit_weights_path()?;
        eprintln!("Loading real SA3 DiT weights from {weights_path:?} ...");
        let raw = load_shard_map(&weights_path);
        let weights_f32 = upconvert_to_f32(raw);
        let mut model = Sa3Dit::new().expect("build Sa3Dit");
        let report = crate::loader::load_sa3_dit_weights(&mut model, &weights_f32)
            .expect("SA3 DiT weight load must be complete with zero skips");
        Some((model, report))
    }

    #[test]
    fn sa3_dit_weight_load_is_complete_with_zero_skips() {
        let Some((_model, report)) = load_real_sa3_dit() else {
            eprintln!(
                "SA3_DIT_WEIGHTS not set and no default found — skipping. Generate with \
                 scripts/sa3_spike/convert_dit_to_safetensors.py."
            );
            return;
        };
        println!(
            "SA3 DiT weight load report: checkpoint_keys_total={} consumed={} \
             skipped_known={:?} rust_params_total={} rust_params_filled={}",
            report.checkpoint_keys_total,
            report.checkpoint_keys_consumed,
            report.checkpoint_keys_skipped_known,
            report.rust_params_total,
            report.rust_params_filled
        );
        assert_eq!(report.checkpoint_keys_total, 525);
        assert_eq!(report.checkpoint_keys_consumed, 521);
        assert_eq!(report.checkpoint_keys_skipped_known.len(), 4);
        assert_eq!(report.rust_params_total, 521);
        assert_eq!(report.rust_params_filled, 521);
    }

    #[test]
    fn sa3_dit_forward_matches_python_reference_on_real_weights() {
        let Some((model, _report)) = load_real_sa3_dit() else {
            eprintln!("SA3_DIT_WEIGHTS not set — skipping sa3_dit_forward_matches_python_reference_on_real_weights.");
            return;
        };
        let Some(fixtures_path) = sa3_dit_fixtures_path() else {
            eprintln!(
                "SA3_DIT_FIXTURES not set and no default found — skipping. Generate with \
                 scripts/sa3_spike/gen_dit_fixtures.py."
            );
            return;
        };

        let raw = load_shard_map(&fixtures_path);
        let fixtures = upconvert_to_f32(raw);

        let x = fixtures.get("x").expect("fixture has x").clone();
        let t = fixtures.get("t").expect("fixture has t").clone();
        let cross = fixtures
            .get("cross_attn_cond_raw")
            .expect("fixture has cross_attn_cond_raw")
            .clone();
        let gcond = fixtures
            .get("global_cond_raw")
            .expect("fixture has global_cond_raw")
            .clone();
        let expected = fixtures
            .get("expected_output")
            .expect("fixture has expected_output")
            .clone();

        let out = model.forward(&x, &t, &cross, &gcond, None);
        out.eval();

        assert_eq!(out.shape(), expected.shape(), "output shape mismatch");
        let diff = max_abs_diff(&out, &expected);
        println!("SA3 DiT full forward max_abs_diff vs Python reference = {diff}");
        assert!(diff < 1e-3, "SA3 DiT forward parity failed: max_abs_diff={diff} (limit 1e-3)");
    }
}
