//! Stable Audio 3 (SA3) medium DiT — LoRA/DoRA wrapper.
//!
//! **Phase 2** of the local SA3 LoRA/DoRA-training project (see the plan at
//! `~/.claude/plans/how-hard-would-it-zazzy-bentley.md`). Wraps every one of
//! the 228 hand-verified LoRA target `Linear` layers in
//! `pmetal_models::architectures::stable_audio3::Sa3Dit` (the Phase 1 port)
//! with [`LinearAdapter`], leaving base weights frozen and everything else
//! (RMSNorms, the `to_scale_shift_gate`/`memory_tokens` buffers, the
//! deterministic timestep-feature buffer) carried through unchanged.
//!
//! # The 228 targets
//!
//! Per transformer block (×24 = 216): `self_attn.{to_qkv,to_out}`,
//! `cross_attn.{to_q,to_kv,to_out}`, `ff.{proj,out}`,
//! `to_local_embed.{fc1,fc2}` — 9 per block. Plus 12 top-level:
//! `preprocess_conv`, `postprocess_conv`, `to_cond_embed.{fc1,fc2}`,
//! `to_global_embed.{fc1,fc2}`, `to_timestep_embed.{fc1,fc2}`, `project_in`,
//! `project_out`, `global_cond_embedder.{fc1,fc2}`. No RMSNorms get LoRA.
//!
//! # Module-tree mapping to the base
//!
//! `Sa3Dit`'s `MlpNoBias` (used for `to_cond_embed`/`to_global_embed`),
//! `MlpBias` (used for `to_timestep_embed`/`global_cond_embedder`), and
//! `LocalEmbedSeq` (used for `to_local_embed`) are three distinct Rust types
//! in the base file that all happen to share the exact same shape — a
//! `fc1 -> SiLU -> fc2` pair, both `Linear`. Rather than tripling that
//! forward/constructor logic, this file collapses them into one shared
//! [`MlpLora`] and re-exposes it under the base's own per-site names via
//! type aliases ([`MlpNoBiasLora`], [`MlpBiasLora`], [`LocalEmbedSeqLora`])
//! so the module tree below still mirrors `Sa3Dit` 1:1 by name.
//!
//! `to_heads`/`from_heads` are private helpers in the base file (not `pub`,
//! and Phase 1 is frozen/independently-verified — not touched here), so they
//! are duplicated locally below rather than modifying that file.
//!
//! # `forward()` return type
//!
//! Unlike `Sa3Dit::forward()` (which returns a plain `Array`), every
//! `*Lora::forward()` here returns `Result<Array, LoraError>` — the same
//! deviation every other `pmetal-lora` architecture file makes (see e.g.
//! `llama_lora::LlamaLoraModel::forward`), because `LinearAdapter::forward`
//! is itself fallible (LoRA-dropout sampling can error). Otherwise every
//! `forward()` below is structurally identical to its `Sa3Dit` counterpart.
//!
//! # DoRA exact-norm requirement
//!
//! Every target here calls [`LinearAdapter::forward_exact`], never
//! `LinearAdapter::forward`. The latter's DoRA path uses `dora.rs`'s
//! documented `||W||_col`-only approximation (fast, but drifts from the
//! exact merged weight as the adapter strengthens); `forward_exact` computes
//! the norm on `V = W + scale*(B@A)`, matching
//! `/Users/emiliosanchez-harris/Mosh/service/sa3/lora_merge.py::apply_dora`
//! and `DoraLinear::merge()` bit-for-bit. This is load-bearing for Phase 5
//! (checkpoint export): training-time forward must match Mosh's production
//! merge math exactly, not approximately. For plain LoRA (non-DoRA),
//! `forward_exact` and `forward` are identical (no norm term).

use pmetal_bridge::compat::{Array, Dtype, Exception, nn, ops};
use pmetal_bridge::impl_module_params;
use pmetal_core::LoraConfig;

use pmetal_models::architectures::stable_audio3::{
    self as base, COND_TOKEN_DIM, DEPTH, EMBED_DIM, FF_INNER, GLOBAL_COND_DIM, IO_CHANNELS,
    LOCAL_ADD_COND_DIM, NUM_HEADS, NUM_MEMORY_TOKENS, ROPE_BASE, ROPE_DIMS, TIMESTEP_FEAT_DIM,
    modulate_gate, modulate_scale_shift, split_scale_shift_gate,
};

use crate::dora::DoraLinear;
use crate::lora::{LinearAdapter, LoraError, LoraLinear};

// ── Small local duplicates of Sa3Dit's private head-reshape helpers ────────
//
// `base::to_heads`/`base::from_heads` are intentionally not `pub` (Phase 1
// is frozen and independently verified — not touched here). Identical to
// the base file's own private helpers.

fn to_heads(x: &Array, batch: i32, seq: i32) -> Array {
    x.reshape(&[batch, seq, NUM_HEADS, base::HEAD_DIM])
        .transpose_axes(&[0, 2, 1, 3])
}

fn from_heads(x: &Array, batch: i32, seq: i32) -> Array {
    x.transpose_axes(&[0, 2, 1, 3]).reshape(&[batch, seq, EMBED_DIM])
}

// ── Base-weight -> LinearAdapter helper ─────────────────────────────────────

/// Wrap one frozen base `Linear` as a [`LinearAdapter`], honoring the parts
/// of `config` that `LoraLinear::from_linear`/`DoraLinear::from_linear`
/// don't already apply on their own (`dropout`, `init_lora_weights`).
///
/// Deliberately does **not** consult `config.target_modules` — unlike a
/// general text-LLM architecture (where a subset of q/k/v/o/gate/up/down may
/// be selected), SA3's target set is architecturally fixed at all 228
/// hand-verified layers (see the module doc comment and the project plan);
/// there is no notion of a config-selectable subset here.
fn linear_adapter_from_base(
    base_linear: &nn::Linear,
    config: &LoraConfig,
) -> Result<LinearAdapter, LoraError> {
    let rank = config.r as i32;
    let mut adapter = if config.use_dora {
        LinearAdapter::Dora(DoraLinear::from_linear(
            base_linear,
            rank,
            config.alpha,
            config.use_rslora,
        )?)
    } else {
        LinearAdapter::Lora(LoraLinear::from_linear(
            base_linear,
            rank,
            config.alpha,
            config.use_rslora,
        )?)
    };

    match &mut adapter {
        LinearAdapter::Lora(l) => {
            l.lora_dropout = config.dropout;
            if !config.init_lora_weights && l.rank > 0 {
                let bound = (1.0_f32 / l.rank as f32).sqrt();
                l.lora_b = pmetal_bridge::compat::random::uniform_range(
                    -bound,
                    bound,
                    &[l.out_features, l.rank],
                    Dtype::Float32,
                );
            }
        }
        LinearAdapter::Dora(d) => {
            d.lora_dropout = config.dropout;
            if !config.init_lora_weights && d.rank > 0 {
                let bound = (1.0_f32 / d.rank as f32).sqrt();
                d.lora_b = pmetal_bridge::compat::random::uniform_range(
                    -bound,
                    bound,
                    &[d.out_features, d.rank],
                    Dtype::Float32,
                );
            }
        }
    }

    Ok(adapter)
}

// ── MlpLora (stands in for MlpNoBias / MlpBias / LocalEmbedSeq) ────────────

/// `fc1 -> SiLU -> fc2`, both LoRA/DoRA-adaptable. See the module doc
/// comment for why this one struct stands in for three base types.
#[derive(Debug)]
pub struct MlpLora {
    pub fc1: LinearAdapter,
    pub fc2: LinearAdapter,
}

/// Stands in for `stable_audio3::MlpNoBias` (`to_cond_embed`/`to_global_embed`).
pub type MlpNoBiasLora = MlpLora;
/// Stands in for `stable_audio3::MlpBias` (`to_timestep_embed`/`global_cond_embedder`).
pub type MlpBiasLora = MlpLora;
/// Stands in for `stable_audio3::LocalEmbedSeq` (per-block `to_local_embed`).
pub type LocalEmbedSeqLora = MlpLora;

impl MlpLora {
    pub fn from_base(
        fc1: &nn::Linear,
        fc2: &nn::Linear,
        config: &LoraConfig,
    ) -> Result<Self, LoraError> {
        Ok(Self {
            fc1: linear_adapter_from_base(fc1, config)?,
            fc2: linear_adapter_from_base(fc2, config)?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, LoraError> {
        let h = self.fc1.forward_exact(x)?;
        let h = nn::silu(&h);
        self.fc2.forward_exact(&h)
    }

    pub fn num_trainable_params(&self) -> usize {
        self.fc1.num_trainable_params() + self.fc2.num_trainable_params()
    }
}

// Only `fc1`/`fc2` (both `LinearAdapter`) are trainable — matches
// `num_trainable_params` above. See the module-level doc comment on
// `LinearAdapter`'s own `ModuleParameters` impl (`lora.rs`) for why this
// tree only ever contains LoRA/DoRA leaves, never frozen weights.
impl_module_params!(MlpLora; fc1, fc2);

// ── DifferentialSelfAttentionLora ───────────────────────────────────────────

#[derive(Debug)]
pub struct DifferentialSelfAttentionLora {
    pub to_qkv: LinearAdapter,
    pub to_out: LinearAdapter,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub scale: f32,
}

impl DifferentialSelfAttentionLora {
    pub fn from_base(
        base_attn: &base::DifferentialSelfAttention,
        config: &LoraConfig,
    ) -> Result<Self, LoraError> {
        Ok(Self {
            to_qkv: linear_adapter_from_base(&base_attn.to_qkv, config)?,
            to_out: linear_adapter_from_base(&base_attn.to_out, config)?,
            q_norm: base_attn.q_norm.clone(),
            k_norm: base_attn.k_norm.clone(),
            scale: base_attn.scale,
        })
    }

    /// `x: [B, T, EMBED_DIM] -> [B, T, EMBED_DIM]`. Structurally identical to
    /// `DifferentialSelfAttention::forward` — see that method for the op
    /// sequence rationale.
    pub fn forward(&mut self, x: &Array) -> Result<Array, LoraError> {
        let shape = x.shape();
        let (b, t) = (shape[0], shape[1]);

        let qkv = self.to_qkv.forward_exact(x)?; // [B, T, 5E]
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

        let q = q.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let k = k.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let q_diff = q_diff.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);
        let k_diff = k_diff.rope(ROPE_DIMS, false, ROPE_BASE, 1.0, 0);

        let out_main = q.sdpa(&k, &v, self.scale, "");
        let out_diff = q_diff.sdpa(&k_diff, &v, self.scale, "");
        let out = out_main.subtract(&out_diff);

        let out = from_heads(&out, b, t);
        self.to_out.forward_exact(&out)
    }

    pub fn num_trainable_params(&self) -> usize {
        self.to_qkv.num_trainable_params() + self.to_out.num_trainable_params()
    }
}

impl_module_params!(DifferentialSelfAttentionLora; to_qkv, to_out);

// ── DifferentialCrossAttentionLora ──────────────────────────────────────────

#[derive(Debug)]
pub struct DifferentialCrossAttentionLora {
    pub to_q: LinearAdapter,
    pub to_kv: LinearAdapter,
    pub to_out: LinearAdapter,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub scale: f32,
}

impl DifferentialCrossAttentionLora {
    pub fn from_base(
        base_attn: &base::DifferentialCrossAttention,
        config: &LoraConfig,
    ) -> Result<Self, LoraError> {
        Ok(Self {
            to_q: linear_adapter_from_base(&base_attn.to_q, config)?,
            to_kv: linear_adapter_from_base(&base_attn.to_kv, config)?,
            to_out: linear_adapter_from_base(&base_attn.to_out, config)?,
            q_norm: base_attn.q_norm.clone(),
            k_norm: base_attn.k_norm.clone(),
            scale: base_attn.scale,
        })
    }

    /// `x: [B, Tx, EMBED_DIM]`, `context: [B, Tc, EMBED_DIM]` -> `[B, Tx, EMBED_DIM]`.
    pub fn forward(&mut self, x: &Array, context: &Array) -> Result<Array, LoraError> {
        let x_shape = x.shape();
        let (b, tx) = (x_shape[0], x_shape[1]);
        let tc = context.shape()[1];

        let q_proj = self.to_q.forward_exact(x)?; // [B, Tx, 2E]
        let q_parts = ops::split(&q_proj, 2, -1);
        let q = to_heads(&q_parts[0], b, tx);
        let q_diff = to_heads(&q_parts[1], b, tx);

        let kv_proj = self.to_kv.forward_exact(context)?; // [B, Tc, 3E]
        let kv_parts = ops::split(&kv_proj, 3, -1);
        let k = to_heads(&kv_parts[0], b, tc);
        let k_diff = to_heads(&kv_parts[1], b, tc);
        let v = to_heads(&kv_parts[2], b, tc);

        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);
        let q_diff = self.q_norm.forward(&q_diff);
        let k_diff = self.k_norm.forward(&k_diff);

        // No RoPE on cross-attention (matches the base).
        let out_main = q.sdpa(&k, &v, self.scale, "");
        let out_diff = q_diff.sdpa(&k_diff, &v, self.scale, "");
        let out = out_main.subtract(&out_diff);

        let out = from_heads(&out, b, tx);
        self.to_out.forward_exact(&out)
    }

    pub fn num_trainable_params(&self) -> usize {
        self.to_q.num_trainable_params()
            + self.to_kv.num_trainable_params()
            + self.to_out.num_trainable_params()
    }
}

impl_module_params!(DifferentialCrossAttentionLora; to_q, to_kv, to_out);

// ── FeedForwardLora ──────────────────────────────────────────────────────────

#[derive(Debug)]
pub struct FeedForwardLora {
    pub proj: LinearAdapter,
    pub out: LinearAdapter,
}

impl FeedForwardLora {
    pub fn from_base(base_ff: &base::FeedForward, config: &LoraConfig) -> Result<Self, LoraError> {
        Ok(Self {
            proj: linear_adapter_from_base(&base_ff.proj, config)?,
            out: linear_adapter_from_base(&base_ff.out, config)?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, LoraError> {
        let projected = self.proj.forward_exact(x)?; // [B, T, 2*FF_INNER]
        let parts = ops::split(&projected, 2, -1);
        let value = &parts[0];
        let gate = &parts[1];
        let gated = value.multiply(&nn::silu(gate));
        self.out.forward_exact(&gated)
    }

    pub fn num_trainable_params(&self) -> usize {
        self.proj.num_trainable_params() + self.out.num_trainable_params()
    }
}

impl_module_params!(FeedForwardLora; proj, out);

// ── TransformerBlockLora ─────────────────────────────────────────────────────

#[derive(Debug)]
pub struct TransformerBlockLora {
    pub pre_norm: nn::RmsNorm,
    pub self_attn: DifferentialSelfAttentionLora,
    pub cross_attend_norm: nn::RmsNorm,
    pub cross_attn: DifferentialCrossAttentionLora,
    pub ff_norm: nn::RmsNorm,
    pub ff: FeedForwardLora,
    /// Frozen, carried through unchanged (not a LoRA target — see the module
    /// doc comment and the plan's target list).
    pub to_scale_shift_gate: Array,
    pub to_local_embed: LocalEmbedSeqLora,
}

impl TransformerBlockLora {
    pub fn from_base(
        base_block: &base::TransformerBlock,
        config: &LoraConfig,
    ) -> Result<Self, LoraError> {
        Ok(Self {
            pre_norm: base_block.pre_norm.clone(),
            self_attn: DifferentialSelfAttentionLora::from_base(&base_block.self_attn, config)?,
            cross_attend_norm: base_block.cross_attend_norm.clone(),
            cross_attn: DifferentialCrossAttentionLora::from_base(&base_block.cross_attn, config)?,
            ff_norm: base_block.ff_norm.clone(),
            ff: FeedForwardLora::from_base(&base_block.ff, config)?,
            to_scale_shift_gate: base_block.to_scale_shift_gate.clone(),
            to_local_embed: LocalEmbedSeqLora::from_base(
                &base_block.to_local_embed.fc1,
                &base_block.to_local_embed.fc2,
                config,
            )?,
        })
    }

    /// Structurally identical to `TransformerBlock::forward` — see that
    /// method for the modulation-order rationale.
    pub fn forward(
        &mut self,
        x: &Array,
        context: &Array,
        global_cond: &Array,
        local_emb_padded: &Array,
    ) -> Result<Array, LoraError> {
        let ss = self.to_scale_shift_gate.add(global_cond).expand_dims(1);
        let ssg = split_scale_shift_gate(&ss);

        let residual = x.clone();
        let h = self.pre_norm.forward(x);
        let h = modulate_scale_shift(&h, &ssg.scale_self, &ssg.shift_self);
        let h = self.self_attn.forward(&h)?;
        let h = modulate_gate(&h, &ssg.gate_self);
        let x = h.add(&residual);

        // Cross-attn is NOT modulated by scale/shift/gate (matches the base).
        let cross_normed = self.cross_attend_norm.forward(&x);
        let cross_out = self.cross_attn.forward(&cross_normed, context)?;
        let x = x.add(&cross_out);

        let x = x.add(local_emb_padded);

        let residual = x.clone();
        let h = self.ff_norm.forward(&x);
        let h = modulate_scale_shift(&h, &ssg.scale_ff, &ssg.shift_ff);
        let h = self.ff.forward(&h)?;
        let h = modulate_gate(&h, &ssg.gate_ff);
        Ok(h.add(&residual))
    }

    pub fn num_trainable_params(&self) -> usize {
        self.self_attn.num_trainable_params()
            + self.cross_attn.num_trainable_params()
            + self.ff.num_trainable_params()
            + self.to_local_embed.num_trainable_params()
    }
}

// `to_scale_shift_gate` (frozen `Array`) and the three `RmsNorm`s are
// deliberately NOT listed — matches `num_trainable_params` above, which
// also excludes them.
impl_module_params!(TransformerBlockLora; self_attn, cross_attn, ff, to_local_embed);

// ── ContinuousTransformerLora ────────────────────────────────────────────────

#[derive(Debug)]
pub struct ContinuousTransformerLora {
    pub project_in: LinearAdapter,
    pub project_out: LinearAdapter,
    /// Frozen, carried through unchanged.
    pub memory_tokens: Array,
    pub global_cond_embedder: MlpBiasLora,
    pub layers: Vec<TransformerBlockLora>,
}

impl ContinuousTransformerLora {
    pub fn from_base(
        base_transformer: &base::ContinuousTransformer,
        config: &LoraConfig,
    ) -> Result<Self, LoraError> {
        let layers = base_transformer
            .layers
            .iter()
            .map(|l| TransformerBlockLora::from_base(l, config))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            project_in: linear_adapter_from_base(&base_transformer.project_in, config)?,
            project_out: linear_adapter_from_base(&base_transformer.project_out, config)?,
            memory_tokens: base_transformer.memory_tokens.clone(),
            global_cond_embedder: MlpBiasLora::from_base(
                &base_transformer.global_cond_embedder.fc1,
                &base_transformer.global_cond_embedder.fc2,
                config,
            )?,
            layers,
        })
    }

    /// Structurally identical to `ContinuousTransformer::forward`.
    pub fn forward(
        &mut self,
        x: &Array,
        context: &Array,
        global_embed: &Array,
        local_add_cond_zeros: &Array,
    ) -> Result<Array, LoraError> {
        let b = x.shape()[0];
        let x = self.project_in.forward_exact(x)?; // [B, T, EMBED_DIM]

        let mem = self
            .memory_tokens
            .expand_dims(0)
            .broadcast_to(&[b, NUM_MEMORY_TOKENS, EMBED_DIM]);
        let mut x = ops::concatenate_axis(&[&mem, &x], 1); // [B, NUM_MEMORY_TOKENS+T, EMBED_DIM]

        let global_cond = self.global_cond_embedder.forward(global_embed)?; // [B, 6*EMBED_DIM]

        // Identical every iteration — hoisted out of the 24-block loop
        // (mirrors `ContinuousTransformer::forward`; ~24 fewer graph
        // nodes/step against the Metal resource-ID ceiling).
        let pad = ops::zeros(&[b, NUM_MEMORY_TOKENS, EMBED_DIM], Dtype::Float32);
        for layer in &mut self.layers {
            let local_emb = layer.to_local_embed.forward(local_add_cond_zeros)?; // [B, T, EMBED_DIM]
            let local_emb_padded = ops::concatenate_axis(&[&pad, &local_emb], 1);
            x = layer.forward(&x, context, &global_cond, &local_emb_padded)?;
        }

        let seq_len = x.shape()[1];
        let content = ops::slice_axis(&x, 1, NUM_MEMORY_TOKENS, seq_len); // drop memory tokens
        self.project_out.forward_exact(&content)
    }

    pub fn num_trainable_params(&self) -> usize {
        self.project_in.num_trainable_params()
            + self.project_out.num_trainable_params()
            + self.global_cond_embedder.num_trainable_params()
            + self
                .layers
                .iter()
                .map(TransformerBlockLora::num_trainable_params)
                .sum::<usize>()
    }
}

// `memory_tokens` (frozen `Array`) is deliberately NOT listed.
impl_module_params!(
    ContinuousTransformerLora;
    project_in,
    project_out,
    global_cond_embedder,
    layers
);

// ── Sa3DitLora ────────────────────────────────────────────────────────────────

/// LoRA/DoRA-wrapped SA3-medium DiT. Mirrors
/// `pmetal_models::architectures::stable_audio3::Sa3Dit`'s module tree
/// field-for-field; see the module doc comment for the 228-target list and
/// the `MlpLora` consolidation.
#[derive(Debug)]
pub struct Sa3DitLora {
    pub preprocess_conv: LinearAdapter,
    pub postprocess_conv: LinearAdapter,
    pub to_cond_embed: MlpNoBiasLora,
    pub to_global_embed: MlpNoBiasLora,
    pub to_timestep_embed: MlpBiasLora,
    pub transformer: ContinuousTransformerLora,
    /// Deterministic, non-learnable — never wrapped (see
    /// `stable_audio3::ExpoFourierFeatures`'s own doc comment).
    pub timestep_features: base::ExpoFourierFeatures,
}

impl Sa3DitLora {
    /// Wrap every one of the 228 LoRA-target layers in `base` with a fresh
    /// [`LinearAdapter`] (frozen copy of the base weight + a rank-`config.r`
    /// LoRA/DoRA adapter, zero-initialized `lora_b` by default — the
    /// standard "LoRA is a no-op at init" convention, matching how
    /// `LoraLinear`/`DoraLinear::from_linear` already behave). Everything
    /// else (norms, buffers, the timestep-feature module) is carried through
    /// unchanged.
    ///
    /// Takes `base` by reference (rather than by value, as the project plan
    /// sketches) so that callers can run `Sa3Dit::forward` on the identical,
    /// unmoved base model for numerical-parity comparisons (see
    /// `tests::lora_init_zero_matches_plain_forward` below) without an extra
    /// full-model clone — `Array`/`nn::Linear`/`nn::RmsNorm` are internally
    /// refcounted, so per-field `.clone()` here is cheap either way.
    pub fn from_base(base_model: &base::Sa3Dit, config: &LoraConfig) -> Result<Self, LoraError> {
        Ok(Self {
            preprocess_conv: linear_adapter_from_base(&base_model.preprocess_conv, config)?,
            postprocess_conv: linear_adapter_from_base(&base_model.postprocess_conv, config)?,
            to_cond_embed: MlpNoBiasLora::from_base(
                &base_model.to_cond_embed.fc1,
                &base_model.to_cond_embed.fc2,
                config,
            )?,
            to_global_embed: MlpNoBiasLora::from_base(
                &base_model.to_global_embed.fc1,
                &base_model.to_global_embed.fc2,
                config,
            )?,
            to_timestep_embed: MlpBiasLora::from_base(
                &base_model.to_timestep_embed.fc1,
                &base_model.to_timestep_embed.fc2,
                config,
            )?,
            transformer: ContinuousTransformerLora::from_base(&base_model.transformer, config)?,
            timestep_features: base::ExpoFourierFeatures {
                freqs: base_model.timestep_features.freqs.clone(),
            },
        })
    }

    /// Matches `Sa3Dit::forward`'s argument list exactly; see the module doc
    /// comment for why the return type is `Result` here.
    pub fn forward(
        &mut self,
        x: &Array,
        t: &Array,
        cross_attn_cond_raw: &Array,
        global_cond_raw: &Array,
        local_add_cond: Option<&Array>,
    ) -> Result<Array, LoraError> {
        let shape = x.shape();
        let (b, t_lat) = (shape[0], shape[2]);

        let context = self.to_cond_embed.forward(cross_attn_cond_raw)?; // [B, 257, EMBED_DIM]
        let global_pre = self.to_global_embed.forward(global_cond_raw)?; // [B, EMBED_DIM]

        let tf = self.timestep_features.forward(t); // [B, TIMESTEP_FEAT_DIM]
        let t_embed = self.to_timestep_embed.forward(&tf)?; // [B, EMBED_DIM]

        let global_embed = global_pre.add(&t_embed);

        // preprocess_conv + residual on channels-LAST input.
        let x_lc = x.transpose_axes(&[0, 2, 1]); // [B, T, IO_CHANNELS]
        let x_pp = self.preprocess_conv.forward_exact(&x_lc)?.add(&x_lc);

        let local = match local_add_cond {
            Some(l) => l.clone(),
            None => ops::zeros(&[b, t_lat, LOCAL_ADD_COND_DIM], Dtype::Float32),
        };

        let h = self.transformer.forward(&x_pp, &context, &global_embed, &local)?; // [B, T, IO_CHANNELS]

        let out = self.postprocess_conv.forward_exact(&h)?.add(&h);
        Ok(out.transpose_axes(&[0, 2, 1])) // back to [B, IO_CHANNELS, T]
    }

    /// Total trainable (LoRA/DoRA) parameter count across all 228 targets.
    pub fn num_trainable_params(&self) -> usize {
        self.preprocess_conv.num_trainable_params()
            + self.postprocess_conv.num_trainable_params()
            + self.to_cond_embed.num_trainable_params()
            + self.to_global_embed.num_trainable_params()
            + self.to_timestep_embed.num_trainable_params()
            + self.transformer.num_trainable_params()
    }

    /// Set training mode (controls LoRA dropout) on every one of the 228
    /// target layers, matching `LinearAdapter::set_training`'s per-layer
    /// scope. `Sa3DitLora` has no other dropout-bearing submodule.
    pub fn set_training(&mut self, training: bool) {
        self.preprocess_conv.set_training(training);
        self.postprocess_conv.set_training(training);
        self.to_cond_embed.fc1.set_training(training);
        self.to_cond_embed.fc2.set_training(training);
        self.to_global_embed.fc1.set_training(training);
        self.to_global_embed.fc2.set_training(training);
        self.to_timestep_embed.fc1.set_training(training);
        self.to_timestep_embed.fc2.set_training(training);
        self.transformer.project_in.set_training(training);
        self.transformer.project_out.set_training(training);
        self.transformer.global_cond_embedder.fc1.set_training(training);
        self.transformer.global_cond_embedder.fc2.set_training(training);
        for layer in &mut self.transformer.layers {
            layer.self_attn.to_qkv.set_training(training);
            layer.self_attn.to_out.set_training(training);
            layer.cross_attn.to_q.set_training(training);
            layer.cross_attn.to_kv.set_training(training);
            layer.cross_attn.to_out.set_training(training);
            layer.ff.proj.set_training(training);
            layer.ff.out.set_training(training);
            layer.to_local_embed.fc1.set_training(training);
            layer.to_local_embed.fc2.set_training(training);
        }
    }

    /// Merge every target's LoRA/DoRA weights into its frozen base weight
    /// (irreversible — see `LinearAdapter::merge`/`DoraLinear::merge`).
    pub fn merge_lora(&mut self) -> Result<(), LoraError> {
        self.preprocess_conv.merge()?;
        self.postprocess_conv.merge()?;
        self.to_cond_embed.fc1.merge()?;
        self.to_cond_embed.fc2.merge()?;
        self.to_global_embed.fc1.merge()?;
        self.to_global_embed.fc2.merge()?;
        self.to_timestep_embed.fc1.merge()?;
        self.to_timestep_embed.fc2.merge()?;
        self.transformer.project_in.merge()?;
        self.transformer.project_out.merge()?;
        self.transformer.global_cond_embedder.fc1.merge()?;
        self.transformer.global_cond_embedder.fc2.merge()?;
        for layer in &mut self.transformer.layers {
            layer.self_attn.to_qkv.merge()?;
            layer.self_attn.to_out.merge()?;
            layer.cross_attn.to_q.merge()?;
            layer.cross_attn.to_kv.merge()?;
            layer.cross_attn.to_out.merge()?;
            layer.ff.proj.merge()?;
            layer.ff.out.merge()?;
            layer.to_local_embed.fc1.merge()?;
            layer.to_local_embed.fc2.merge()?;
        }
        Ok(())
    }
}

// `timestep_features` (deterministic, non-learnable — see
// `ExpoFourierFeatures`'s own doc comment in the base file) is deliberately
// NOT listed, matching `num_trainable_params`/`set_training` above. This is
// what makes `Sa3DitLora` usable directly with `nn::value_and_grad` and
// `Optimizer::update` (`pmetal-bridge/src/compat/nn.rs` /
// `optimizers.rs`) — the training-loop pattern `lora_trainer.rs` already
// establishes for `LlamaLoraForCausalLM`.
impl_module_params!(
    Sa3DitLora;
    preprocess_conv,
    postprocess_conv,
    to_cond_embed,
    to_global_embed,
    to_timestep_embed,
    transformer
);

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_bridge::compat::random;
    use pmetal_models::architectures::stable_audio3::{Sa3Dit, max_abs_diff};

    fn random_forward_inputs(b: i32, t_lat: i32) -> (Array, Array, Array, Array) {
        let x = random::normal(&[b, IO_CHANNELS, t_lat], Dtype::Float32);
        let t = random::normal(&[b], Dtype::Float32);
        let cross = random::normal(&[b, 257, COND_TOKEN_DIM], Dtype::Float32);
        let gcond = random::normal(&[b, GLOBAL_COND_DIM], Dtype::Float32);
        (x, t, cross, gcond)
    }

    // ── Verification #1: LoRA-init-zero sanity check ───────────────────────
    //
    // With lora_b at its zero-init default, Sa3DitLora::forward() must match
    // plain Sa3Dit::forward() on the SAME base weights (same underlying
    // Array buffers — from_base takes `&Sa3Dit`, so nothing is re-randomized
    // between the two forward calls).

    #[test]
    fn lora_init_zero_matches_plain_forward() {
        random::seed(1234);
        let base_model = Sa3Dit::new().expect("build base Sa3Dit");

        let (x, t, cross, gcond) = random_forward_inputs(1, 8);

        let plain_out = base_model.forward(&x, &t, &cross, &gcond, None);
        plain_out.eval();

        let config = LoraConfig {
            r: 16,
            alpha: 16.0,
            use_dora: false,
            ..Default::default()
        };
        let mut wrapped =
            Sa3DitLora::from_base(&base_model, &config).expect("wrap Sa3Dit with LoRA");
        let wrapped_out = wrapped
            .forward(&x, &t, &cross, &gcond, None)
            .expect("wrapped forward");
        wrapped_out.eval();

        assert_eq!(plain_out.shape(), wrapped_out.shape());
        let diff = max_abs_diff(&plain_out, &wrapped_out);
        println!("LoRA-init-zero sanity: max_abs_diff = {diff}");
        assert!(
            diff < 1e-5,
            "LoRA-init-zero forward diverges from plain forward: max_abs_diff={diff}"
        );
    }

    /// Same check with `use_dora: true` — DoRA's magnitude vector is
    /// initialized to `||W||_row` exactly (base weight's own row norm), so
    /// at `lora_b=0` (V=W) the DoRA rescale is `magnitude / ||W||_row = 1`,
    /// i.e. still a no-op. Exercises the `forward_exact` DoRA path (not just
    /// the plain-LoRA path above).
    #[test]
    fn dora_init_zero_matches_plain_forward() {
        random::seed(5678);
        let base_model = Sa3Dit::new().expect("build base Sa3Dit");

        let (x, t, cross, gcond) = random_forward_inputs(1, 8);

        let plain_out = base_model.forward(&x, &t, &cross, &gcond, None);
        plain_out.eval();

        let config = LoraConfig {
            r: 16,
            alpha: 16.0,
            use_dora: true,
            ..Default::default()
        };
        let mut wrapped =
            Sa3DitLora::from_base(&base_model, &config).expect("wrap Sa3Dit with DoRA");
        let wrapped_out = wrapped
            .forward(&x, &t, &cross, &gcond, None)
            .expect("wrapped forward");
        wrapped_out.eval();

        let diff = max_abs_diff(&plain_out, &wrapped_out);
        println!("DoRA-init-zero sanity: max_abs_diff = {diff}");
        assert!(
            diff < 1e-5,
            "DoRA-init-zero forward diverges from plain forward: max_abs_diff={diff}"
        );
    }

    // ── Verification #4: trainable-parameter-count sanity ──────────────────
    //
    // Independently enumerates every one of the 228 targets' (in, out)
    // dims from the architecture's own constants (NOT by introspecting the
    // wrapped model), so this catches a target being silently skipped or
    // double-wrapped.

    fn expected_trainable_param_count(r: i32, use_dora: bool) -> usize {
        let per_target = |in_f: i32, out_f: i32| -> usize {
            let base = (r as usize) * (in_f as usize) + (out_f as usize) * (r as usize);
            base + if use_dora { out_f as usize } else { 0 }
        };

        // 9 targets per transformer block, x24 (dit_mlx_medium.py's per-block set).
        let per_block_targets: [(i32, i32); 9] = [
            (EMBED_DIM, 5 * EMBED_DIM),       // self_attn.to_qkv
            (EMBED_DIM, EMBED_DIM),           // self_attn.to_out
            (EMBED_DIM, 2 * EMBED_DIM),       // cross_attn.to_q
            (EMBED_DIM, 3 * EMBED_DIM),       // cross_attn.to_kv
            (EMBED_DIM, EMBED_DIM),           // cross_attn.to_out
            (EMBED_DIM, 2 * FF_INNER),        // ff.proj
            (FF_INNER, EMBED_DIM),            // ff.out
            (LOCAL_ADD_COND_DIM, EMBED_DIM),  // to_local_embed.fc1
            (EMBED_DIM, EMBED_DIM),           // to_local_embed.fc2
        ];
        let per_block_total: usize =
            per_block_targets.iter().map(|&(i, o)| per_target(i, o)).sum();

        // 12 top-level targets.
        let top_level_targets: [(i32, i32); 12] = [
            (IO_CHANNELS, IO_CHANNELS),      // preprocess_conv
            (IO_CHANNELS, IO_CHANNELS),      // postprocess_conv
            (COND_TOKEN_DIM, EMBED_DIM),     // to_cond_embed.fc1
            (EMBED_DIM, EMBED_DIM),          // to_cond_embed.fc2
            (GLOBAL_COND_DIM, EMBED_DIM),    // to_global_embed.fc1
            (EMBED_DIM, EMBED_DIM),          // to_global_embed.fc2
            (TIMESTEP_FEAT_DIM, EMBED_DIM),  // to_timestep_embed.fc1
            (EMBED_DIM, EMBED_DIM),          // to_timestep_embed.fc2
            (IO_CHANNELS, EMBED_DIM),        // project_in
            (EMBED_DIM, IO_CHANNELS),        // project_out
            (EMBED_DIM, EMBED_DIM),          // global_cond_embedder.fc1
            (EMBED_DIM, 6 * EMBED_DIM),      // global_cond_embedder.fc2
        ];
        let top_level_total: usize =
            top_level_targets.iter().map(|&(i, o)| per_target(i, o)).sum();

        per_block_total * DEPTH + top_level_total
    }

    #[test]
    fn trainable_param_count_matches_228_targets_formula() {
        random::seed(42);
        let base_model = Sa3Dit::new().expect("build base Sa3Dit");
        let config = LoraConfig {
            r: 16,
            alpha: 16.0,
            use_dora: true,
            ..Default::default()
        };
        let wrapped = Sa3DitLora::from_base(&base_model, &config).expect("wrap Sa3Dit with DoRA");

        let got = wrapped.num_trainable_params();
        let expected = expected_trainable_param_count(16, true);
        assert_eq!(
            got, expected,
            "trainable param count mismatch (r=16, dora=true): got {got}, expected {expected} \
             — a target may have been skipped or double-wrapped"
        );
    }

    #[test]
    fn trainable_param_count_matches_228_targets_formula_lora_only() {
        random::seed(43);
        let base_model = Sa3Dit::new().expect("build base Sa3Dit");
        let config = LoraConfig {
            r: 8,
            alpha: 16.0,
            use_dora: false,
            ..Default::default()
        };
        let wrapped = Sa3DitLora::from_base(&base_model, &config).expect("wrap Sa3Dit with LoRA");

        let got = wrapped.num_trainable_params();
        let expected = expected_trainable_param_count(8, false);
        assert_eq!(
            got, expected,
            "trainable param count mismatch (r=8, dora=false): got {got}, expected {expected}"
        );
    }

    // ── Structural smoke test: merge_lora doesn't error on a freshly wrapped model ──

    #[test]
    fn merge_lora_smoke_test() {
        random::seed(99);
        let base_model = Sa3Dit::new().expect("build base Sa3Dit");
        let config = LoraConfig {
            r: 4,
            alpha: 8.0,
            use_dora: true,
            ..Default::default()
        };
        let mut wrapped = Sa3DitLora::from_base(&base_model, &config).expect("wrap");
        wrapped.merge_lora().expect("merge_lora should not error");
    }
}
