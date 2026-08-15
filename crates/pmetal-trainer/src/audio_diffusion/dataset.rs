//! Rust-side reader for `scripts/sa3_precompute/precompute.py`'s output.
//!
//! # Precompute contract (verified against the local MLX SA3 reference —
//! see `precompute.py`'s module docstring for the full source citations)
//!
//! Each sample is one `<id>.safetensors` file (no batch dim) holding:
//!   - `latent`               `[256, T_lat]`  — VAE-encoded rectified-flow
//!                                              `x0` target (SAME-L, softnorm-
//!                                              normalized).
//!   - `cross_attn_cond_raw`  `[257, 768]`    — T5Gemma tokens (padding
//!                                              replaced by the learned
//!                                              padding_embedding) + 1
//!                                              appended seconds_total token.
//!                                              RAW — [`Sa3Dit::forward`]
//!                                              applies `to_cond_embed`
//!                                              itself.
//!   - `global_cond_raw`      `[768]`         — the seconds_total embedding
//!                                              alone (NOT pooled text).
//!                                              RAW — [`Sa3Dit::forward`]
//!                                              applies `to_global_embed`
//!                                              itself.
//!
//! `local_add_cond` is intentionally absent: standard (non-inpainting)
//! text-to-audio training passes `None`, which `Sa3Dit`/`Sa3DitLora`
//! broadcast to zeros internally (`dit_mlx_medium.py:374-375`).
//!
//! A sibling `manifest.json` (one JSON array, one object per sample) points
//! at each tensor file and carries the human-readable fields (prompt,
//! duration, T_lat) plus float `_sum` fields written by the precompute
//! script for round-trip verification (see the `dataset_loader_tests`
//! module below).
//!
//! [`Sa3Dit::forward`]: pmetal_models::architectures::stable_audio3::Sa3Dit::forward

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chacha20::ChaCha12Rng;
use pmetal_bridge::compat::Array;
use rand::SeedableRng;
use rand::seq::SliceRandom;

/// One row of `manifest.json`, as written by `scripts/sa3_precompute/precompute.py`.
///
/// `#[serde(default)]` on the verification-only fields keeps this reader
/// forward-compatible with a manifest that omits them (they're a precompute
/// convenience, not part of the training contract).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Sa3ManifestEntry {
    pub id: String,
    pub prompt: String,
    pub duration_seconds: f32,
    pub t_lat: usize,
    /// Path to the per-sample `.safetensors` file, relative to the
    /// directory `manifest.json` itself lives in.
    pub tensor_file: String,
    #[serde(default)]
    pub source_wav: Option<String>,
    #[serde(default)]
    pub latent_sum: Option<f32>,
    #[serde(default)]
    pub cross_attn_cond_raw_sum: Option<f32>,
    #[serde(default)]
    pub global_cond_raw_sum: Option<f32>,
}

/// One precomputed training sample, tensors loaded into MLX arrays. No
/// batch dim — [`Sa3DataLoader`] adds it when assembling a [`Sa3Batch`].
#[derive(Debug, Clone)]
pub struct Sa3PrecomputedSample {
    pub id: String,
    pub prompt: String,
    pub duration_seconds: f32,
    pub t_lat: usize,
    /// `[256, T_lat]`
    pub latent: Array,
    /// `[257, 768]`, raw (pre `to_cond_embed`)
    pub cross_attn_cond_raw: Array,
    /// `[768]`, raw (pre `to_global_embed`)
    pub global_cond_raw: Array,
}

/// A shuffled minibatch, stacked on a new leading batch axis. Field shapes
/// line up exactly with [`Sa3Dit::forward`](pmetal_models::architectures::stable_audio3::Sa3Dit::forward)'s
/// `x`/`cross_attn_cond_raw`/`global_cond_raw` args (pass `t` and
/// `local_add_cond` separately — `t` is a training-time-sampled rectified-flow
/// timestep, not a precompute concern, and `local_add_cond` is `None` for
/// vanilla text-to-audio training).
#[derive(Debug, Clone)]
pub struct Sa3Batch {
    pub ids: Vec<String>,
    /// `[B, 256, T_lat]` — every sample in one batch shares the same T_lat
    /// (see [`Sa3DataLoader`]'s bucketing note).
    pub latent: Array,
    /// `[B, 257, 768]`
    pub cross_attn_cond_raw: Array,
    /// `[B, 768]`
    pub global_cond_raw: Array,
    /// Per-sample true clip duration in seconds, from the manifest's
    /// `duration_seconds` (NOT assumed to be a constant 20.0 — verified
    /// 2026-08-13 against `bro-sa3-full/manifest.json`: 31/33 clips are
    /// exactly 20.0s, but one is 19.6s and one is 11.7s). This is the
    /// `seconds_total` the official trainer's `dist_shift` machinery keys
    /// off of (`training/diffusion.py::training_step`'s
    /// `effective_seq_len = ceil(seconds_total * sample_rate /
    /// downsampling_ratio)`) — see
    /// `loss::apply_dist_shift`/`apply_dist_shift_batch`. Length `B`,
    /// parallel to `ids`.
    pub duration_seconds: Vec<f32>,
}

/// Read and parse a precompute manifest (the plain JSON array
/// `precompute.py` writes — not JSONL, unlike most other `pmetal-trainer`
/// dataset readers, since precompute runs are batch/one-shot rather than
/// streamed).
pub fn load_manifest(manifest_path: impl AsRef<Path>) -> Result<Vec<Sa3ManifestEntry>> {
    let manifest_path = manifest_path.as_ref();
    let text = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("reading SA3 precompute manifest at {manifest_path:?}"))?;
    let entries: Vec<Sa3ManifestEntry> = serde_json::from_str(&text)
        .with_context(|| format!("parsing SA3 precompute manifest at {manifest_path:?}"))?;
    if entries.is_empty() {
        anyhow::bail!("SA3 precompute manifest at {manifest_path:?} has zero samples");
    }
    Ok(entries)
}

/// Load one sample's tensors from its `.safetensors` shard.
///
/// `base_dir` is the directory `manifest.json` lives in — `entry.tensor_file`
/// is resolved relative to it, matching how `precompute.py` writes the path.
///
/// Uses the exact same primitive `pmetal-models::loader` uses for the DiT
/// checkpoint and the Phase 1 parity fixtures
/// (`pmetal_bridge::inline_array::load_safetensors_shard`) — no new
/// file-format reader, per the plan.
pub fn load_sample(base_dir: &Path, entry: &Sa3ManifestEntry) -> Result<Sa3PrecomputedSample> {
    let tensor_path = base_dir.join(&entry.tensor_file);
    let tensor_path_str = tensor_path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("non-UTF8 tensor path: {tensor_path:?}"))?;

    let pairs = pmetal_bridge::inline_array::load_safetensors_shard(tensor_path_str)
        .ok_or_else(|| anyhow::anyhow!("failed to load safetensors shard at {tensor_path:?}"))?;
    let mut map: HashMap<String, Array> = pairs.into_iter().collect();

    let mut take = |key: &str| -> Result<Array> {
        map.remove(key)
            .ok_or_else(|| anyhow::anyhow!("{tensor_path:?} is missing required tensor {key:?}"))
    };
    let latent = take("latent")?;
    let cross_attn_cond_raw = take("cross_attn_cond_raw")?;
    let global_cond_raw = take("global_cond_raw")?;

    Ok(Sa3PrecomputedSample {
        id: entry.id.clone(),
        prompt: entry.prompt.clone(),
        duration_seconds: entry.duration_seconds,
        t_lat: entry.t_lat,
        latent,
        cross_attn_cond_raw,
        global_cond_raw,
    })
}

/// Shuffled-minibatch loader over a precomputed SA3 manifest.
///
/// Eagerly loads every sample's tensors into memory at construction —
/// appropriate for the small, local LoRA-training datasets this project
/// targets (tens to low hundreds of short clips at a few hundred KB each),
/// not a streaming/token-packing abstraction like `pmetal_data`'s.
///
/// **T_lat bucketing:** samples are grouped by their exact `t_lat` (latent
/// length) before batching, and a batch never mixes two different `t_lat`
/// values. This keeps [`Sa3Batch`] stacking a plain concatenate — no
/// padding, no loss mask — at the cost of needing same-duration clips to
/// share a batch. For a LoRA-training dataset built from clips trimmed to a
/// small set of fixed durations (the common case; see
/// `scripts/sa3_precompute/precompute.py`'s docstring), this is a
/// deliberate simplicity/generality tradeoff, not an oversight — a
/// padded/masked variable-length batcher is straightforward to add later if
/// a dataset actually needs it.
pub struct Sa3DataLoader {
    samples: Vec<Sa3PrecomputedSample>,
    /// Sample-id -> index into `samples`, built once at construction. Used
    /// by [`Self::restore_epoch_snapshot`] to re-resolve a checkpointed
    /// epoch's sample IDs back into this (possibly different-process)
    /// loader's own index space — robust to any load-order differences
    /// between processes, unlike persisting raw indices directly.
    id_index: HashMap<String, usize>,
    batch_size: usize,
    rng: ChaCha12Rng,
    /// The in-progress epoch's shuffled index groups, as produced by
    /// [`Self::shuffled_index_groups`] — populated lazily by
    /// [`Self::next_batch`] (or explicitly by [`Self::restore_epoch_snapshot`]
    /// on resume). Empty means "no epoch in progress yet."
    current_epoch: Vec<Vec<usize>>,
    /// How many of `current_epoch`'s groups have already been consumed via
    /// [`Self::next_batch`].
    position: usize,
}

impl Sa3DataLoader {
    /// Load every sample referenced by `manifest_path` and build a loader
    /// seeded for reproducible shuffling.
    pub fn from_manifest(
        manifest_path: impl AsRef<Path>,
        batch_size: usize,
        seed: u64,
    ) -> Result<Self> {
        anyhow::ensure!(batch_size > 0, "batch_size must be >= 1");
        let manifest_path = manifest_path.as_ref();
        let entries = load_manifest(manifest_path)?;
        let base_dir: PathBuf = manifest_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let mut samples = Vec::with_capacity(entries.len());
        for entry in &entries {
            let sample = load_sample(&base_dir, entry)
                .with_context(|| format!("loading SA3 precomputed sample {:?}", entry.id))?;
            samples.push(sample);
        }
        let id_index: HashMap<String, usize> =
            samples.iter().enumerate().map(|(i, s)| (s.id.clone(), i)).collect();
        anyhow::ensure!(
            id_index.len() == samples.len(),
            "SA3 precompute manifest has duplicate sample ids — every id must be unique for \
             faithful-resume epoch-snapshot round-tripping to be unambiguous"
        );

        Ok(Self {
            samples,
            id_index,
            batch_size,
            // `chacha20::ChaCha12Rng` — NOT `rand::rngs::StdRng` — so the
            // shuffle stream can be checkpointed/restored bit-exactly via
            // `rng_state`/`restore_rng_state`. Same algorithm as `StdRng`'s
            // own internal implementation (see `rng_state`'s module doc
            // comment), so this is a zero-behavior-change swap for any
            // fresh (non-resumed) run.
            rng: ChaCha12Rng::seed_from_u64(seed),
            current_epoch: Vec::new(),
            position: 0,
        })
    }

    /// Total sample count across every T_lat bucket.
    pub fn num_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Read-only access to the loaded samples (e.g. for a Phase-1-bridging
    /// smoke test that wants to forward exactly one real sample).
    pub fn samples(&self) -> &[Sa3PrecomputedSample] {
        &self.samples
    }

    /// Shuffle + T_lat-bucket every sample into batch-sized index groups —
    /// the shared core of [`Self::epoch_batches`] (fresh-list, stateless)
    /// and [`Self::next_batch`] (cursor-tracking, resume-aware). Advances
    /// `self.rng` by exactly the shuffles below, same as before this was
    /// split out.
    fn shuffled_index_groups(&mut self) -> Vec<Vec<usize>> {
        let mut buckets: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, sample) in self.samples.iter().enumerate() {
            buckets.entry(sample.t_lat).or_default().push(i);
        }

        let mut batch_index_groups: Vec<Vec<usize>> = Vec::new();
        // Sort bucket keys for a deterministic base ordering before shuffling
        // (HashMap iteration order isn't stable across runs; leaving it
        // unsorted would make even a fixed-seed RNG produce a different
        // batch stream depending on hashing, which defeats the point of
        // seeding).
        let mut t_lats: Vec<usize> = buckets.keys().copied().collect();
        t_lats.sort_unstable();
        for t_lat in t_lats {
            let mut idxs = buckets.remove(&t_lat).expect("key came from buckets.keys()");
            idxs.shuffle(&mut self.rng);
            for chunk in idxs.chunks(self.batch_size) {
                batch_index_groups.push(chunk.to_vec());
            }
        }
        batch_index_groups.shuffle(&mut self.rng);
        batch_index_groups
    }

    /// Build one epoch's worth of shuffled, T_lat-bucketed batches.
    ///
    /// Each call advances the loader's RNG, so consecutive calls (successive
    /// training epochs) produce different (but still seed-reproducible,
    /// given a fixed call sequence) shuffles rather than repeating the same
    /// batch order every epoch.
    ///
    /// Stateless with respect to [`Self::next_batch`]'s epoch cursor (does
    /// NOT touch `current_epoch`/`position`) — kept as-is for existing
    /// callers/tests that want a plain "one full epoch, right now" list.
    /// [`AudioDiffusionTrainer::train`](super::train_loop::AudioDiffusionTrainer::train)
    /// uses [`Self::next_batch`] instead, so that mid-epoch checkpointing
    /// can capture exactly which batches remain — see `rng_state`'s module
    /// doc comment for why RNG state alone can't reproduce an
    /// already-drawn epoch's shuffle.
    pub fn epoch_batches(&mut self) -> Vec<Sa3Batch> {
        let batch_index_groups = self.shuffled_index_groups();
        batch_index_groups.iter().map(|idxs| self.stack_batch(idxs)).collect()
    }

    /// Pull the next training batch, transparently starting a new shuffled
    /// epoch (via [`Self::shuffled_index_groups`]) whenever the in-progress
    /// one is exhausted. The resume-aware, cursor-tracking counterpart to
    /// [`Self::epoch_batches`] — see [`Self::current_epoch_snapshot`] /
    /// [`Self::restore_epoch_snapshot`] for how a checkpoint captures and
    /// restores exactly where this cursor is.
    pub fn next_batch(&mut self) -> Sa3Batch {
        if self.position >= self.current_epoch.len() {
            self.current_epoch = self.shuffled_index_groups();
            self.position = 0;
        }
        let idxs = self.current_epoch[self.position].clone();
        self.position += 1;
        self.stack_batch(&idxs)
    }

    /// Number of batches in one full epoch under the current dataset +
    /// `batch_size` (constant across epochs — same buckets, same sizes,
    /// only intra-group shuffle order changes). `0` if the dataset is
    /// somehow empty (guarded against elsewhere — `load_manifest` already
    /// rejects an empty manifest).
    pub fn batches_per_epoch(&mut self) -> usize {
        self.shuffled_index_groups().len()
    }

    /// Snapshot of the in-progress epoch for checkpointing: every batch's
    /// sample IDs in shuffled order, plus how many have already been
    /// consumed via [`Self::next_batch`]. `None` if no epoch has started
    /// yet (a brand-new loader, or one that has only ever used
    /// [`Self::epoch_batches`]).
    pub fn current_epoch_snapshot(&self) -> Option<(Vec<Vec<String>>, usize)> {
        if self.current_epoch.is_empty() {
            return None;
        }
        let ids: Vec<Vec<String>> = self
            .current_epoch
            .iter()
            .map(|group| group.iter().map(|&i| self.samples[i].id.clone()).collect())
            .collect();
        Some((ids, self.position))
    }

    /// Restore the in-progress epoch from a checkpoint's
    /// [`Self::current_epoch_snapshot`], re-resolving each persisted sample
    /// ID back to THIS loader's own index space via `id_index` (built at
    /// construction) rather than trusting persisted raw indices.
    pub fn restore_epoch_snapshot(&mut self, ids: &[Vec<String>], position: usize) -> Result<()> {
        let mut groups = Vec::with_capacity(ids.len());
        for group in ids {
            let mut idxs = Vec::with_capacity(group.len());
            for id in group {
                let idx = *self.id_index.get(id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "resume epoch snapshot references unknown sample id {id:?} — does this \
                         process's dataset manifest match the one the checkpoint was saved from?"
                    )
                })?;
                idxs.push(idx);
            }
            groups.push(idxs);
        }
        anyhow::ensure!(
            position <= groups.len(),
            "resume epoch snapshot position {position} exceeds its own group count {}",
            groups.len()
        );
        self.current_epoch = groups;
        self.position = position;
        Ok(())
    }

    /// Raw ChaCha12 state of the shuffle RNG, for faithful checkpointing —
    /// see `rng_state`'s module doc comment.
    pub fn rng_state(&self) -> chacha20::SerializedRngState {
        self.rng.serialize_state()
    }

    /// Restore the shuffle RNG's exact state from a prior
    /// [`Self::rng_state`] capture.
    pub fn restore_rng_state(&mut self, state: &chacha20::SerializedRngState) {
        self.rng = ChaCha12Rng::deserialize_state(state);
    }

    fn stack_batch(&self, idxs: &[usize]) -> Sa3Batch {
        assert!(!idxs.is_empty(), "stack_batch called with an empty index group");
        let mut ids = Vec::with_capacity(idxs.len());
        let mut duration_seconds = Vec::with_capacity(idxs.len());
        let mut latent: Option<Array> = None;
        let mut cross: Option<Array> = None;
        let mut global: Option<Array> = None;

        for &i in idxs {
            let sample = &self.samples[i];
            ids.push(sample.id.clone());
            duration_seconds.push(sample.duration_seconds);
            let l = sample.latent.expand_dims(0);
            let c = sample.cross_attn_cond_raw.expand_dims(0);
            let g = sample.global_cond_raw.expand_dims(0);
            latent = Some(match latent {
                None => l,
                Some(acc) => acc.concatenate_2(&l, 0),
            });
            cross = Some(match cross {
                None => c,
                Some(acc) => acc.concatenate_2(&c, 0),
            });
            global = Some(match global {
                None => g,
                Some(acc) => acc.concatenate_2(&g, 0),
            });
        }

        Sa3Batch {
            ids,
            latent: latent.expect("idxs non-empty"),
            cross_attn_cond_raw: cross.expect("idxs non-empty"),
            global_cond_raw: global.expect("idxs non-empty"),
            duration_seconds,
        }
    }
}

/// `sum(|x|)` as a plain f32 — the round-trip verification primitive used by
/// this module's tests (mirrors `precompute.py`'s own `*_sum` manifest
/// fields, computed the same way on the Python side:
/// `float(mx.abs(x.astype(mx.float32)).sum().item())`).
pub fn abs_sum(array: &Array) -> f32 {
    array.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32()).abs().sum(None).item_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Default location `scripts/sa3_precompute/precompute.py` output gets
    /// copied to for Rust-side testing, mirroring the `SA3_DIT_WEIGHTS`
    /// / `SA3_DIT_FIXTURES` env-var-with-`~/.cache` default convention
    /// `stable_audio3.rs`'s tests already use.
    fn manifest_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("SA3_PRECOMPUTE_MANIFEST") {
            return Some(PathBuf::from(p));
        }
        let home = std::env::var("HOME").ok()?;
        let default = PathBuf::from(home)
            .join(".cache/pmetal-sa3-precompute/bro-sa3-test/manifest.json");
        if default.exists() { Some(default) } else { None }
    }

    #[test]
    fn manifest_parses_and_yields_correctly_shaped_batches() {
        let Some(path) = manifest_path() else {
            eprintln!(
                "SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping. Generate with \
                 scripts/sa3_precompute/precompute.py (see its module docstring)."
            );
            return;
        };

        let mut loader = Sa3DataLoader::from_manifest(&path, 3, 20260812).expect("load manifest");
        assert_eq!(loader.num_samples(), 8, "expected the 8-sample bro-sa3 test manifest");

        let batches = loader.epoch_batches();
        let total: usize = batches.iter().map(|b| b.ids.len()).sum();
        assert_eq!(total, 8, "every sample must appear exactly once per epoch");

        for batch in &batches {
            assert!(batch.ids.len() <= 3, "batch exceeds requested batch_size");
            let b = batch.ids.len() as i32;
            assert_eq!(batch.latent.shape(), [b, 256, 216]);
            assert_eq!(batch.cross_attn_cond_raw.shape(), [b, 257, 768]);
            assert_eq!(batch.global_cond_raw.shape(), [b, 768]);
        }
    }

    #[test]
    fn epoch_batches_cover_every_sample_with_no_duplicates_or_drops() {
        let Some(path) = manifest_path() else {
            eprintln!("SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping.");
            return;
        };
        let mut loader = Sa3DataLoader::from_manifest(&path, 3, 7).expect("load manifest");
        let batches = loader.epoch_batches();
        let mut seen: Vec<String> = batches.iter().flat_map(|b| b.ids.clone()).collect();
        seen.sort();
        let mut expected: Vec<String> = loader.samples().iter().map(|s| s.id.clone()).collect();
        expected.sort();
        assert_eq!(seen, expected);
    }

    /// The task's explicit "done" bar: values must round-trip byte-identical
    /// to what Python wrote, checked via a `.sum()` comparison against
    /// hardcoded numbers pinned from a real `precompute.py` run on 2026-08-12
    /// (`manifest.json`'s own `latent_sum`/`cross_attn_cond_raw_sum`/
    /// `global_cond_raw_sum` fields for these exact two samples), not just a
    /// shape check.
    #[test]
    fn tensor_values_round_trip_byte_identical_to_python_pinned_sums() {
        let Some(path) = manifest_path() else {
            eprintln!("SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping.");
            return;
        };
        let base_dir = path.parent().expect("manifest has a parent dir").to_path_buf();
        let entries = load_manifest(&path).expect("parse manifest");

        // broi_00_00: distinct caption group, first sample.
        let e0 = entries.iter().find(|e| e.id == "broi_00_00").expect("broi_00_00 present");
        let s0 = load_sample(&base_dir, e0).expect("load broi_00_00");
        assert!((abs_sum(&s0.latent) - 43511.269_5).abs() < 0.01, "latent sum mismatch for broi_00_00");
        assert!(
            (abs_sum(&s0.cross_attn_cond_raw) - 39203.546_9).abs() < 0.01,
            "cross_attn_cond_raw sum mismatch for broi_00_00"
        );
        assert!(
            (abs_sum(&s0.global_cond_raw) - 574.363_4).abs() < 0.01,
            "global_cond_raw sum mismatch for broi_00_00"
        );

        // broi_00_06: the one sample with a DIFFERENT caption ("... dark, busy
        // percussion") in the test set — its cross_attn_cond_raw sum must
        // differ from the other seven (same duration -> same global_cond_raw,
        // different prompt -> different cross_attn_cond_raw).
        let e6 = entries.iter().find(|e| e.id == "broi_00_06").expect("broi_00_06 present");
        let s6 = load_sample(&base_dir, e6).expect("load broi_00_06");
        assert!((abs_sum(&s6.latent) - 43542.015_6).abs() < 0.01, "latent sum mismatch for broi_00_06");
        assert!(
            (abs_sum(&s6.cross_attn_cond_raw) - 44067.445_3).abs() < 0.01,
            "cross_attn_cond_raw sum mismatch for broi_00_06"
        );
        assert!(
            (abs_sum(&s6.global_cond_raw) - 574.363_4).abs() < 0.01,
            "global_cond_raw sum mismatch for broi_00_06"
        );
        // Sanity: this is the whole point of the pin above — a caption change
        // must move cross_attn_cond_raw but leave the (same-duration)
        // global_cond_raw untouched.
        assert!(
            (abs_sum(&s0.cross_attn_cond_raw) - abs_sum(&s6.cross_attn_cond_raw)).abs() > 1.0,
            "different captions should not produce identical cross_attn_cond_raw"
        );
        assert!(
            (abs_sum(&s0.global_cond_raw) - abs_sum(&s6.global_cond_raw)).abs() < 0.01,
            "same-duration samples should share global_cond_raw exactly"
        );
    }

    /// Bonus/ideal check from the plan: feed one real precomputed sample
    /// through the actual Phase-1 `Sa3Dit::forward()` and confirm it runs
    /// without shape errors, bridging Phase 1 and Phase 3. Needs the same
    /// real DiT weights `stable_audio3.rs`'s own tests gate on
    /// (`SA3_DIT_WEIGHTS`) — skips cleanly if absent, same convention.
    #[test]
    fn one_real_sample_forwards_through_sa3_dit_without_shape_errors() {
        let Some(manifest) = manifest_path() else {
            eprintln!("SA3_PRECOMPUTE_MANIFEST not set and no default found — skipping.");
            return;
        };
        let Ok(weights_path) = std::env::var("SA3_DIT_WEIGHTS").or_else(|_| {
            std::env::var("HOME").map(|h| {
                format!("{h}/.cache/pmetal-sa3-spike/dit_medium_f16.safetensors")
            })
        }) else {
            eprintln!("SA3_DIT_WEIGHTS not set — skipping Phase-1 bridge smoke test.");
            return;
        };
        if !std::path::Path::new(&weights_path).exists() {
            eprintln!("{weights_path} not found — skipping Phase-1 bridge smoke test.");
            return;
        }

        let mut loader = Sa3DataLoader::from_manifest(&manifest, 2, 1).expect("load manifest");
        let batch = loader.epoch_batches().into_iter().next().expect("at least one batch");

        let pairs = pmetal_bridge::inline_array::load_safetensors_shard(&weights_path)
            .expect("load real SA3 DiT weights");
        let weights: HashMap<String, Array> = pairs
            .into_iter()
            .map(|(k, v)| (k, v.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32())))
            .collect();
        let mut model = pmetal_models::architectures::stable_audio3::Sa3Dit::new()
            .expect("build Sa3Dit");
        pmetal_models::loader::load_sa3_dit_weights(&mut model, &weights)
            .expect("SA3 DiT weight load must be complete");

        let b = batch.ids.len() as i32;
        let t_lat = batch.latent.shape()[2];
        let x = batch.latent.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
        let cross =
            batch.cross_attn_cond_raw.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
        let global =
            batch.global_cond_raw.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
        // t: one uniform-random rectified-flow timestep per sample in the
        // batch — a training-time concern (Phase 4's job), a fixed value is
        // enough here since this test only proves the shapes/wiring, not
        // loss correctness.
        let t = Array::full(&[b], 0.5, pmetal_bridge::compat::Dtype::Float32.as_i32());

        let out = model.forward(&x, &t, &cross, &global, None);
        out.eval();
        assert_eq!(out.shape(), [b, 256, t_lat], "DiT output shape must match the latent input shape");
        let out_f32 = out.as_dtype(pmetal_bridge::compat::Dtype::Float32.as_i32());
        let sum = out_f32.abs().sum(None).item_f32();
        assert!(sum.is_finite() && sum > 0.0, "DiT forward on a real precomputed sample produced non-finite/zero output");
    }
}
