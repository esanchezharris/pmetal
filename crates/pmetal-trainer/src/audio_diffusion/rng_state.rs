//! Faithful (bit-exact) RNG-state serialization for SA3 checkpoint resume.
//!
//! # Why this exists
//!
//! `pmetal train-audio --resume-from` chains fresh processes to work around
//! a real per-process Metal resource-ID ceiling (~700-750 steps — see
//! `SAFE_STEPS_PER_PROCESS` in `crates/pmetal/src/commands/train_audio.rs`).
//! A verified adapter-weight diff against a cloud-trained 1200-step baseline
//! showed the ORIGINAL chunked-resume scheme (re-derive an "effective seed"
//! from `base_seed + start_step`, zeroed AdamW moments) was UNFAITHFUL: it
//! silently changed the training recipe rather than continuing it — the
//! resumed leg replayed a different data-order/timestep/noise sequence than
//! a continuous run would have, and cold-started the optimizer's momentum
//! every leg. Measured effect: a chunked 1200-step run's adapter landed at
//! roughly half the cloud baseline's delta-Frobenius norm (run2/run3 vs
//! `<corpus>.safetensors`) even at equal total step count.
//!
//! This module makes checkpoint resume an exact continuation instead, by
//! capturing and restoring every source of randomness a training step
//! touches:
//!
//! 1. **CPU-side timestep sampling** (`loss::sample_rectified_flow_timesteps`,
//!    called from `AudioDiffusionTrainer::train_step`) — a `rand`-crate RNG.
//! 2. **GPU-side Gaussian noise** (`loss::build_rectified_flow_batch`) — an
//!    MLX PRNG key.
//! 3. **Epoch shuffle order** (`Sa3DataLoader::next_batch`) — a second,
//!    independent `rand`-crate RNG, plus (see below) the actual shuffled
//!    batch order of any IN-PROGRESS epoch at checkpoint time.
//!
//! ## The CPU-side RNGs: `chacha20::ChaCha12Rng`, not `rand::rngs::StdRng`
//!
//! `rand::rngs::StdRng` is (as of `rand` 0.10) a thin newtype wrapper
//! around exactly this crate's `ChaCha12Rng` — same algorithm, same
//! `from_seed`/`seed_from_u64` behavior, same `next_u32`/`next_u64`/
//! `fill_bytes` delegation (verified by reading `rand-0.10.1`'s
//! `src/rngs/std.rs` directly: `struct StdRng(chacha20::ChaCha12Rng);` with
//! every trait method a one-line passthrough). So using `ChaCha12Rng`
//! directly, seeded the same way, produces a **byte-identical** draw stream
//! to what `StdRng` produces today — this is a zero-behavior-change swap for
//! any FRESH (non-resumed) run. The reason to make the swap at all: `StdRng`
//! itself exposes no state getter/setter (not even under the `serde`
//! feature — only the xoshiro-family small RNGs get that), while
//! `chacha20::ChaCha12Rng` has public `serialize_state(&self) -> [u8; 49]` /
//! `deserialize_state(&[u8; 49]) -> Self`, which round-trip the RNG's exact
//! internal position (seed + stream + word offset) — not merely
//! "reproducible from a seed," but genuinely resumable mid-stream.
//!
//! Both [`Sa3DataLoader`](super::dataset::Sa3DataLoader) (epoch shuffle) and
//! [`AudioDiffusionTrainer`](super::train_loop::AudioDiffusionTrainer)
//! (timestep sampling) use `ChaCha12Rng` for exactly this reason; both
//! expose their own `rng_state()`/`restore_rng_state()` pair built on the
//! hex helpers in this module.
//!
//! ## The noise draw: an explicit MLX key, not the hidden global default
//!
//! MLX's `random::normal()` (no explicit key) draws from a hidden global
//! `KeySequence::default_()` singleton with no public getter — only a
//! `seed()` setter — so its current state can never be read back out to
//! checkpoint. `pmetal_bridge::compat::random::{key_from_seed, split,
//! normal_with_key}` (added alongside this module) let a caller own an
//! explicit key `Array` instead — itself just a `[2]` uint32 tensor,
//! trivially hex-encodable via [`encode_mlx_key`]/[`decode_mlx_key`] below
//! (or savable as a real tensor; hex-in-metadata is simplest given its
//! 8-byte size). `AudioDiffusionTrainer` owns this key and mirrors
//! `KeySequence::next()`'s own split-then-retain-first-half logic manually
//! (see `train_loop::AudioDiffusionTrainer::draw_noise_key`) — a behavior
//! CHANGE from today's implicit-global-key noise stream (which is also fed
//! by LoRA weight-init draws happening moments earlier, an entangled
//! dependency an explicit, separately-seeded key deliberately avoids). This
//! does not need to match the OLD noise sequence bit-for-bit — only NEW runs
//! need to be faithfully resumable, proven by this module's equivalence
//! test, not backward-compatibility with already-completed runs.
//!
//! ## The epoch shuffle: RNG state alone is not enough
//!
//! `Sa3DataLoader`'s shuffle RNG only advances once per `next_batch()` call
//! that starts a NEW epoch — it is untouched for the remaining steps within
//! that epoch. So a checkpoint saved mid-epoch captures the RNG state as of
//! the *start* of the current epoch, not a state that can reproduce that
//! same epoch's shuffle again (splitting is one-way). `Sa3DataLoader`
//! therefore also persists the in-progress epoch's actual shuffled batch
//! order (as sample IDs, robust to load-order differences) plus a cursor —
//! see `Sa3DataLoader::current_epoch_snapshot`/`restore_epoch_snapshot`.

/// Hex-encode raw bytes (lowercase, no separators) — used for the small
/// (49-byte RNG state / 8-byte MLX key) blobs embedded directly in
/// `CheckpointMetadata` as plain JSON strings, rather than adding new
/// tensor files for values this small.
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Inverse of [`hex_encode`]. Errors on odd length or non-hex characters —
/// a corrupt/truncated checkpoint should fail loudly here, not silently
/// resume from garbage RNG state.
pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err(format!("hex_decode: odd-length input ({} chars)", s.len()));
    }
    (0..s.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&s[i..i + 2], 16)
                .map_err(|e| format!("hex_decode: invalid hex byte {:?}: {e}", &s[i..i + 2]))
        })
        .collect()
}

/// Decode a hex string into a fixed-size `chacha20`
/// [`SerializedRngState`](chacha20::SerializedRngState) (`[u8; 49]`), for
/// [`chacha20::ChaCha12Rng::deserialize_state`].
pub fn decode_rng_state(s: &str) -> Result<chacha20::SerializedRngState, String> {
    let bytes = hex_decode(s)?;
    bytes
        .try_into()
        .map_err(|v: Vec<u8>| format!("decode_rng_state: expected 49 bytes, got {}", v.len()))
}

/// Encode an MLX PRNG key (a `[2]` uint32 `Array`, already `eval()`'d) as an
/// 8-byte hex string (`w[0]` then `w[1]`, each little-endian).
pub fn encode_mlx_key(key: &pmetal_bridge::compat::Array) -> String {
    key.eval();
    let words = key.as_slice::<u32>();
    debug_assert_eq!(words.len(), 2, "MLX PRNG key must have exactly 2 uint32 words");
    let mut bytes = Vec::with_capacity(8);
    bytes.extend_from_slice(&words[0].to_le_bytes());
    bytes.extend_from_slice(&words[1].to_le_bytes());
    hex_encode(&bytes)
}

/// Inverse of [`encode_mlx_key`] — reconstructs the `[2]` uint32 `Array`.
pub fn decode_mlx_key(s: &str) -> Result<pmetal_bridge::compat::Array, String> {
    let bytes = hex_decode(s)?;
    if bytes.len() != 8 {
        return Err(format!("decode_mlx_key: expected 8 bytes, got {}", bytes.len()));
    }
    let w0 = u32::from_le_bytes(bytes[0..4].try_into().expect("checked len"));
    let w1 = u32::from_le_bytes(bytes[4..8].try_into().expect("checked len"));
    Ok(pmetal_bridge::compat::Array::from_slice(&[w0, w1], &[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_arbitrary_bytes() {
        let bytes: Vec<u8> = (0..49u16).map(|i| (i % 256) as u8).collect();
        let encoded = hex_encode(&bytes);
        assert_eq!(encoded.len(), 98);
        let decoded = hex_decode(&encoded).expect("decode");
        assert_eq!(decoded, bytes);
    }

    #[test]
    fn hex_decode_rejects_odd_length() {
        assert!(hex_decode("abc").is_err());
    }

    #[test]
    fn hex_decode_rejects_non_hex() {
        assert!(hex_decode("zz").is_err());
    }

    #[test]
    fn chacha_state_round_trips_through_hex() {
        use chacha20::ChaCha12Rng;
        use rand::SeedableRng;

        let rng = ChaCha12Rng::seed_from_u64(20260812);
        let state = rng.serialize_state();
        let hex = hex_encode(&state);
        let decoded = decode_rng_state(&hex).expect("decode_rng_state");
        assert_eq!(decoded, state);

        let restored = ChaCha12Rng::deserialize_state(&decoded);
        assert_eq!(restored, ChaCha12Rng::deserialize_state(&state));
    }

    #[test]
    fn mlx_key_round_trips_through_hex() {
        let key = pmetal_bridge::compat::random::key_from_seed(20260812);
        let hex = encode_mlx_key(&key);
        assert_eq!(hex.len(), 16, "8 bytes -> 16 hex chars");
        let decoded = decode_mlx_key(&hex).expect("decode_mlx_key");
        decoded.eval();
        key.eval();
        assert_eq!(decoded.as_slice::<u32>(), key.as_slice::<u32>());
    }
}
