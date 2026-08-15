//! Mosh-compatible LoRA/DoRA checkpoint export (Phase 5).
//!
//! **Phase 5** of the local SA3 LoRA/DoRA-training project (see the plan at
//! `~/.claude/plans/how-hard-would-it-zazzy-bentley.md`). Converts pmetal's
//! own trained LoRA/DoRA parameters — the flattened
//! `Sa3DitLora::flatten_params()` map that [`super::train_loop`]'s native
//! checkpoint writer (`crate::checkpoint::CheckpointManager`) already
//! produces — into the EXACT safetensors schema
//! `/Users/emiliosanchez-harris/Mosh/service/sa3/lora_merge.py` expects, with
//! **zero changes to that file**. This is a second, additional export
//! format alongside pmetal's own native `lora_weights.safetensors` +
//! `metadata.json` (Phase 4), not a replacement.
//!
//! # The target contract (verified against `lora_merge.py` directly)
//!
//! - Safetensors keys: `<module>.parametrizations.weight.0.{lora_A,lora_B,magnitude}`,
//!   where `<module>` is the PyTorch module path `lora_merge.py`'s
//!   `map_module_to_npz_key` expects — see [`rust_site_to_torch_module`]'s
//!   doc comment for the exact derivation.
//! - `__metadata__["lora_config"]` = a JSON string
//!   `{"rank": <int>, "alpha": <float>, "adapter_type": "dora-rows" | "lora"}`
//!   (field names verified against `lora_merge.py::weights_for_selection`,
//!   which reads `rank`, `alpha` (falling back to `lora_alpha`), and
//!   `adapter_type`).
//! - `magnitude` (DoRA only) must be 1-D `[out_features]` — Rust's
//!   `DoraLinear::magnitude` is `[out_features, 1]` (`sum_axis(1, true)` in
//!   `pmetal-lora/src/dora.rs`), so this module reshapes it down to 1-D
//!   before writing (`lora_merge.py::apply_dora` does `magnitude[:, None]`,
//!   which only broadcasts correctly against a 1-D `[out]` vector).
//! - The two 1x1-"conv" targets (`preprocess_conv`/`postprocess_conv`) need
//!   **no special-casing**: Phase 1 implements them as plain `Linear`
//!   (`Sa3Dit::preprocess_conv: nn::Linear`), so their `lora_A`/`lora_B` are
//!   already plain 2-D `[rank, IO_CHANNELS]`/`[IO_CHANNELS, rank]` — exactly
//!   what `lora_merge.py::weights_for_selection` combines with the base
//!   conv weight after ITS OWN squeeze
//!   (`W.reshape(W.shape[0], 1, -1)[:, 0, :]` for the base npz's `[out, 1,
//!   in]` conv layout). Confirmed by the zero-code-change merge test (see
//!   the project report) rather than assumed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pmetal_bridge::compat::Array;
use safetensors::tensor::{Dtype as StDtype, TensorView};

use crate::{Result, SftError};

/// `lora_config.adapter_type` string for a DoRA export (`"dora-rows"` —
/// matches `lora_merge.py::weights_for_selection`'s accepted set, which also
/// contains the plain `"dora"` alias, but pmetal always writes the
/// `"dora-rows"` spelling since that's what the official
/// `stable_audio_3/train_lora.py` recipe itself defaults to — see
/// `config.rs`'s doc comment).
pub const MOSH_ADAPTER_TYPE_DORA_ROWS: &str = "dora-rows";
/// `lora_config.adapter_type` string for a plain-LoRA (non-DoRA) export.
pub const MOSH_ADAPTER_TYPE_LORA: &str = "lora";

/// Report from a completed Mosh-format export — mirrors the "did every
/// target actually make it out" completeness discipline this project uses
/// elsewhere (e.g. `Sa3WeightLoadReport`).
#[derive(Debug, Clone)]
pub struct MoshExportReport {
    /// Number of distinct LoRA-target "sites" (module paths) written.
    /// Should be 228 for a full `Sa3DitLora` export (fewer only if exporting
    /// a partial/filtered parameter map).
    pub sites_exported: usize,
    /// Output file path.
    pub out_path: PathBuf,
}

/// Convert one Rust-side LoRA "site" path — the dotted path shared by a
/// target module's `.lora_a` / `.lora_b` / `.magnitude` leaves in
/// `Sa3DitLora::flatten_params()` (e.g.
/// `"transformer.layers.5.self_attn.to_qkv"`, `"preprocess_conv"`,
/// `"transformer.layers.5.to_local_embed.fc1"`) — into the PyTorch module
/// path `lora_merge.py::map_module_to_npz_key` expects (e.g.
/// `"model.transformer.layers.5.self_attn.to_qkv"`,
/// `"model.preprocess_conv"`, `"model.transformer.layers.5.to_local_embed.0"`).
///
/// # Derivation (the inverse of `pmetal_models::loader::rename_sa3_dit_key`,
/// composed with `map_module_to_npz_key`'s own forward transform)
///
/// `rename_sa3_dit_key` (loader.rs) renames the REAL base SA3 npz's own key
/// space into `Sa3Dit`'s `ModuleParameters` leaf names:
///   - per-block `ff.ff.0.proj.` → `ff.proj.`, `ff.ff.2.` → `ff.out.`
///   - per-block `to_local_embed.seq.0.` → `to_local_embed.fc1.`,
///     `to_local_embed.seq.2.` → `to_local_embed.fc2.`
///   - top-level `to_cond_embed.0.`/`.2.` → `.fc1.`/`.fc2.` (and the same
///     for `to_global_embed`, `to_timestep_embed`,
///     `transformer.global_cond_embedder`)
///
/// Separately, `lora_merge.py::map_module_to_npz_key` (Mosh's OWN, already
/// verified ground truth) converts a PyTorch LoRA-training module path into
/// that same real npz key space via exactly TWO rules: strip a leading
/// `"model."`, and rewrite `.to_local_embed.<n>.` → `.to_local_embed.seq.<n>.`
/// (nothing else — in particular it does NOT touch `ff.ff.0/2`, meaning the
/// PyTorch training code's own module tree already spells that double `ff`
/// nesting the same way the npz does).
///
/// Composing these two facts gives this function directly: apply
/// `rename_sa3_dit_key`'s per-target renames IN REVERSE, but landing on the
/// npz's real key spelling for `to_local_embed` (`.0`/`.2`, no `seq`, since
/// PyTorch's own naming has no `seq` wrapper — `map_module_to_npz_key` ADDS
/// `seq` on its way from PyTorch to npz, so going the other way removes it)
/// while leaving `ff.ff.0.proj`/`ff.ff.2` bytewise unchanged (PyTorch and
/// npz already agree there). Then prepend `"model."`.
///
/// Verified two ways: (1) every site this function's inverse-of-inverse
/// produces, round-tripped through Mosh's OWN `map_module_to_npz_key`
/// (invoked unmodified via a Python subprocess in
/// `tests::every_228_site_round_trips_through_moshs_own_forward_function`),
/// lands on a key that is *actually present* in the real
/// `dit_medium_f16.npz`'s 525 keys — not just plausible-looking, checked
/// against the real file. (2) the same real-npz check is repeated in the
/// end-to-end verification the project report documents (zero-skip
/// `lora_merge.py` run against a real exported checkpoint).
pub fn rust_site_to_torch_module(site: &str) -> String {
    let transformed = if let Some(rest) = site.strip_prefix("transformer.layers.") {
        // rest = "{idx}.{subpath...}"
        let mut split = rest.splitn(2, '.');
        let idx = split.next().unwrap_or("");
        let subpath = split.next().unwrap_or("");
        let subpath = subpath
            .replace("ff.proj", "ff.ff.0.proj")
            .replace("ff.out", "ff.ff.2")
            .replace("to_local_embed.fc1", "to_local_embed.0")
            .replace("to_local_embed.fc2", "to_local_embed.2");
        format!("transformer.layers.{idx}.{subpath}")
    } else {
        site.replace("to_cond_embed.fc1", "to_cond_embed.0")
            .replace("to_cond_embed.fc2", "to_cond_embed.2")
            .replace("to_global_embed.fc1", "to_global_embed.0")
            .replace("to_global_embed.fc2", "to_global_embed.2")
            .replace("to_timestep_embed.fc1", "to_timestep_embed.0")
            .replace("to_timestep_embed.fc2", "to_timestep_embed.2")
            .replace(
                "transformer.global_cond_embedder.fc1",
                "transformer.global_cond_embedder.0",
            )
            .replace(
                "transformer.global_cond_embedder.fc2",
                "transformer.global_cond_embedder.2",
            )
    };
    format!("model.{transformed}")
}

/// One LoRA target's parts, gathered from the flattened `.lora_a`/`.lora_b`/
/// `.magnitude` leaves that share a "site" prefix.
#[derive(Default)]
struct SiteParts {
    lora_a: Option<Array>,
    lora_b: Option<Array>,
    magnitude: Option<Array>,
}

/// Group a flattened LoRA parameter map (as `Sa3DitLora::flatten_params()`
/// produces — keys like `"transformer.layers.0.self_attn.to_qkv.lora_a"`)
/// by site. Fails closed on any key that doesn't end in one of the three
/// known suffixes, rather than silently dropping it — matches this
/// project's "a silent partial load/export is the most dangerous failure
/// mode" discipline (see `stable_audio3.rs`/`loader.rs`).
fn group_by_site(lora_params: &HashMap<Rc<str>, Array>) -> Result<HashMap<String, SiteParts>> {
    let mut sites: HashMap<String, SiteParts> = HashMap::new();
    for (key, arr) in lora_params {
        let key_str: &str = key.as_ref();
        let (site, part) = if let Some(s) = key_str.strip_suffix(".lora_a") {
            (s, "lora_a")
        } else if let Some(s) = key_str.strip_suffix(".lora_b") {
            (s, "lora_b")
        } else if let Some(s) = key_str.strip_suffix(".magnitude") {
            (s, "magnitude")
        } else {
            return Err(SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "mosh_export: unrecognized LoRA checkpoint key '{key_str}' \
                     (expected a '.lora_a' / '.lora_b' / '.magnitude' suffix)"
                ),
            )));
        };
        let entry = sites.entry(site.to_string()).or_default();
        match part {
            "lora_a" => entry.lora_a = Some(arr.clone()),
            "lora_b" => entry.lora_b = Some(arr.clone()),
            "magnitude" => entry.magnitude = Some(arr.clone()),
            _ => unreachable!(),
        }
    }
    Ok(sites)
}

/// Read one `Array`'s data out as `(shape_usize, f32_le_bytes)`, upconverting
/// to f32 first (mirrors `stable_audio3::upconvert_to_f32`'s own "compare at
/// fp32" convention — pmetal's LoRA/DoRA params already train in fp32, so
/// this is a no-op cast in practice, but stays correct if that ever
/// changes). `safetensors` stores tensor bytes in the dtype's natural
/// (little-endian, on every platform this project targets — Apple Silicon
/// and x86_64/CUDA are both LE) byte representation, matching every other
/// direct `safetensors` writer in this codebase
/// (`pmetal-merge/src/lora_merge.rs`).
fn f32_bytes(arr: &Array) -> (Vec<usize>, Vec<u8>) {
    let shape: Vec<usize> = arr.shape().iter().map(|&d| d as usize).collect();
    let n: usize = shape.iter().product();
    let mut owned = arr.clone();
    let data = owned
        .to_f32_vec(n)
        .expect("mosh_export: array element count must match its own shape product");
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for f in &data {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    (shape, bytes)
}

/// Export `lora_params` (as produced by `Sa3DitLora::flatten_params()` — see
/// `train_loop::AudioDiffusionTrainer::save_checkpoint`, whose native
/// pmetal-format checkpoint this is an ADDITIONAL, alternate export of, not
/// a replacement) to the exact schema
/// `/Users/emiliosanchez-harris/Mosh/service/sa3/lora_merge.py` expects.
///
/// `rank`/`alpha` come from the same `LoraConfig` the training run used
/// (`AudioDiffusionConfig::lora`); `use_dora` selects the
/// `"dora-rows"`/`"lora"` `adapter_type` string AND whether a `magnitude`
/// tensor is expected/written per site (matches
/// `Sa3DitLora::from_base`/`linear_adapter_from_base`'s own DoRA-vs-LoRA
/// branch — every site must agree, so a site missing `magnitude` under
/// `use_dora=true` is a hard error, not a silent skip).
///
/// Output tensor order is sorted by site name for a deterministic file
/// (byte-identical across re-runs of the same trained weights).
pub fn export_mosh_checkpoint(
    lora_params: &HashMap<Rc<str>, Array>,
    rank: i32,
    alpha: f32,
    use_dora: bool,
    out_path: &Path,
) -> Result<MoshExportReport> {
    let sites = group_by_site(lora_params)?;

    let mut site_names: Vec<&String> = sites.keys().collect();
    site_names.sort();

    // (key, shape, bytes) — bytes owned here so TensorViews below can borrow
    // from them for the single `serialize_to_file` call.
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(site_names.len() * 3);

    for site in &site_names {
        let parts = &sites[site.as_str()];
        let lora_a = parts.lora_a.as_ref().ok_or_else(|| {
            SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("mosh_export: site '{site}' is missing lora_a"),
            ))
        })?;
        let lora_b = parts.lora_b.as_ref().ok_or_else(|| {
            SftError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("mosh_export: site '{site}' is missing lora_b"),
            ))
        })?;

        let torch_module = rust_site_to_torch_module(site);
        let base_key = format!("{torch_module}.parametrizations.weight.0");

        let (a_shape, a_bytes) = f32_bytes(lora_a);
        owned.push((format!("{base_key}.lora_A"), a_shape, a_bytes));
        let (b_shape, b_bytes) = f32_bytes(lora_b);
        owned.push((format!("{base_key}.lora_B"), b_shape, b_bytes));

        if use_dora {
            let magnitude = parts.magnitude.as_ref().ok_or_else(|| {
                SftError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "mosh_export: site '{site}' is missing magnitude (use_dora=true \
                         but this DoraLinear target has no magnitude leaf — every site \
                         must agree on adapter type)"
                    ),
                ))
            })?;
            // Rust stores magnitude as [out_features, 1] (dora.rs:
            // `weight.square().sum_axis(1, true).sqrt()`); Mosh's
            // `apply_dora` does `magnitude[:, None]`, which only broadcasts
            // correctly against V's [out, in] shape when magnitude itself is
            // 1-D [out] — reshape down before writing.
            let mag_shape = magnitude.shape();
            let out_features = mag_shape[0];
            let mag_1d = magnitude.reshape(&[out_features]);
            let (mag_shape, mag_bytes) = f32_bytes(&mag_1d);
            owned.push((format!("{base_key}.magnitude"), mag_shape, mag_bytes));
        }
    }

    let adapter_type = if use_dora { MOSH_ADAPTER_TYPE_DORA_ROWS } else { MOSH_ADAPTER_TYPE_LORA };
    let lora_config_json = serde_json::json!({
        "rank": rank,
        "alpha": alpha,
        "adapter_type": adapter_type,
    })
    .to_string();
    let mut metadata: HashMap<String, String> = HashMap::new();
    metadata.insert("lora_config".to_string(), lora_config_json);

    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(key, shape, bytes)| {
            let view = TensorView::new(StDtype::F32, shape.clone(), bytes).unwrap_or_else(|e| {
                panic!("mosh_export: invalid tensor view for '{key}' (shape={shape:?}): {e}")
            });
            (key.clone(), view)
        })
        .collect();

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(SftError::Io)?;
    }
    safetensors::serialize_to_file(views, Some(metadata), out_path).map_err(|e| {
        SftError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("mosh_export: failed to write '{}': {e}", out_path.display()),
        ))
    })?;

    Ok(MoshExportReport {
        sites_exported: site_names.len(),
        out_path: out_path.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Key-inversion unit tests (no model/training needed) ────────────────

    #[test]
    fn regular_target_passes_through_unchanged_under_model_prefix() {
        assert_eq!(
            rust_site_to_torch_module("transformer.layers.0.self_attn.to_qkv"),
            "model.transformer.layers.0.self_attn.to_qkv"
        );
        assert_eq!(
            rust_site_to_torch_module("transformer.layers.12.cross_attn.to_out"),
            "model.transformer.layers.12.cross_attn.to_out"
        );
    }

    #[test]
    fn to_local_embed_drops_fc_naming_and_seq_wrapper() {
        assert_eq!(
            rust_site_to_torch_module("transformer.layers.5.to_local_embed.fc1"),
            "model.transformer.layers.5.to_local_embed.0"
        );
        assert_eq!(
            rust_site_to_torch_module("transformer.layers.5.to_local_embed.fc2"),
            "model.transformer.layers.5.to_local_embed.2"
        );
    }

    #[test]
    fn ff_restores_the_double_ff_nesting() {
        assert_eq!(
            rust_site_to_torch_module("transformer.layers.3.ff.proj"),
            "model.transformer.layers.3.ff.ff.0.proj"
        );
        assert_eq!(
            rust_site_to_torch_module("transformer.layers.3.ff.out"),
            "model.transformer.layers.3.ff.ff.2"
        );
    }

    #[test]
    fn top_level_mlps_restore_numeric_indices() {
        assert_eq!(
            rust_site_to_torch_module("to_cond_embed.fc1"),
            "model.to_cond_embed.0"
        );
        assert_eq!(
            rust_site_to_torch_module("to_cond_embed.fc2"),
            "model.to_cond_embed.2"
        );
        assert_eq!(
            rust_site_to_torch_module("to_global_embed.fc1"),
            "model.to_global_embed.0"
        );
        assert_eq!(
            rust_site_to_torch_module("to_timestep_embed.fc2"),
            "model.to_timestep_embed.2"
        );
        assert_eq!(
            rust_site_to_torch_module("transformer.global_cond_embedder.fc1"),
            "model.transformer.global_cond_embedder.0"
        );
        assert_eq!(
            rust_site_to_torch_module("transformer.global_cond_embedder.fc2"),
            "model.transformer.global_cond_embedder.2"
        );
    }

    #[test]
    fn conv_and_project_targets_pass_through_unchanged() {
        assert_eq!(rust_site_to_torch_module("preprocess_conv"), "model.preprocess_conv");
        assert_eq!(rust_site_to_torch_module("postprocess_conv"), "model.postprocess_conv");
        assert_eq!(
            rust_site_to_torch_module("transformer.project_in"),
            "model.transformer.project_in"
        );
        assert_eq!(
            rust_site_to_torch_module("transformer.project_out"),
            "model.transformer.project_out"
        );
    }

    // ── Round-trip verification against Mosh's OWN map_module_to_npz_key ──
    //
    // Per the plan's explicit call to "TEST the round-trip explicitly (Rust
    // key -> your inverse -> Python's forward -> should equal the original
    // Rust key)": shells out to Python to import
    // `/Users/emiliosanchez-harris/Mosh/service/sa3/lora_merge.py` UNMODIFIED
    // and call its own `map_module_to_npz_key` on every one of the 228
    // torch module paths this file's inversion produces, then checks the
    // result is a key that's ACTUALLY PRESENT in the real
    // `dit_medium_f16.npz` (not just plausible-looking). Skips cleanly (like
    // every other real-artifact-gated test in this project) when Mosh's repo
    // or the real npz isn't available in this environment.

    fn mosh_lora_merge_path() -> Option<std::path::PathBuf> {
        let p = std::path::PathBuf::from("/Users/emiliosanchez-harris/Mosh/service/sa3/lora_merge.py");
        if p.exists() { Some(p) } else { None }
    }

    fn real_npz_path() -> Option<std::path::PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let p = std::path::PathBuf::from(home)
            .join("AI/stable-audio-3/optimized/mlx/models/mlx/dit_medium_f16.npz");
        if p.exists() { Some(p) } else { None }
    }

    /// The 228 site names, derived the SAME way `export_mosh_checkpoint`
    /// derives them in production: from a real, freshly-built
    /// `Sa3DitLora::flatten_params()` map (not hand-enumerated here — a
    /// hand-enumerated list could silently drift from what the exporter
    /// actually iterates).
    fn all_228_site_names() -> Vec<String> {
        use pmetal_bridge::compat::random;
        use pmetal_bridge::compat::ModuleParametersExt;
        use pmetal_core::LoraConfig;
        use pmetal_lora::stable_audio3_lora::Sa3DitLora;
        use pmetal_models::architectures::stable_audio3::Sa3Dit;

        random::seed(2026);
        let base = Sa3Dit::new().expect("build base Sa3Dit");
        let config = LoraConfig { r: 4, alpha: 8.0, use_dora: true, ..Default::default() };
        let wrapped = Sa3DitLora::from_base(&base, &config).expect("wrap with DoRA");
        let flat: HashMap<Rc<str>, Array> = wrapped.flatten_params();
        let sites = group_by_site(&flat).expect("group_by_site on a fresh model must not error");
        let mut names: Vec<String> = sites.keys().cloned().collect();
        names.sort();
        names
    }

    #[test]
    fn every_228_site_round_trips_through_moshs_own_forward_function() {
        let Some(lora_merge_py) = mosh_lora_merge_path() else {
            eprintln!("Mosh repo not found at the expected path — skipping round-trip test.");
            return;
        };
        let Some(npz_path) = real_npz_path() else {
            eprintln!("Real SA3 base npz not found — skipping round-trip test.");
            return;
        };

        let sites = all_228_site_names();
        assert_eq!(sites.len(), 228, "expected exactly 228 LoRA target sites, got {}", sites.len());

        let torch_modules: Vec<String> = sites.iter().map(|s| rust_site_to_torch_module(s)).collect();

        // One Python subprocess for the whole batch (not one per site) —
        // imports lora_merge.py by file path (no package/sys.path
        // assumptions about Mosh's layout), calls its OWN
        // map_module_to_npz_key on every candidate module path, and checks
        // each result against the real npz's actual key set.
        let script = format!(
            r#"
import importlib.util, json, sys
import numpy as np

spec = importlib.util.spec_from_file_location("lora_merge", {lora_merge_py:?})
lora_merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lora_merge)

real_keys = set(np.load({npz_path:?}).files)

modules = json.loads(sys.stdin.read())
bad = []
for m in modules:
    npz_key = lora_merge.map_module_to_npz_key(m)
    if npz_key is None or npz_key not in real_keys:
        bad.append((m, npz_key))

print(json.dumps({{"total": len(modules), "bad": bad}}))
"#,
            lora_merge_py = lora_merge_py.to_str().expect("valid UTF-8 path"),
            npz_path = npz_path.to_str().expect("valid UTF-8 path"),
        );

        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("python3")
            .arg("-c")
            .arg(&script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn python3 (required for this verification test)");
        child
            .stdin
            .as_mut()
            .expect("child stdin")
            .write_all(serde_json::to_string(&torch_modules).unwrap().as_bytes())
            .expect("write stdin");
        let output = child.wait_with_output().expect("wait for python3");
        assert!(
            output.status.success(),
            "python3 round-trip script failed: stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );

        let stdout = String::from_utf8_lossy(&output.stdout);
        let parsed: serde_json::Value =
            serde_json::from_str(stdout.trim()).expect("parse python3 JSON output");
        let total = parsed["total"].as_u64().unwrap();
        let bad = parsed["bad"].as_array().unwrap();
        println!(
            "round-trip check: {total} torch module paths checked via Mosh's own \
             map_module_to_npz_key, {} failed to resolve to a real npz key",
            bad.len()
        );
        if !bad.is_empty() {
            println!("first failures: {:?}", &bad[..bad.len().min(10)]);
        }
        assert_eq!(total, 228);
        assert!(
            bad.is_empty(),
            "{} of 228 sites did not round-trip to a real npz key via Mosh's own \
             map_module_to_npz_key — see printed failures above",
            bad.len()
        );
    }

    // ── Export smoke test: no real weights needed (random-init LoRA) ──────

    #[test]
    fn export_writes_228_sites_with_lora_a_b_and_magnitude_for_dora() {
        use pmetal_bridge::compat::random;
        use pmetal_bridge::compat::ModuleParametersExt;
        use pmetal_core::LoraConfig;
        use pmetal_lora::stable_audio3_lora::Sa3DitLora;
        use pmetal_models::architectures::stable_audio3::Sa3Dit;

        random::seed(777);
        let base = Sa3Dit::new().expect("build base Sa3Dit");
        let config = LoraConfig { r: 4, alpha: 8.0, use_dora: true, ..Default::default() };
        let wrapped = Sa3DitLora::from_base(&base, &config).expect("wrap with DoRA");
        let flat: HashMap<Rc<str>, Array> = wrapped.flatten_params();

        let tmp = tempfile::tempdir().expect("tempdir");
        let out_path = tmp.path().join("mosh_lora.safetensors");

        let report = export_mosh_checkpoint(&flat, 4, 8.0, true, &out_path).expect("export");
        assert_eq!(report.sites_exported, 228);
        assert!(out_path.exists());

        // Read back via the safetensors crate directly (not lora_merge.py —
        // that's the separate Python-side verification) to confirm the file
        // is well-formed: 228*3 tensors (A, B, magnitude per site) and the
        // metadata is present with the right adapter_type.
        let bytes = std::fs::read(&out_path).expect("read exported file");
        let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parse safetensors");
        assert_eq!(tensors.names().len(), 228 * 3);

        let (_, metadata) = safetensors::tensor::SafeTensors::read_metadata(&bytes)
            .expect("read safetensors header");
        let meta_map = metadata.metadata().as_ref().expect("has __metadata__");
        let lora_config_str = meta_map.get("lora_config").expect("has lora_config");
        let lora_config: serde_json::Value = serde_json::from_str(lora_config_str).unwrap();
        assert_eq!(lora_config["rank"], 4);
        assert_eq!(lora_config["adapter_type"], "dora-rows");
    }

    #[test]
    fn export_omits_magnitude_for_plain_lora() {
        use pmetal_bridge::compat::random;
        use pmetal_bridge::compat::ModuleParametersExt;
        use pmetal_core::LoraConfig;
        use pmetal_lora::stable_audio3_lora::Sa3DitLora;
        use pmetal_models::architectures::stable_audio3::Sa3Dit;

        random::seed(778);
        let base = Sa3Dit::new().expect("build base Sa3Dit");
        let config = LoraConfig { r: 4, alpha: 8.0, use_dora: false, ..Default::default() };
        let wrapped = Sa3DitLora::from_base(&base, &config).expect("wrap plain LoRA");
        let flat: HashMap<Rc<str>, Array> = wrapped.flatten_params();

        let tmp = tempfile::tempdir().expect("tempdir");
        let out_path = tmp.path().join("mosh_lora.safetensors");
        let report = export_mosh_checkpoint(&flat, 4, 8.0, false, &out_path).expect("export");
        assert_eq!(report.sites_exported, 228);

        let bytes = std::fs::read(&out_path).expect("read exported file");
        let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parse safetensors");
        assert_eq!(tensors.names().len(), 228 * 2); // A + B only, no magnitude
    }
}
