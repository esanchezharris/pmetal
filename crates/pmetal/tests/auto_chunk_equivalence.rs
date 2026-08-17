//! End-to-end proof that `train-audio`'s auto-chunk orchestration spawns
//! exactly the leg chain a careful user would run by hand: an auto-chunked
//! run and a manually-chunked run of the same recipe must land on
//! **bit-identical** final adapter weights.
//!
//! Runs the REAL `pmetal` binary (`CARGO_BIN_EXE_pmetal`) as subprocesses —
//! the same process boundaries a real run has, which is the whole point
//! (the Metal resource-ID ceiling is per-process). `PMETAL_SAFE_STEPS_PER_
//! PROCESS=8` shrinks the legs so 20 total steps exercise a genuine 3-leg
//! chain (8, 16, 20) in ~2 minutes instead of tens of minutes at the real
//! 600-step ceiling — the orchestration code path is identical.
//!
//! Gated on the real SA3 weights + full manifest (skip-if-absent, same
//! convention as `sa3_resume_equivalence.rs`).

use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace_root() -> PathBuf {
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

/// One `pmetal train-audio` subprocess with the shared recipe. `extra` adds
/// per-invocation args (`--steps`, `--resume-from`, ...). Probes off and
/// checkpoints final-only for speed — neither affects weights (probe purity
/// is proven separately).
fn run_leg(weights: &Path, manifest: &Path, out: &Path, safe_steps: &str, extra: &[&str]) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pmetal"));
    cmd.arg("train-audio")
        .args(["--base-model", &weights.to_string_lossy()])
        .args(["--dataset", &manifest.to_string_lossy()])
        .args(["--output", &out.to_string_lossy()])
        .args(["--lora-r", "16"])
        .args(["--lora-alpha", "16"])
        .arg("--use-dora")
        .args(["--learning-rate", "1e-4"])
        .args(["--batch-size", "1"])
        .args(["--seed", "42"])
        .args(["--checkpoint-every", "9999"])
        .args(["--log-every", "0"])
        .args(["--probe-every", "0"])
        .env("PMETAL_SAFE_STEPS_PER_PROCESS", safe_steps)
        .args(extra);
    let status = cmd.status().expect("spawn pmetal train-audio");
    assert!(status.success(), "leg failed ({status}): {extra:?}");
}

/// Max |a-b| across every tensor of two adapter checkpoint shards, asserting
/// identical key sets.
fn max_shard_diff(a: &Path, b: &Path) -> f32 {
    let load = |p: &Path| -> std::collections::HashMap<String, pmetal_bridge::compat::Array> {
        pmetal_bridge::inline_array::load_safetensors_shard(&p.to_string_lossy())
            .unwrap_or_else(|| panic!("load {}", p.display()))
            .into_iter()
            .collect()
    };
    let ma = load(a);
    let mb = load(b);
    let mut ka: Vec<&String> = ma.keys().collect();
    let mut kb: Vec<&String> = mb.keys().collect();
    ka.sort();
    kb.sort();
    assert_eq!(ka, kb, "adapter tensor key sets must match");
    let mut max = 0.0f32;
    for k in ka {
        let d = ma[k].subtract(&mb[k]).abs().max(None).item_f32();
        if d > max {
            max = d;
        }
    }
    max
}

#[test]
fn auto_chunk_equals_manual_chunking() {
    let Some(weights) = sa3_dit_weights_path() else {
        eprintln!("SA3_DIT_WEIGHTS not set and no default found — skipping auto_chunk_equals_manual_chunking.");
        return;
    };
    let Some(manifest) = sa3_full_manifest_path() else {
        eprintln!("SA3_FULL_MANIFEST not set and no default found — skipping auto_chunk_equals_manual_chunking.");
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let auto_dir = tmp.path().join("auto");
    let manual_dir = tmp.path().join("manual");

    // AUTO: one command, 20 steps, ceiling 8 -> the orchestrator must run
    // legs targeting steps 8, 16, 20 itself.
    eprintln!("auto-chunked run (1 command, 3 legs)...");
    run_leg(&weights, &manifest, &auto_dir, "8", &["--steps", "20", "--export-mosh"]);

    // MANUAL: the exact chain a careful user runs by hand today.
    eprintln!("manually-chunked run (3 commands)...");
    run_leg(&weights, &manifest, &manual_dir, "8", &["--steps", "8"]);
    let s8 = manual_dir.join("step_8");
    run_leg(&weights, &manifest, &manual_dir, "8", &["--steps", "16", "--resume-from", &s8.to_string_lossy()]);
    let s16 = manual_dir.join("step_16");
    run_leg(
        &weights,
        &manifest,
        &manual_dir,
        "8",
        &["--steps", "20", "--resume-from", &s16.to_string_lossy(), "--export-mosh"],
    );

    // Every leg boundary the manual chain has, the auto chain must have.
    for step in [8, 16, 20] {
        assert!(auto_dir.join(format!("step_{step}")).is_dir(), "auto run missing step_{step} checkpoint");
    }

    let diff = max_shard_diff(
        &auto_dir.join("step_20/lora_weights.safetensors"),
        &manual_dir.join("step_20/lora_weights.safetensors"),
    );
    eprintln!("auto vs manual final adapter: max diff = {diff:.10}");
    assert_eq!(diff, 0.0, "auto-chunked and manually-chunked runs must be bit-identical");

    // The Mosh export must exist in both AND be identical too (it's the
    // artifact production actually consumes).
    let mosh_diff = max_shard_diff(&auto_dir.join("mosh_lora.safetensors"), &manual_dir.join("mosh_lora.safetensors"));
    assert_eq!(mosh_diff, 0.0, "auto-chunked Mosh export must match the manual chain's");
}
