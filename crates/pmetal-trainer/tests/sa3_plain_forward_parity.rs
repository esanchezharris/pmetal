//! Diagnostic companion to `sa3_grad_parity.rs`: PLAIN (no LoRA at all)
//! forward-parity check against `scratchpad/sa3_plain_forward_torch.py`.
//! Isolates whether base-weight loading / the raw `Sa3Dit::forward` call
//! matches torch, independent of any LoRA/DoRA wrapping.

use std::collections::HashMap;
use std::path::PathBuf;

use pmetal_bridge::compat::Array;
use pmetal_models::architectures::stable_audio3::{Sa3Dit, upconvert_to_f32};

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var(var).ok().map(PathBuf::from)
}

fn sa3_dit_weights_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SA3_DIT_WEIGHTS") {
        return Some(PathBuf::from(p));
    }
    let home = std::env::var("HOME").ok()?;
    let default = PathBuf::from(home).join(".cache/pmetal-sa3-spike/dit_medium_f16.safetensors");
    if default.exists() { Some(default) } else { None }
}

#[test]
fn plain_forward_parity_vs_torch() {
    let Some(weights_path) = sa3_dit_weights_path() else {
        eprintln!("SKIP: no real SA3 DiT weights found");
        return;
    };
    let Some(batch_path) = env_path("SA3_PLAIN_BATCH") else {
        eprintln!("SKIP: SA3_PLAIN_BATCH not set");
        return;
    };
    if !batch_path.exists() {
        eprintln!("SKIP: batch file missing");
        return;
    }

    let path_str = weights_path.to_str().expect("utf8 path");
    let pairs = pmetal_bridge::inline_array::load_safetensors_shard(path_str)
        .expect("failed to load SA3 DiT weights shard");
    let raw: HashMap<String, Array> = pairs.into_iter().collect();
    let weights_f32 = upconvert_to_f32(raw);
    let mut model = Sa3Dit::new().expect("build Sa3Dit");
    let report = pmetal_models::loader::load_sa3_dit_weights(&mut model, &weights_f32)
        .expect("weight load must be complete");
    println!("{report:?}");

    let batch_pairs = pmetal_bridge::inline_array::load_safetensors_shard(
        batch_path.to_str().expect("utf8 path"),
    )
    .expect("failed to load batch");
    let batch: HashMap<String, Array> = batch_pairs.into_iter().collect();

    let z_t = batch.get("z_t").expect("z_t").clone();
    let t = batch.get("t").expect("t").clone();
    let cross = batch.get("cross").expect("cross").clone();
    let gcond = batch.get("gcond").expect("gcond").clone();
    let target = batch.get("target").expect("target").clone();
    let torch_output = batch.get("output").expect("output").clone();

    let mut output = model.forward(&z_t, &t, &cross, &gcond, None);
    output.eval();
    let diff = pmetal_models::architectures::stable_audio3::max_abs_diff(&output, &torch_output);
    println!("plain forward max_abs_diff vs torch output = {diff}");

    let mut loss = pmetal_trainer::audio_diffusion::rectified_flow_mse_loss(&output, &target);
    loss.eval();
    println!("rust PLAIN loss = {:.8}", loss.item_f32());
}
