//! Gradient-parity harness -- RUST side (companion to
//! `scratchpad/sa3_grad_parity_torch.py`, deep-research report
//! `sa3-lora-quiet-output-deep-research.md` Sec 3 / candidate 2: "the
//! backward pass has never been cross-verified" -- forward parity
//! (1.76e-4) was proven, but never a gradient).
//!
//! Loads the SAME physical base DiT weights the torch reference script
//! loads (`dit_medium_f16.npz` upconverted fp16->fp32), wraps the same 228
//! Linear/Conv1d targets with `Sa3DitLora` (dora-rows, r16), injects the
//! SAME `lora_a`/`lora_b` values the torch side used (from
//! `shared_lora_init.safetensors`; DoRA `magnitude` is left at its natural
//! `||W||_row` init on both sides -- identical given identical base
//! weights, which also serves as an implicit extra check), forwards the
//! SAME frozen batch (`shared_batch.safetensors`: 2 real precomputed
//! samples, t=[0.5,0.9], fixed seeded noise, local_add_cond=None -- pmetal's
//! actual training-time default), computes the same
//! `rectified_flow_mse_loss`, and dumps loss + all 684 adapter-parameter
//! gradients to `rust_grads.safetensors` for a separate Python comparison
//! script to diff against `torch_grads.safetensors`.
//!
//! Skips cleanly (same convention as `sa3_resume_equivalence.rs`) if the
//! real weights, the shared-batch file, or the shared-init file are
//! absent -- this is a manually-orchestrated harness (paths passed via env
//! vars), not part of the default CI-friendly suite.

use std::collections::HashMap;
use std::path::PathBuf;

use pmetal_bridge::compat::Array;
use pmetal_core::LoraConfig;
use pmetal_lora::LinearAdapter;
use pmetal_lora::stable_audio3_lora::Sa3DitLora;
use pmetal_models::architectures::stable_audio3::{Sa3Dit, upconvert_to_f32};
use pmetal_trainer::audio_diffusion::rectified_flow_mse_loss;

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

fn load_real_base_model(weights_path: &std::path::Path) -> Sa3Dit {
    let path_str = weights_path.to_str().expect("valid UTF-8 path");
    let pairs = pmetal_bridge::inline_array::load_safetensors_shard(path_str)
        .expect("failed to load SA3 DiT weights shard");
    let raw: HashMap<String, Array> = pairs.into_iter().collect();
    let weights_f32 = upconvert_to_f32(raw);
    let mut model = Sa3Dit::new().expect("build Sa3Dit");
    pmetal_models::loader::load_sa3_dit_weights(&mut model, &weights_f32)
        .expect("SA3 DiT weight load must be complete with zero skips");
    model
}

fn load_shard(path: &std::path::Path) -> HashMap<String, Array> {
    let pairs = pmetal_bridge::inline_array::load_safetensors_shard(
        path.to_str().expect("valid UTF-8 path"),
    )
    .unwrap_or_else(|| panic!("failed to load {path:?}"));
    pairs.into_iter().collect()
}

/// Set `lora_a`/`lora_b` on one DoRA adapter from the shared-init shard,
/// keyed by `name` (the same dotted torch-style target name used on the
/// Python side, e.g. "transformer.layers.0.self_attn.to_qkv").
fn inject(adapter: &mut LinearAdapter, name: &str, shared: &HashMap<String, Array>) {
    let a = shared
        .get(&format!("{name}.lora_a"))
        .unwrap_or_else(|| panic!("missing {name}.lora_a in shared-init shard"));
    let b = shared
        .get(&format!("{name}.lora_b"))
        .unwrap_or_else(|| panic!("missing {name}.lora_b in shared-init shard"));
    match adapter {
        LinearAdapter::Dora(d) => {
            assert_eq!(d.lora_a.shape(), a.shape(), "{name}.lora_a shape mismatch");
            assert_eq!(d.lora_b.shape(), b.shape(), "{name}.lora_b shape mismatch");
            d.lora_a = a.clone();
            d.lora_b = b.clone();
        }
        LinearAdapter::Lora(_) => panic!("{name}: expected DoRA, got plain LoRA"),
    }
}

#[test]
fn gradient_parity_vs_torch_reference() {
    let Some(weights_path) = sa3_dit_weights_path() else {
        eprintln!("SKIP: no real SA3 DiT weights found (set SA3_DIT_WEIGHTS)");
        return;
    };
    let Some(batch_path) = env_path("SA3_GRAD_PARITY_BATCH") else {
        eprintln!("SKIP: SA3_GRAD_PARITY_BATCH not set (shared_batch.safetensors)");
        return;
    };
    let Some(init_path) = env_path("SA3_GRAD_PARITY_INIT") else {
        eprintln!("SKIP: SA3_GRAD_PARITY_INIT not set (shared_lora_init.safetensors)");
        return;
    };
    let out_path = env_path("SA3_GRAD_PARITY_OUT")
        .unwrap_or_else(|| PathBuf::from("rust_grads.safetensors"));
    if !batch_path.exists() || !init_path.exists() {
        eprintln!("SKIP: batch/init files don't exist on disk");
        return;
    }

    let base_model = load_real_base_model(&weights_path);
    let config = LoraConfig { r: 16, alpha: 16.0, use_dora: true, ..Default::default() };
    let mut model = Sa3DitLora::from_base(&base_model, &config).expect("wrap with DoRA");

    let shared_init = load_shard(&init_path);

    // ---- Inject the SAME lora_a/lora_b values the torch side used ----
    inject(&mut model.preprocess_conv, "preprocess_conv", &shared_init);
    inject(&mut model.postprocess_conv, "postprocess_conv", &shared_init);
    inject(&mut model.to_cond_embed.fc1, "to_cond_embed.0", &shared_init);
    inject(&mut model.to_cond_embed.fc2, "to_cond_embed.2", &shared_init);
    inject(&mut model.to_global_embed.fc1, "to_global_embed.0", &shared_init);
    inject(&mut model.to_global_embed.fc2, "to_global_embed.2", &shared_init);
    inject(&mut model.to_timestep_embed.fc1, "to_timestep_embed.0", &shared_init);
    inject(&mut model.to_timestep_embed.fc2, "to_timestep_embed.2", &shared_init);
    inject(&mut model.transformer.project_in, "transformer.project_in", &shared_init);
    inject(&mut model.transformer.project_out, "transformer.project_out", &shared_init);
    inject(
        &mut model.transformer.global_cond_embedder.fc1,
        "transformer.global_cond_embedder.0",
        &shared_init,
    );
    inject(
        &mut model.transformer.global_cond_embedder.fc2,
        "transformer.global_cond_embedder.2",
        &shared_init,
    );
    for (i, block) in model.transformer.layers.iter_mut().enumerate() {
        let p = format!("transformer.layers.{i}");
        inject(&mut block.self_attn.to_qkv, &format!("{p}.self_attn.to_qkv"), &shared_init);
        inject(&mut block.self_attn.to_out, &format!("{p}.self_attn.to_out"), &shared_init);
        inject(&mut block.cross_attn.to_q, &format!("{p}.cross_attn.to_q"), &shared_init);
        inject(&mut block.cross_attn.to_kv, &format!("{p}.cross_attn.to_kv"), &shared_init);
        inject(&mut block.cross_attn.to_out, &format!("{p}.cross_attn.to_out"), &shared_init);
        inject(&mut block.ff.proj, &format!("{p}.ff.ff.0.proj"), &shared_init);
        inject(&mut block.ff.out, &format!("{p}.ff.ff.2"), &shared_init);
        inject(&mut block.to_local_embed.fc1, &format!("{p}.to_local_embed.0"), &shared_init);
        inject(&mut block.to_local_embed.fc2, &format!("{p}.to_local_embed.2"), &shared_init);
    }

    // ---- Frozen batch (byte-identical to the torch side) ----
    let batch = load_shard(&batch_path);
    let z_t = batch.get("z_t").expect("z_t").clone();
    let t = batch.get("t").expect("t").clone();
    let cross = batch.get("cross").expect("cross").clone();
    let gcond = batch.get("gcond").expect("gcond").clone();
    let target = batch.get("target").expect("target").clone();

    let loss_fn = |m: &mut Sa3DitLora,
                    (noised, t, cross, global, target): (&Array, &Array, &Array, &Array, &Array)|
     -> Result<Array, pmetal_bridge::compat::Exception> {
        let pred = m
            .forward(noised, t, cross, global, None)
            .map_err(|e| pmetal_bridge::compat::Exception::custom(e.to_string()))?;
        Ok(rectified_flow_mse_loss(&pred, target))
    };

    let mut loss_and_grad = pmetal_bridge::compat::nn::value_and_grad(loss_fn);
    let inputs = (&z_t, &t, &cross, &gcond, &target);
    let (mut loss, gradients) = loss_and_grad(&mut model, inputs).expect("forward+backward");
    loss.eval();
    let loss_val = loss.item_f32();
    println!("rust loss = {loss_val:.8}");

    // ---- Extract the 684 target gradients by the same dotted names ----
    let mut names = vec![
        "preprocess_conv".to_string(),
        "postprocess_conv".to_string(),
        "to_cond_embed.0".to_string(),
        "to_cond_embed.2".to_string(),
        "to_global_embed.0".to_string(),
        "to_global_embed.2".to_string(),
        "to_timestep_embed.0".to_string(),
        "to_timestep_embed.2".to_string(),
        "transformer.project_in".to_string(),
        "transformer.project_out".to_string(),
        "transformer.global_cond_embedder.0".to_string(),
        "transformer.global_cond_embedder.2".to_string(),
    ];
    for i in 0..24 {
        let p = format!("transformer.layers.{i}");
        names.push(format!("{p}.self_attn.to_qkv"));
        names.push(format!("{p}.self_attn.to_out"));
        names.push(format!("{p}.cross_attn.to_q"));
        names.push(format!("{p}.cross_attn.to_kv"));
        names.push(format!("{p}.cross_attn.to_out"));
        names.push(format!("{p}.ff.ff.0.proj"));
        names.push(format!("{p}.ff.ff.2"));
        names.push(format!("{p}.to_local_embed.0"));
        names.push(format!("{p}.to_local_embed.2"));
    }
    assert_eq!(names.len(), 228);

    // Map MY torch-style dotted names to Sa3DitLora's ACTUAL field-name
    // tree (as produced by `impl_module_params!` / `flatten_nested_ref_owned`)
    // -- printed once so a naming mismatch is a loud, readable failure
    // rather than a silent empty comparison.
    let rust_path = |torch_name: &str| -> String {
        // "to_cond_embed.0" -> "to_cond_embed.fc1" / ".2" -> ".fc2"
        // "ff.ff.0.proj" -> "ff.proj" / "ff.ff.2" -> "ff.out"
        // "to_local_embed.0"/".2" -> "to_local_embed.fc1"/"fc2"
        let s = torch_name.to_string();
        let s = s.replace(".to_local_embed.0", ".to_local_embed.fc1");
        let s = s.replace(".to_local_embed.2", ".to_local_embed.fc2");
        let s = if s.starts_with("to_cond_embed.0") {
            "to_cond_embed.fc1".to_string()
        } else if s.starts_with("to_cond_embed.2") {
            "to_cond_embed.fc2".to_string()
        } else if s.starts_with("to_global_embed.0") {
            "to_global_embed.fc1".to_string()
        } else if s.starts_with("to_global_embed.2") {
            "to_global_embed.fc2".to_string()
        } else if s.starts_with("to_timestep_embed.0") {
            "to_timestep_embed.fc1".to_string()
        } else if s.starts_with("to_timestep_embed.2") {
            "to_timestep_embed.fc2".to_string()
        } else if s == "transformer.global_cond_embedder.0" {
            "transformer.global_cond_embedder.fc1".to_string()
        } else if s == "transformer.global_cond_embedder.2" {
            "transformer.global_cond_embedder.fc2".to_string()
        } else {
            s
        };
        s.replace(".ff.ff.0.proj", ".ff.proj").replace(".ff.ff.2", ".ff.out")
    };

    // Debug: print the first 15 keys actually present in `gradients` so a
    // structural naming mismatch is immediately diagnosable.
    let mut sample_keys: Vec<String> = gradients.keys().map(|k| k.to_string()).collect();
    sample_keys.sort();
    println!("gradients dict has {} keys; first 15:", sample_keys.len());
    for k in sample_keys.iter().take(15) {
        println!("  {k}");
    }

    let mut out_entries: Vec<(String, Array)> = Vec::with_capacity(228 * 3);
    let mut missing = Vec::new();
    for torch_name in &names {
        let rp = rust_path(torch_name);
        for attr in ["lora_a", "lora_b", "magnitude"] {
            let key = format!("{rp}.{attr}");
            match gradients.get(key.as_str()) {
                Some(g) => out_entries.push((format!("{torch_name}.{attr}"), g.clone())),
                None => missing.push(key),
            }
        }
    }
    if !missing.is_empty() {
        panic!(
            "gradient key lookup failed for {} of 684 entries; first 10: {:?}\navailable sample keys: {:?}",
            missing.len(),
            &missing[..missing.len().min(10)],
            &sample_keys[..sample_keys.len().min(30)],
        );
    }
    assert_eq!(out_entries.len(), 228 * 3);

    for (_, g) in out_entries.iter_mut() {
        g.eval();
    }
    let refs: Vec<(&str, &Array)> = out_entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
    Array::save_safetensors(out_path.to_str().expect("utf8 path"), &refs);
    println!("wrote {} gradient tensors to {:?}", refs.len(), out_path);

    // Also write the scalar loss next to it for the comparison script.
    std::fs::write(
        out_path.with_file_name("rust_meta.json"),
        format!("{{\"loss\": {loss_val}}}"),
    )
    .expect("write rust_meta.json");
}
