//! Model loading utilities for PMetal.
//!
//! Provides functionality to load model weights from safetensor files,
//! with support for HuggingFace model formats and weight name mapping.
use pmetal_bridge::compat::{
    Array, Exception, ModuleParameters, ModuleParametersExt, Param, nn, transforms,
};

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::architectures::bert::BertForEmbedding;
use crate::architectures::clip::CLIPTextModel;
use crate::architectures::flux::FluxDiT;
use crate::architectures::gemma::GemmaForCausalLM;
use crate::architectures::llama::{LlamaConfig, LlamaForCausalLM};
use crate::architectures::mistral::MistralForCausalLM;
use crate::architectures::mllama::MllamaForConditionalGeneration;
use crate::architectures::nemotron_h::{
    NemotronHForCausalLM, load_nemotron_weights as load_nemotron,
};
use crate::architectures::phi::PhiForCausalLM;
use crate::architectures::qwen2::Qwen2ForCausalLM;
use crate::architectures::qwen3::Qwen3ForCausalLM;
use crate::architectures::qwen3_next::{
    Qwen3NextConfig, Qwen3NextForCausalLM, Qwen3NextSanitizeOptions, sanitize_weights,
};
use crate::architectures::t5::T5EncoderModel;
use crate::architectures::vae::FluxVAE;

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SafeTensors error: {0}")]
    SafeTensors(String),
    #[error("Missing weight: {0}")]
    MissingWeight(String),
    #[error("Shape mismatch for {key}: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        key: String,
        expected: Vec<i32>,
        actual: Vec<i32>,
    },
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("MLX error: {0}")]
    Mlx(String),
    #[error("MLX IO error: {0}")]
    MlxIo(#[from] pmetal_bridge::compat::IoError),
}

impl From<pmetal_bridge::compat::Exception> for LoadError {
    fn from(e: pmetal_bridge::compat::Exception) -> Self {
        Self::Mlx(e.to_string())
    }
}

const PARAM_EVAL_BATCH_SIZE: usize = 128;

/// Load a safetensors shard file into a `HashMap<String, Array>`.
///
/// This wraps `pmetal_bridge::inline_array::load_safetensors_shard` which
/// returns `Option<Vec<(String, InlineArray)>>` and converts it into the
/// `HashMap<String, Array>` that the model loaders expect.
fn load_shard(path: &std::path::Path) -> Result<HashMap<String, Array>, LoadError> {
    let path_str = path.to_str().ok_or_else(|| {
        LoadError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Non-UTF8 path: {:?}", path),
        ))
    })?;
    pmetal_bridge::inline_array::load_safetensors_shard(path_str)
        .map(|pairs| pairs.into_iter().collect::<HashMap<_, _>>())
        .ok_or_else(|| LoadError::SafeTensors(format!("Failed to load safetensors: {}", path_str)))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen3NextLoadOptions {
    pub skip_routed_experts: bool,
}

#[derive(Debug, Clone)]
struct MlxQuantizationConfig {
    bits: i32,
    group_size: i32,
    per_tensor_overrides: HashMap<String, i32>,
}

fn assign_loaded_weights<M: ModuleParameters + ModuleParametersExt>(
    model: &mut M,
    loaded: HashMap<String, Array>,
) {
    let mut params = model.flatten_params_mut();
    for (key, value) in loaded {
        if let Some(param) = params.get_mut(&key) {
            **param = value;
        }
    }
}

fn eval_loaded_parameters<M: ModuleParameters + ModuleParametersExt>(
    model: &M,
) -> Result<(), LoadError> {
    let params = model.flatten_params();
    let arrays: Vec<Array> = params.into_values().collect();
    for chunk in arrays.chunks(PARAM_EVAL_BATCH_SIZE) {
        pmetal_bridge::compat::transforms::eval(chunk.iter())
            .map_err(|e| LoadError::Mlx(e.to_string()))?;
    }
    Ok(())
}

fn load_mlx_quantization_config(
    model_dir: &Path,
) -> Result<Option<MlxQuantizationConfig>, LoadError> {
    let config_path = model_dir.join("config.json");
    if !config_path.exists() {
        return Ok(None);
    }

    let raw = std::fs::read_to_string(&config_path)?;
    let json: serde_json::Value = serde_json::from_str(&raw)?;
    let Some(quant) = json
        .get("quantization")
        .or_else(|| json.get("quantization_config"))
        .or_else(|| {
            json.get("text_config").and_then(|text| {
                text.get("quantization")
                    .or_else(|| text.get("quantization_config"))
            })
        })
    else {
        return Ok(None);
    };

    let bits = quant
        .get("bits")
        .and_then(|value| value.as_i64())
        .unwrap_or(4) as i32;
    let group_size = quant
        .get("group_size")
        .and_then(|value| value.as_i64())
        .unwrap_or(64) as i32;
    if bits <= 0 {
        return Err(LoadError::SafeTensors(format!(
            "Invalid MLX quantization bits in config.json: {bits}"
        )));
    }
    if group_size <= 0 {
        return Err(LoadError::SafeTensors(format!(
            "Invalid MLX quantization group_size in config.json: {group_size}"
        )));
    }

    let per_tensor_overrides = quant
        .get("per_tensor_overrides")
        .and_then(|value| value.as_object())
        .map(|object| {
            object
                .iter()
                .filter_map(|(key, value)| value.as_i64().map(|bits| (key.clone(), bits as i32)))
                .collect()
        })
        .unwrap_or_default();

    Ok(Some(MlxQuantizationConfig {
        bits,
        group_size,
        per_tensor_overrides,
    }))
}

fn quant_aux_base_key(key: &str) -> Option<&str> {
    key.strip_suffix(".scales")
        .or_else(|| key.strip_suffix(".biases"))
}

fn is_quant_aux_key(key: &str) -> bool {
    quant_aux_base_key(key).is_some()
}

fn dequantize_mlx_quantized_weights(
    weights: &mut HashMap<String, Array>,
    config: &MlxQuantizationConfig,
) {
    let base_keys: Vec<String> = weights
        .keys()
        .filter(|key| !is_quant_aux_key(key))
        .filter(|key| {
            weights.contains_key(&format!("{key}.scales"))
                && weights.contains_key(&format!("{key}.biases"))
        })
        .cloned()
        .collect();

    for key in base_keys {
        let Some(weight) = weights.get(&key).cloned() else {
            continue;
        };
        let Some(scales) = weights.get(&format!("{key}.scales")).cloned() else {
            continue;
        };
        let Some(biases) = weights.get(&format!("{key}.biases")).cloned() else {
            continue;
        };
        let bits = config
            .per_tensor_overrides
            .get(&key)
            .copied()
            .unwrap_or(config.bits);
        let dequantized = weight.dequantize(&scales, &biases, config.group_size, bits);
        weights.insert(key, dequantized);
    }

    weights.retain(|key, _| !is_quant_aux_key(key));
}

pub fn load_clip_weights(
    model: &mut CLIPTextModel,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    for (name, weight) in weights {
        let name = if let Some(stripped) = name.strip_prefix("text_model.") {
            stripped
        } else {
            name
        };

        match name {
            "embeddings.token_embedding.weight" => {
                model.token_embedding.weight =
                    pmetal_bridge::compat::module::Param::new(weight.clone())
            }
            "embeddings.position_embedding.weight" => {
                model.position_embedding = pmetal_bridge::compat::module::Param::new(weight.clone())
            }
            "final_layer_norm.weight" => {
                model.final_layer_norm.weight =
                    pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
            }
            "final_layer_norm.bias" => {
                model.final_layer_norm.bias =
                    pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
            }
            _ if name.starts_with("encoder.layers.") => {
                let parts: Vec<&str> = name.split('.').collect();
                let idx = parts[2].parse::<usize>().map_err(|_| {
                    LoadError::SafeTensors(format!("Invalid layer index in key: {}", name))
                })?;
                if idx >= model.layers.len() {
                    continue;
                }
                let sub_path = parts[3..].join(".");
                match sub_path.as_str() {
                    "self_attn.q_proj.weight" => {
                        model.layers[idx].attn.q_proj.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "self_attn.q_proj.bias" => {
                        model.layers[idx].attn.q_proj.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "self_attn.k_proj.weight" => {
                        model.layers[idx].attn.k_proj.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "self_attn.k_proj.bias" => {
                        model.layers[idx].attn.k_proj.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "self_attn.v_proj.weight" => {
                        model.layers[idx].attn.v_proj.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "self_attn.v_proj.bias" => {
                        model.layers[idx].attn.v_proj.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "self_attn.out_proj.weight" => {
                        model.layers[idx].attn.out_proj.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "self_attn.out_proj.bias" => {
                        model.layers[idx].attn.out_proj.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "layer_norm1.weight" => {
                        model.layers[idx].norm1.weight =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "layer_norm1.bias" => {
                        model.layers[idx].norm1.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "layer_norm2.weight" => {
                        model.layers[idx].norm2.weight =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "layer_norm2.bias" => {
                        model.layers[idx].norm2.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "mlp.fc1.weight" => {
                        model.layers[idx].mlp.fc1.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "mlp.fc1.bias" => {
                        model.layers[idx].mlp.fc1.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    "mlp.fc2.weight" => {
                        model.layers[idx].mlp.fc2.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "mlp.fc2.bias" => {
                        model.layers[idx].mlp.fc2.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn load_t5_weights(
    model: &mut T5EncoderModel,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    for (name, weight) in weights {
        match name.as_str() {
            "shared.weight" => {
                model.shared.weight = pmetal_bridge::compat::module::Param::new(weight.clone())
            }
            "encoder.final_layer_norm.weight" => {
                model.final_layer_norm.weight =
                    pmetal_bridge::compat::module::Param::new(weight.clone())
            }
            _ if name.starts_with("encoder.block.") => {
                let parts: Vec<&str> = name.split('.').collect();
                let idx = parts[2].parse::<usize>().map_err(|_| {
                    LoadError::SafeTensors(format!("Invalid layer index in key: {}", name))
                })?;
                if idx >= model.blocks.len() {
                    continue;
                }
                let sub_path = parts[3..].join(".");
                match sub_path.as_str() {
                    "layer.0.SelfAttention.q.weight" => {
                        model.blocks[idx].layer_0_attn.q.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.0.SelfAttention.k.weight" => {
                        model.blocks[idx].layer_0_attn.k.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.0.SelfAttention.v.weight" => {
                        model.blocks[idx].layer_0_attn.v.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.0.SelfAttention.o.weight" => {
                        model.blocks[idx].layer_0_attn.o.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.0.SelfAttention.relative_attention_bias.weight" => {
                        if let Some(ref mut rel_bias) =
                            model.blocks[idx].layer_0_attn.relative_attention_bias
                        {
                            rel_bias.embedding.weight =
                                pmetal_bridge::compat::module::Param::new(weight.clone());
                        }
                    }
                    "layer.0.layer_norm.weight" => {
                        model.blocks[idx].layer_0_norm.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.1.DenseReluDense.wi_0.weight" => {
                        model.blocks[idx].layer_1_mlp.wi_0.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.1.DenseReluDense.wi_1.weight" => {
                        model.blocks[idx].layer_1_mlp.wi_1.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.1.DenseReluDense.wo.weight" => {
                        model.blocks[idx].layer_1_mlp.wo.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    "layer.1.layer_norm.weight" => {
                        model.blocks[idx].layer_1_norm.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone())
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn load_vae_weights(
    model: &mut FluxVAE,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    // Helper to load ResnetBlock weights from HF-style keys
    fn load_resnet_block(
        block: &mut crate::architectures::vae::ResnetBlock,
        weights: &HashMap<String, Array>,
        prefix: &str,
    ) -> Result<(), LoadError> {
        load_group_norm_weight(&mut block.norm1, weights, &format!("{prefix}.norm1"))?;
        load_conv2d_weight(&mut block.conv1, weights, &format!("{prefix}.conv1"))?;
        load_group_norm_weight(&mut block.norm2, weights, &format!("{prefix}.norm2"))?;
        load_conv2d_weight(&mut block.conv2, weights, &format!("{prefix}.conv2"))?;
        if let Some(ref mut shortcut) = block.conv_shortcut {
            // Only load if the weights exist (skip silently if they don't)
            let key = format!("{prefix}.conv_shortcut.weight");
            if weights.contains_key(&key) {
                load_conv2d_weight(shortcut, weights, &format!("{prefix}.conv_shortcut"))?;
            }
        }
        Ok(())
    }

    // Helper to load VAEAttentionBlock weights
    fn load_attn_block(
        attn: &mut crate::architectures::vae::VAEAttentionBlock,
        weights: &HashMap<String, Array>,
        prefix: &str,
    ) -> Result<(), LoadError> {
        load_group_norm_weight(&mut attn.norm, weights, &format!("{prefix}.group_norm"))?;
        load_conv2d_weight(&mut attn.q, weights, &format!("{prefix}.to_q"))?;
        load_conv2d_weight(&mut attn.k, weights, &format!("{prefix}.to_k"))?;
        load_conv2d_weight(&mut attn.v, weights, &format!("{prefix}.to_v"))?;
        load_conv2d_weight(&mut attn.proj_out, weights, &format!("{prefix}.to_out.0"))?;
        Ok(())
    }

    // Encoder weights
    if let Some(ref mut encoder) = model.encoder {
        load_conv2d_weight(&mut encoder.conv_in, weights, "encoder.conv_in")?;

        // Down blocks: block 0 has no downsampler, blocks 1-3 have downsamplers
        load_resnet_block(
            &mut encoder.down_1_0,
            weights,
            "encoder.down_blocks.0.resnets.0",
        )?;
        load_resnet_block(
            &mut encoder.down_1_1,
            weights,
            "encoder.down_blocks.0.resnets.1",
        )?;

        load_resnet_block(
            &mut encoder.down_2_0,
            weights,
            "encoder.down_blocks.1.resnets.0",
        )?;
        load_resnet_block(
            &mut encoder.down_2_1,
            weights,
            "encoder.down_blocks.1.resnets.1",
        )?;
        load_conv2d_weight(
            &mut encoder.down_2_sampler.conv,
            weights,
            "encoder.down_blocks.1.downsamplers.0.conv",
        )?;

        load_resnet_block(
            &mut encoder.down_3_0,
            weights,
            "encoder.down_blocks.2.resnets.0",
        )?;
        load_resnet_block(
            &mut encoder.down_3_1,
            weights,
            "encoder.down_blocks.2.resnets.1",
        )?;
        load_conv2d_weight(
            &mut encoder.down_3_sampler.conv,
            weights,
            "encoder.down_blocks.2.downsamplers.0.conv",
        )?;

        load_resnet_block(
            &mut encoder.down_4_0,
            weights,
            "encoder.down_blocks.3.resnets.0",
        )?;
        load_resnet_block(
            &mut encoder.down_4_1,
            weights,
            "encoder.down_blocks.3.resnets.1",
        )?;
        load_conv2d_weight(
            &mut encoder.down_4_sampler.conv,
            weights,
            "encoder.down_blocks.3.downsamplers.0.conv",
        )?;

        // Mid block
        load_resnet_block(
            &mut encoder.mid_block_1,
            weights,
            "encoder.mid_block.resnets.0",
        )?;
        load_attn_block(
            &mut encoder.mid_attn,
            weights,
            "encoder.mid_block.attentions.0",
        )?;
        load_resnet_block(
            &mut encoder.mid_block_2,
            weights,
            "encoder.mid_block.resnets.1",
        )?;

        load_group_norm_weight(&mut encoder.norm_out, weights, "encoder.conv_norm_out")?;
        load_conv2d_weight(&mut encoder.conv_out, weights, "encoder.conv_out")?;
    }

    // Decoder weights
    let decoder = &mut model.decoder;
    load_conv2d_weight(&mut decoder.conv_in, weights, "decoder.conv_in")?;

    // Mid block
    load_resnet_block(
        &mut decoder.mid_block_1,
        weights,
        "decoder.mid_block.resnets.0",
    )?;
    load_attn_block(
        &mut decoder.mid_attn,
        weights,
        "decoder.mid_block.attentions.0",
    )?;
    load_resnet_block(
        &mut decoder.mid_block_2,
        weights,
        "decoder.mid_block.resnets.1",
    )?;

    // Up blocks: blocks 0-2 have upsamplers, block 3 does not
    load_resnet_block(
        &mut decoder.up_1_0,
        weights,
        "decoder.up_blocks.0.resnets.0",
    )?;
    load_resnet_block(
        &mut decoder.up_1_1,
        weights,
        "decoder.up_blocks.0.resnets.1",
    )?;
    load_resnet_block(
        &mut decoder.up_1_2,
        weights,
        "decoder.up_blocks.0.resnets.2",
    )?;
    load_conv2d_weight(
        &mut decoder.up_1_sampler.conv,
        weights,
        "decoder.up_blocks.0.upsamplers.0.conv",
    )?;

    load_resnet_block(
        &mut decoder.up_2_0,
        weights,
        "decoder.up_blocks.1.resnets.0",
    )?;
    load_resnet_block(
        &mut decoder.up_2_1,
        weights,
        "decoder.up_blocks.1.resnets.1",
    )?;
    load_resnet_block(
        &mut decoder.up_2_2,
        weights,
        "decoder.up_blocks.1.resnets.2",
    )?;
    load_conv2d_weight(
        &mut decoder.up_2_sampler.conv,
        weights,
        "decoder.up_blocks.1.upsamplers.0.conv",
    )?;

    load_resnet_block(
        &mut decoder.up_3_0,
        weights,
        "decoder.up_blocks.2.resnets.0",
    )?;
    load_resnet_block(
        &mut decoder.up_3_1,
        weights,
        "decoder.up_blocks.2.resnets.1",
    )?;
    load_resnet_block(
        &mut decoder.up_3_2,
        weights,
        "decoder.up_blocks.2.resnets.2",
    )?;
    load_conv2d_weight(
        &mut decoder.up_3_sampler.conv,
        weights,
        "decoder.up_blocks.2.upsamplers.0.conv",
    )?;

    load_resnet_block(
        &mut decoder.up_4_0,
        weights,
        "decoder.up_blocks.3.resnets.0",
    )?;
    load_resnet_block(
        &mut decoder.up_4_1,
        weights,
        "decoder.up_blocks.3.resnets.1",
    )?;
    load_resnet_block(
        &mut decoder.up_4_2,
        weights,
        "decoder.up_blocks.3.resnets.2",
    )?;

    load_group_norm_weight(&mut decoder.norm_out, weights, "decoder.conv_norm_out")?;
    load_conv2d_weight(&mut decoder.conv_out, weights, "decoder.conv_out")?;

    Ok(())
}

pub fn load_flux_weights(
    model: &mut FluxDiT,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    for (name, weight) in weights {
        let name = if let Some(stripped) = name.strip_prefix("model.diffusion_model.") {
            stripped
        } else {
            name
        };

        if name.starts_with("double_blocks.") {
            let parts: Vec<&str> = name.split('.').collect();
            let idx = parts[1].parse::<usize>().map_err(|_| {
                LoadError::SafeTensors(format!("Invalid block index in key: {}", name))
            })?;
            if idx >= model.blocks.len() {
                continue;
            }
            let sub_path = parts[2..].join(".");

            match sub_path.as_str() {
                "img_mod.lin.weight" => {
                    model.blocks[idx].norm1_a.linear.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_mod.lin.bias" => {
                    model.blocks[idx].norm1_a.linear.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "txt_mod.lin.weight" => {
                    model.blocks[idx].norm1_b.linear.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_mod.lin.bias" => {
                    model.blocks[idx].norm1_b.linear.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "img_attn.qkv.weight" => {
                    model.blocks[idx].attn.a_to_qkv.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_attn.qkv.bias" => {
                    model.blocks[idx].attn.a_to_qkv.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "txt_attn.qkv.weight" => {
                    model.blocks[idx].attn.b_to_qkv.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_attn.qkv.bias" => {
                    model.blocks[idx].attn.b_to_qkv.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "img_attn.norm.query_norm.scale" => {
                    model.blocks[idx].attn.norm_q_a.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_attn.norm.key_norm.scale" => {
                    model.blocks[idx].attn.norm_k_a.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_attn.norm.query_norm.scale" => {
                    model.blocks[idx].attn.norm_q_b.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_attn.norm.key_norm.scale" => {
                    model.blocks[idx].attn.norm_k_b.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }

                "img_attn.proj.weight" => {
                    model.blocks[idx].attn.a_to_out.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_attn.proj.bias" => {
                    model.blocks[idx].attn.a_to_out.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "txt_attn.proj.weight" => {
                    model.blocks[idx].attn.b_to_out.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_attn.proj.bias" => {
                    model.blocks[idx].attn.b_to_out.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "img_mlp.0.weight" => {
                    model.blocks[idx].ff_a[0].weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_mlp.0.bias" => {
                    model.blocks[idx].ff_a[0].bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "img_mlp.2.weight" => {
                    model.blocks[idx].ff_a[1].weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_mlp.2.bias" => {
                    model.blocks[idx].ff_a[1].bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "txt_mlp.0.weight" => {
                    model.blocks[idx].ff_b[0].weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_mlp.0.bias" => {
                    model.blocks[idx].ff_b[0].bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "txt_mlp.2.weight" => {
                    model.blocks[idx].ff_b[1].weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_mlp.2.bias" => {
                    model.blocks[idx].ff_b[1].bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                _ => {}
            }
        } else if name.starts_with("single_blocks.") {
            let parts: Vec<&str> = name.split('.').collect();
            let idx = parts[1].parse::<usize>().map_err(|_| {
                LoadError::SafeTensors(format!("Invalid block index in key: {}", name))
            })?;
            if idx >= model.single_blocks.len() {
                continue;
            }
            let sub_path = parts[2..].join(".");

            match sub_path.as_str() {
                "modulation.lin.weight" => {
                    model.single_blocks[idx].norm.linear.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "modulation.lin.bias" => {
                    model.single_blocks[idx].norm.linear.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "linear1.weight" => {
                    model.single_blocks[idx].to_qkv_mlp.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "linear1.bias" => {
                    model.single_blocks[idx].to_qkv_mlp.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "linear2.weight" => {
                    model.single_blocks[idx].proj_out.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "linear2.bias" => {
                    model.single_blocks[idx].proj_out.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "norm.query_norm.scale" => {
                    model.single_blocks[idx].norm_q_a.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "norm.key_norm.scale" => {
                    model.single_blocks[idx].norm_k_a.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                _ => {}
            }
        } else {
            match name {
                "time_in.in_layer.weight" => {
                    model.time_embedder.linear_1.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "time_in.in_layer.bias" => {
                    model.time_embedder.linear_1.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "time_in.out_layer.weight" => {
                    model.time_embedder.linear_2.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "time_in.out_layer.bias" => {
                    model.time_embedder.linear_2.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "txt_in.weight" => {
                    model.context_embedder.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "txt_in.bias" => {
                    model.context_embedder.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "vector_in.in_layer.weight" => {
                    model.pooled_text_embedder[0].weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "vector_in.in_layer.bias" => {
                    model.pooled_text_embedder[0].bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "vector_in.out_layer.weight" => {
                    model.pooled_text_embedder[1].weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "vector_in.out_layer.bias" => {
                    model.pooled_text_embedder[1].bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "guidance_in.in_layer.weight" => {
                    if let Some(ref mut ge) = model.guidance_embedder {
                        ge.linear_1.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone());
                    }
                }
                "guidance_in.in_layer.bias" => {
                    if let Some(ref mut ge) = model.guidance_embedder {
                        ge.linear_1.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()));
                    }
                }
                "guidance_in.out_layer.weight" => {
                    if let Some(ref mut ge) = model.guidance_embedder {
                        ge.linear_2.weight =
                            pmetal_bridge::compat::module::Param::new(weight.clone());
                    }
                }
                "guidance_in.out_layer.bias" => {
                    if let Some(ref mut ge) = model.guidance_embedder {
                        ge.linear_2.bias =
                            pmetal_bridge::compat::module::Param::new(Some(weight.clone()));
                    }
                }

                "img_in.weight" => {
                    model.x_embedder.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "img_in.bias" => {
                    model.x_embedder.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }

                "final_layer.adaLN_modulation.1.weight" => {
                    model.final_norm_out.linear.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "final_layer.adaLN_modulation.1.bias" => {
                    model.final_norm_out.linear.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                "final_layer.linear.weight" => {
                    model.final_proj_out.weight =
                        pmetal_bridge::compat::module::Param::new(weight.clone())
                }
                "final_layer.linear.bias" => {
                    model.final_proj_out.bias =
                        pmetal_bridge::compat::module::Param::new(Some(weight.clone()))
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Weight index for sharded models.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct WeightIndex {
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
    pub weight_map: HashMap<String, String>,
}

fn is_non_text_auxiliary_weight(key: &str) -> bool {
    key.starts_with("model.visual.")
        || key.starts_with("visual.")
        || key.starts_with("model.audio.")
        || key.starts_with("model.multi_modal_projector.")
}

fn is_qwen3_next_raw_routed_expert_weight(key: &str) -> bool {
    key.contains(".mlp.experts.")
}

fn should_keep_qwen3_next_raw_weight(key: &str, options: Qwen3NextLoadOptions) -> bool {
    !(is_non_text_auxiliary_weight(key)
        || key.contains("mtp.")
        || options.skip_routed_experts && is_qwen3_next_raw_routed_expert_weight(key))
}

fn is_qwen3_next_routed_expert_param_key(key: &str) -> bool {
    key.ends_with(".mlp.switch_mlp_gate_proj")
        || key.ends_with(".mlp.switch_mlp_up_proj")
        || key.ends_with(".mlp.switch_mlp_down_proj")
}

fn is_qwen3_next_allowed_missing_param(key: &str, options: Qwen3NextLoadOptions) -> bool {
    options.skip_routed_experts && is_qwen3_next_routed_expert_param_key(key)
}

/// Validate that a shard path does not escape the model directory (path traversal protection).
///
/// HuggingFace cache uses symlinks: snapshot files point to `../../blobs/`.
/// We validate that the canonical shard path stays within the HF repo root
/// (the common ancestor of both `snapshots/` and `blobs/`), not just the
/// snapshot directory itself.
fn validate_shard_path(
    model_dir: &Path,
    shard_file: &str,
) -> Result<std::path::PathBuf, LoadError> {
    // Reject path traversal in the shard filename itself
    if shard_file.contains("..") || shard_file.starts_with('/') {
        return Err(LoadError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("Shard filename contains path traversal: {}", shard_file),
        )));
    }
    let shard_path = model_dir.join(shard_file);
    let canonical_dir = model_dir.canonicalize().map_err(LoadError::Io)?;
    let canonical_shard = shard_path.canonicalize().map_err(|e| {
        LoadError::Io(std::io::Error::new(
            e.kind(),
            format!(
                "Shard file not found: {} (in {})",
                shard_file,
                model_dir.display()
            ),
        ))
    })?;
    // First check: shard is directly inside model_dir (non-symlinked case)
    if canonical_shard.starts_with(&canonical_dir) {
        // Return original path to preserve .safetensors extension for mlx-rs
        return Ok(shard_path);
    }
    // Second check: HF cache layout — shard symlinks to ../../blobs/ within
    // the same repo directory (e.g. models--Org--Name/{snapshots,blobs}/)
    // Allow if both canonical paths share the same HF repo root.
    if let Some(repo_root) = find_hf_repo_root(&canonical_dir) {
        if canonical_shard.starts_with(&repo_root) {
            // Return original symlink path to preserve .safetensors extension
            return Ok(shard_path);
        }
    }
    Err(LoadError::Io(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!("Shard path escapes model directory: {:?}", shard_path),
    )))
}

/// Find the HuggingFace repo root directory for a given path.
///
/// HF cache layout: `~/.cache/huggingface/hub/models--Org--Name/snapshots/<hash>/`
/// The repo root is `models--Org--Name/` which contains both `snapshots/` and `blobs/`.
fn find_hf_repo_root(path: &Path) -> Option<std::path::PathBuf> {
    let mut current = Some(path);
    while let Some(p) = current {
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("models--") || name.starts_with("datasets--") {
                return Some(p.to_path_buf());
            }
        }
        current = p.parent();
    }
    None
}

/// Load generic weights using safetensors.
pub fn load_generic_weights<M: ModuleParameters + ModuleParametersExt>(
    model: &mut M,
    model_dir: impl AsRef<Path>,
) -> Result<(), LoadError> {
    let model_dir = model_dir.as_ref();
    let single_file = model_dir.join("model.safetensors");
    if single_file.exists() {
        let loaded = load_shard(&single_file)?;
        assign_loaded_weights(model, loaded);
        eval_loaded_parameters(model)?;
        return Ok(());
    }
    let index_path = model_dir.join("model.safetensors.index.json");
    if !index_path.exists() {
        return Err(LoadError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "No weights found",
        )));
    }
    let index_content = std::fs::read_to_string(&index_path).map_err(LoadError::Io)?;
    let index: WeightIndex = serde_json::from_str(&index_content)?;
    let shard_files: HashSet<&String> = index.weight_map.values().collect();
    for shard_file in shard_files {
        let shard_path = validate_shard_path(model_dir, shard_file)?;
        let loaded = load_shard(&shard_path)?;
        assign_loaded_weights(model, loaded);
    }
    eval_loaded_parameters(model)?;
    Ok(())
}

fn load_weights_filtered<F>(
    model_dir: impl AsRef<Path>,
    mut keep_key: F,
) -> Result<HashMap<String, Array>, LoadError>
where
    F: FnMut(&str) -> bool,
{
    let model_dir = model_dir.as_ref();
    let quant_config = load_mlx_quantization_config(model_dir)?;
    let mut all_weights = HashMap::new();
    let single_file = model_dir.join("model.safetensors");
    if single_file.exists() {
        let mut weights = load_shard(&single_file)?;
        if let Some(config) = &quant_config {
            dequantize_mlx_quantized_weights(&mut weights, config);
        }
        return Ok(weights
            .into_iter()
            .filter(|(key, _)| keep_key(key) && !is_quant_aux_key(key))
            .collect());
    }

    let index_path = model_dir.join("model.safetensors.index.json");
    if !index_path.exists() {
        return Err(LoadError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "No weights found",
        )));
    }

    let index_content = std::fs::read_to_string(&index_path).map_err(LoadError::Io)?;
    let index: WeightIndex = serde_json::from_str(&index_content)?;
    let wanted_keys: HashSet<String> = index
        .weight_map
        .keys()
        .filter(|key| {
            keep_key(key)
                || quant_config.is_some() && quant_aux_base_key(key).is_some_and(&mut keep_key)
        })
        .cloned()
        .collect();
    let shard_files: HashSet<&String> = index
        .weight_map
        .iter()
        .filter(|(key, _)| wanted_keys.contains(*key))
        .map(|(_, shard_file)| shard_file)
        .collect();

    for shard_file in shard_files {
        let shard_path = validate_shard_path(model_dir, shard_file)?;
        let shard_weights = load_shard(&shard_path)?;
        all_weights.extend(
            shard_weights
                .into_iter()
                .filter(|(key, _)| wanted_keys.contains(key)),
        );
    }

    if let Some(config) = &quant_config {
        dequantize_mlx_quantized_weights(&mut all_weights, config);
    }

    Ok(all_weights
        .into_iter()
        .filter(|(key, _)| keep_key(key) && !is_quant_aux_key(key))
        .collect())
}

pub fn load_nemotron_weights(
    model: &mut NemotronHForCausalLM,
    model_dir: impl AsRef<Path>,
) -> Result<(), LoadError> {
    let weights = load_weights(model_dir)?;
    load_nemotron(model, &weights).map_err(|e| LoadError::SafeTensors(format!("{:?}", e)))
}

/// Load weights for Qwen3Next models with sanitization.
///
/// Handles expert weight stacking, (1+w) RMSNorm offset, and conv1d transposition.
pub fn load_qwen3_next_weights(
    model: &mut Qwen3NextForCausalLM,
    model_dir: impl AsRef<Path>,
    config: &Qwen3NextConfig,
) -> Result<(), LoadError> {
    load_qwen3_next_weights_with_options(model, model_dir, config, Qwen3NextLoadOptions::default())
}

pub fn load_qwen3_next_weights_with_options(
    model: &mut Qwen3NextForCausalLM,
    model_dir: impl AsRef<Path>,
    config: &Qwen3NextConfig,
    options: Qwen3NextLoadOptions,
) -> Result<(), LoadError> {
    let mut weights = load_weights_filtered(model_dir, |key| {
        should_keep_qwen3_next_raw_weight(key, options)
    })?;
    sanitize_weights(
        &mut weights,
        config,
        Qwen3NextSanitizeOptions {
            skip_routed_experts: options.skip_routed_experts,
        },
    )
    .map_err(|e| LoadError::SafeTensors(format!("{:?}", e)))?;

    // Apply sanitized weights to model parameters
    let mut params = model.flatten_params_mut();
    let expected_keys: HashSet<String> = params.keys().map(|key| key.to_string()).collect();
    let mut loaded_param_keys = HashSet::new();
    let mut matched = 0usize;
    let mut unmatched = Vec::new();
    for (key, value) in &weights {
        if let Some(param) = params.get_mut(&**key) {
            **param = value.clone();
            loaded_param_keys.insert(key.clone());
            matched += 1;
        } else {
            unmatched.push(key.clone());
        }
    }
    if !unmatched.is_empty() {
        tracing::warn!(
            "Qwen3Next weight loading skipped {} unmatched weights (first 10): {:?}",
            unmatched.len(),
            &unmatched[..unmatched.len().min(10)]
        );
    }

    let missing: Vec<String> = expected_keys
        .difference(&loaded_param_keys)
        .filter(|key| !is_qwen3_next_allowed_missing_param(key, options))
        .take(20)
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(LoadError::SafeTensors(format!(
            "Qwen3Next weight loading is missing model parameters: {:?}",
            missing
        )));
    }

    tracing::info!("Qwen3Next weight loading: all {matched} weights matched successfully");
    Ok(())
}

/// Load all safetensor weights from a model directory.
pub fn load_weights(model_dir: impl AsRef<Path>) -> Result<HashMap<String, Array>, LoadError> {
    load_weights_filtered(model_dir, |_| true)
}

pub fn load_llama_weights(
    model: &mut LlamaForCausalLM,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    if let Some(w) = weights.get("model.embed_tokens.weight") {
        model.model.embed_tokens.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight("model.embed_tokens.weight".into()));
    }
    for (i, layer) in model.model.layers.iter_mut().enumerate() {
        let prefix = format!("model.layers.{i}");
        load_linear_weight(
            &mut layer.self_attn.q_proj,
            weights,
            &format!("{prefix}.self_attn.q_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.k_proj,
            weights,
            &format!("{prefix}.self_attn.k_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.v_proj,
            weights,
            &format!("{prefix}.self_attn.v_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.o_proj,
            weights,
            &format!("{prefix}.self_attn.o_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.gate_proj,
            weights,
            &format!("{prefix}.mlp.gate_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.up_proj,
            weights,
            &format!("{prefix}.mlp.up_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.down_proj,
            weights,
            &format!("{prefix}.mlp.down_proj"),
        )?;
        load_rms_norm_weight(
            &mut layer.input_layernorm,
            weights,
            &format!("{prefix}.input_layernorm"),
        )?;
        load_rms_norm_weight(
            &mut layer.post_attention_layernorm,
            weights,
            &format!("{prefix}.post_attention_layernorm"),
        )?;
    }
    load_rms_norm_weight(&mut model.model.norm, weights, "model.norm")?;
    if let Some(ref mut lm_head) = model.lm_head {
        if let Some(w) = weights.get("lm_head.weight") {
            lm_head.weight = pmetal_bridge::compat::module::Param::new(w.clone());
        }
    }
    Ok(())
}

pub fn load_mistral_weights(
    model: &mut MistralForCausalLM,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    if let Some(w) = weights.get("model.embed_tokens.weight") {
        model.model.embed_tokens.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight("model.embed_tokens.weight".into()));
    }
    for (i, layer) in model.model.layers.iter_mut().enumerate() {
        let prefix = format!("model.layers.{i}");
        load_linear_weight(
            &mut layer.self_attn.q_proj,
            weights,
            &format!("{prefix}.self_attn.q_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.k_proj,
            weights,
            &format!("{prefix}.self_attn.k_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.v_proj,
            weights,
            &format!("{prefix}.self_attn.v_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.o_proj,
            weights,
            &format!("{prefix}.self_attn.o_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.gate_proj,
            weights,
            &format!("{prefix}.mlp.gate_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.up_proj,
            weights,
            &format!("{prefix}.mlp.up_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.down_proj,
            weights,
            &format!("{prefix}.mlp.down_proj"),
        )?;
        load_rms_norm_weight(
            &mut layer.input_layernorm,
            weights,
            &format!("{prefix}.input_layernorm"),
        )?;
        load_rms_norm_weight(
            &mut layer.post_attention_layernorm,
            weights,
            &format!("{prefix}.post_attention_layernorm"),
        )?;
    }
    load_rms_norm_weight(&mut model.model.norm, weights, "model.norm")?;
    if let Some(ref mut lm_head) = model.lm_head {
        if let Some(w) = weights.get("lm_head.weight") {
            lm_head.weight = pmetal_bridge::compat::module::Param::new(w.clone());
        }
    }
    Ok(())
}

pub fn load_gemma_weights(
    model: &mut GemmaForCausalLM,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    if let Some(w) = weights.get("model.embed_tokens.weight") {
        model.model.embed_tokens.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight("model.embed_tokens.weight".into()));
    }
    if let Some(ref mut layers) = model.model.layers.gemma1 {
        for (i, layer) in layers.iter_mut().enumerate() {
            let prefix = format!("model.layers.{i}");
            load_linear_weight(
                &mut layer.self_attn.q_proj,
                weights,
                &format!("{prefix}.self_attn.q_proj"),
            )?;
            load_linear_weight(
                &mut layer.self_attn.k_proj,
                weights,
                &format!("{prefix}.self_attn.k_proj"),
            )?;
            load_linear_weight(
                &mut layer.self_attn.v_proj,
                weights,
                &format!("{prefix}.self_attn.v_proj"),
            )?;
            load_linear_weight(
                &mut layer.self_attn.o_proj,
                weights,
                &format!("{prefix}.self_attn.o_proj"),
            )?;
            load_linear_weight(
                &mut layer.mlp.gate_proj,
                weights,
                &format!("{prefix}.mlp.gate_proj"),
            )?;
            load_linear_weight(
                &mut layer.mlp.up_proj,
                weights,
                &format!("{prefix}.mlp.up_proj"),
            )?;
            load_linear_weight(
                &mut layer.mlp.down_proj,
                weights,
                &format!("{prefix}.mlp.down_proj"),
            )?;
            load_gemma_rms_norm_weight(
                &mut layer.input_layernorm,
                weights,
                &format!("{prefix}.input_layernorm"),
            )?;
            load_gemma_rms_norm_weight(
                &mut layer.post_attention_layernorm,
                weights,
                &format!("{prefix}.post_attention_layernorm"),
            )?;
        }
    } else if let Some(ref mut layers) = model.model.layers.gemma2 {
        for (i, layer) in layers.iter_mut().enumerate() {
            let prefix = format!("model.layers.{i}");
            load_linear_weight(
                &mut layer.self_attn.q_proj,
                weights,
                &format!("{prefix}.self_attn.q_proj"),
            )?;
            load_linear_weight(
                &mut layer.self_attn.k_proj,
                weights,
                &format!("{prefix}.self_attn.k_proj"),
            )?;
            load_linear_weight(
                &mut layer.self_attn.v_proj,
                weights,
                &format!("{prefix}.self_attn.v_proj"),
            )?;
            load_linear_weight(
                &mut layer.self_attn.o_proj,
                weights,
                &format!("{prefix}.self_attn.o_proj"),
            )?;
            load_linear_weight(
                &mut layer.mlp.gate_proj,
                weights,
                &format!("{prefix}.mlp.gate_proj"),
            )?;
            load_linear_weight(
                &mut layer.mlp.up_proj,
                weights,
                &format!("{prefix}.mlp.up_proj"),
            )?;
            load_linear_weight(
                &mut layer.mlp.down_proj,
                weights,
                &format!("{prefix}.mlp.down_proj"),
            )?;
            load_gemma_rms_norm_weight(
                &mut layer.input_layernorm,
                weights,
                &format!("{prefix}.input_layernorm"),
            )?;
            load_gemma_rms_norm_weight(
                &mut layer.post_attention_layernorm,
                weights,
                &format!("{prefix}.post_attention_layernorm"),
            )?;
            load_gemma_rms_norm_weight(
                &mut layer.pre_feedforward_layernorm,
                weights,
                &format!("{prefix}.pre_feedforward_layernorm"),
            )?;
            load_gemma_rms_norm_weight(
                &mut layer.post_feedforward_layernorm,
                weights,
                &format!("{prefix}.post_feedforward_layernorm"),
            )?;
        }
    }
    load_gemma_rms_norm_weight(&mut model.model.norm, weights, "model.norm")?;
    Ok(())
}

pub fn load_phi_weights(
    model: &mut PhiForCausalLM,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    if let Some(w) = weights.get("model.embed_tokens.weight") {
        model.model.embed_tokens.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight("model.embed_tokens.weight".into()));
    }
    for (i, layer) in model.model.layers.iter_mut().enumerate() {
        let prefix = format!("model.layers.{i}");
        load_linear_weight(
            &mut layer.self_attn.q_proj,
            weights,
            &format!("{prefix}.self_attn.q_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.k_proj,
            weights,
            &format!("{prefix}.self_attn.k_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.v_proj,
            weights,
            &format!("{prefix}.self_attn.v_proj"),
        )?;
        load_linear_weight(
            &mut layer.self_attn.o_proj,
            weights,
            &format!("{prefix}.self_attn.o_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.gate_up_proj,
            weights,
            &format!("{prefix}.mlp.gate_up_proj"),
        )?;
        load_linear_weight(
            &mut layer.mlp.down_proj,
            weights,
            &format!("{prefix}.mlp.down_proj"),
        )?;
        load_phi_rms_norm_weight(
            &mut layer.input_layernorm,
            weights,
            &format!("{prefix}.input_layernorm"),
        )?;
        load_phi_rms_norm_weight(
            &mut layer.post_attention_layernorm,
            weights,
            &format!("{prefix}.post_attention_layernorm"),
        )?;
    }
    load_phi_rms_norm_weight(&mut model.model.norm, weights, "model.norm")?;
    load_linear_weight(&mut model.lm_head, weights, "lm_head")?;
    Ok(())
}

fn load_linear_weight(
    linear: &mut pmetal_bridge::compat::nn::Linear,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        linear.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    let bias_key = format!("{prefix}.bias");
    if let Some(b) = weights.get(&bias_key) {
        linear.bias = pmetal_bridge::compat::module::Param::new(Some(b.clone()));
    }
    Ok(())
}

fn load_rms_norm_weight(
    norm: &mut pmetal_bridge::compat::nn::RmsNorm,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        norm.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    Ok(())
}

#[allow(dead_code)] // Utility for architectures that use LayerNorm (e.g. GPT-style models)
fn load_layer_norm_weight(
    norm: &mut pmetal_bridge::compat::nn::LayerNorm,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        norm.weight = pmetal_bridge::compat::module::Param::new(Some(w.clone()));
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    let bias_key = format!("{prefix}.bias");
    if let Some(b) = weights.get(&bias_key) {
        norm.bias = pmetal_bridge::compat::module::Param::new(Some(b.clone()));
    }
    Ok(())
}

fn load_gemma_rms_norm_weight(
    norm: &mut crate::architectures::gemma::GemmaRmsNorm,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        norm.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    Ok(())
}

fn load_phi_rms_norm_weight(
    norm: &mut crate::architectures::phi::PhiRMSNorm,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        norm.weight = pmetal_bridge::compat::module::Param::new(w.clone());
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    Ok(())
}

fn load_conv2d_weight(
    conv: &mut nn::Conv2d,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        // HF/PyTorch Conv2d weights are [O, I, H, W], MLX uses [O, H, W, I]
        let w = w.transpose_axes(&[0, 2, 3, 1]);
        conv.weight = pmetal_bridge::compat::module::Param::new(w);
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    let bias_key = format!("{prefix}.bias");
    if let Some(b) = weights.get(&bias_key) {
        conv.bias = pmetal_bridge::compat::module::Param::new(Some(b.clone()));
    }
    Ok(())
}

fn load_group_norm_weight(
    norm: &mut nn::GroupNorm,
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(), LoadError> {
    let weight_key = format!("{prefix}.weight");
    if let Some(w) = weights.get(&weight_key) {
        norm.weight = pmetal_bridge::compat::module::Param::new(Some(w.clone()));
    } else {
        return Err(LoadError::MissingWeight(weight_key));
    }
    let bias_key = format!("{prefix}.bias");
    if let Some(b) = weights.get(&bias_key) {
        norm.bias = pmetal_bridge::compat::module::Param::new(Some(b.clone()));
    }
    Ok(())
}

/// Load weights for BERT/RoBERTa/DistilBERT models from a HuggingFace checkpoint.
///
/// HuggingFace BERT checkpoints use a different naming convention than PMetal's
/// internal parameter paths.  This function maps HF names to PMetal names before
/// loading, so standard `model.safetensors` files from the HF Hub work without
/// any prior conversion.
///
/// ## Name mapping
///
/// | HuggingFace key pattern               | PMetal parameter path                |
/// |---------------------------------------|--------------------------------------|
/// | `bert.embeddings.*`                   | `model.embeddings.*`                 |
/// | `bert.encoder.layer.{i}.*`            | `model.layers.{i}.*`                 |
/// | `attention.self.query`                | `attention.query`                    |
/// | `attention.self.key`                  | `attention.key`                      |
/// | `attention.self.value`                | `attention.value`                    |
/// | `attention.output.dense`              | `attention_output.dense`             |
/// | `intermediate.dense`                  | `intermediate.dense`                 |
/// | `output.dense` (FFN)                  | `output.dense`                       |
/// | `LayerNorm` (any position)            | `layer_norm`                         |
/// | `embeddings.position_ids`             | skipped (buffer, not a parameter)    |
/// | `pooler.*`                            | skipped (not part of BertForEmbedding)|
///
/// Both `bert.` prefixed keys (standard BERT / RoBERTa) and bare keys (some
/// fine-tuned checkpoints that strip the top-level prefix) are handled.
pub fn load_bert_weights(
    model: &mut BertForEmbedding,
    weights: &HashMap<String, Array>,
) -> Result<(), LoadError> {
    let mut params = model.flatten_params_mut();
    let mut matched: usize = 0;

    for (hf_name, weight) in weights {
        // Skip non-parameter buffers and the optional pooler head (not part of
        // BertForEmbedding which is embeddings-only).
        if hf_name.ends_with("position_ids")
            || hf_name.starts_with("pooler.")
            || hf_name.starts_with("bert.pooler.")
        {
            continue;
        }

        // Map the HF key to the PMetal parameter path.
        let pmetal_name = remap_bert_weight_name(hf_name);

        if let Some(param) = params.get_mut(&*pmetal_name) {
            **param = weight.clone();
            matched += 1;
        }
        // Silently skip keys that don't have a corresponding PMetal parameter
        // (e.g. cls.predictions.*, cls.seq_relationship.* from MLM/NSP heads).
    }

    if matched == 0 {
        return Err(LoadError::SafeTensors(
            "BERT weight loading: no parameters matched. \
             Verify that the checkpoint is a BERT/RoBERTa model."
                .into(),
        ));
    }

    tracing::info!("BERT weight loading: {matched} parameters loaded successfully");
    Ok(())
}

/// Map a single HuggingFace BERT weight name to the corresponding PMetal
/// parameter path.
///
/// Called once per key in the safetensors file; cheap string manipulation only.
fn remap_bert_weight_name(hf_name: &str) -> String {
    // 1. Strip the top-level `bert.` prefix emitted by the standard HF BERT
    //    implementation (not present in some fine-tuned variants).
    let name = hf_name.strip_prefix("bert.").unwrap_or(hf_name);

    // 2. Remap `encoder.layer.{i}` → `layers.{i}` (drop "encoder." wrapper).
    let name = if let Some(rest) = name.strip_prefix("encoder.layer.") {
        // rest = "{i}.{...}"  e.g. "0.attention.self.query.weight"
        format!("layers.{rest}")
    } else {
        name.to_string()
    };

    // 3. Remap attention sub-structure:
    //    `attention.self.query`  → `attention.query`
    //    `attention.self.key`    → `attention.key`
    //    `attention.self.value`  → `attention.value`
    //    `attention.output.dense` → `attention_output.dense`
    let name = name
        .replace("attention.self.query", "attention.query")
        .replace("attention.self.key", "attention.key")
        .replace("attention.self.value", "attention.value")
        .replace("attention.output.dense", "attention_output.dense")
        .replace("attention.output.LayerNorm", "attention_output.layer_norm");

    // 4. Remap LayerNorm everywhere: `LayerNorm` → `layer_norm`.
    //    This covers `embeddings.LayerNorm`, `output.LayerNorm`, etc.
    let name = name.replace("LayerNorm", "layer_norm");

    // 5. Prepend `model.` to match `BertForEmbedding { model: BertModel }`.
    format!("model.{name}")
}

// ── Stable Audio 3 (SA3) medium DiT weight loading (Phase 1) ───────────────
//
// See `crate::architectures::stable_audio3` for the model itself. Two
// loading paths, clearly separated:
//
//   1. `rename_sa3_dit_key` / `load_sa3_dit_weights` — the PRIMARY, TESTED
//      path. `dit_medium_f16.npz` (the only real checkpoint that exists
//      locally — Phase 0 already established there is no raw PyTorch
//      checkpoint on disk) is ALREADY in MLX-format key space (it was
//      produced by `dit_mlx_medium.py::convert_weights` at some point
//      upstream), so this only needs a handful of small renames to match
//      our `Sa3Dit` struct's own `ModuleParameters` leaf names, plus a shape
//      squeeze for the two 1x1-conv weights.
//   2. `pytorch_to_mlx_sa3_key` — a FALLBACK path implementing the
//      documented PyTorch→MLX rename rules from
//      `dit_mlx_medium.py::convert_weights` (prefix strip, `.gamma`→
//      `.weight`, conv axis transpose, `to_local_embed.{0,2}.`→
//      `to_local_embed.seq.{0,2}.`), for a raw `stable-audio-3-medium`
//      safetensors checkpoint if one ever becomes available. **UNTESTED**
//      end-to-end (no such checkpoint exists locally to test against) —
//      only the string-transform logic itself is unit-tested below. Its
//      output feeds into `rename_sa3_dit_key` (both land in the same
//      MLX-format key space), so the pipeline is: raw PyTorch key →
//      `pytorch_to_mlx_sa3_key` → MLX-format key → `rename_sa3_dit_key` →
//      Rust param path.

/// The 4 keys present in `dit_medium_f16.npz` that are legitimately NOT part
/// of the [`crate::architectures::stable_audio3::Sa3Dit`] module — empirically
/// confirmed (not assumed) by loading the real Python `DiT` class with
/// `load_weights(..., strict=True)`, which rejects exactly these 4 as
/// "not in model":
///
///   - `cond.padding_embedding`, `cond.seconds_total_bias`,
///     `cond.seconds_total_weight` — weights for the `seconds_total`
///     conditioner, a standalone module the plan permanently excludes from
///     the LoRA target list (and which `dit_mlx_medium.py`'s `DiT` class
///     never even instantiates — there's no `self.cond = ...` anywhere in
///     it). It's a leftover from whatever the checkpoint was originally
///     exported from, not something this DiT port needs.
///   - `transformer.rotary_pos_emb.inv_freq` — a legacy RoPE buffer from an
///     earlier module shape; the current `DiT` computes RoPE inline via
///     `mx.fast.rope`/`Array::rope` per call (no stored `inv_freq`), so this
///     key is dead weight in the checkpoint.
///
/// A silent partial load is the most dangerous failure mode for this model
/// (plan's own words) — [`load_sa3_dit_weights`] therefore treats ANY key
/// outside this exact list that doesn't match an `Sa3Dit` param as a hard
/// error, not a silent skip.
pub const SA3_KNOWN_EXCLUDED_KEYS: &[&str] = &[
    "cond.padding_embedding",
    "cond.seconds_total_bias",
    "cond.seconds_total_weight",
    "transformer.rotary_pos_emb.inv_freq",
];

/// Rename one raw MLX-format SA3 DiT checkpoint key (as it appears in
/// `dit_medium_f16.npz`, or a safetensors re-save of it that preserves key
/// names) to the dotted `ModuleParameters` leaf path
/// [`crate::architectures::stable_audio3::Sa3Dit`] actually exposes.
///
/// Returns `None` for the 4 [`SA3_KNOWN_EXCLUDED_KEYS`]. Every other key is
/// assumed to belong to the model — [`load_sa3_dit_weights`] verifies this
/// assumption after renaming (any renamed key that still doesn't match an
/// `Sa3Dit` leaf is a hard error, never a silent skip).
///
/// Most keys need no rename at all — `Sa3Dit`'s field names were chosen to
/// mirror the checkpoint directly. The exceptions, all from Python spelling
/// a `[Linear, None, Linear]` list under a name also used for something else
/// (see `dit_mlx_medium.py`):
///   - `to_cond_embed.{0,2}.` / `to_global_embed.{0,2}.` /
///     `to_timestep_embed.{0,2}.` / `transformer.global_cond_embedder.{0,2}.`
///     → `.{fc1,fc2}.` (top-level 2-layer MLPs).
///   - per-block `ff.ff.0.proj.` → `ff.proj.`, `ff.ff.2.` → `ff.out.`
///     (Python's `self.ff = [_GLUWrap(), None, Linear, None]` — the list is
///     ALSO named `ff`, hence the double `ff.ff.`).
///   - per-block `to_local_embed.seq.0.` → `to_local_embed.fc1.`,
///     `to_local_embed.seq.2.` → `to_local_embed.fc2.`.
pub fn rename_sa3_dit_key(raw: &str) -> Option<String> {
    if SA3_KNOWN_EXCLUDED_KEYS.contains(&raw) {
        return None;
    }

    let renamed = if let Some(rest) = raw.strip_prefix("transformer.layers.") {
        // rest = "{idx}.{subpath...}"
        let mut split = rest.splitn(2, '.');
        let idx = split.next().unwrap_or("");
        let subpath = split.next().unwrap_or("");
        let subpath = subpath
            .replace("ff.ff.0.proj.", "ff.proj.")
            .replace("ff.ff.2.", "ff.out.")
            .replace("to_local_embed.seq.0.", "to_local_embed.fc1.")
            .replace("to_local_embed.seq.2.", "to_local_embed.fc2.");
        format!("transformer.layers.{idx}.{subpath}")
    } else {
        raw.replace("to_cond_embed.0.", "to_cond_embed.fc1.")
            .replace("to_cond_embed.2.", "to_cond_embed.fc2.")
            .replace("to_global_embed.0.", "to_global_embed.fc1.")
            .replace("to_global_embed.2.", "to_global_embed.fc2.")
            .replace("to_timestep_embed.0.", "to_timestep_embed.fc1.")
            .replace("to_timestep_embed.2.", "to_timestep_embed.fc2.")
            .replace(
                "transformer.global_cond_embedder.0.",
                "transformer.global_cond_embedder.fc1.",
            )
            .replace(
                "transformer.global_cond_embedder.2.",
                "transformer.global_cond_embedder.fc2.",
            )
    };
    Some(renamed)
}

/// Detailed report from [`load_sa3_dit_weights`], for the "did every tensor
/// actually load" verification the plan requires (not just a bool).
#[derive(Debug, Clone)]
pub struct Sa3WeightLoadReport {
    /// Total keys present in the input checkpoint map.
    pub checkpoint_keys_total: usize,
    /// Checkpoint keys that were renamed and assigned to an `Sa3Dit` param.
    pub checkpoint_keys_consumed: usize,
    /// Checkpoint keys matched by [`SA3_KNOWN_EXCLUDED_KEYS`] (not part of
    /// the DiT module — see that constant's doc comment).
    pub checkpoint_keys_skipped_known: Vec<String>,
    /// Total `Sa3Dit` leaf parameters (from `ModuleParameters`).
    pub rust_params_total: usize,
    /// `Sa3Dit` leaf parameters that received a value (== `rust_params_total`
    /// whenever this function returns `Ok`, since a mismatch in either
    /// direction is a hard error — kept as a separate field so callers don't
    /// have to re-derive it).
    pub rust_params_filled: usize,
}

/// Load real SA3-medium DiT weights (already in MLX-format key space — see
/// the module-level doc comment) into an [`Sa3Dit`](crate::architectures::stable_audio3::Sa3Dit).
///
/// Fails closed: if any checkpoint key (other than the 4
/// [`SA3_KNOWN_EXCLUDED_KEYS`]) doesn't match an `Sa3Dit` parameter after
/// renaming, OR any `Sa3Dit` parameter doesn't receive a value, this returns
/// `Err` with the specific mismatched key lists rather than silently
/// completing a partial load — "a silent partial load is the most dangerous
/// failure mode here" (it'll still "run" and produce plausible-but-wrong
/// output) is the plan's own words, and worth taking literally.
pub fn load_sa3_dit_weights(
    model: &mut crate::architectures::stable_audio3::Sa3Dit,
    weights: &HashMap<String, Array>,
) -> Result<Sa3WeightLoadReport, LoadError> {
    let checkpoint_keys_total = weights.len();
    let mut renamed: HashMap<String, Array> = HashMap::with_capacity(weights.len());
    let mut checkpoint_keys_skipped_known = Vec::new();

    for (raw_key, arr) in weights {
        // Two-stage rename (see the module doc comment): try the raw-PyTorch
        // fallback FIRST. `pytorch_to_mlx_sa3_key` returns `None` for any key
        // that doesn't start with `model.model.` — i.e. every key in an
        // already-MLX-format checkpoint (`dit_medium_f16.npz` derivatives)
        // falls straight through unchanged, so this is a strict superset of
        // the old single-stage behavior. **Wiring bug fixed 2026-08-13**:
        // `pytorch_to_mlx_sa3_key` existed and was unit-tested in isolation
        // but was never actually called here — a raw torch checkpoint
        // (`model.model.*` keys) failed closed with every key "unexpected"
        // because nothing stripped the prefix. Caught immediately (fails
        // closed, not a silent partial load) when run15's base-checkpoint
        // training run tried to load `dit_medium_BASE_f16.safetensors`.
        let (mlx_key, needs_conv_transpose): (String, bool) =
            match pytorch_to_mlx_sa3_key(raw_key) {
                Some((k, t)) => (k, t),
                None => (raw_key.clone(), false),
            };

        let Some(new_key) = rename_sa3_dit_key(&mlx_key) else {
            checkpoint_keys_skipped_known.push(raw_key.clone());
            continue;
        };

        // The two 1x1-conv weights are stored as [out, k=1, in] (MLX conv
        // layout) but `Sa3Dit` treats them as plain `Linear` (kernel_size=1
        // conv == per-timestep Linear) whose weight must be 2D [out, in]. A
        // raw PyTorch checkpoint stores the SAME weight as [out, in, k=1]
        // (`needs_conv_transpose`, from `pytorch_to_mlx_sa3_key`) — transpose
        // to MLX's [out, k, in] layout first so the squeeze below is
        // identical for both checkpoint formats.
        let value = if mlx_key == "preprocess_conv.weight" || mlx_key == "postprocess_conv.weight"
        {
            let arr = if needs_conv_transpose { arr.transpose_axes(&[0, 2, 1]) } else { arr.clone() };
            let shape = arr.shape();
            if shape.len() != 3 || shape[1] != 1 {
                return Err(LoadError::ShapeMismatch {
                    key: raw_key.clone(),
                    expected: vec![shape.first().copied().unwrap_or(0), 1, shape.get(2).copied().unwrap_or(0)],
                    actual: shape.to_vec(),
                });
            }
            arr.reshape(&[shape[0], shape[2]])
        } else {
            arr.clone()
        };

        renamed.insert(new_key, value);
    }

    let checkpoint_keys_consumed = renamed.len();

    // Completeness check BEFORE assignment, in both directions.
    let expected_leaf_names: HashSet<String> =
        model.flatten_params_mut().keys().cloned().collect();
    let renamed_key_set: HashSet<String> = renamed.keys().cloned().collect();

    let missing_in_checkpoint: Vec<String> = expected_leaf_names
        .difference(&renamed_key_set)
        .cloned()
        .collect();
    let unexpected_in_checkpoint: Vec<String> = renamed_key_set
        .difference(&expected_leaf_names)
        .cloned()
        .collect();

    if !missing_in_checkpoint.is_empty() || !unexpected_in_checkpoint.is_empty() {
        let mut missing_sorted = missing_in_checkpoint.clone();
        missing_sorted.sort();
        let mut unexpected_sorted = unexpected_in_checkpoint.clone();
        unexpected_sorted.sort();
        return Err(LoadError::SafeTensors(format!(
            "SA3 DiT weight load incomplete: {} Sa3Dit param(s) with no matching \
             checkpoint key after rename (first 10: {:?}); {} checkpoint key(s) \
             (after rename) with no matching Sa3Dit param (first 10: {:?})",
            missing_sorted.len(),
            missing_sorted.iter().take(10).collect::<Vec<_>>(),
            unexpected_sorted.len(),
            unexpected_sorted.iter().take(10).collect::<Vec<_>>(),
        )));
    }

    let rust_params_total = expected_leaf_names.len();

    assign_loaded_weights(model, renamed);
    eval_loaded_parameters(model)?;

    Ok(Sa3WeightLoadReport {
        checkpoint_keys_total,
        checkpoint_keys_consumed,
        checkpoint_keys_skipped_known,
        rust_params_total,
        rust_params_filled: rust_params_total,
    })
}

/// **Fallback / untested path** (see the module-level doc comment above):
/// convert a raw PyTorch `stable-audio-3-medium` safetensors key (e.g.
/// `model.model.transformer.layers.0.self_attn.to_qkv.weight`) into the same
/// MLX-format key space [`rename_sa3_dit_key`] expects, mirroring
/// `dit_mlx_medium.py::convert_weights` exactly:
///   - strip the `model.model.` prefix (returns `None` if absent — i.e. this
///     is not a raw-checkpoint key at all).
///   - `.gamma` suffix (RMSNorm) → `.weight`.
///   - `preprocess_conv.weight` / `postprocess_conv.weight`: PyTorch layout
///     is `[out, in, k]`; MLX layout is `[out, k, in]`. This function
///     returns `needs_conv_transpose=true` for these two keys — the caller
///     must call `.transpose_axes(&[0, 2, 1])` on the tensor itself (this
///     function only renames strings, it doesn't touch tensor data).
///   - `.to_local_embed.0.` / `.to_local_embed.2.` →
///     `.to_local_embed.seq.0.` / `.to_local_embed.seq.2.`.
///
/// Returns `(mlx_format_key, needs_conv_transpose)`.
pub fn pytorch_to_mlx_sa3_key(raw: &str) -> Option<(String, bool)> {
    const PREFIX: &str = "model.model.";
    let sk = raw.strip_prefix(PREFIX)?;

    if sk == "preprocess_conv.weight" || sk == "postprocess_conv.weight" {
        return Some((sk.to_string(), true));
    }

    if let Some(base) = sk.strip_suffix(".gamma") {
        return Some((format!("{base}.weight"), false));
    }

    let sk = sk
        .replace(".to_local_embed.0.", ".to_local_embed.seq.0.")
        .replace(".to_local_embed.2.", ".to_local_embed.seq.2.");
    Some((sk, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_safetensors(
        path: &Path,
        weights: &HashMap<String, Array>,
    ) -> Result<(), pmetal_bridge::compat::IoError> {
        let entries: Vec<_> = weights
            .iter()
            .map(|(key, value)| (key.as_str(), value))
            .collect();
        Array::save_safetensors(path.to_string_lossy().as_ref(), &entries);
        Ok(())
    }

    #[test]
    fn qwen3_next_raw_weight_filter_skips_auxiliary_and_routed_expert_keys() {
        let options = Qwen3NextLoadOptions {
            skip_routed_experts: true,
        };

        assert!(should_keep_qwen3_next_raw_weight(
            "model.language_model.embed_tokens.weight",
            options
        ));
        assert!(!should_keep_qwen3_next_raw_weight(
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            options
        ));
        assert!(!should_keep_qwen3_next_raw_weight(
            "model.visual.patch_embed.weight",
            options
        ));
        assert!(!should_keep_qwen3_next_raw_weight("mtp.fc.weight", options));
    }

    #[test]
    fn qwen3_next_missing_allowlist_only_covers_routed_expert_params() {
        let options = Qwen3NextLoadOptions {
            skip_routed_experts: true,
        };

        assert!(is_qwen3_next_allowed_missing_param(
            "model.layers.0.mlp.switch_mlp_gate_proj",
            options
        ));
        assert!(!is_qwen3_next_allowed_missing_param(
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            options
        ));
        assert!(!is_qwen3_next_allowed_missing_param(
            "model.layers.0.mlp.switch_mlp_gate_proj",
            Qwen3NextLoadOptions::default()
        ));
    }

    #[test]
    fn load_weights_filtered_reads_only_needed_shards() {
        let temp = tempdir().unwrap();
        let model_dir = temp.path();
        let text_shard = model_dir.join("text.safetensors");
        let broken_shard = model_dir.join("broken.safetensors");

        let mut text_weights = HashMap::new();
        text_weights.insert(
            "model.embed_tokens.weight".to_string(),
            Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]),
        );
        write_safetensors(&text_shard, &text_weights).unwrap();
        std::fs::write(&broken_shard, b"not safetensors").unwrap();

        let index = serde_json::json!({
            "metadata": {},
            "weight_map": {
                "model.embed_tokens.weight": "text.safetensors",
                "model.language_model.layers.0.mlp.experts.gate_up_proj": "broken.safetensors"
            }
        });
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index).unwrap(),
        )
        .unwrap();

        let loaded =
            load_weights_filtered(model_dir, |key| !key.contains(".mlp.experts.")).unwrap();

        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains_key("model.embed_tokens.weight"));
    }

    #[test]
    fn load_mlx_quantization_config_accepts_alias_and_overrides() {
        let temp = tempdir().unwrap();
        std::fs::write(
            temp.path().join("config.json"),
            r#"{
                "quantization": {
                    "bits": 4,
                    "group_size": 64,
                    "per_tensor_overrides": {
                        "model.layers.0.self_attn.q_proj.weight": 8
                    }
                }
            }"#,
        )
        .unwrap();

        let config = load_mlx_quantization_config(temp.path())
            .unwrap()
            .expect("quantization config");
        assert_eq!(config.bits, 4);
        assert_eq!(config.group_size, 64);
        assert_eq!(
            config
                .per_tensor_overrides
                .get("model.layers.0.self_attn.q_proj.weight"),
            Some(&8)
        );
    }

    #[test]
    fn load_weights_dequantizes_mlx_affine_quantized_tensors() {
        let temp = tempdir().unwrap();
        let model_dir = temp.path();
        let weight = Array::from_slice(&[1.0f32; 128], &[2, 64]);
        let (packed, scales, biases) = weight.quantize_weights(64, 4);

        let mut weights = HashMap::new();
        weights.insert("linear.weight".to_string(), packed);
        weights.insert("linear.weight.scales".to_string(), scales);
        weights.insert("linear.weight.biases".to_string(), biases);
        write_safetensors(&model_dir.join("model.safetensors"), &weights).unwrap();
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();

        let loaded = load_weights(model_dir).unwrap();
        assert_eq!(loaded.len(), 1);
        let restored = loaded.get("linear.weight").unwrap();
        assert_eq!(restored.shape(), &[2, 64]);
        assert!(!loaded.contains_key("linear.weight.scales"));
        assert!(!loaded.contains_key("linear.weight.biases"));
    }

    // ── SA3 DiT weight loading (Phase 1) ────────────────────────────────────

    #[test]
    fn rename_sa3_dit_key_excludes_the_4_known_non_dit_keys() {
        for k in SA3_KNOWN_EXCLUDED_KEYS {
            assert_eq!(rename_sa3_dit_key(k), None, "expected {k} to be excluded");
        }
    }

    #[test]
    fn rename_sa3_dit_key_passes_through_already_matching_keys() {
        // Most keys need zero rename — field names were chosen to mirror
        // the checkpoint directly.
        for k in [
            "preprocess_conv.weight",
            "postprocess_conv.weight",
            "transformer.project_in.weight",
            "transformer.project_out.weight",
            "transformer.memory_tokens",
            "transformer.layers.0.pre_norm.weight",
            "transformer.layers.0.self_attn.to_qkv.weight",
            "transformer.layers.0.self_attn.q_norm.weight",
            "transformer.layers.0.cross_attend_norm.weight",
            "transformer.layers.0.cross_attn.to_kv.weight",
            "transformer.layers.0.ff_norm.weight",
            "transformer.layers.23.to_scale_shift_gate",
        ] {
            assert_eq!(rename_sa3_dit_key(k).as_deref(), Some(k));
        }
    }

    #[test]
    fn rename_sa3_dit_key_renames_top_level_mlps() {
        assert_eq!(
            rename_sa3_dit_key("to_cond_embed.0.weight").as_deref(),
            Some("to_cond_embed.fc1.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("to_cond_embed.2.weight").as_deref(),
            Some("to_cond_embed.fc2.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("to_global_embed.0.weight").as_deref(),
            Some("to_global_embed.fc1.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("to_timestep_embed.0.bias").as_deref(),
            Some("to_timestep_embed.fc1.bias")
        );
        assert_eq!(
            rename_sa3_dit_key("to_timestep_embed.2.weight").as_deref(),
            Some("to_timestep_embed.fc2.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.global_cond_embedder.0.bias").as_deref(),
            Some("transformer.global_cond_embedder.fc1.bias")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.global_cond_embedder.2.weight").as_deref(),
            Some("transformer.global_cond_embedder.fc2.weight")
        );
    }

    #[test]
    fn rename_sa3_dit_key_renames_per_block_ff_and_local_embed() {
        assert_eq!(
            rename_sa3_dit_key("transformer.layers.5.ff.ff.0.proj.weight").as_deref(),
            Some("transformer.layers.5.ff.proj.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.layers.5.ff.ff.0.proj.bias").as_deref(),
            Some("transformer.layers.5.ff.proj.bias")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.layers.5.ff.ff.2.weight").as_deref(),
            Some("transformer.layers.5.ff.out.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.layers.5.ff.ff.2.bias").as_deref(),
            Some("transformer.layers.5.ff.out.bias")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.layers.5.to_local_embed.seq.0.weight").as_deref(),
            Some("transformer.layers.5.to_local_embed.fc1.weight")
        );
        assert_eq!(
            rename_sa3_dit_key("transformer.layers.5.to_local_embed.seq.2.bias").as_deref(),
            Some("transformer.layers.5.to_local_embed.fc2.bias")
        );
    }

    #[test]
    fn pytorch_to_mlx_sa3_key_handles_documented_rename_rules() {
        // Prefix strip.
        assert_eq!(pytorch_to_mlx_sa3_key("not_prefixed.weight"), None);

        // .gamma -> .weight (RMSNorm).
        assert_eq!(
            pytorch_to_mlx_sa3_key("model.model.transformer.layers.0.pre_norm.gamma"),
            Some((
                "transformer.layers.0.pre_norm.weight".to_string(),
                false
            ))
        );
        assert_eq!(
            pytorch_to_mlx_sa3_key(
                "model.model.transformer.layers.3.self_attn.q_norm.gamma"
            ),
            Some((
                "transformer.layers.3.self_attn.q_norm.weight".to_string(),
                false
            ))
        );

        // Conv weights: rename passes through unchanged, transpose flag set.
        assert_eq!(
            pytorch_to_mlx_sa3_key("model.model.preprocess_conv.weight"),
            Some(("preprocess_conv.weight".to_string(), true))
        );
        assert_eq!(
            pytorch_to_mlx_sa3_key("model.model.postprocess_conv.weight"),
            Some(("postprocess_conv.weight".to_string(), true))
        );

        // to_local_embed.{0,2} -> to_local_embed.seq.{0,2}.
        assert_eq!(
            pytorch_to_mlx_sa3_key(
                "model.model.transformer.layers.7.to_local_embed.0.weight"
            ),
            Some((
                "transformer.layers.7.to_local_embed.seq.0.weight".to_string(),
                false
            ))
        );
        assert_eq!(
            pytorch_to_mlx_sa3_key(
                "model.model.transformer.layers.7.to_local_embed.2.bias"
            ),
            Some((
                "transformer.layers.7.to_local_embed.seq.2.bias".to_string(),
                false
            ))
        );

        // Plain pass-through (e.g. an already-fine Linear weight).
        assert_eq!(
            pytorch_to_mlx_sa3_key("model.model.transformer.layers.0.self_attn.to_qkv.weight"),
            Some((
                "transformer.layers.0.self_attn.to_qkv.weight".to_string(),
                false
            ))
        );
    }

    #[test]
    fn pytorch_to_mlx_sa3_key_output_feeds_rename_sa3_dit_key_cleanly() {
        // The two-stage pipeline (raw PyTorch key -> pytorch_to_mlx_sa3_key
        // -> MLX-format key -> rename_sa3_dit_key -> Rust param path) must
        // compose without either stage rejecting the other's output.
        let raw = "model.model.transformer.layers.2.ff.ff.0.proj.weight";
        let (mlx_key, needs_transpose) = pytorch_to_mlx_sa3_key(raw).expect("stage 1");
        assert!(!needs_transpose);
        let rust_path = rename_sa3_dit_key(&mlx_key).expect("stage 2");
        assert_eq!(rust_path, "transformer.layers.2.ff.proj.weight");
    }

    /// Build a small (structurally-real, numerically-fake) SA3 DiT weight
    /// map covering every key a real `dit_medium_f16.npz` has, so
    /// `load_sa3_dit_weights`'s completeness bookkeeping (521 consumed / 4
    /// known-excluded / 0 unmatched in either direction) can be verified
    /// WITHOUT the ~2.9GB real checkpoint. Real-weight parity (numerical
    /// correctness, not just completeness) is covered separately by the
    /// `SA3_DIT_WEIGHTS`/`SA3_DIT_FIXTURES`-gated tests in
    /// `architectures::stable_audio3::tests`.
    fn synthetic_full_sa3_checkpoint() -> HashMap<String, Array> {
        use crate::architectures::stable_audio3 as sa3;

        let mut wd = HashMap::new();
        let lin = |out: i32, r#in: i32| Array::from_slice(&vec![0.0f32; (out * r#in) as usize], &[out, r#in]);
        let vec1 = |n: i32| Array::from_slice(&vec![0.0f32; n as usize], &[n]);

        wd.insert(
            "preprocess_conv.weight".to_string(),
            Array::from_slice(
                &vec![0.0f32; (sa3::IO_CHANNELS * sa3::IO_CHANNELS) as usize],
                &[sa3::IO_CHANNELS, 1, sa3::IO_CHANNELS],
            ),
        );
        wd.insert(
            "postprocess_conv.weight".to_string(),
            Array::from_slice(
                &vec![0.0f32; (sa3::IO_CHANNELS * sa3::IO_CHANNELS) as usize],
                &[sa3::IO_CHANNELS, 1, sa3::IO_CHANNELS],
            ),
        );
        for (name, in_dim) in [("to_cond_embed", sa3::COND_TOKEN_DIM), ("to_global_embed", sa3::GLOBAL_COND_DIM)] {
            wd.insert(format!("{name}.0.weight"), lin(sa3::EMBED_DIM, in_dim));
            wd.insert(format!("{name}.2.weight"), lin(sa3::EMBED_DIM, sa3::EMBED_DIM));
        }
        wd.insert(
            "to_timestep_embed.0.weight".to_string(),
            lin(sa3::EMBED_DIM, sa3::TIMESTEP_FEAT_DIM),
        );
        wd.insert("to_timestep_embed.0.bias".to_string(), vec1(sa3::EMBED_DIM));
        wd.insert(
            "to_timestep_embed.2.weight".to_string(),
            lin(sa3::EMBED_DIM, sa3::EMBED_DIM),
        );
        wd.insert("to_timestep_embed.2.bias".to_string(), vec1(sa3::EMBED_DIM));

        wd.insert(
            "transformer.project_in.weight".to_string(),
            lin(sa3::EMBED_DIM, sa3::IO_CHANNELS),
        );
        wd.insert(
            "transformer.project_out.weight".to_string(),
            lin(sa3::IO_CHANNELS, sa3::EMBED_DIM),
        );
        wd.insert(
            "transformer.memory_tokens".to_string(),
            Array::from_slice(
                &vec![0.0f32; (sa3::NUM_MEMORY_TOKENS * sa3::EMBED_DIM) as usize],
                &[sa3::NUM_MEMORY_TOKENS, sa3::EMBED_DIM],
            ),
        );
        wd.insert(
            "transformer.global_cond_embedder.0.weight".to_string(),
            lin(sa3::EMBED_DIM, sa3::EMBED_DIM),
        );
        wd.insert(
            "transformer.global_cond_embedder.0.bias".to_string(),
            vec1(sa3::EMBED_DIM),
        );
        wd.insert(
            "transformer.global_cond_embedder.2.weight".to_string(),
            lin(6 * sa3::EMBED_DIM, sa3::EMBED_DIM),
        );
        wd.insert(
            "transformer.global_cond_embedder.2.bias".to_string(),
            vec1(6 * sa3::EMBED_DIM),
        );

        for i in 0..sa3::DEPTH {
            let p = format!("transformer.layers.{i}");
            wd.insert(format!("{p}.pre_norm.weight"), vec1(sa3::EMBED_DIM));
            wd.insert(
                format!("{p}.self_attn.to_qkv.weight"),
                lin(5 * sa3::EMBED_DIM, sa3::EMBED_DIM),
            );
            wd.insert(
                format!("{p}.self_attn.to_out.weight"),
                lin(sa3::EMBED_DIM, sa3::EMBED_DIM),
            );
            wd.insert(format!("{p}.self_attn.q_norm.weight"), vec1(sa3::HEAD_DIM));
            wd.insert(format!("{p}.self_attn.k_norm.weight"), vec1(sa3::HEAD_DIM));

            wd.insert(format!("{p}.cross_attend_norm.weight"), vec1(sa3::EMBED_DIM));
            wd.insert(
                format!("{p}.cross_attn.to_q.weight"),
                lin(2 * sa3::EMBED_DIM, sa3::EMBED_DIM),
            );
            wd.insert(
                format!("{p}.cross_attn.to_kv.weight"),
                lin(3 * sa3::EMBED_DIM, sa3::EMBED_DIM),
            );
            wd.insert(
                format!("{p}.cross_attn.to_out.weight"),
                lin(sa3::EMBED_DIM, sa3::EMBED_DIM),
            );
            wd.insert(format!("{p}.cross_attn.q_norm.weight"), vec1(sa3::HEAD_DIM));
            wd.insert(format!("{p}.cross_attn.k_norm.weight"), vec1(sa3::HEAD_DIM));

            wd.insert(format!("{p}.ff_norm.weight"), vec1(sa3::EMBED_DIM));
            wd.insert(
                format!("{p}.ff.ff.0.proj.weight"),
                lin(2 * sa3::FF_INNER, sa3::EMBED_DIM),
            );
            wd.insert(format!("{p}.ff.ff.0.proj.bias"), vec1(2 * sa3::FF_INNER));
            wd.insert(
                format!("{p}.ff.ff.2.weight"),
                lin(sa3::EMBED_DIM, sa3::FF_INNER),
            );
            wd.insert(format!("{p}.ff.ff.2.bias"), vec1(sa3::EMBED_DIM));

            wd.insert(format!("{p}.to_scale_shift_gate"), vec1(6 * sa3::EMBED_DIM));

            wd.insert(
                format!("{p}.to_local_embed.seq.0.weight"),
                lin(sa3::EMBED_DIM, sa3::LOCAL_ADD_COND_DIM),
            );
            wd.insert(format!("{p}.to_local_embed.seq.0.bias"), vec1(sa3::EMBED_DIM));
            wd.insert(
                format!("{p}.to_local_embed.seq.2.weight"),
                lin(sa3::EMBED_DIM, sa3::EMBED_DIM),
            );
            wd.insert(format!("{p}.to_local_embed.seq.2.bias"), vec1(sa3::EMBED_DIM));
        }

        // The 4 known-excluded keys, present in the real checkpoint too.
        wd.insert("cond.padding_embedding".to_string(), vec1(sa3::GLOBAL_COND_DIM));
        wd.insert(
            "cond.seconds_total_bias".to_string(),
            vec1(sa3::GLOBAL_COND_DIM),
        );
        wd.insert(
            "cond.seconds_total_weight".to_string(),
            lin(sa3::GLOBAL_COND_DIM, sa3::IO_CHANNELS),
        );
        wd.insert(
            "transformer.rotary_pos_emb.inv_freq".to_string(),
            vec1(16),
        );

        wd
    }

    #[test]
    fn load_sa3_dit_weights_consumes_all_521_and_skips_exactly_4_known() {
        use crate::architectures::stable_audio3::Sa3Dit;

        let checkpoint = synthetic_full_sa3_checkpoint();
        assert_eq!(checkpoint.len(), 521 + 4, "synthetic fixture must cover every real key");

        let mut model = Sa3Dit::new().expect("build model");
        let report = load_sa3_dit_weights(&mut model, &checkpoint).expect("load succeeds");

        assert_eq!(report.checkpoint_keys_total, 525);
        assert_eq!(report.checkpoint_keys_consumed, 521);
        assert_eq!(report.checkpoint_keys_skipped_known.len(), 4);
        let mut skipped = report.checkpoint_keys_skipped_known.clone();
        skipped.sort();
        let mut expected_skipped: Vec<String> =
            SA3_KNOWN_EXCLUDED_KEYS.iter().map(|s| s.to_string()).collect();
        expected_skipped.sort();
        assert_eq!(skipped, expected_skipped);
        assert_eq!(report.rust_params_total, 521);
        assert_eq!(report.rust_params_filled, 521);
    }

    #[test]
    fn load_sa3_dit_weights_fails_closed_on_missing_key() {
        use crate::architectures::stable_audio3::Sa3Dit;

        let mut checkpoint = synthetic_full_sa3_checkpoint();
        checkpoint.remove("transformer.layers.0.self_attn.to_qkv.weight");

        let mut model = Sa3Dit::new().expect("build model");
        let err = load_sa3_dit_weights(&mut model, &checkpoint)
            .expect_err("a missing real key must be a hard error, not a silent skip");
        let msg = err.to_string();
        assert!(
            msg.contains("Sa3Dit param(s) with no matching checkpoint key"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn load_sa3_dit_weights_fails_closed_on_unexpected_key() {
        use crate::architectures::stable_audio3::Sa3Dit;

        let mut checkpoint = synthetic_full_sa3_checkpoint();
        checkpoint.insert(
            "transformer.layers.0.some_new_unknown_field.weight".to_string(),
            Array::from_slice(&[0.0f32], &[1]),
        );

        let mut model = Sa3Dit::new().expect("build model");
        let err = load_sa3_dit_weights(&mut model, &checkpoint)
            .expect_err("an unrecognized key must be a hard error, not a silent skip");
        let msg = err.to_string();
        assert!(
            msg.contains("checkpoint key(s) (after rename) with no matching Sa3Dit param"),
            "unexpected error message: {msg}"
        );
    }

    /// Regression test for a REAL wiring bug found 2026-08-13: `pytorch_to_mlx_sa3_key`
    /// existed, was correctly implemented, and was unit-tested in isolation
    /// (`pytorch_to_mlx_sa3_key_handles_documented_rename_rules` /
    /// `..._output_feeds_rename_sa3_dit_key_cleanly` above) — but
    /// `load_sa3_dit_weights` never actually CALLED it, so a raw PyTorch
    /// checkpoint (`model.model.*` keys) failed closed with every key
    /// "unexpected" (nothing stripped the prefix). Caught for real when
    /// pmetal's `train-audio` tried to load a genuine base-checkpoint
    /// safetensors (`dit_medium_BASE_f16.safetensors`, streamed via HTTP
    /// range requests straight from `stabilityai/stable-audio-3-medium-base`,
    /// original torch key names, `scripts/sa3_spike/stream_base_dit.py`) —
    /// exactly the "vacuous verification" failure mode this repo's own
    /// CLAUDE.md warns about: isolated unit tests of a string transform can
    /// pass forever while the function they test is never actually called.
    ///
    /// This test builds a full synthetic checkpoint in genuine PyTorch key
    /// space (not just a couple of hand-picked keys) — every real key gets
    /// the `model.model.` prefix, and the two 1x1-conv weights are
    /// transposed to PyTorch's `[out, in, k]` layout (the fixture's base
    /// values are already MLX `[out, k, in]`, so this test transposes them
    /// to PyTorch layout on the way in, then asserts `load_sa3_dit_weights`
    /// transposes them straight back and the actual DATA — not just the
    /// shape — survives the round trip). The 3 `cond.*` keys are dropped:
    /// they live under `conditioner.*` in a real torch state dict, never
    /// under `model.model.`, so `stream_base_dit.py`'s own `PREFIX = "model."`
    /// filter never fetches them — a faithful PyTorch-format fixture
    /// shouldn't include them either.
    #[test]
    fn load_sa3_dit_weights_handles_a_raw_pytorch_checkpoint_via_the_fallback_rename() {
        use crate::architectures::stable_audio3::Sa3Dit;

        let mlx_checkpoint = synthetic_full_sa3_checkpoint();

        // Distinctive, position-identifiable values for the preprocess conv
        // weight so the transpose round-trip is checked on DATA, not just
        // shape (a transpose bug that merely permutes axes without moving
        // the right elements would still pass a shape-only assertion).
        let io = crate::architectures::stable_audio3::IO_CHANNELS;
        let mut distinctive = vec![0.0f32; (io * io) as usize];
        for (i, v) in distinctive.iter_mut().enumerate() {
            *v = i as f32;
        }
        let mlx_preprocess_conv = Array::from_slice(&distinctive, &[io, 1, io]);

        let mut torch_checkpoint: HashMap<String, Array> = HashMap::new();
        for (key, arr) in &mlx_checkpoint {
            // The 3 `cond.*` conditioner keys have no `model.model.`-prefixed
            // equivalent in a real torch state dict (they're under
            // `conditioner.*`) — a faithful checkpoint just doesn't have them.
            if SA3_KNOWN_EXCLUDED_KEYS.contains(&key.as_str()) && key.starts_with("cond.") {
                continue;
            }
            let torch_key = format!("model.model.{key}");
            let value = if key == "preprocess_conv.weight" {
                mlx_preprocess_conv.transpose_axes(&[0, 2, 1]) // MLX[out,1,in] -> torch[out,in,1]
            } else if key == "postprocess_conv.weight" {
                arr.transpose_axes(&[0, 2, 1])
            } else {
                arr.clone()
            };
            torch_checkpoint.insert(torch_key, value);
        }
        // 521 real DiT params + `transformer.rotary_pos_emb.inv_freq` (the
        // only excluded key that survives the `cond.*` filter above).
        assert_eq!(torch_checkpoint.len(), 522);

        let mut model = Sa3Dit::new().expect("build model");
        let report = load_sa3_dit_weights(&mut model, &torch_checkpoint)
            .expect("a raw PyTorch checkpoint must load via the pytorch_to_mlx_sa3_key fallback");

        assert_eq!(report.checkpoint_keys_total, 522);
        assert_eq!(report.checkpoint_keys_consumed, 521);
        assert_eq!(
            report.checkpoint_keys_skipped_known,
            vec!["model.model.transformer.rotary_pos_emb.inv_freq".to_string()]
        );
        assert_eq!(report.rust_params_total, 521);
        assert_eq!(report.rust_params_filled, 521);

        // Data round-trip: after load, the model's actual preprocess_conv
        // weight (now 2D [out,in], per Sa3Dit's Linear-shaped param) must
        // equal the ORIGINAL distinctive MLX-layout values, squeezed —
        // proving the torch->MLX transpose the loader applied is a true
        // inverse of the MLX->torch transpose this test applied to build
        // the fixture, not merely shape-compatible.
        let mut params = model.flatten_params_mut();
        let loaded = params
            .remove("preprocess_conv.weight")
            .expect("preprocess_conv.weight must be present after load");
        loaded.eval();
        let got: &[f32] = loaded.as_slice::<f32>();
        assert_eq!(got, distinctive.as_slice());
    }
}
