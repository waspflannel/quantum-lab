use std::error::Error;
use std::path::Path;

use super::safetensors::{Safetensors, Tensor};

pub struct DSparkLayer {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    pub input_norm: Tensor,
    pub post_attention_norm: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub struct DSparkHead {
    pub fc: Tensor,
    pub hidden_norm: Tensor,
    pub layers: Vec<DSparkLayer>,
    pub norm: Tensor,
    pub markov_w1: Tensor,
    pub markov_w2: Tensor,
    pub confidence: Tensor,
    pub confidence_bias: Tensor,
    pub file: Safetensors,
}

const LAYERS: usize = 5;

impl DSparkHead {
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let mut file = Safetensors::open(path)?;
        let mut take = |name: &str| file.take(name);
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            let mut layer = |name: &str| take(&format!("layers.{index}.{name}.weight"));
            layers.push(DSparkLayer {
                q: layer("self_attn.q_proj")?,
                k: layer("self_attn.k_proj")?,
                v: layer("self_attn.v_proj")?,
                o: layer("self_attn.o_proj")?,
                gate: layer("mlp.gate_proj")?,
                up: layer("mlp.up_proj")?,
                down: layer("mlp.down_proj")?,
                input_norm: layer("input_layernorm")?,
                post_attention_norm: layer("post_attention_layernorm")?,
                q_norm: layer("self_attn.q_norm")?,
                k_norm: layer("self_attn.k_norm")?,
            });
        }
        Ok(Self {
            fc: take("fc.weight")?,
            hidden_norm: take("hidden_norm.weight")?,
            norm: take("norm.weight")?,
            markov_w1: take("markov_head.markov_w1.weight")?,
            markov_w2: take("markov_head.markov_w2.weight")?,
            confidence: take("confidence_head.proj.weight")?,
            confidence_bias: take("confidence_head.proj.bias")?,
            layers,
            file,
        })
    }
}
