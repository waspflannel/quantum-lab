use std::error::Error;
use std::path::Path;

use super::gguf::{Gguf, TensorInfo};

#[derive(Clone, Copy)]
pub struct Config {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub context_length: usize,
}

pub struct Layer {
    pub attn_norm: TensorInfo,
    pub attn_q: TensorInfo,
    pub attn_k: TensorInfo,
    pub attn_v: TensorInfo,
    pub attn_output: TensorInfo,
    pub attn_q_norm: TensorInfo,
    pub attn_k_norm: TensorInfo,
    pub ffn_norm: TensorInfo,
    pub ffn_gate: TensorInfo,
    pub ffn_up: TensorInfo,
    pub ffn_down: TensorInfo,
}

impl Layer {
    pub(crate) fn byte_len(&self) -> usize {
        [
            &self.attn_norm,
            &self.attn_q,
            &self.attn_k,
            &self.attn_v,
            &self.attn_output,
            &self.attn_q_norm,
            &self.attn_k_norm,
            &self.ffn_norm,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
        .iter()
        .map(|tensor| tensor.bytes.len())
        .sum()
    }
}

pub struct Qwen3 {
    pub config: Config,
    pub token_embd: TensorInfo,
    pub output_norm: TensorInfo,
    pub output: Option<TensorInfo>,
    pub layers: Vec<Layer>,
    gguf: Gguf,
}

impl Qwen3 {
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let mut gguf = Gguf::open(path)?;
        let token_embd = gguf.take("token_embd.weight")?;
        let config = read_config(&gguf, &token_embd)?;
        let output_norm = gguf.take("output_norm.weight")?;
        let output = gguf.take("output.weight").ok();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for n in 0..config.num_hidden_layers {
            layers.push(take_layer(&mut gguf, n)?);
        }
        Ok(Self {
            config,
            token_embd,
            output_norm,
            output,
            layers,
            gguf,
        })
    }

    pub fn bytes(&self, tensor: &TensorInfo) -> &[u8] {
        self.gguf.bytes(tensor)
    }
}

fn read_config(gguf: &Gguf, token_embd: &TensorInfo) -> Result<Config, String> {
    let count = |key: &str| gguf.number(key).map(|value| value as usize);
    Ok(Config {
        num_hidden_layers: count("qwen3.block_count")?,
        hidden_size: count("qwen3.embedding_length")?,
        intermediate_size: count("qwen3.feed_forward_length")?,
        num_attention_heads: count("qwen3.attention.head_count")?,
        num_key_value_heads: count("qwen3.attention.head_count_kv")?,
        head_dim: count("qwen3.attention.key_length")?,
        vocab_size: token_embd.dims[1],
        rms_norm_eps: gguf.number("qwen3.attention.layer_norm_rms_epsilon")? as f32,
        rope_theta: gguf.number("qwen3.rope.freq_base")? as f32,
        context_length: count("qwen3.context_length")?,
    })
}

fn take_layer(gguf: &mut Gguf, n: usize) -> Result<Layer, String> {
    let mut take = |name: &str| gguf.take(&format!("blk.{n}.{name}.weight"));
    Ok(Layer {
        attn_norm: take("attn_norm")?,
        attn_q: take("attn_q")?,
        attn_k: take("attn_k")?,
        attn_v: take("attn_v")?,
        attn_output: take("attn_output")?,
        attn_q_norm: take("attn_q_norm")?,
        attn_k_norm: take("attn_k_norm")?,
        ffn_norm: take("ffn_norm")?,
        ffn_gate: take("ffn_gate")?,
        ffn_up: take("ffn_up")?,
        ffn_down: take("ffn_down")?,
    })
}
