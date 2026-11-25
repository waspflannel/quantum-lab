use super::{Activations, HostMatrix, KvCache, LayerWeights, Pass};
use crate::cpu;
use crate::weightloader::qwen3::Config;

pub(super) fn run_layer(
    config: &Config,
    weights: &LayerWeights,
    cache: &mut KvCache<Vec<u8>>,
    work: &mut Activations<Vec<f32>>,
    up: &mut [f32],
    pass: Pass,
) {
    cache.grow(pass.start_pos + pass.tokens);
    attention_block(config, weights, cache, work, pass);
    mlp_block(config, weights, work, up, pass.tokens);
}

fn attention_block(
    config: &Config,
    weights: &LayerWeights,
    cache: &mut KvCache<Vec<u8>>,
    work: &mut Activations<Vec<f32>>,
    pass: Pass,
) {
    let tokens = pass.tokens;
    let eps = config.rms_norm_eps;
    let hidden = tokens * config.hidden_size;
    let q_width = config.num_attention_heads * config.head_dim;
    let kv_width = config.num_key_value_heads * config.head_dim;
    cpu::rmsnorm(
        &work.x[..hidden],
        &weights.attn_norm,
        eps,
        &mut work.normed[..hidden],
    );
    matvec(&weights.attn_q, &work.normed, tokens, &mut work.q, false);
    matvec(&weights.attn_k, &work.normed, tokens, &mut work.k, false);
    matvec(&weights.attn_v, &work.normed, tokens, &mut work.v, false);

    let q = &mut work.q[..tokens * q_width];
    let theta = config.rope_theta;
    cpu::norm_rope_heads(q, q_width, &weights.attn_q_norm, eps, theta, pass.start_pos);
    cpu::norm_rope_heads(
        &mut work.k[..tokens * kv_width],
        kv_width,
        &weights.attn_k_norm,
        eps,
        theta,
        pass.start_pos,
    );
    for t in 0..tokens {
        cache.write(
            pass.start_pos + t,
            &work.k[t * kv_width..][..kv_width],
            &work.v[t * kv_width..][..kv_width],
        );
    }
    cpu::attention(
        &work.q[..tokens * q_width],
        cache,
        config.num_attention_heads,
        config.num_key_value_heads,
        pass.start_pos,
        &mut work.attn_out[..tokens * q_width],
    );
    matvec(
        &weights.attn_output,
        &work.attn_out,
        tokens,
        &mut work.x,
        true,
    );
}

fn mlp_block(
    config: &Config,
    weights: &LayerWeights,
    work: &mut Activations<Vec<f32>>,
    up: &mut [f32],
    tokens: usize,
) {
    let hidden = tokens * config.hidden_size;
    let inner = tokens * config.intermediate_size;
    cpu::rmsnorm(
        &work.x[..hidden],
        &weights.ffn_norm,
        config.rms_norm_eps,
        &mut work.normed[..hidden],
    );
    matvec(
        &weights.ffn_gate,
        &work.normed,
        tokens,
        &mut work.gate,
        false,
    );
    matvec(&weights.ffn_up, &work.normed, tokens, up, false);
    cpu::swiglu(&mut work.gate[..inner], &up[..inner]);
    matvec(&weights.ffn_down, &work.gate, tokens, &mut work.x, true);
}

pub(super) fn last_token_logits(
    config: &Config,
    norm: &[f32],
    matrix: &HostMatrix,
    work: &mut Activations<Vec<f32>>,
    tokens: usize,
) {
    let hidden = config.hidden_size;
    let last = &work.x[(tokens - 1) * hidden..tokens * hidden];
    cpu::rmsnorm(last, norm, config.rms_norm_eps, &mut work.normed[..hidden]);
    matvec(matrix, &work.normed, 1, &mut work.logits, false);
}

fn matvec(weight: &HostMatrix, x: &[f32], tokens: usize, y: &mut [f32], accumulate: bool) {
    cpu::matvec(
        weight.ty,
        weight.cols,
        weight.data,
        &x[..tokens * weight.cols],
        tokens,
        &mut y[..tokens * weight.rows],
        accumulate,
    );
}
