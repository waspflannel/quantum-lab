use cudarc::driver::{CudaSlice, DriverError};

use super::weights::GpuLayerWeights;
use super::GpuActivations;
use crate::gpu::attention::{self, Rows};
use crate::gpu::{
    matvec, mmq, norm, prefill, takes_decode_route, Gpu, GpuMatrix, Output, MMQ_MIN_TOKENS,
};
use crate::weightloader::gguf::GgmlType;
use crate::weightloader::qwen3::Config;

#[derive(Clone, Copy, PartialEq)]
enum Route {
    Matvec,
    DecodeMmq,
    Gemm,
}

fn route(tokens: usize, exact: bool) -> Route {
    if !takes_decode_route(tokens, exact) {
        Route::Gemm
    } else if tokens >= MMQ_MIN_TOKENS {
        Route::DecodeMmq
    } else {
        Route::Matvec
    }
}

pub(super) fn run_layer(
    gpu: &Gpu,
    config: &Config,
    weights: &GpuLayerWeights,
    rows: &Rows,
    work: &mut GpuActivations,
) -> Result<(), DriverError> {
    let tokens = rows.tokens;
    norm::rmsnorm(
        gpu,
        &work.x.as_view(),
        &weights.attn_norm,
        config.rms_norm_eps,
        tokens,
        None,
    )?;
    let q_rows = config.num_attention_heads * config.head_dim;
    project_qkv(gpu, &weights.attn_qk, q_rows, &weights.attn_v, rows, work)?;
    let norms = (&weights.attn_q_norm, &weights.attn_k_norm);
    norm::rope_store(gpu, config, norms, rows, &work.q, &work.k, &work.v)?;
    attention::attention(gpu, config, rows, &work.q)?;
    let output = &weights.attn_output;
    project(
        gpu,
        output,
        tokens,
        rows.exact,
        &mut work.x,
        Output::AddResidual,
    )?;
    let (ffn_norm, gate_up, down) = (&weights.ffn_norm, &weights.ffn_gate_up, &weights.ffn_down);
    mlp(gpu, config, ffn_norm, gate_up, down, work, rows)
}

fn project_qkv(
    gpu: &Gpu,
    qk: &GpuMatrix,
    q_rows: usize,
    v: &GpuMatrix,
    rows: &Rows,
    work: &mut GpuActivations,
) -> Result<(), DriverError> {
    let tokens = rows.tokens;
    let out = [&work.q, &work.k, &work.v];
    match route(tokens, rows.exact) {
        Route::DecodeMmq => mmq::qkv(gpu, qk, q_rows, v, tokens, out),
        Route::Matvec => matvec::qkv(gpu, qk, q_rows, v, tokens, out),
        Route::Gemm => prefill::qkv(
            gpu,
            qk,
            q_rows,
            v,
            tokens,
            [&mut work.q, &mut work.k, &mut work.v],
        ),
    }
}

fn mlp(
    gpu: &Gpu,
    config: &Config,
    norm: &CudaSlice<f32>,
    gate_up: &GpuMatrix,
    down: &GpuMatrix,
    work: &mut GpuActivations,
    rows: &Rows,
) -> Result<(), DriverError> {
    let tokens = rows.tokens;
    norm::rmsnorm(
        gpu,
        &work.x.as_view(),
        norm,
        config.rms_norm_eps,
        tokens,
        None,
    )?;
    let half = gate_up.rows / 2;
    match route(tokens, rows.exact) {
        Route::Gemm if gate_up.ty == GgmlType::Q4K => {
            return prefill::swiglu_mlp(gpu, gate_up, down, tokens, &mut work.x);
        }
        Route::Gemm => {
            prefill::gemm(gpu, gate_up, 0..half, tokens, &mut work.gate, Output::Write)?;
            let up_rows = half..2 * half;
            prefill::gemm(
                gpu,
                gate_up,
                up_rows,
                tokens,
                &mut work.gate,
                Output::SwiGlu,
            )?;
        }
        Route::DecodeMmq => mmq::gate_up(gpu, gate_up, tokens, &mut work.gate)?,
        Route::Matvec => matvec::gate_up(gpu, gate_up, tokens, &mut work.gate)?,
    }
    norm::quantize(gpu, &work.gate, tokens * half)?;
    project(
        gpu,
        down,
        tokens,
        rows.exact,
        &mut work.x,
        Output::AddResidual,
    )
}

pub(super) fn project(
    gpu: &Gpu,
    weight: &GpuMatrix,
    tokens: usize,
    exact: bool,
    y: &mut CudaSlice<f32>,
    output: Output,
) -> Result<(), DriverError> {
    match route(tokens, exact) {
        Route::Gemm => prefill::gemm(gpu, weight, 0..weight.rows, tokens, y, output),
        Route::DecodeMmq => mmq::matvec(gpu, weight, tokens, y, output),
        Route::Matvec => matvec::matvec(gpu, weight, tokens, y, output),
    }
}

pub(super) fn last_token_logits(
    gpu: &Gpu,
    config: &Config,
    norm: &CudaSlice<f32>,
    matrix: &GpuMatrix,
    work: &mut GpuActivations,
    tokens: usize,
) -> Result<(), DriverError> {
    let hidden = config.hidden_size;
    let last = work.x.slice((tokens - 1) * hidden..tokens * hidden);
    norm::rmsnorm(gpu, &last, norm, config.rms_norm_eps, 1, None)?;
    project(gpu, matrix, 1, false, &mut work.logits, Output::Write)
}

pub(super) fn verification_logits(
    gpu: &Gpu,
    config: &Config,
    norm: &CudaSlice<f32>,
    matrix: &GpuMatrix,
    work: &mut GpuActivations,
    tokens: usize,
    logits: &mut CudaSlice<f32>,
) -> Result<(), DriverError> {
    norm::rmsnorm(
        gpu,
        &work.x.as_view(),
        norm,
        config.rms_norm_eps,
        tokens,
        None,
    )?;
    project(gpu, matrix, tokens, true, logits, Output::Write)
}
