# Manual kernel iteration on the RTX 5070

Before retaining a kernel, record this card in the results file:

1. Operation and exact `(N, K, T)`, quantization and output epilogue.
2. Byte floor: packed weights + input + output. Useful FLOPs: `2*N*K*T`.
3. Memory floor: bytes / measured sustained-read bytes/s. Compute floor needs a measured compute rate; do not substitute advertised FP4 throughput for FP32 or FP16 MMA.
4. Cold-L2 median, minimum and p95; effective GB/s and percent of the read probe.
5. One proposed cause of the gap, and the corresponding profiler question.
6. sm_120 legality: ordinary MMA and cp.async; no TMEM, tcgen05 or two-SM assumptions. Keep shared memory within the device and launch limits.
7. Sweep within one kernel family, then compare frozen release binaries in alternating A/B order.
8. Check independent numerical error and complete generated outputs. Delete losers; record a retry condition.

Per-kernel GPU time comes from `profile` (below). The `kernel-bench` binary, which timed single kernels against their byte floor, was removed in the organization pass (`results/org-pass-2026-11-14.md`): it compiled the GPU module into itself to reach its internals, and its kernel launch lists went stale with each kernel change. Time a single kernel with a throwaway probe instead.

```powershell
cargo build --release
# Use the same NVRTC PATH as C:\inference-engine\.notes\bench-14b.ps1.
.\target\release\numerics.exe C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf corpus-ids.json
```

`numerics model.gguf tokenizer.json text.txt` reports windowed perplexity comparable to `llama-perplexity -c 512 -f text.txt`. `benchmarks/ab.ps1 -A old.exe -B new.exe` runs alternating A/B pairs and skips runs while another process keeps the GPU busy.

`numerics` accepts a JSON array of recorded tokenizer IDs. It teacher-forces the same sequence through single-token decode and successively longer prefill prefixes. It emits every next-token NLL, PPL for both paths, mean signed NLL difference, maximum absolute difference and a count above 0.1 NLL. It is intentionally manual and quadratic in corpus length: use a short fixed qualification corpus. It does not compare against llama.cpp logits or establish distribution quality on its own.

## Profiling notes

`profile` attributes GPU time to every kernel, including the nodes of captured graphs, through CUPTI's activity API. It takes `jinference`'s arguments and drives the same session, so `--draft-model` profiles DSpark chat rounds and a run without it profiles plain decode. Each reply prints two tables to stdout, the prompt (up to the first sampled token) and the decode, per token; the stream column separates the target's kernels from the DSpark head's. Build it with `cargo build --release --features profile` (rebuild without the feature before timing `jinference.exe`). It needs CUPTI and cudart on PATH; the CUDA 12.8 torch wheel's `cupti64_2025.1.1.dll`, copied under the name `cupti64_12.dll` (in `C:\inference-engine\.notes\tools\cupti`), works. Pass `--repeat 2` and read the second reply for a warm prompt phase.

```powershell
$env:PATH = 'C:\inference-engine\.notes\tools\cupti;' + $env:PATH
# One DSpark chat round, as scripts\run.ps1 chat runs it.
.\target\release\profile.exe --model C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf --tokenizer C:\inference-engine\models\tokenizer.json --ctx-size 8192 -ctk q8_0 -ctv q8_0 --prompt-file scripts\prompts\chat-essay.txt --draft-model C:\inference-engine\models\dspark-qwen3-14b-block7\model.safetensors --draft-max 7 --draft-vocab 32768 --lookup-ngram 5 > essay-profile.csv
# Plain decode of 256 tokens after a long raw prompt.
.\target\release\profile.exe --model C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf --tokenizer C:\inference-engine\models\tokenizer.json --raw --prompt-file long.txt --max-tokens 256 -ctk f16 -ctv f16 > long-profile.csv
```

Nsight Compute 2026.4 (`winget install Nvidia.Nsight.Compute`) installs `ncu.exe` under `target\windows-desktop-win7-x64` and a bundled `nsys.exe` under `host\target-windows-x64`. `nsys` graph-node tracing works without special permissions; `ncu` needs GPU performance counters enabled for all users (an administrator driver setting, ERR_NVGPUCTRPERM otherwise). Kernel timings from instrumentation are not interchangeable with unprofiled end-to-end throughput.

```powershell
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\host\target-windows-x64\nsys.exe'
& $nsys profile --trace=cuda --cuda-graph-trace=node -o decode .\target\release\jinference.exe --model C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf --tokenizer C:\inference-engine\models\tokenizer.json --raw --prompt 'The capital of France is' --max-tokens 64
& $nsys stats --report cuda_gpu_kern_sum --format csv decode.nsys-rep
```

```powershell
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node -o ninfer-all .\target\release\jinference.exe --model C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf --tokenizer C:\inference-engine\models\tokenizer.json --raw --prompt 'The capital of France is' --max-tokens 128
# Ask one question: are gate/up projections limited by DRAM bandwidth or issue stalls?
ncu --kernel-name regex:gate_up --launch-count 1 --set basic .\target\release\jinference.exe --model C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf --tokenizer C:\inference-engine\models\tokenizer.json --raw --prompt 'The capital of France is' --max-tokens 8
compute-sanitizer --tool memcheck .\target\release\jinference.exe --model C:\inference-engine\models\Qwen3-14B-Q4_K_M.gguf --tokenizer C:\inference-engine\models\tokenizer.json --raw --prompt 'The capital of France is' --max-tokens 8
```

Node tracing can add substantial overhead. Graph captures remain lazy, so capture overhead appears in the first occurrence of each topology. No NVTX phase ranges have been implemented yet. Nsight syntax was checked against the [NVIDIA Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html); the tool version installed later must support the selected switches.
