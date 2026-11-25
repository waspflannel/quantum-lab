param(
    [Parameter(Mandatory)] [string]$A,
    [Parameter(Mandatory)] [string]$B,
    [string[]]$Modes = @('baseline', 'lookup3', 'pp512', 'dspark', 'copy'),
    [int]$Pairs = 3,
    [int]$MaxBusy = 15,
    [string]$Models = 'C:\inference-engine\models'
)
$ErrorActionPreference = 'Continue'
$env:PATH = 'C:\Users\jaden\AppData\Local\uv\cache\archive-v0\hlTrU5PclE-TRZ6X\torch\lib;' + $env:PATH
$prompts = Join-Path (Split-Path -Parent $PSScriptRoot) 'scripts\prompts'
$common = @('--model', "$Models\Qwen3-14B-Q4_K_M.gguf", '--tokenizer', "$Models\tokenizer.json")
$short = @('--raw', '--max-tokens', '128', '--prompt', 'The capital of France is')
$chat = @('--max-tokens', '512', '--ctx-size', '8192', '-ctk', 'q8_0', '-ctv', 'q8_0', '--temperature', '0', '--lookup-ngram', '5', '--draft-min', '1')
$workloads = @{
    baseline = $short
    lookup3 = $short + @('--lookup-ngram', '3')
    pp512 = @('--raw', '--max-tokens', '128', '--prompt', (' hello' * 512))
    dspark = $chat + @('--draft-max', '7', '--draft-model', "$Models\dspark-qwen3-14b-block7\model.safetensors", '--draft-vocab', '32768', '--draft-p-min', '0.5', '--prompt-file', "$prompts\chat-essay.txt")
    copy = $chat + @('--draft-max', '31', '--prompt-file', "$prompts\document-copy.txt")
}
$modeList = $Modes -split ','
foreach ($mode in $modeList) {
    if (-not $workloads.ContainsKey($mode)) { throw "unknown mode '$mode' (known: $($workloads.Keys -join ', '))" }
}

function Wait-Idle {
    for ($i = 0; $i -lt 30; $i++) {
        $busy = [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
        if ($busy -le $MaxBusy) { return $true }
        Start-Sleep -Seconds 2
    }
    return $false
}

function Invoke-Run([string]$exe, [string]$mode) {
    $out = & $exe @common @($workloads[$mode]) 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { throw "FAILED: $exe $mode exited with $LASTEXITCODE`n$out" }
    $decode = [regex]::Match($out, 'decode: \d+ tokens, ([\d.]+) tok/s').Groups[1].Value
    $prompt = [regex]::Match($out, 'prompt: \d+ tokens, ([\d.]+) tok/s').Groups[1].Value
    if (-not $decode) { throw "FAILED: $exe $mode printed no decode rate`n$out" }
    [pscustomobject]@{ Decode = [double]$decode; Prompt = [double]$prompt }
}

$results = @()
for ($pair = 0; $pair -lt $Pairs; $pair++) {
    $order = if ($pair % 2 -eq 0) { @('A', 'B') } else { @('B', 'A') }
    foreach ($label in $order) {
        $exe = if ($label -eq 'A') { $A } else { $B }
        foreach ($mode in $modeList) {
            if (-not (Wait-Idle)) { "skipped $label $mode (GPU busy)"; continue }
            $run = Invoke-Run $exe $mode
            "$label $mode decode $($run.Decode) prompt $($run.Prompt)"
            $results += [pscustomobject]@{ Label = $label; Mode = $mode; Decode = $run.Decode; Prompt = $run.Prompt }
        }
    }
}

function Median($values) {
    $sorted = @($values | Sort-Object)
    if ($sorted.Count -eq 0) { return 'none (all runs skipped)' }
    $mid = [math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2) { $sorted[$mid] } else { ($sorted[$mid - 1] + $sorted[$mid]) / 2 }
}

'--- medians'
foreach ($mode in $modeList) {
    foreach ($label in 'A', 'B') {
        $runs = $results | Where-Object { $_.Label -eq $label -and $_.Mode -eq $mode }
        $line = "$label $mode decode $(Median ($runs | ForEach-Object Decode))"
        if ($mode -eq 'pp512') { $line += " prompt $(Median ($runs | ForEach-Object Prompt))" }
        $line
    }
}
