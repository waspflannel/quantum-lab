
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('chat', 'copy', 'dspark', 'plain')]
    [string]$Mode = 'chat',

    [string]$Prompt,
    [string]$PromptFile,

    [int]$MaxTokens = 0,
    [int]$CtxSize = 0,
    [ValidateSet('', 'q8_0', 'f16')]
    [string]$KvType = '',
    [int]$LookupNgram = 5,
    [Alias('Guesses')]
    [int]$DraftMax = 0,

    [string]$Engine,

    [switch]$Timings
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$models = 'C:\inference-engine\models'
$exe = if ($Engine) { $Engine } else { Join-Path $root 'target\release\jinference.exe' }
$model = Join-Path $models 'Qwen3-14B-Q4_K_M.gguf'
$tokenizer = Join-Path $models 'tokenizer.json'
$dsparkHead = Join-Path $models 'dspark-qwen3-14b-block7\model.safetensors'
$defaultDraftMax = @{ chat = 7; copy = 31; dspark = 7 }
if ($CtxSize -le 0) { $CtxSize = 8192 }
if (-not $KvType) { $KvType = if ($CtxSize -le 6144) { 'f16' } else { 'q8_0' } }
$nvrtcDir = 'C:\Users\jaden\vfx_sdk_core_v1.3.0.0_windows\VFXSDK_windows_1.3.0.0\VideoFX\bin'
if (-not (Get-Command 'nvrtc64_120_0.dll' -ErrorAction SilentlyContinue) -and (Test-Path $nvrtcDir)) {
    $env:PATH = $nvrtcDir + ';' + $env:PATH
}

function Assert-File([string]$path, [string]$what) {
    if (-not (Test-Path $path)) {
        throw "Missing $what at $path"
    }
}

Assert-File $exe 'the jinference binary (run cargo build --release)'
Assert-File $model 'the 14B model'
Assert-File $tokenizer 'the tokenizer'

$engineArgs = @(
    '--model', $model,
    '--tokenizer', $tokenizer,
    '--ctx-size', "$CtxSize",
    '-ctk', $KvType,
    '-ctv', $KvType,
    '--temperature', '0'
)
if ($MaxTokens -gt 0) {
    $engineArgs += @('--max-tokens', "$MaxTokens")
}

if ($Mode -eq 'plain') {
    Write-Verbose 'Mode: plain (no drafting)'
} else {
    if ($DraftMax -le 0) {
        $DraftMax = $defaultDraftMax[$Mode]
    }
    $engineArgs += @('--lookup-ngram', "$LookupNgram", '--draft-max', "$DraftMax", '--draft-min', '1')
    if ($Mode -in 'chat', 'dspark') {
        Assert-File $dsparkHead 'the DSpark head'
        $engineArgs += @('--draft-model', $dsparkHead, '--draft-vocab', '32768', '--draft-p-min', '0.5')
        Write-Verbose "Mode: $Mode (DSpark head, guesses up to $DraftMax, lookup on)"
    } else {
        Write-Verbose "Mode: copy (lookup only, guesses up to $DraftMax)"
    }
}

if ($PromptFile) {
    Assert-File $PromptFile 'the prompt file'
    $engineArgs += @('--prompt-file', (Resolve-Path $PromptFile).Path)
} elseif ($Prompt) {
    $engineArgs += @('--prompt', $Prompt)
} else {
    $engineArgs += '--interactive'
}

if ($Timings) {
    $engineArgs += '--timings'
}

if ($VerbosePreference -ne 'SilentlyContinue') {
    $engineArgs += '--verbose'
}

& $exe @engineArgs
exit $LASTEXITCODE
