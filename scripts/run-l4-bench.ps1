<#
.SYNOPSIS
    Run sovereign-bench on Google Colab via colab-job.ps1 with automatic VM cleanup.

.EXAMPLE
    .\scripts\run-l4-bench.ps1 -Mode probe -Gpu L4

.EXAMPLE
    .\scripts\run-l4-bench.ps1 -Mode eval -Smoke -Presets "muse15_dflash_med" -Gpu L4
#>
[CmdletBinding()]
param(
    [ValidateSet("probe", "eval", "context-cliff")]
    [string]$Mode = "probe",

    [ValidateSet("T4", "L4", "G4", "A100", "H100")]
    [string]$Gpu = "L4",

    [string]$Presets = "muse15_q8kv_low,muse15_q8kv_med,muse15_dflash_med,qwen4_q8kv_think,qwen4_mtp_think",

    [string]$LlamaBin = "/content/llama.cpp/build/bin/llama-server",

    [string]$ModelDir = "/content/drive/MyDrive/SovereignAI/models",

    [string]$ColabJobPath = "C:\AIApps\colab\colab-job.ps1",

    [int]$LongCtxTokens = 8000,

    [int]$MaxRunMinutes = 40,

    [switch]$Smoke
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$BenchDir = Join-Path $RepoRoot "bench"
if (-not (Test-Path $ColabJobPath)) {
    throw "colab-job.ps1 not found at $ColabJobPath. Pass -ColabJobPath to specify its location."
}

$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Session = "sovbench-$Mode-$Timestamp"
$OutFile = "/content/outputs/bench_${Mode}_${Timestamp}.json"

$RunnerWrapper = Join-Path $env:TEMP "colab_sovbench_entry_$Timestamp.py"
$SmokeArg = if ($Smoke) { "'--smoke'," } else { "" }
$ManageArg = if ($Mode -ne "probe") { "'--manage-server'," } else { "" }

@"
import subprocess, sys
cmd = [
    sys.executable, "/content/inputs/runner.py",
    "--mode", "$Mode",
    $ManageArg
    $SmokeArg
    "--llama-bin", "$LlamaBin",
    "--model-dir", "$ModelDir",
    "--presets", "$Presets",
    "--longctx-tokens", "$LongCtxTokens",
    "--max-run-minutes", "$MaxRunMinutes",
    "--out", "$OutFile",
]
print("[entry] Running:", " ".join(cmd), flush=True)
raise SystemExit(subprocess.call(cmd))
"@ | Set-Content -Path $RunnerWrapper -Encoding UTF8

try {
    $Uploads = @(
        (Join-Path $BenchDir "presets.py"),
        (Join-Path $BenchDir "tasks.py"),
        (Join-Path $BenchDir "graders.py"),
        (Join-Path $BenchDir "runner.py")
    )
    & $ColabJobPath `
        -Script $RunnerWrapper `
        -Gpu $Gpu `
        -Session $Session `
        -Timeout ($MaxRunMinutes * 60 + 300) `
        -Upload $Uploads `
        -Download $OutFile
}
finally {
    Remove-Item $RunnerWrapper -ErrorAction SilentlyContinue
}
