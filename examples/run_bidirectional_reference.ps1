$ErrorActionPreference = 'Stop'
$reference = Join-Path $PSScriptRoot '..\third_party\bidirectional_reference'
$reference = [IO.Path]::GetFullPath($reference)
Push-Location $reference
try {
    python check_env.py
    python check_grad.py
    python check_train.py --scene Fluctuating --seeds 42 --methods none both --root scratch
    python compare.py --root scratch
} finally {
    Pop-Location
}
