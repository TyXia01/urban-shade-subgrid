$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

python -m pip install -e . --quiet
python -m urban_shade verify
python -m pytest
python -m urban_shade synthetic --config configs\pilot_synthetic.yaml
python -m urban_shade components --config configs\pilot_synthetic.yaml
python -m urban_shade phases --config configs\pilot_synthetic.yaml --max-phases 8

Write-Host "Pilot complete: $ProjectRoot\results\pilot_synthetic"
