$ErrorActionPreference = 'Stop'
$project = 'H:\2026try\Claude_pr\PRMPNN'
$python = 'E:\anaconda3\envs\pytorch-clean\python.exe'
$env:PRMPNN_PRI_ROOT = $project
$env:PYTHONUNBUFFERED = '1'
Set-Location -LiteralPath $project

& $python scripts\train_prmpnn.py `
  --config configs\benchmark_local.yaml `
  --manifest-dir baselines\common_local `
  --steps 10000 `
  --val-interval 500 `
  --val-count 64 `
  --seed 20261112 `
  --val-seed 20261111 `
  --output runs\prmpnn\local_seed20261112 `
  --device cuda:0
exit $LASTEXITCODE
