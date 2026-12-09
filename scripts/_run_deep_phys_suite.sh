#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

/root/miniconda3/bin/python scripts/train_deep_phys_bilateral.py \
  --output artifacts/audit/deep_phys_v1_full249_train_only_20261129.json \
  > runs/deep_phys_v1_full_20261129.log 2>&1

/root/miniconda3/bin/python scripts/train_deep_phys_bilateral.py \
  --no-env-shift \
  --output artifacts/audit/deep_phys_v1_physonly_full249_train_only_20261129.json \
  > runs/deep_phys_v1_physonly_20261129.log 2>&1
