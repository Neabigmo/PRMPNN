#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

/root/miniconda3/bin/python scripts/train_deep_phys_v3.py \
  --output artifacts/audit/deep_phys_v3_full249_train_only_20261129.json \
  > runs/deep_phys_v3_20261129.log 2>&1
