#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

while [ ! -f artifacts/audit/deep_phys_v1_physonly_full249_train_only_20261129.json ]; do
  sleep 15
done

/root/miniconda3/bin/python scripts/analyze_deep_phys_report.py \
  artifacts/audit/deep_phys_v1_physonly_full249_train_only_20261129.json \
  > runs/physonly_analysis_20261129.txt 2>&1

/root/miniconda3/bin/python scripts/train_deep_phys_v2.py \
  --output artifacts/audit/deep_phys_v2_full249_train_only_20261129.json \
  > runs/deep_phys_v2_full_20261129.log 2>&1

/root/miniconda3/bin/python scripts/analyze_deep_phys_report.py \
  artifacts/audit/deep_phys_v2_full249_train_only_20261129.json \
  > runs/v2_analysis_20261129.txt 2>&1
