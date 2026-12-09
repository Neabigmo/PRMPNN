#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN
/root/miniconda3/bin/python -m prmpnn_benchmark audit \
  --config configs/benchmark_v1_2.yaml \
  --output artifacts/audit \
  --workers 4

