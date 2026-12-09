#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN
/root/miniconda3/bin/python -m prmpnn_benchmark smoke \
  --config configs/benchmark_v1_2.yaml --device cuda:0 \
  --output artifacts/smoke_v1_2.json

