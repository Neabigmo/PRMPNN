#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$(dirname "${BASH_SOURCE[0]}")"
/root/miniconda3/bin/python -X utf8 -m training.run_selection
bash run_formal.sh
