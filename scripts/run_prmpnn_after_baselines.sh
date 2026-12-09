#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/pri/experiments/PRMPNN
# The evaluator imports the shared `pri` package from the parent runtime tree.
# Keep this explicit so a background launch cannot silently fail before metrics.
export PYTHONPATH=/root/autodl-tmp/pri${PYTHONPATH:+:$PYTHONPATH}

ligand_log=baselines/ligandmpnn/run_seed0/train.jsonl
na_log=baselines/na_mpnn/run_seed0/train.jsonl

wait_for_terminal() {
  local label="$1"
  local log="$2"
  local pattern='"step": 10000'
  while ! grep -q "$pattern" "$log" 2>/dev/null; do
    if [ -e "$log" ] && ! pgrep -f "scripts/train_${label}.py --steps 10000" >/dev/null; then
      echo "$label exited before step 10000" >&2
      exit 2
    fi
    sleep 60
  done
}

while [ ! -s "$ligand_log" ] || [ ! -s "$na_log" ]; do
  sleep 60
done
wait_for_terminal ligandmpnn "$ligand_log"
wait_for_terminal na_mpnn "$na_log"
test -s baselines/ligandmpnn/run_seed0/best.pt
test -s baselines/ligandmpnn/run_seed0/last.pt
test -s baselines/na_mpnn/run_seed0/best.pt
test -s baselines/na_mpnn/run_seed0/last.pt

output=runs/prmpnn/seed20261111
if [ -e "$output/train.jsonl" ] || [ -e "$output/best.pt" ] || [ -e "$output/last.pt" ]; then
  echo "refusing to overwrite an existing PRMPNN run" >&2
  exit 3
fi
mkdir -p "$output"
/root/miniconda3/bin/python scripts/train_prmpnn.py \
  --config configs/benchmark_v1_2.yaml --steps 10000 --val-interval 500 \
  --val-count 64 --output "$output" --device cuda:0 \
  > artifacts/prmpnn_full.log 2>&1

/root/miniconda3/bin/python scripts/evaluate_prmpnn.py \
  --config configs/benchmark_v1_2.yaml --split val \
  --checkpoint "$output/best.pt" \
  --output artifacts/eval/prmpnn_vs_priors_val.json --device cuda:0
