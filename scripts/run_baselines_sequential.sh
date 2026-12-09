#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/pri/experiments/PRMPNN

# These are deliberate pre-training checks at the expensive, long-running
# boundary. They prevent a parser preflight partial from becoming a baseline.
while [ ! -s baselines/ligandmpnn/preflight_mapping.jsonl ] || [ "$(wc -l < baselines/ligandmpnn/preflight_mapping.jsonl)" -ne 1846 ]; do
  sleep 60
done

ligand_dir=baselines/ligandmpnn/run_seed0
ligand_log="$ligand_dir/train.jsonl"
if [ -e "$ligand_log" ] || [ -e "$ligand_dir/best.pt" ] || [ -e "$ligand_dir/last.pt" ]; then
  if ! grep -q '"step": 10000' "$ligand_log" 2>/dev/null; then
    echo "refusing to overwrite an existing incomplete LigandMPNN run" >&2
    exit 3
  fi
  ligand_pid=0
else
  mkdir -p "$ligand_dir"
  nohup /root/miniconda3/bin/python scripts/train_ligandmpnn.py \
    --steps 10000 --val-interval 250 \
    --output "$ligand_dir" --device cuda:0 \
    > artifacts/ligand_full.log 2>&1 </dev/null &
  ligand_pid=$!
  echo "started LigandMPNN pid=$ligand_pid"
fi

# A normal process exit before step 10000 is a hard failure; do not silently
# trigger the NA-MPNN stage from a partial or crashed baseline.
while ! grep -q '"step": 10000' "$ligand_log" 2>/dev/null; do
  if [ "$ligand_pid" -ne 0 ] && ! kill -0 "$ligand_pid" 2>/dev/null; then
    echo 'LigandMPNN exited before step 10000' >&2
    exit 2
  fi
  sleep 60
done

# NA preflight is allowed to finish while LigandMPNN trains, but it must be
# merged and exact before NA-MPNN starts.
while [ ! -s baselines/na_mpnn/preflight_mapping.jsonl ] || [ "$(wc -l < baselines/na_mpnn/preflight_mapping.jsonl)" -ne 1846 ]; do
  if [ -s baselines/na_mpnn/preflight_mapping.part0.jsonl ] && [ "$(wc -l < baselines/na_mpnn/preflight_mapping.part0.jsonl)" -eq 1846 ]; then
    /root/miniconda3/bin/python scripts/merge_preflight_mapping.py \
      --input-glob 'baselines/na_mpnn/preflight_mapping.part*.jsonl' \
      --output baselines/na_mpnn/preflight_mapping.jsonl
    break
  fi
  sleep 60
done

na_dir=baselines/na_mpnn/run_seed0
if [ -e "$na_dir/train.jsonl" ] || [ -e "$na_dir/best.pt" ] || [ -e "$na_dir/last.pt" ]; then
  echo 'refusing to overwrite an existing NA-MPNN run' >&2
  exit 3
fi
exec /root/miniconda3/bin/python scripts/train_na_mpnn.py \
  --steps 10000 --val-interval 250 \
  --output "$na_dir" --device cuda:0
