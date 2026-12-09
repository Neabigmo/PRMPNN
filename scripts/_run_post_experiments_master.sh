#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

PY=/root/miniconda3/bin/python
OUTDIR="artifacts/eval/final_test"
mkdir -p "$OUTDIR" runs
rm -f runs/POST_EXPS_DONE.flag

echo "[$(date -Is)] STAGE A: 6-shard Same-Protocol External Baselines (NA-MPNN & LigandMPNN) on Test-205" > runs/post_exps_progress.log
for s in 0 1 2 3 4 5; do
  $PY scripts/eval_external_baselines_test205_freerunning.py \
    --split test --include-official-pretrained \
    --shard-id "$s" --num-shards 6 \
    --output "${OUTDIR}/ext_base_shard${s}.json" \
    > "runs/ext_base_shard${s}.log" 2>&1 &
done
wait

$PY scripts/eval_external_baselines_test205_freerunning.py \
  --split test \
  --merge-inputs "${OUTDIR}/ext_base_shard0.json,${OUTDIR}/ext_base_shard1.json,${OUTDIR}/ext_base_shard2.json,${OUTDIR}/ext_base_shard3.json,${OUTDIR}/ext_base_shard4.json,${OUTDIR}/ext_base_shard5.json" \
  --output "${OUTDIR}/external_baselines_test205_freerunning.json" \
  > runs/ext_base_merge.log 2>&1

echo "[$(date -Is)] STAGE A COMPLETE; STAGE B: 6-shard Multi-Dimensional Explorations on Test-205" >> runs/post_exps_progress.log
for s in 0 1 2 3 4 5; do
  $PY scripts/run_multidim_explorations_test205.py \
    --shard-id "$s" --num-shards 6 \
    --output "${OUTDIR}/explore_shard${s}.json" \
    > "runs/explore_shard${s}.log" 2>&1 &
done
wait

$PY scripts/run_multidim_explorations_test205.py \
  --merge-inputs "${OUTDIR}/explore_shard0.json,${OUTDIR}/explore_shard1.json,${OUTDIR}/explore_shard2.json,${OUTDIR}/explore_shard3.json,${OUTDIR}/explore_shard4.json,${OUTDIR}/explore_shard5.json" \
  --output "${OUTDIR}/multidim_explorations_test205.json" \
  > runs/explore_merge.log 2>&1

echo "[$(date -Is)] ALL POST EXPERIMENTS COMPLETE" >> runs/post_exps_progress.log
touch runs/POST_EXPS_DONE.flag
