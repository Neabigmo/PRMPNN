#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

/root/miniconda3/bin/python scripts/train_rna_cone_v31.py \
  --output artifacts/audit/deep_phys_v31_full249_train_only_20261130.json \
  > runs/deep_phys_v31_20261130.log 2>&1

PASS=$(/root/miniconda3/bin/python -c "
import json
v3 = json.load(open('artifacts/audit/deep_phys_v3_full249_train_only_20261129.json'))['held_free']
v31 = json.load(open('artifacts/audit/deep_phys_v31_full249_train_only_20261130.json'))['held_free']
r_keys = ['global|rna_only/rna', 'global|joint/rna', 'interface_region|rna_only/rna', 'interface_region|joint/rna']
m3 = sum(v3[k]['macro_delta_pp'] for k in r_keys) / 4
m31 = sum(v31[k]['macro_delta_pp'] for k in r_keys) / 4
pos_all = all(v31[k]['macro_delta_pp'] > 0 for k in r_keys)
print('YES' if (pos_all and m31 > m3) else 'NO')
")
echo "V31_BEATS_V3_ON_HELD40=$PASS" > runs/v31_gate_decision.txt

if [ "$PASS" = "YES" ]; then
  CKPT="artifacts/audit/deep_phys_v31_full249_train_only_20261130.pt"
  mkdir -p artifacts/eval/deep_phys_v31_val205
  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes interface_region \
      --decode-set extended --seeds 20261190,20261191,20261192 \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v31_val205/iface_3seed_shard${s}.json" \
      > "runs/val205_v31_iface_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val \
    --merge-inputs "artifacts/eval/deep_phys_v31_val205/iface_3seed_shard0.json,artifacts/eval/deep_phys_v31_val205/iface_3seed_shard1.json,artifacts/eval/deep_phys_v31_val205/iface_3seed_shard2.json,artifacts/eval/deep_phys_v31_val205/iface_3seed_shard3.json" \
    --output "artifacts/eval/deep_phys_v31_val205/val205_v31_interface_region_3seed_20261130.json" \
    > "runs/val205_v31_iface_merged.log" 2>&1

  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes global \
      --decode-set primary --seeds 20261190 \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v31_val205/global_shard${s}.json" \
      > "runs/val205_v31_global_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val \
    --merge-inputs "artifacts/eval/deep_phys_v31_val205/global_shard0.json,artifacts/eval/deep_phys_v31_val205/global_shard1.json,artifacts/eval/deep_phys_v31_val205/global_shard2.json,artifacts/eval/deep_phys_v31_val205/global_shard3.json" \
    --output "artifacts/eval/deep_phys_v31_val205/val205_v31_global_summary_20261130.json" \
    > "runs/val205_v31_global_merged.log" 2>&1
fi
