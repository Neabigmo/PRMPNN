#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

/root/miniconda3/bin/python scripts/train_rna_cone_v31.py \
  --epochs-rna 14 --lr-rna 7.5e-4 \
  --output artifacts/audit/deep_phys_v32_full249_train_only_20261130.json \
  > runs/deep_phys_v32_20261130.log 2>&1

PASS=$(/root/miniconda3/bin/python -c "
import json
v32 = json.load(open('artifacts/audit/deep_phys_v32_full249_train_only_20261130.json'))['held_free']
r_keys = ['global|rna_only/rna', 'global|joint/rna', 'interface_region|rna_only/rna', 'interface_region|joint/rna']
ok = all(v32[k]['macro_delta_pp'] > 0 for k in r_keys)
print('YES' if ok else 'NO')
")
echo "V32_HELD40_PASS=$PASS" > runs/v32_gate_decision.txt

if [ "$PASS" = "YES" ]; then
  CKPT="artifacts/audit/deep_phys_v32_full249_train_only_20261130.pt"
  mkdir -p artifacts/eval/deep_phys_v32_val205
  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes interface_region \
      --decode-set extended --seeds 20261190,20261191,20261192 \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v32_val205/iface_3seed_shard${s}.json" \
      > "runs/val205_v32_iface_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val \
    --merge-inputs "artifacts/eval/deep_phys_v32_val205/iface_3seed_shard0.json,artifacts/eval/deep_phys_v32_val205/iface_3seed_shard1.json,artifacts/eval/deep_phys_v32_val205/iface_3seed_shard2.json,artifacts/eval/deep_phys_v32_val205/iface_3seed_shard3.json" \
    --output "artifacts/eval/deep_phys_v32_val205/val205_v32_interface_region_3seed_20261130.json" \
    > "runs/val205_v32_iface_merged.log" 2>&1

  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes global \
      --decode-set primary --seeds 20261190 \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v32_val205/global_shard${s}.json" \
      > "runs/val205_v32_global_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val \
    --merge-inputs "artifacts/eval/deep_phys_v32_val205/global_shard0.json,artifacts/eval/deep_phys_v32_val205/global_shard1.json,artifacts/eval/deep_phys_v32_val205/global_shard2.json,artifacts/eval/deep_phys_v32_val205/global_shard3.json" \
    --output "artifacts/eval/deep_phys_v32_val205/val205_v32_global_summary_20261130.json" \
    > "runs/val205_v32_global_merged.log" 2>&1
fi
