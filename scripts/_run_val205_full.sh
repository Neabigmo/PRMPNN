#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

CKPT="artifacts/audit/deep_phys_v21_full249_train_only_20261129.pt"
mkdir -p artifacts/eval/deep_phys_v21_val205

# Stage 1: Fast Val-205 Interface-Region Design (4 shards in parallel, ~2-3 min!)
for s in 0 1 2 3; do
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --checkpoint "$CKPT" --split val --mask-modes interface_region \
    --decode-set extended --seeds 20261190 \
    --shard-id "$s" --num-shards 4 \
    --output "artifacts/eval/deep_phys_v21_val205/iface_region_shard${s}.json" \
    > "runs/val205_iface_shard${s}.log" 2>&1 &
done
wait

/root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
  --split val \
  --merge-inputs "artifacts/eval/deep_phys_v21_val205/iface_region_shard0.json,artifacts/eval/deep_phys_v21_val205/iface_region_shard1.json,artifacts/eval/deep_phys_v21_val205/iface_region_shard2.json,artifacts/eval/deep_phys_v21_val205/iface_region_shard3.json" \
  --output "artifacts/eval/deep_phys_v21_val205/val205_interface_region_summary_20261129.json" \
  > "runs/val205_iface_merged.log" 2>&1

# Stage 2: Full Val-205 Global Full-Chain Design (4 shards in parallel, ~20-25 min!)
for s in 0 1 2 3; do
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --checkpoint "$CKPT" --split val --mask-modes global \
    --decode-set primary --seeds 20261190 \
    --shard-id "$s" --num-shards 4 \
    --output "artifacts/eval/deep_phys_v21_val205/global_shard${s}.json" \
    > "runs/val205_global_shard${s}.log" 2>&1 &
done
wait

/root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
  --split val \
  --merge-inputs "artifacts/eval/deep_phys_v21_val205/global_shard0.json,artifacts/eval/deep_phys_v21_val205/global_shard1.json,artifacts/eval/deep_phys_v21_val205/global_shard2.json,artifacts/eval/deep_phys_v21_val205/global_shard3.json" \
  --output "artifacts/eval/deep_phys_v21_val205/val205_global_summary_20261129.json" \
  > "runs/val205_global_merged.log" 2>&1
