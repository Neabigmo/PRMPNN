#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

CKPT="artifacts/audit/deep_phys_v3_full249_train_only_20261129.pt"
mkdir -p artifacts/eval/deep_phys_v3_val205

# Stage 1: 3-Seed Matched Val-205 Interface-Region Design (strict safe_only, 4 shards)
for s in 0 1 2 3; do
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --checkpoint "$CKPT" --split val --mask-modes interface_region \
    --decode-set extended --seeds 20261190,20261191,20261192 \
    --shard-id "$s" --num-shards 4 \
    --output "artifacts/eval/deep_phys_v3_val205/iface_3seed_shard${s}.json" \
    > "runs/val205_v3_iface_shard${s}.log" 2>&1 &
done
wait

/root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
  --split val \
  --merge-inputs "artifacts/eval/deep_phys_v3_val205/iface_3seed_shard0.json,artifacts/eval/deep_phys_v3_val205/iface_3seed_shard1.json,artifacts/eval/deep_phys_v3_val205/iface_3seed_shard2.json,artifacts/eval/deep_phys_v3_val205/iface_3seed_shard3.json" \
  --output "artifacts/eval/deep_phys_v3_val205/val205_v3_interface_region_3seed_20261129.json" \
  > "runs/val205_v3_iface_merged.log" 2>&1

# Stage 2: Val-205 Global Full-Chain Design (strict safe_only, 4 shards)
for s in 0 1 2 3; do
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --checkpoint "$CKPT" --split val --mask-modes global \
    --decode-set primary --seeds 20261190 \
    --shard-id "$s" --num-shards 4 \
    --output "artifacts/eval/deep_phys_v3_val205/global_shard${s}.json" \
    > "runs/val205_v3_global_shard${s}.log" 2>&1 &
done
wait

/root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
  --split val \
  --merge-inputs "artifacts/eval/deep_phys_v3_val205/global_shard0.json,artifacts/eval/deep_phys_v3_val205/global_shard1.json,artifacts/eval/deep_phys_v3_val205/global_shard2.json,artifacts/eval/deep_phys_v3_val205/global_shard3.json" \
  --output "artifacts/eval/deep_phys_v3_val205/val205_v3_global_summary_20261129.json" \
  > "runs/val205_v3_global_merged.log" 2>&1
