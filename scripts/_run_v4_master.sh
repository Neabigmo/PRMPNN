#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

rm -f runs/V4_ALL_DONE.flag runs/v4_gate_decision.txt
mkdir -p runs artifacts/audit artifacts/eval/deep_phys_v4_val205

echo "[$(date -Is)] STAGE 1: Training DeepPhys v4 (189 fit -> 20 inner -> 40 held, global + interface_region)" > runs/v4_master_progress.log
/root/miniconda3/bin/python scripts/train_deep_phys_v4.py \
  --epochs-protein 16 --epochs-rna 18 \
  --output artifacts/audit/deep_phys_v4_full249_train_only_20261130.json \
  > runs/deep_phys_v4_train_20261130.log 2>&1

CKPT="artifacts/audit/deep_phys_v4_full249_train_only_20261130.pt"

GATE=$(/root/miniconda3/bin/python - << 'PY'
import json
d = json.load(open("artifacts/audit/deep_phys_v4_full249_train_only_20261130.json"))
hf = d["held_task_aware_full"]
p_keys = ["global|protein_only/protein", "global|joint/protein", "interface_region|protein_only/protein", "interface_region|joint/protein"]
r_keys = ["global|rna_only/rna", "global|joint/rna", "interface_region|rna_only/rna", "interface_region|joint/rna"]
p_mean = sum(hf[k]["macro_delta_pp"] for k in p_keys) / 4.0
r_mean = sum(hf[k]["macro_delta_pp"] for k in r_keys) / 4.0
p_rep = sum(hf[k]["repairs"] for k in p_keys)
p_reg = sum(hf[k]["regressions"] for k in p_keys)
r_rep = sum(hf[k]["repairs"] for k in r_keys)
r_reg = sum(hf[k]["regressions"] for k in r_keys)
ok = (p_mean > 0.5) and (r_mean > 0.0) and (p_rep > p_reg) and (r_rep > r_reg)
print("YES" if ok else "NO")
PY
)
echo "V4_HELD40_GATE=$GATE" > runs/v4_gate_decision.txt
echo "[$(date -Is)] STAGE 2: Held-40 Gate = $GATE" >> runs/v4_master_progress.log

if [ "$GATE" = "YES" ]; then
  echo "[$(date -Is)] STAGE 3A: Val-205 Tier-B (task_aware_full / known_partner_full_context) interface_region 3-seed" >> runs/v4_master_progress.log
  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes interface_region \
      --decode-set extended --seeds 20261190,20261191,20261192 \
      --atom-policy task_aware_full \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v4_val205/tierB_iface_shard${s}.json" \
      > "runs/val205_v4_tierB_iface_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val --atom-policy task_aware_full \
    --merge-inputs "artifacts/eval/deep_phys_v4_val205/tierB_iface_shard0.json,artifacts/eval/deep_phys_v4_val205/tierB_iface_shard1.json,artifacts/eval/deep_phys_v4_val205/tierB_iface_shard2.json,artifacts/eval/deep_phys_v4_val205/tierB_iface_shard3.json" \
    --output "artifacts/eval/deep_phys_v4_val205/val205_v4_tierB_full_interface_region_3seed_20261130.json" \
    > "runs/val205_v4_tierB_iface_merged.log" 2>&1

  echo "[$(date -Is)] STAGE 3B: Val-205 Tier-B (task_aware_full / known_partner_full_context) global" >> runs/v4_master_progress.log
  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes global \
      --decode-set primary --seeds 20261190 \
      --atom-policy task_aware_full \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v4_val205/tierB_global_shard${s}.json" \
      > "runs/val205_v4_tierB_global_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val --atom-policy task_aware_full \
    --merge-inputs "artifacts/eval/deep_phys_v4_val205/tierB_global_shard0.json,artifacts/eval/deep_phys_v4_val205/tierB_global_shard1.json,artifacts/eval/deep_phys_v4_val205/tierB_global_shard2.json,artifacts/eval/deep_phys_v4_val205/tierB_global_shard3.json" \
    --output "artifacts/eval/deep_phys_v4_val205/val205_v4_tierB_full_global_20261130.json" \
    > "runs/val205_v4_tierB_global_merged.log" 2>&1

  echo "[$(date -Is)] STAGE 4A: Val-205 Tier-A (strict safe_only) interface_region 3-seed" >> runs/v4_master_progress.log
  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes interface_region \
      --decode-set extended --seeds 20261190,20261191,20261192 \
      --atom-policy safe_only \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v4_val205/tierA_iface_shard${s}.json" \
      > "runs/val205_v4_tierA_iface_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val --atom-policy safe_only \
    --merge-inputs "artifacts/eval/deep_phys_v4_val205/tierA_iface_shard0.json,artifacts/eval/deep_phys_v4_val205/tierA_iface_shard1.json,artifacts/eval/deep_phys_v4_val205/tierA_iface_shard2.json,artifacts/eval/deep_phys_v4_val205/tierA_iface_shard3.json" \
    --output "artifacts/eval/deep_phys_v4_val205/val205_v4_tierA_safe_interface_region_3seed_20261130.json" \
    > "runs/val205_v4_tierA_iface_merged.log" 2>&1

  echo "[$(date -Is)] STAGE 4B: Val-205 Tier-A (strict safe_only) global" >> runs/v4_master_progress.log
  for s in 0 1 2 3; do
    /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split val --mask-modes global \
      --decode-set primary --seeds 20261190 \
      --atom-policy safe_only \
      --shard-id "$s" --num-shards 4 \
      --output "artifacts/eval/deep_phys_v4_val205/tierA_global_shard${s}.json" \
      > "runs/val205_v4_tierA_global_shard${s}.log" 2>&1 &
  done
  wait
  /root/miniconda3/bin/python scripts/eval_deep_phys_modes.py \
    --split val --atom-policy safe_only \
    --merge-inputs "artifacts/eval/deep_phys_v4_val205/tierA_global_shard0.json,artifacts/eval/deep_phys_v4_val205/tierA_global_shard1.json,artifacts/eval/deep_phys_v4_val205/tierA_global_shard2.json,artifacts/eval/deep_phys_v4_val205/tierA_global_shard3.json" \
    --output "artifacts/eval/deep_phys_v4_val205/val205_v4_tierA_safe_global_20261130.json" \
    > "runs/val205_v4_tierA_global_merged.log" 2>&1

  /root/miniconda3/bin/python - << 'PY'
import json
train_d = json.load(open("artifacts/audit/deep_phys_v4_full249_train_only_20261130.json"))
tb_if = json.load(open("artifacts/eval/deep_phys_v4_val205/val205_v4_tierB_full_interface_region_3seed_20261130.json"))["summary"]
tb_gl = json.load(open("artifacts/eval/deep_phys_v4_val205/val205_v4_tierB_full_global_20261130.json"))["summary"]
ta_if = json.load(open("artifacts/eval/deep_phys_v4_val205/val205_v4_tierA_safe_interface_region_3seed_20261130.json"))["summary"]
ta_gl = json.load(open("artifacts/eval/deep_phys_v4_val205/val205_v4_tierA_safe_global_20261130.json"))["summary"]
assert train_d["test_accessed"] is False
summary_all = {
    "architecture": train_d["architecture"],
    "selected_epochs": train_d["selected_epochs"],
    "test_accessed": False,
    "held40_tierB_task_aware_full": {
        k: {
            "macro_pp": round(v["macro_delta_pp"], 3),
            "ci95": [round(x, 3) for x in v["component_bootstrap_95ci_pp"]],
            "rep_reg": f"{v['repairs']}/{v['regressions']}",
            "iface5A_pp": round(v["iface_5A_macro_delta_pp"], 3),
            "iface5A_rep_reg": f"{v['iface_5A_repairs']}/{v['iface_5A_regressions']}",
        }
        for k, v in sorted(train_d["held_task_aware_full"].items())
    },
    "held40_tierA_safe_only": {
        k: {
            "macro_pp": round(v["macro_delta_pp"], 3),
            "ci95": [round(x, 3) for x in v["component_bootstrap_95ci_pp"]],
            "rep_reg": f"{v['repairs']}/{v['regressions']}",
        }
        for k, v in sorted(train_d["held_safe_only"].items())
    },
    "val205_tierB_known_partner_full_interface_region_3seed": tb_if,
    "val205_tierB_known_partner_full_global": tb_gl,
    "val205_tierA_strict_safe_only_interface_region_3seed": ta_if,
    "val205_tierA_strict_safe_only_global": ta_gl,
}
open("artifacts/eval/deep_phys_v4_val205/FINAL_V4_SUMMARY.json", "w").write(json.dumps(summary_all, indent=2))
PY
fi

echo "[$(date -Is)] ALL_STAGES_COMPLETE (GATE=$GATE)" >> runs/v4_master_progress.log
touch runs/V4_ALL_DONE.flag
