#!/usr/bin/env bash
# PRMPNN FINAL FREEZE PIPELINE (pre-registered in docs/FINAL_TEST_PREREGISTER_20261202.md)
# train v4.2 -> Held-40 gate -> [gate pass: Val-205 v4.2 + champion select | gate fail: v41 by default]
# -> ONE Test-205 pass with champion -> comprehensive report
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

rm -f runs/FINAL_ALL_DONE.flag runs/final_gate_decision.txt
mkdir -p runs artifacts/audit artifacts/eval/deep_phys_v42_val205 artifacts/eval/final_test

PY=/root/miniconda3/bin/python
V42_CKPT="artifacts/audit/deep_phys_v42_full249_train_only_20261202.pt"
V42_JSON="artifacts/audit/deep_phys_v42_full249_train_only_20261202.json"

run_eval_group () {
  # $1=split $2=tag $3=datestr $4=ckpt $5=tier(B/A) $6=outdir $7=extra_flags
  local SPLIT="$1" TAG="$2" DATE="$3" CKPT="$4" TIER="$5" OUTDIR="$6" EXTRA="${7:-}"
  local POL POLTAG
  if [ "$TIER" = "tierB" ]; then POL="task_aware_full"; POLTAG="full"; else POL="safe_only"; POLTAG="safe"; fi
  local IFACE_OUT GLOBAL_OUT
  if [ "$SPLIT" = "val" ]; then
    IFACE_OUT="${OUTDIR}/val205_${TAG}_${TIER}_${POLTAG}_interface_region_3seed_${DATE}.json"
    GLOBAL_OUT="${OUTDIR}/val205_${TAG}_${TIER}_${POLTAG}_global_${DATE}.json"
  else
    IFACE_OUT="${OUTDIR}/test205_${TAG}_${TIER}_${POLTAG}_interface_region_3seed.json"
    GLOBAL_OUT="${OUTDIR}/test205_${TAG}_${TIER}_${POLTAG}_global.json"
  fi
  for s in 0 1 2 3; do
    $PY scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split "$SPLIT" --mask-modes interface_region \
      --decode-set extended --seeds 20261190,20261191,20261192 \
      --atom-policy "$POL" $EXTRA \
      --shard-id "$s" --num-shards 4 \
      --output "${OUTDIR}/${TIER}_${SPLIT}_iface_shard${s}.json" \
      > "runs/${TAG}_${TIER}_${SPLIT}_iface_shard${s}.log" 2>&1 &
  done
  wait
  $PY scripts/eval_deep_phys_modes.py \
    --split "$SPLIT" --atom-policy "$POL" $EXTRA \
    --merge-inputs "${OUTDIR}/${TIER}_${SPLIT}_iface_shard0.json,${OUTDIR}/${TIER}_${SPLIT}_iface_shard1.json,${OUTDIR}/${TIER}_${SPLIT}_iface_shard2.json,${OUTDIR}/${TIER}_${SPLIT}_iface_shard3.json" \
    --output "$IFACE_OUT" \
    > "runs/${TAG}_${TIER}_${SPLIT}_iface_merged.log" 2>&1
  for s in 0 1 2 3; do
    $PY scripts/eval_deep_phys_modes.py \
      --checkpoint "$CKPT" --split "$SPLIT" --mask-modes global \
      --decode-set primary --seeds 20261190 \
      --atom-policy "$POL" $EXTRA \
      --shard-id "$s" --num-shards 4 \
      --output "${OUTDIR}/${TIER}_${SPLIT}_global_shard${s}.json" \
      > "runs/${TAG}_${TIER}_${SPLIT}_global_shard${s}.log" 2>&1 &
  done
  wait
  $PY scripts/eval_deep_phys_modes.py \
    --split "$SPLIT" --atom-policy "$POL" $EXTRA \
    --merge-inputs "${OUTDIR}/${TIER}_${SPLIT}_global_shard0.json,${OUTDIR}/${TIER}_${SPLIT}_global_shard1.json,${OUTDIR}/${TIER}_${SPLIT}_global_shard2.json,${OUTDIR}/${TIER}_${SPLIT}_global_shard3.json" \
    --output "$GLOBAL_OUT" \
    > "runs/${TAG}_${TIER}_${SPLIT}_global_merged.log" 2>&1
}

echo "[$(date -Is)] STAGE 1: Train DeepPhys v4.2 RNA (rank-causal WC + soft safe gate)" > runs/final_master_progress.log
$PY scripts/train_deep_phys_v42.py \
  --epochs-rna 18 \
  --output "$V42_JSON" \
  > runs/deep_phys_v42_train_20261202.log 2>&1

GATE=$($PY - << 'PYEOF'
import json
d = json.load(open("artifacts/audit/deep_phys_v42_full249_train_only_20261202.json"))
hf, hs = d["held_task_aware_full"], d["held_safe_only"]
r_keys = ["global|rna_only/rna", "global|joint/rna", "interface_region|rna_only/rna", "interface_region|joint/rna"]
f_mean = sum(hf[k]["macro_delta_pp"] for k in r_keys) / 4.0
s_mean = sum(hs[k]["macro_delta_pp"] for k in r_keys) / 4.0
f_rep = sum(hf[k]["repairs"] for k in r_keys)
f_reg = sum(hf[k]["regressions"] for k in r_keys)
s_rep = sum(hs[k]["repairs"] for k in r_keys)
s_reg = sum(hs[k]["regressions"] for k in r_keys)
ok = (f_mean > 0.0) and (s_mean > 0.0) and (f_rep > f_reg) and (s_rep > s_reg) and (d["selected_epochs"]["rna"] > 0)
print("YES" if ok else "NO")
PYEOF
)
echo "V42_HELD40_GATE=$GATE" > runs/final_gate_decision.txt
echo "[$(date -Is)] STAGE 2: Held-40 Dual-Tier Gate = $GATE" >> runs/final_master_progress.log

if [ "$GATE" = "YES" ]; then
  echo "[$(date -Is)] STAGE 3A: Val-205 v4.2 Tier-B" >> runs/final_master_progress.log
  run_eval_group val v42 20261202 "$V42_CKPT" tierB artifacts/eval/deep_phys_v42_val205
  echo "[$(date -Is)] STAGE 3B: Val-205 v4.2 Tier-A" >> runs/final_master_progress.log
  run_eval_group val v42 20261202 "$V42_CKPT" tierA artifacts/eval/deep_phys_v42_val205

  echo "[$(date -Is)] STAGE 4: Pre-registered champion selection (Val only)" >> runs/final_master_progress.log
  $PY scripts/select_champion.py \
    --output artifacts/eval/final_test/champion_decision.json \
    > runs/final_champion_select.log 2>&1
else
  echo "[$(date -Is)] GATE FAILED -- pre-registered contingency: v4.2 disqualified, v4.1 champion by default; proceeding directly to ONE-SHOT Test with v4.1." >> runs/final_master_progress.log
  $PY - << 'PYEOF'
import json, hashlib
from pathlib import Path
ck = "artifacts/audit/deep_phys_v41_full249_train_only_20261201.pt"
h = hashlib.sha256()
with open(ck, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
decision = {
    "preregistered_rule": "docs/FINAL_TEST_PREREGISTER_20261202.md section 2 contingency",
    "catastrophe_threshold_pp": -0.75,
    "v41_panel": {}, "v42_panel": {},
    "v41_panel_score": 0.0, "v42_panel_score": -999.0,
    "v41_catastrophic_entries": [],
    "v42_catastrophic_entries": ["DISQUALIFIED: failed train-split Held-40 dual-tier gate"],
    "winner": "v41",
    "reason": "v4.2 failed Held-40 gate -> pre-registered contingency: v4.1 champion by default",
    "champion_checkpoint": ck,
    "champion_checkpoint_sha256": h.hexdigest(),
    "test_accessed": False,
}
Path("artifacts/eval/final_test").mkdir(parents=True, exist_ok=True)
open("artifacts/eval/final_test/champion_decision.json", "w").write(json.dumps(decision, indent=2))
PYEOF
fi

CHAMPION_CKPT=$($PY -c "import json; print(json.load(open('artifacts/eval/final_test/champion_decision.json'))['champion_checkpoint'])")
echo "[$(date -Is)] STAGE 5: ONE-SHOT Test-205 with champion $CHAMPION_CKPT -- Tier-B" >> runs/final_master_progress.log
run_eval_group test final x "$CHAMPION_CKPT" tierB artifacts/eval/final_test "--unlock-test-final"
echo "[$(date -Is)] STAGE 6: ONE-SHOT Test-205 Tier-A" >> runs/final_master_progress.log
run_eval_group test final x "$CHAMPION_CKPT" tierA artifacts/eval/final_test "--unlock-test-final"

echo "[$(date -Is)] STAGE 7: Comprehensive final report" >> runs/final_master_progress.log
$PY scripts/build_final_report.py \
  --test-dir artifacts/eval/final_test \
  --champion-json artifacts/eval/final_test/champion_decision.json \
  --tag final \
  --output-md artifacts/eval/final_test/FINAL_TEST_REPORT.md \
  --output-json artifacts/eval/final_test/FINAL_TEST_REPORT.json \
  > runs/final_report_build.log 2>&1

echo "[$(date -Is)] ALL_STAGES_COMPLETE (GATE=$GATE)" >> runs/final_master_progress.log
touch runs/FINAL_ALL_DONE.flag
