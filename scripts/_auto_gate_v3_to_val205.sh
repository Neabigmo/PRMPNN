#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd /root/autodl-tmp/pri/experiments/PRMPNN

REPORT="artifacts/audit/deep_phys_v3_full249_train_only_20261129.json"
while [ ! -f "$REPORT" ]; do
  sleep 20
done

PASS=$(/root/miniconda3/bin/python -c "
import json
d = json.load(open('$REPORT'))['held_free']
# Require positive macro recovery on ALL 4 interface_region bilateral directions AND positive mean global on both sides
if_keys = [
  'interface_region|protein_only/protein',
  'interface_region|rna_only/rna',
  'interface_region|joint/protein',
  'interface_region|joint/rna',
]
gl_p = (d['global|protein_only/protein']['macro_delta_pp'] + d['global|joint/protein']['macro_delta_pp']) / 2
gl_r = (d['global|rna_only/rna']['macro_delta_pp'] + d['global|joint/rna']['macro_delta_pp']) / 2
ok = all(d[k]['macro_delta_pp'] > 0 for k in if_keys) and gl_p > 0 and gl_r > 0
print('YES' if ok else 'NO')
")

echo "HELD40_GATE_PASS=$PASS" > runs/v3_gate_decision.txt
if [ "$PASS" = "YES" ]; then
  bash scripts/_run_val205_v3.sh > runs/v3_val205_master.log 2>&1
fi
