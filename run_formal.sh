#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python=/root/miniconda3/bin/python
cd "$(dirname "${BASH_SOURCE[0]}")"
p="$(dirname "$(readlink -f weights)")"
val="$p/results/benchmark/validation"
out="$p/results/benchmark/formal"
mkdir -p "$out" "$p/results/baselines" "$p/results/experiments"
exec 8>"$out/.run.lock"
flock -n 8
trap 'echo "Phase 4 stopped at line $LINENO (exit $?)" >&2' ERR
w="$p/weights/prmpnn"
ck="$w/prmpnn_final.pt"
oldval="$p/results/benchmark"
"$python" -X utf8 finalize_validation.py "$p" \
    "$oldval/reference_val_global.json" "$oldval/reference_val_interface.json" --seal
"$python" -X utf8 -m evaluation.readout_labels --split test --checkpoint "$ck" > "$out/test_base_readout_labels.log" 2>&1
pending=() outputs=() failed=0
for i in 0 1 2 3; do
    outputs+=("$out/shard_$i.json")
    if [ ! -s "$out/shard_$i.json" ]; then
        "$python" -X utf8 -m evaluation.evaluate_prmpnn --split test --unlock-test-final \
            --checkpoint "$ck" --shard-id "$i" --num-shards 4 \
            --output "$out/shard_$i.json" > "$out/shard_$i.log" 2>&1 &
        pending+=("$!")
    fi
    if [ "${#pending[@]}" -ge "${PRMPNN_TEST_JOBS:-1}" ] || [ "$i" -eq 3 ]; then
        for pid in "${pending[@]}"; do wait "$pid" || failed=1; done
        [ "$failed" -eq 0 ]
        pending=()
    fi
done
if [ ! -s "$out/test.json" ]; then
    "$python" -X utf8 -m training.selector --split test --checkpoint "$ck" --shards "${outputs[@]}" --output "$out/test.json"
fi
external="$p/results/baselines/external.json"
if [ ! -s "$external" ]; then
    if ! "$python" -X utf8 -m evaluation.evaluate_baselines --benchmark "$out/test.json" --output "$external" \
        --references "$p/experiments_archive/legacy_test205_ref"/ext_base_shard*.json > "$out/baseline_alignment.log" 2>&1; then
        "$python" -X utf8 -m evaluation.evaluate_baselines --benchmark "$out/test.json" --output "$external" \
            >> "$out/baseline_alignment.log" 2>&1
    fi
fi
for ex in ablation_study biophysics_anatomy robustness_pareto specificity_decoys alternating_hybrid case_studies; do
    result="$p/results/experiments/$ex.json"
    if [ -s "$result" ]; then continue; fi
    extra=()
    if [ "$ex" = ablation_study ]; then
        extra=(--separate "$w/candidate_orthogonal.pt" --shared "$w/candidate_shared.pt" --iterative "$w/candidate_iterative.pt")
    fi
    "$python" -X utf8 -m "experiments.$ex" --split test --checkpoint "$ck" --output "$result" "${extra[@]}" > "$out/$ex.log" 2>&1
done
"$python" -X utf8 -m evaluation.final_report "$p"
"$python" -X utf8 -m pytest -q -p no:cacheprovider tests/ > "$out/final_tests.log" 2>&1
"$python" -X utf8 prepare_delivery.py "$p" "$PWD" "$p/experiments_archive/final_delivery"
echo 'Main benchmark, four external baselines, six experiments, final tests and delivery package completed.' 

bash "$PWD/promote_workspace.sh"
tar -czf "$p/experiments_archive/prmpnn_final_delivery.tar.gz" -C "$p/experiments_archive/final_delivery" .
echo "Final delivery ready for local synchronization and GitHub publication"
