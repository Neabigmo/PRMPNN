#!/usr/bin/env bash
# PRMPNN final-pipeline watchdog: shutdown host on completion, crash, or 30h hard cap.
# Before powering off, bundles all key artifacts into artifacts/final_results_bundle.tar.gz
# and records the shutdown reason in runs/FINAL_SHUTDOWN_REASON.txt.
set -uo pipefail
cd /root/autodl-tmp/pri/experiments/PRMPNN

DEADLINE=$(( $(date +%s) + 30*3600 ))
echo "[$(date -Is)] WATCHDOG START" >> runs/final_watchdog.log

bundle_and_shutdown() {
  local why="$1"
  echo "[$(date -Is)] WATCHDOG TRIGGER: $why" >> runs/final_watchdog.log
  echo "$why" > runs/FINAL_SHUTDOWN_REASON.txt
  tar -czf artifacts/final_results_bundle.tar.gz \
    artifacts/eval/final_test \
    artifacts/eval/deep_phys_v42_val205 \
    artifacts/audit/deep_phys_v42_full249_train_only_20261202.json \
    artifacts/audit/deep_phys_v42_full249_train_only_20261202.pt \
    runs/final_master_progress.log runs/final_gate_decision.txt \
    runs/deep_phys_v42_train_20261202.log runs/final_champion_select.log \
    runs/final_watchdog.log runs/FINAL_SHUTDOWN_REASON.txt \
    docs/FINAL_TEST_PREREGISTER_20261202.md 2>/dev/null || true
  sync
  sleep 30
  shutdown -h now
  sleep 120
  poweroff -f
}

while true; do
  if [ -f runs/FINAL_ALL_DONE.flag ]; then
    bundle_and_shutdown "COMPLETED: FINAL_ALL_DONE.flag present"
  fi
  if ! pgrep -f "_run_final_master.sh" >/dev/null 2>&1; then
    bundle_and_shutdown "CRASHED_OR_EXITED: master process gone without DONE flag"
  fi
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    bundle_and_shutdown "TIMEOUT: 30h hard cap reached"
  fi
  sleep 120
done
