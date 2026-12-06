#!/bin/zsh
# Round-4 part B driver: B1 (N=24 seeds 17, 27), then the B2 N=32 probe (seed 7, 60k; one 90k retry if it does not
# bind; seeds 17/27 on val only, at the budget that bound seed 7). "Binds" := final val EM at N=32 >= 0.95.
cd "$(dirname "$0")/.."
em() { grep RESULT binding/logs/$1.log 2>/dev/null | sed -E 's/.*"val_em": ([0-9.]+).*/\1/'; }
echo "[$(date +%T)] B1"; binding/queue.sh binding/queues/qR4_B1.txt
echo "[$(date +%T)] B2 60k s7"; binding/queue.sh binding/queues/qR4_B2_60k_s7.txt
e=$(em B2_N32_alph32_60k_s7); echo "[$(date +%T)] B2 60k s7 val@32 = ${e:-none}"
if [[ -n "$e" ]] && (( e >= 0.95 )); then budget=60; else
  echo "[$(date +%T)] B2 60k did not bind: retry 90k"; binding/queue.sh binding/queues/qR4_B2_90k_s7.txt
  e=$(em B2_N32_alph32_90k_s7); echo "[$(date +%T)] B2 90k s7 val@32 = ${e:-none}"
  if [[ -n "$e" ]] && (( e >= 0.95 )); then budget=90; else budget=""; fi
fi
if [[ -n "$budget" ]]; then echo "[$(date +%T)] B2 seeds 17/27 at ${budget}k"; binding/queue.sh binding/queues/qR4_B2_${budget}k_s17_s27.txt
else echo "[$(date +%T)] B2: seed 7 did not bind at 60k or 90k; stop (no further seeds)"; fi
echo "[$(date +%T)] part B done"
