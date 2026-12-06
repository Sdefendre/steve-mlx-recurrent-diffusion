#!/bin/zsh
# Round-4 B2 rerun after the worktree loss: same pre-registered probe logic as round4_B2.sh, with *_rerun ids,
# and every finished run committed + pushed immediately via binding/commit_unit.sh.
cd "$(dirname "$0")/.."
em() { grep RESULT binding/logs/$1.log 2>/dev/null | sed -E 's/.*"val_em": ([0-9.]+).*/\1/'; }
binding/queue.sh binding/queues/qR4_B2_60k_s7_rerun.txt
e=$(em B2_N32_alph32_60k_s7_rerun); binding/commit_unit.sh "Round 4 B2 (rerun) N=32 probe seed 7 @60k: final val@32 = ${e:-none}"
if [[ -n "$e" ]] && (( e >= 0.95 )); then budget=60; else
  binding/queue.sh binding/queues/qR4_B2_90k_s7_rerun.txt
  e=$(em B2_N32_alph32_90k_s7_rerun); binding/commit_unit.sh "Round 4 B2 (rerun) N=32 probe seed 7 retry @90k: final val@32 = ${e:-none}"
  if [[ -n "$e" ]] && (( e >= 0.95 )); then budget=90; else budget=""; fi
fi
if [[ -n "$budget" ]]; then
  for s in 17 27; do
    grep "_s${s}_rerun " binding/queues/qR4_B2_${budget}k_s17_s27_rerun.txt > binding/queues/.b2_one.txt
    binding/queue.sh binding/queues/.b2_one.txt
    binding/commit_unit.sh "Round 4 B2 (rerun) N=32 probe seed $s @${budget}k (val only): final val@32 = $(em B2_N32_alph32_${budget}k_s${s}_rerun)"
  done
  rm -f binding/queues/.b2_one.txt
else echo "[$(date +%T)] B2: seed 7 did not bind at 60k or 90k; stop"; fi
echo "[$(date +%T)] B2 rerun done"
