#!/bin/zsh
# Round-4 part A driver (pre-registered order): A1, A2, [A2b if A2 escaped >= 4 runs before its first failure and is not 9/9], A3, A4.
cd "$(dirname "$0")/.."
esc() { local n=0; for id in $(sed -E 's/.*--run-id ([^ ]+).*/\1/' "$1" | grep -v '^#'); do
  em=$(grep RESULT binding/logs/$id.log 2>/dev/null | sed -E 's/.*"val_em": ([0-9.]+).*/\1/'); [[ -n "$em" ]] && (( em >= 0.90 )) && n=$((n+1)); done; echo $n; }
echo "[$(date +%T)] A1"; binding/run_arm.sh binding/queues/qR4_A1.txt
echo "[$(date +%T)] A2"; binding/run_arm.sh binding/queues/qR4_A2.txt
k=$(esc binding/queues/qR4_A2.txt); echo "[$(date +%T)] A2 escapes: $k"
if (( k >= 4 && k < 9 )); then echo "[$(date +%T)] A2b (A2 helped: $k escapes before first failure)"; binding/run_arm.sh binding/queues/qR4_A2b.txt; else echo "[$(date +%T)] A2b skipped (k=$k)"; fi
echo "[$(date +%T)] A3"; binding/run_arm.sh binding/queues/qR4_A3.txt
echo "[$(date +%T)] A4"; binding/queue.sh binding/queues/qR4_A4.txt
echo "[$(date +%T)] part A done"
