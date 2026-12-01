#!/bin/zsh
# Serial run queue: one training job at a time; logs load before each run.
# usage: binding/queue.sh <file with one train_exp.py arg-line per line>
# Disk guard (round 4): before each run, wait (re-checking every 60 s) while free space on the
# volume holding the repo is below MIN_FREE_GB (default 5), so a run never starts on a nearly full shared disk.
cd "$(dirname "$0")/.."
mkdir -p binding/logs
MIN_FREE_GB=${MIN_FREE_GB:-5}
free_gb() { df -k . | awk 'NR==2 {printf "%d", $4/1048576}'; }
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  id=$(echo "$line" | sed -E 's/.*--run-id ([^ ]+).*/\1/')
  while (( $(free_gb) < MIN_FREE_GB )); do
    echo "[$(date +%T)] disk guard: $(free_gb) GB free < ${MIN_FREE_GB} GB; pausing before $id"
    sleep 60
  done
  echo "[$(date +%T)] load: $(uptime | sed 's/.*load averages: //') | free: $(free_gb) GB | start $id"
  eval python3.11 binding/train_exp.py $line > binding/logs/$id.log 2>&1
  grep RESULT binding/logs/$id.log || echo "FAILED $id"
done < "$1"
