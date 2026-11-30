#!/bin/zsh
# Serial run queue: one training job at a time; logs load before each run.
# usage: binding/queue.sh <file with one train_exp.py arg-line per line>
cd "$(dirname "$0")/.."
mkdir -p binding/logs
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  id=$(echo "$line" | sed -E 's/.*--run-id ([^ ]+).*/\1/')
  echo "[$(date +%T)] load: $(uptime | sed 's/.*load averages: //') | start $id"
  eval python3.11 binding/train_exp.py $line > binding/logs/$id.log 2>&1
  grep RESULT binding/logs/$id.log || echo "FAILED $id"
done < "$1"
