#!/bin/zsh
# Serial run queue: one training job at a time; logs load before each run.
# usage: binding/queue.sh <file with one train_exp.py arg-line per line>
# Disk guard (round 4): before each run, wait (re-checking every 60 s) while free space on the
# volume holding the repo is below MIN_FREE_GB (default 5), so a run never starts on a nearly full shared disk.
cd "$(dirname "$0")/.."
queue=$1
log_dir=binding/logs
if [[ $queue == --round5 ]]; then
  queue=/dev/stdin
  log_dir=results/round5
fi
mkdir -p "$log_dir"
MIN_FREE_GB=${MIN_FREE_GB:-5}
free_gb() { df -k . | awk 'NR==2 {printf "%d", $4/1048576}'; }
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  id=$(echo "$line" | sed -E 's/.*--run-id ([^ ]+).*/\1/')
  if [[ $1 == --round5 ]]; then
    # Generated arguments contain no spaces. Never evaluate shell code or overwrite a run.
    (( $(free_gb) >= 3 )) || { echo "Round 5 aborted: less than 3 GiB free"; exit 1; }
    [[ $id =~ '^R5_[[:alnum:]_]+$' ]] || exit 1
    echo "[$(date +%T)] load: $(uptime | sed 's/.*load averages: //') | free: $(free_gb) GB | start $id"
    (setopt NO_CLOBBER; python3.11 binding/train_exp.py ${=line} > "$log_dir/$id.log" 2>&1) || exit 1
    grep RESULT "$log_dir/$id.log" || exit 1
    continue
  fi
  while (( $(free_gb) < MIN_FREE_GB )); do
    echo "[$(date +%T)] disk guard: $(free_gb) GB free < ${MIN_FREE_GB} GB; pausing before $id"
    sleep 60
  done
  echo "[$(date +%T)] load: $(uptime | sed 's/.*load averages: //') | free: $(free_gb) GB | start $id"
  eval python3.11 binding/train_exp.py $line > binding/logs/$id.log 2>&1
  grep RESULT binding/logs/$id.log || echo "FAILED $id"
done < "$queue"
