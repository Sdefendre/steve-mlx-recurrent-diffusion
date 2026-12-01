#!/bin/zsh
# usage: binding/run_arm.sh <queue-file> [escape-threshold=0.90]
# Runs an arm's runs serially (via queue.sh, one line at a time) and stops the arm early as soon as one run
# fails to escape (final val EM < threshold), because 9/9 is then impossible (pre-registered rule, round 4).
cd "$(dirname "$0")/.."
thr=${2:-0.90}
tmp=$(mktemp -d binding/queues/.arm.XXXX)
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  print -r -- "$line" > $tmp/one.txt
  binding/queue.sh $tmp/one.txt
  id=$(echo "$line" | sed -E 's/.*--run-id ([^ ]+).*/\1/')
  em=$(grep RESULT binding/logs/$id.log | sed -E 's/.*"val_em": ([0-9.]+).*/\1/')
  if [[ -z "$em" ]] || (( em < thr )); then
    echo "[$(date +%T)] ARM STOPPED EARLY after $id (val_em=${em:-none} < $thr): 9/9 no longer reachable"
    break
  fi
done < "$1"
rm -rf $tmp
