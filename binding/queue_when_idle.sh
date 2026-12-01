#!/bin/zsh
# usage: binding/queue_when_idle.sh <max-1min-load> <queue-file>
# Waits until the 1-minute load average is below the threshold (e.g. after a reboot), then runs the queue.
cd "$(dirname "$0")/.."
while true; do
  l=$(sysctl -n vm.loadavg | awk '{print $2}')
  if (( l < $1 )); then break; fi
  sleep 30
done
echo "[$(date +%T)] load $l < $1; starting $2"
binding/queue.sh "$2"
