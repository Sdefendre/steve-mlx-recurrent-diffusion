#!/bin/zsh
# usage: binding/queue_after.sh <pid-to-wait-for> <queue-file>
# Waits for a specific PID (not a name pattern: pattern waits can match their own shell) and then
# runs the serial queue. Launch detached so it is not tied to a tool's background-task time limit.
cd "$(dirname "$0")/.."
while kill -0 "$1" 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] pid $1 gone; starting $2"
binding/queue.sh "$2"
