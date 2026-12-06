#!/bin/zsh
# usage: binding/run_after.sh <pid-to-wait-for> <script> [args...]   (PID-based chaining; never pgrep patterns)
cd "$(dirname "$0")/.."
pid=$1; shift
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] pid $pid gone; running $*"
"$@"
