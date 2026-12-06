#!/bin/zsh
# usage: binding/commit_unit.sh "<message>"   Commit + push finished-run artifacts (logs, results, final checkpoints)
# immediately, so nothing depends on the uncommitted worktree surviving. Scrubs paths, regenerates tables, refuses
# to commit if a personal path/email pattern is staged, and uses the GitHub noreply identity from main's history.
cd "$(dirname "$0")/.."
python3.11 binding/scrub_paths.py >/dev/null
python3.11 binding/make_table.py >/dev/null 2>&1
python3.11 binding/summarize_round4.py >/dev/null 2>&1
python3.11 binding/efficiency_round4.py >/dev/null 2>&1
git add binding/logs binding/results binding/checkpoints 2>/dev/null
# pattern built at runtime (no literal username/home path stored in the repo)
PAT="/Users/|/home/|$(whoami)|$(basename "$HOME")|@gmail|/private/(tmp|var)"
if git diff --cached -U0 | grep -E '^\+' | grep -qiE "$PAT"; then
  echo "[$(date +%T)] commit_unit BLOCKED: personal detail in staged diff"; git reset -q; exit 1; fi
NR=$(git log -1 --format=%ae e17a933)
GIT_AUTHOR_NAME=Sdefendre GIT_AUTHOR_EMAIL="$NR" GIT_COMMITTER_NAME=Sdefendre GIT_COMMITTER_EMAIL="$NR" git commit -q -m "$1" && git push -q origin "HEAD:$(git branch --show-current)" 2>&1 | tail -1
echo "[$(date +%T)] committed: $1"
