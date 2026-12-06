#!/bin/zsh
# After B1 (seeds 17, 27) finishes: pre-registered A4 3000-step confirmation, post-hoc A5, then the B2 driver.
cd "$(dirname "$0")/.."
binding/queue.sh binding/queues/qR4_A4confirm_A5.txt
binding/round4_B2.sh
