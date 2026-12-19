"""Run one registered job at a time via the binding queue.

python3.11 binding/round5.py smoke A     # likewise B, C
python3.11 binding/round5.py pilot
python3.11 binding/round5.py next        # Phase 2 only, one pending grid job
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "round5"
STAGES = {4: "1,2,4", 8: "1,2,4,8", 16: "1,2,4,8,16"}
SEEDS = (7, 17, 27)
ARMS = ("A", "B", "C")


def grid():
    for n in STAGES:
        for seed in SEEDS:
            for arm in ARMS:
                yield f"R5_N{n}_s{seed}_{arm}", n, seed, arm


def arguments(run_id, n, seed, arm, steps):
    return ["--run-id", run_id, "--group", "round5", "--steps", str(steps),
            "--seed", str(seed), "--pos", "rope", "--det-embed", "--clip", "1.0",
            "--curriculum", STAGES[n], "--gate", "0.9", "--replay", "0.5",
            "--alphabet", "16" if n == 16 else "8", "--max-length", "128" if n == 16 else "64",
            "--eval-ns", str(n), "--target-n", str(n), "--eval-every", "500",
            "--round5-arm", arm]


def check_disk():
    if min(shutil.disk_usage(p).free for p in (ROOT, "/")) < 3 * 1024**3:
        raise SystemExit("Round 5 aborted: less than 3 GiB free")


@contextmanager
def training_slot():
    # The lock is shared by all checkouts and released even on process exit.
    path = Path(tempfile.gettempdir()) / f"mlx-binding-round5-{os.getuid()}.lock"
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Round 5 already training")
        check_disk()
        yield


def completed(job):
    run_id, n, seed, arm = job
    result = RESULTS / f"{run_id}.json"
    if not result.exists():
        return False
    row = json.loads(result.read_text())
    cfg = row["config"]
    if (row["status"] != "ok" or row["run_id"] != run_id or row["target_n"] != n
            or cfg["seed"] != seed or cfg["round5_arm"] != arm or cfg["steps"] != 12000
            or cfg["batch"] != 32 or cfg["lr"] != 5e-4 or cfg["wd"] != 0.01
            or cfg["bias_correction"] or cfg["warmup"] != 0 or cfg["schedule"] != "const"
            or row["alphabet"] != ("16" if n == 16 else "8") or row["sealed"] is not None
            or row["checkpoint"] != f"binding/checkpoints/{run_id}"
            or cfg["curriculum"] != STAGES[n] or cfg["gate"] != 0.9 or cfg["replay"] != 0.5
            or cfg["clip"] != 1.0 or not cfg["det_embed"] or cfg["det_attn"]
            or [v["step"] for v in row["curve"]] != list(range(500, 12001, 500))
            or not (ROOT / row["checkpoint"] / "weights.safetensors").is_file()
            or not (RESULTS / f"{run_id}.log").is_file()):
        raise SystemExit(f"Incomplete round 5 record: {run_id}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "pilot", "next"])
    parser.add_argument("arm", choices=ARMS, nargs="?")
    args = parser.parse_args()
    if (args.mode == "smoke") != bool(args.arm):
        parser.error("specify an arm for smoke only")
    if args.mode == "next":
        job = next((job for job in grid() if not completed(job)), None)
        if not job:
            print("All grid jobs logged")
            return
        argv = arguments(*job, 12000)
    elif args.mode == "pilot":
        argv = arguments("R5_pilot_N4_s99_C", 4, 99, "C", 3000)
    else:
        argv = arguments(f"R5_smoke_N4_s99_{args.arm}", 4, 99, args.arm, 300)
    check_disk()
    subprocess.run(["binding/queue.sh", "--round5"], cwd=ROOT, input=" ".join(argv) + "\n",
                   text=True, check=True)


if __name__ == "__main__":
    main()
