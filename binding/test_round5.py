"""Runner guards and an isolated 200-step comparison against pinned round 4.

Run 'python3.11 binding/test_round5.py -v' for live GPU parity. Add --record
once to keep both logs and JSON records, never the temporary checkpoints.
"""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx

import round5

BASE = "fed05ac7c21eaa221b8d4d68518a1d1fbdf0dcb2"
FILES = ("data.py", "autoresearch/train.py", "autoresearch/prepare.py", "binding/tasks.py",
         "binding/models.py", "binding/common.py", "binding/train_exp.py")
RECORD = False


class RunnerTests(unittest.TestCase):
    def test_grid_order_and_recipe(self):
        jobs = list(round5.grid())
        self.assertEqual([j[1:] for j in jobs], [(n, seed, arm) for n in (4, 8, 16)
                         for seed in (7, 17, 27) for arm in "ABC"])
        for job in jobs:
            args = round5.arguments(*job, 12000)
            self.assertEqual(args[args.index("--alphabet") + 1], "16" if job[1] == 16 else "8")
            self.assertIn("--det-embed", args)
            self.assertNotIn("--eval-sealed-test", args)
            self.assertEqual(args[args.index("--clip") + 1], "1.0")

    def test_sealed_gate_before_any_data_access(self):
        import eval_sealed
        with patch("round5.completed", side_effect=[True] * 26 + [False]), \
                patch("tasks.split") as split, patch("models.load") as load:
            with self.assertRaisesRegex(SystemExit, "all 27"):
                eval_sealed.score_round5()
            split.assert_not_called()
            load.assert_not_called()

    def test_disk_and_training_lock(self):
        with tempfile.TemporaryDirectory() as tmp, patch("round5.tempfile.gettempdir", return_value=tmp), \
                patch("round5.shutil.disk_usage") as disk:
            disk.return_value.free = 3 * 1024**3 - 1
            with self.assertRaises(SystemExit):
                round5.check_disk()
            disk.return_value.free += 1
            with round5.training_slot(), self.assertRaises(SystemExit):
                with round5.training_slot():
                    self.fail("concurrent training allowed")


def parity_run(root, original):
    run_id = "R5_parity_" + ("round4" if original else "A")
    files = FILES if original else (*FILES, "binding/round5.py")
    for rel in files:
        output = root / rel
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_bytes(subprocess.check_output(["git", "show", f"{BASE}:{rel}"], cwd=round5.ROOT)
                           if original else (round5.ROOT / rel).read_bytes())
    args = round5.arguments(run_id, 4, 99, "A", 200)
    if original:
        args = args[:-2]  # round 4 predates --round5-arm
    # The new trainer acquires its own slot. Protect the unchanged trainer from outside.
    with round5.training_slot() if original else nullcontext():
        proc = subprocess.run([sys.executable, "binding/train_exp.py", *args], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if proc.returncode:
        raise RuntimeError(proc.stdout)
    path = root / ("binding/results/runs.jsonl" if original else f"results/round5/{run_id}.json")
    result = json.loads(path.read_text())
    if RECORD:
        round5.RESULTS.mkdir(parents=True, exist_ok=True)
        with (round5.RESULTS / f"{run_id}.log").open("x") as log:
            log.write(proc.stdout)
        with (round5.RESULTS / f"{run_id}.json").open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    return result


class ParityTests(unittest.TestCase):
    def test_round4_weights_on_metal(self):
        self.assertTrue(mx.metal.is_available())
        self.assertEqual(mx.default_device(), mx.gpu)
        with tempfile.TemporaryDirectory() as tmp:
            old = parity_run(Path(tmp) / "old", True)
            new = parity_run(Path(tmp) / "new", False)
        for key in ("num_params", "batch_sha256", "loss_head", "param_sha256", "val_em"):
            self.assertEqual(old[key], new[key], key)
        print("200-step GPU parameter SHA-256:", new["param_sha256"])


if __name__ == "__main__":
    if "--record" in sys.argv:
        sys.argv.remove("--record")
        RECORD = True
    unittest.main()
