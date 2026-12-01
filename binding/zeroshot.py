"""Zero-shot length generalization of trained checkpoints (no fine-tuning).

  python3.11 binding/zeroshot.py --prefix R1_curric+rope --out binding/results/zeroshot_R1.json

Evaluates every seed's checkpoint on N-pair val (and sealed_test for --sealed-ns) splits from
binding/tasks.py with the batched decoder (identical to prepare.generate_answer). No
model selection depends on these numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fast_eval, prepare, write_json  # noqa: E402
import models  # noqa: E402
import tasks  # noqa: E402

HERE = Path(__file__).resolve().parent


def spec(s):  # "8:6" -> (alphabet "8", N 6)
    a, n = s.split(":")
    return a, int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    ap.add_argument("--val", nargs="+", default=["8:3", "8:4", "8:5", "8:6", "8:7", "8:8", "16:4", "16:8", "16:16"])
    ap.add_argument("--sealed", nargs="+", default=["8:6", "8:8", "16:16"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {"prefix": args.prefix, "note": "zero-shot unless the checkpoint was trained at that N; EM via 2-step masked-diffusion decode", "results": []}
    for seed in args.seeds:
        m = models.load(HERE / "checkpoints" / f"{args.prefix}_s{seed}")
        for kind, specs in (("val", args.val), ("sealed_test", args.sealed)):
            for a, n in map(spec, specs):
                rows = list(tasks.split(kind, n, a))
                fe = fast_eval(m, rows)
                k = int(round(fe["em"] * len(rows)))
                r = {"seed": seed, "split": kind, "alphabet": a, "n_pairs": n, "n": len(rows),
                     "em": round(fe["em"], 4), "ci95": prepare._wilson_ci(k, len(rows)),
                     "in_prompt": round(fe["in_prompt"], 4), "value_nll": round(fe["value_nll"], 4),
                     **{f"baseline_{b}": round(v, 4) for b, v in tasks.baselines(n, a).items()}}
                out["results"].append(r)
                print(json.dumps(r), flush=True)
    write_json(args.out, out)


if __name__ == "__main__":
    main()
