"""Sealed-test evaluation for FINAL scale-up configs (run once, after val selection).

  python3.11 binding/eval_sealed_scale.py --group N8_gated_40k:8:8 --group N16_warm:16:16 [--also 8:4,8:6]

--group PREFIX:N:ALPHABET   headline (target) N for that config
--also  extra "alphabet:N" sealed cells evaluated for every group (cross-length behaviour)
Writes binding/results/<--out> (default sealed_scale.json).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fast_eval, prepare, write_json  # noqa: E402
import models  # noqa: E402
import tasks  # noqa: E402

HERE = Path(__file__).resolve().parent


def cell(m, n, a):
    rows = list(tasks.split("sealed_test", n, a))
    fe = fast_eval(m, rows)
    k = int(round(fe["em"] * len(rows)))
    return {"em": round(fe["em"], 4), "correct": k, "n": len(rows), "ci95": prepare._wilson_ci(k, len(rows)),
            "p_vs_in_prompt": prepare._binom_p_ge(k, len(rows), 1.0 / n),
            "in_prompt": round(fe["in_prompt"], 4), "value_nll": round(fe["value_nll"], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    ap.add_argument("--also", default="")
    ap.add_argument("--out", default="sealed_scale.json")
    ap.add_argument("--ckpts", default="", help="comma list of checkpoint dir names in --seeds order (overrides PREFIX_s<seed>, e.g. for *_rerun)")
    args = ap.parse_args()
    extra = [(a, int(n)) for a, n in (x.split(":") for x in args.also.split(",") if x)]
    out = {"split": "sealed_test", "decoder": "binding fast_eval (== prepare.generate_answer)", "groups": []}
    for g in args.group:
        prefix, n, a = g.split(":")
        n = int(n)
        per_seed, cross = [], []
        for s in args.seeds:
            names = [c for c in args.ckpts.split(",") if c]
            ck = HERE / "checkpoints" / (names[args.seeds.index(s)] if names else f"{prefix}_s{s}")
            m = models.load(ck)
            nparams = sum(v.size for _, v in tree_flatten(m.parameters()))
            c = cell(m, n, a)
            per_seed.append({"seed": s, "checkpoint": ck.name, "num_params": nparams, **c})
            for ea, en in extra:
                cross.append({"seed": s, "alphabet": ea, "n_pairs": en, **cell(m, en, ea)})
            print(prefix, s, json.dumps(per_seed[-1]), flush=True)
        ems = [p["em"] for p in per_seed]
        mean, sd = statistics.mean(ems), statistics.stdev(ems)
        tc, tn = sum(p["correct"] for p in per_seed), sum(p["n"] for p in per_seed)
        out["groups"].append({"prefix": prefix, "n_pairs": n, "alphabet": a,
                              **{f"baseline_{k}": v for k, v in tasks.baselines(n, a).items()},
                              "per_seed": per_seed, "em_mean": round(mean, 4), "em_sd": round(sd, 4),
                              "em_mean_ci95_t_over_seeds": [round(mean - 4.303 * sd / math.sqrt(3), 4), round(mean + 4.303 * sd / math.sqrt(3), 4)],
                              "pooled_correct": tc, "pooled_n": tn, "pooled_ci95": prepare._wilson_ci(tc, tn),
                              "cross_length": cross})
        print(prefix, "mean", round(mean, 4), "sd", round(sd, 4), "pooled", prepare._wilson_ci(tc, tn), flush=True)
    write_json(HERE / "results" / args.out, out)


if __name__ == "__main__":
    main()
