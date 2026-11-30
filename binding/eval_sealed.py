"""Score FINAL chosen configs (and the baseline on the same seeds) on sealed_test.

Run once, after selection on val is frozen. Uses the frozen official harness
(prepare.evaluate_candidate). Writes binding/results/sealed_test.json.

  python3.11 binding/eval_sealed.py --group final=C1_curric3stage+rope --group baseline20k=A1_long20k --seeds 7 17 27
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
from common import prepare, write_json  # noqa: E402
import models  # noqa: E402

HERE = Path(__file__).resolve().parent
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="label=run_prefix (checkpoint binding/checkpoints/<prefix>_s<seed>)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    args = ap.parse_args()
    splits = prepare.build_splits()
    out = {"split": "sealed_test", "n": len(splits["sealed_test"]), "prepare_sha256": prepare.harness_sha256(), "groups": {}}
    for g in args.group:
        label, prefix = g.split("=")
        per_seed = []
        for s in args.seeds:
            ck = HERE / "checkpoints" / f"{prefix}_s{s}"
            m = models.load(ck)
            nparams = sum(v.size for _, v in tree_flatten(m.parameters()))
            r = prepare.evaluate_candidate(m, splits["sealed_test"], "sealed_test", eval_depths=False)
            f = r["fixed"]
            per_seed.append({
                "seed": s, "checkpoint": str(ck.relative_to(HERE.parent)), "num_params": nparams,
                "em": f["exact_match"], "correct": f["correct"], "n": f["n"], "wilson_ci_95": f["wilson_ci_95"],
                "p_vs_25pct": f["exact_binomial_p_vs_25pct"], "in_prompt": f["in_prompt_value_rate"],
                "value_nll": r["val_value_nll"], "eos_acc": r["val_eos_acc"],
                "adaptive_em": r["adaptive_t0.8"]["exact_match"], "adaptive_mean_loops": r["adaptive_t0.8"]["mean_loops"],
            })
            print(label, json.dumps(per_seed[-1]), flush=True)
        ems = [p["em"] for p in per_seed]
        k = len(ems)
        mean = statistics.mean(ems)
        sd = statistics.stdev(ems) if k > 1 else 0.0
        half = T95.get(k, 1.96) * sd / math.sqrt(k) if k > 1 else 0.0
        tot_c = sum(p["correct"] for p in per_seed)
        tot_n = sum(p["n"] for p in per_seed)
        out["groups"][label] = {
            "run_prefix": prefix, "seeds": args.seeds, "per_seed": per_seed,
            "em_mean": round(mean, 4), "em_sd": round(sd, 4),
            "em_mean_ci95_t_over_seeds": [round(mean - half, 4), round(mean + half, 4)],
            "pooled_correct": tot_c, "pooled_n": tot_n, "pooled_wilson_ci_95": prepare._wilson_ci(tot_c, tot_n),
            "value_nll_mean": round(statistics.mean(p["value_nll"] for p in per_seed), 4),
        }
        print(label, json.dumps({k2: v for k2, v in out["groups"][label].items() if k2 != "per_seed"}), flush=True)
    write_json(HERE / "results" / "sealed_test.json", out)


if __name__ == "__main__":
    main()
