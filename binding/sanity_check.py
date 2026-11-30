"""Sanity-check the task, baselines and the training-target pipeline.

Checks (train + val only; sealed_test is only counted, never scored):
  * prompt format / fixed length / distinct keys & values / answer correctness
  * query-position and answer-digit uniformity
  * empirical EM of query-independent strategies (upper-bounded by 25%)
  * make_batch target alignment: labels at [value, EOS] positions, MASK inputs,
    loss mask only on masked answer positions, value supervised ~X% of rows
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EOS, MASK, PAD, SEP, encode, parse, prepare, write_json  # noqa: E402
import train as baseline_train  # noqa: E402


def main():
    s = prepare.build_splits()
    out = {"split_meta": s["meta"]}
    for name in ["train", "val"]:
        rows = s[name]
        lengths = collections.Counter(len(r["prompt"]) for r in rows)
        qpos = collections.Counter()
        ans = collections.Counter()
        bad = 0
        for r in rows:
            keys, vals, qk = parse(r["prompt"])
            ok = (
                len(keys) == 4 and len(set(keys)) == 4 and len(set(vals)) == 4
                and qk in keys and vals[keys.index(qk)] == r["answer"]
                and set(keys) <= set("abcdefgh") and set(vals) <= set("12345678")
            )
            bad += int(not ok)
            qpos[keys.index(qk)] += 1
            ans[r["answer"]] += 1
        # query-independent strategies
        strat = {f"always_pair_{i}": sum(parse(r["prompt"])[1][i] == r["answer"] for r in rows) / len(rows) for i in range(4)}
        strat["max_digit_in_prompt"] = sum(max(parse(r["prompt"])[1]) == r["answer"] for r in rows) / len(rows)
        strat["min_digit_in_prompt"] = sum(min(parse(r["prompt"])[1]) == r["answer"] for r in rows) / len(rows)
        rng = random.Random(0)
        strat["uniform_in_prompt"] = sum(rng.choice(parse(r["prompt"])[1]) == r["answer"] for r in rows) / len(rows)
        strat["oracle_binding"] = sum(parse(r["prompt"])[1][parse(r["prompt"])[0].index(parse(r["prompt"])[2])] == r["answer"] for r in rows) / len(rows)
        out[name] = {
            "n": len(rows),
            "prompt_length_hist": dict(lengths),
            "malformed_rows": bad,
            "query_pair_index_hist": dict(sorted(qpos.items())),
            "answer_digit_hist": dict(sorted(ans.items())),
            "query_independent_strategy_em": {k: round(v, 4) for k, v in strat.items()},
        }

    # make_batch alignment
    cfg = baseline_train.Config()
    rng = random.Random(0)
    rows = s["train"][:4000]
    ids, labels, mask = baseline_train.make_batch(rows, cfg, rng)
    ids, labels, mask = ids.tolist(), labels.tolist(), mask.tolist()
    value_supervised = eos_supervised = misaligned = leak = 0
    for r, i, l, m in zip(rows, ids, labels, mask):
        P = len(encode(r["prompt"])) + 1
        misaligned += int(i[P - 1] != SEP or l[P] != ord(r["answer"]) or l[P + 1] != EOS)
        misaligned += int(any(m[:P]) or any(m[P + 2 :]))
        value_supervised += int(m[P] == 1)
        eos_supervised += int(m[P + 1] == 1)
        # a supervised position must be hidden in the input
        leak += int((m[P] == 1 and i[P] != MASK) or (m[P + 1] == 1 and i[P + 1] != MASK))
    out["make_batch"] = {
        "rows": len(rows),
        "misaligned": misaligned,
        "supervised_but_visible (label leak)": leak,
        "frac_rows_value_supervised": round(value_supervised / len(rows), 4),
        "frac_rows_eos_supervised": round(eos_supervised / len(rows), 4),
    }
    write_json(Path(__file__).parent / "diag" / "sanity_check.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
