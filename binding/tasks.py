"""N-pair associative recall: generator, alphabet rule, and held-out splits.

Format is unchanged from data.synthetic:  "k1=v1 k2=v2 ... kN=vN; q=?" -> value of q.
Keys are distinct, values are distinct, the query is one of the N keys.

Alphabet rule (explicit):
  * alphabet "8"  : keys from 'abcdefgh', values from '12345678'  (the original task;
                    supports N <= 8). Global chance = 1/8.
  * alphabet "16" : keys from 'abcdefghijklmnop', values from '0123456789ABCDEF'
                    (supports N <= 16). Global chance = 1/16. Needed for N = 16.
  In-prompt baseline for N pairs = 1/N (guess one of the N in-prompt values); it is the
  tight bound for any query-independent strategy because the queried slot is uniform.
  Prompt length is 4N + 4 bytes (no longer a fixed 20).

Held-out splits for N != 4 (and for N = 4 under alphabet 16) are generated here with
fixed seeds; for N = 4 / alphabet 8 the frozen autoresearch/prepare.py splits are used.
Training rows are generated on the fly and rejected if they appear in ANY eval split
(see forbidden_prompts()).
"""
from __future__ import annotations

import random
from functools import lru_cache

ALPHABETS = {
    "8": ("abcdefgh", "12345678"),
    "16": ("abcdefghijklmnop", "0123456789ABCDEF"),
    "26": ("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),  # round 3: N=24 pilot only
    # round 4: N=32 probe. Single ASCII bytes only; avoids the format characters ' ', '=', ';', '?'.
    "32": ("abcdefghijklmnopqrstuvwxyz!#$%&*", "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"),
}
SPLIT_SIZE = 1000
# every (N) that has val/sealed splits; training never emits these prompts
# Round 2 used (3,4,5,6,7,8,16) for alphabets 8 and 16. Round 3 adds alphabet-16 N=2 and N=12
# (one-model-for-all-lengths grid) and alphabet-26 splits for the N=24 pilot. Alphabet 8 is unchanged,
# so the 4-pair recipes draw exactly the same training stream as in rounds 1-2.
EVAL_NS = {"8": (3, 4, 5, 6, 7, 8), "16": (2, 3, 4, 5, 6, 7, 8, 12, 16), "26": (2, 4, 8, 16, 24),
           "32": (2, 4, 8, 16, 24, 32)}


def make_row(rng: random.Random, n_pairs: int, alphabet: str = "8") -> dict:
    keys, vals = ALPHABETS[alphabet]
    if n_pairs > len(keys):
        raise ValueError(f"alphabet {alphabet} supports at most {len(keys)} pairs")
    letters = rng.sample(list(keys), n_pairs)
    values = rng.sample(list(vals), n_pairs)
    key = rng.choice(letters)
    facts = " ".join(k + "=" + v for k, v in zip(letters, values))
    return {"prompt": facts + "; " + key + "=?", "answer": values[letters.index(key)]}


def baselines(n_pairs: int, alphabet: str = "8") -> dict:
    return {"in_prompt": 1.0 / n_pairs, "global_chance": 1.0 / len(ALPHABETS[alphabet][1])}


def _seed(kind: str, n: int, alphabet: str) -> int:
    base = {"val": 7_100_000, "sealed_test": 8_200_000}[kind]
    return base + 1000 * n + int(alphabet)


@lru_cache(maxsize=None)
def _frozen_prompts() -> frozenset:
    from common import prepare  # noqa: WPS433
    from data import synthetic
    s = prepare.build_splits()
    p = {r["prompt"] for r in s["val"]} | {r["prompt"] for r in s["sealed_test"]}
    p |= {r["prompt"] for r in synthetic(20000, 7)} | {r["prompt"] for r in synthetic(250, 92831)}
    p |= {r["prompt"] for r in synthetic(600, 20261130)}
    return frozenset(p)


@lru_cache(maxsize=None)
def split(kind: str, n_pairs: int, alphabet: str = "8") -> tuple:
    """Deterministic, disjoint val / sealed_test rows for (N, alphabet)."""
    if n_pairs == 4 and alphabet == "8":
        from common import prepare
        return tuple(prepare.build_splits()[kind])
    avoid = set(_frozen_prompts())
    if kind == "sealed_test":
        avoid |= {r["prompt"] for r in split("val", n_pairs, alphabet)}
    rng = random.Random(_seed(kind, n_pairs, alphabet))
    rows, seen = [], set()
    tries = 0
    while len(rows) < SPLIT_SIZE:
        tries += 1
        if tries > 200 * SPLIT_SIZE:
            break  # tiny prompt spaces (N=1) cannot fill a disjoint split
        r = make_row(rng, n_pairs, alphabet)
        if r["prompt"] in avoid or r["prompt"] in seen:
            continue
        seen.add(r["prompt"])
        rows.append(r)
    return tuple(rows)


def forbidden_prompts(eval_ns=None) -> set:
    """Every eval prompt the training stream must never emit."""
    eval_ns = EVAL_NS if eval_ns is None else eval_ns
    f = set(_frozen_prompts())
    for a, ns in eval_ns.items():
        for n in ns:
            if n <= len(ALPHABETS[a][0]):
                for kind in ("val", "sealed_test"):
                    f |= {r["prompt"] for r in split(kind, n, a)}
    return f
