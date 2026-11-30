"""Diagnose the 25% plateau: is the model binding keys to values at all?

Usage:
  python3.11 binding/diagnose.py --ckpt autoresearch/checkpoints/baseline_seed7 --out binding/diag/baseline_seed7.json

Uses VAL rows only (never sealed_test).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DIGITS, MASK, PAD, SEP, batch_ids, encode, fast_eval, generate_batch, parse,
    prepare, value_logits, write_json,
)

import train as baseline_train  # autoresearch/train.py (on sys.path via common)  # noqa: E402


def load(ckpt: str):
    import models
    return models.load(ckpt)


def requery(prompt: str, new_key: str) -> str:
    facts, _ = prompt.split("; ")
    return facts + "; " + new_key + "=?"


def attn_weights(block, x, mask):
    """Recompute block's attention probabilities [B, H, L, L] from its input x."""
    a = block.attention
    z = block.norm1(x)
    q, k = a.query_proj(z), a.key_proj(z)
    B, L, D = q.shape
    H = a.num_heads
    q = q.reshape(B, L, H, D // H).transpose(0, 2, 1, 3)
    k = k.reshape(B, L, H, D // H).transpose(0, 2, 1, 3)
    if hasattr(a, "rope"):
        q, k = a.rope(q), a.rope(k)
    s = (q * (1.0 / math.sqrt(D // H))) @ k.transpose(0, 1, 3, 2) + mask
    return mx.softmax(s, axis=-1)


def attention_probe(model, prompts):
    """Attention mass from the value-MASK position onto structural positions,
    for every block application (prelude, core@d, coda@d)."""
    ids, ctx = batch_ids(prompts)
    c = model.config
    x = model.tokens(ids) + model.modality(mx.array(0))
    if "positions" in model:
        x = x + model.positions(mx.arange(x.shape[1]))
    mask = mx.where((ids != PAD)[:, None, None, :], 0.0, -1e9)
    B = len(prompts)
    # structural positions (prompt length is fixed at 20 bytes)
    qkey_pos, true_key_pos, true_val_pos = [], [], []
    for p in prompts:
        keys, vals, qk = parse(p)
        i = keys.index(qk)
        qkey_pos.append(17)
        true_key_pos.append(4 * i)
        true_val_pos.append(4 * i + 2)
    other_val_pos = [[4 * j + 2 for j in range(4) if 4 * j + 2 != tv] for tv in true_val_pos]
    other_key_pos = [[4 * j for j in range(4) if 4 * j != tk] for tk in true_key_pos]
    vpos = ctx[0]
    stages = []

    def record(name, block, x):
        w = attn_weights(block, x, mask)  # B,H,L,L
        row = w[:, :, vpos, :]  # B,H,L  (query = value-MASK position)
        mx.eval(row)
        r = row.tolist()
        out = {}
        for h in range(len(r[0])):
            tv = sum(r[b][h][true_val_pos[b]] for b in range(B)) / B
            ov = sum(sum(r[b][h][p] for p in other_val_pos[b]) / 3 for b in range(B)) / B
            tk = sum(r[b][h][true_key_pos[b]] for b in range(B)) / B
            ok = sum(sum(r[b][h][p] for p in other_key_pos[b]) / 3 for b in range(B)) / B
            qk = sum(r[b][h][qkey_pos[b]] for b in range(B)) / B
            out[f"h{h}"] = {
                "true_value": round(tv, 4), "mean_other_value": round(ov, 4),
                "true_key": round(tk, 4), "mean_other_key": round(ok, 4),
                "query_key": round(qk, 4),
            }
        stages.append({"stage": name, "heads": out})

    record("prelude", model.prelude, x)
    x = model.prelude(x, mask)
    for d in range(c.loops):
        record(f"core@{d+1}", model.core, x)
        x = model.core(x, mask)
        record(f"coda@{d+1}", model.coda, x)
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()

    splits = prepare.build_splits()
    rows = splits["val"][: args.n]
    model = load(args.ckpt)
    nparams = sum(v.size for _, v in tree_flatten(model.parameters()))
    prompts = [r["prompt"] for r in rows]

    base = fast_eval(model, rows)
    preds = []
    for s in range(0, len(prompts), 250):
        preds += generate_batch(model, prompts[s : s + 250])

    by_qpos = collections.defaultdict(lambda: [0, 0])
    pred_pos_hist = collections.Counter()
    same_as_qpos = 0
    for r, p in zip(rows, preds):
        keys, vals, qk = parse(r["prompt"])
        qi = keys.index(qk)
        by_qpos[qi][0] += int(p == r["answer"])
        by_qpos[qi][1] += 1
        if p in vals:
            pi = vals.index(p)
            pred_pos_hist[pi] += 1
            same_as_qpos += int(pi == qi)
        else:
            pred_pos_hist["out_of_prompt"] += 1

    # Query dependence: swap the query key over all 4 in-prompt keys.
    n_inv = 0
    distinct_counts = collections.Counter()
    sub = prompts[:400]
    variants = []
    for p in sub:
        keys, _, _ = parse(p)
        variants += [requery(p, k) for k in keys]
    vpreds = []
    for s in range(0, len(variants), 400):
        vpreds += generate_batch(model, variants[s : s + 400])
    for i in range(len(sub)):
        group = vpreds[4 * i : 4 * i + 4]
        d = len(set(group))
        distinct_counts[d] += 1
        n_inv += int(d == 1)
    acc_variants = sum(
        int(vp == parse(v)[1][parse(v)[0].index(parse(v)[2])]) for v, vp in zip(variants, vpreds)
    ) / len(variants)

    # Probability mass decomposition at the value position (final depth).
    vl = mx.concatenate([value_logits(model, prompts[s : s + 250]) for s in range(0, len(prompts), 250)])
    pr = mx.softmax(vl, axis=-1).tolist()
    p_true = p_inprompt = p_digits = 0.0
    for r, pv in zip(rows, pr):
        keys, vals, qk = parse(r["prompt"])
        p_true += pv[ord(r["answer"])]
        p_inprompt += sum(pv[ord(v)] for v in vals)
        p_digits += sum(pv[d] for d in DIGITS)
    n = len(rows)

    # Loss split on val with [MASK, MASK]: value position vs EOS position.
    ids, ctx = batch_ids(prompts[:500])
    out, _ = model(ids)
    bi = mx.arange(500)
    c = mx.array(ctx[:500])
    eos_nll = nn.losses.cross_entropy(out[-1][bi, c + 1], mx.full((500,), 259), reduction="mean")
    mx.eval(eos_nll)

    attn = attention_probe(model, prompts[:256])

    result = {
        "ckpt": args.ckpt,
        "num_params": nparams,
        "split": "val",
        "n": n,
        "fast_eval": base,
        "acc_by_query_pair_index": {str(k): round(v[0] / v[1], 4) for k, v in sorted(by_qpos.items())},
        "n_by_query_pair_index": {str(k): v[1] for k, v in sorted(by_qpos.items())},
        "predicted_value_pair_index_hist": {str(k): v for k, v in pred_pos_hist.items()},
        "p_pred_pair_index_eq_query_index": round(same_as_qpos / n, 4),
        "query_swap": {
            "n_prompts": len(sub),
            "frac_prediction_invariant_to_query": round(n_inv / len(sub), 4),
            "distinct_predictions_over_4_queries_hist": dict(distinct_counts),
            "em_over_all_4_queries": round(acc_variants, 4),
        },
        "value_prob_mass": {
            "mean_p_true": round(p_true / n, 4),
            "mean_p_in_prompt_values": round(p_inprompt / n, 4),
            "mean_p_all_8_digits": round(p_digits / n, 4),
            "p_true_given_in_prompt": round(p_true / max(p_inprompt, 1e-9), 4),
        },
        "val_eos_nll": round(float(eos_nll.item()), 6),
        "attention_from_value_mask": attn,
    }
    write_json(args.out, result)
    printable = {k: v for k, v in result.items() if k != "attention_from_value_mask"}
    print(json.dumps(printable, indent=1))
    # compact attention summary: max over heads of true_value - mean_other_value
    for st in attn:
        best = max(st["heads"].items(), key=lambda kv: kv[1]["true_value"] - kv[1]["mean_other_value"])
        print(st["stage"], "best head", best[0], best[1])


if __name__ == "__main__":
    main()
