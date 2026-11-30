"""Single-factor experiment trainer for key->value binding.

Defaults reproduce the retained autoresearch baseline (autoresearch/train.py,
commit 3079d75): same ResearchModel, same make_batch noise schedule, same loss,
AdamW(lr=5e-4, wd=0.01, MLX default bias_correction=False), batch 32, 100k
frozen train pool. Differences vs the original runner, none of which change
the math:
  * fixed STEP budget instead of a 60 s wall-clock budget (the Mac is shared,
    so wall-clock budgets are not reproducible); 2,000 steps ~ the original
    60 s budget (1.4k-1.8k steps).
  * dynamic padding (pad to batch max instead of 64): PAD keys are masked and
    PAD positions carry no loss, so outputs at real positions are identical.

Every run appends one JSON line to binding/results/runs.jsonl (also failures).
Model selection uses VAL only; --eval-sealed-test is for the final configs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EOS, MASK, PAD, SEP, encode, fast_eval, prepare  # noqa: E402
import train as baseline_train  # autoresearch/train.py  # noqa: E402
import models  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "runs.jsonl"
KEYS, VALS = "abcdefgh", "12345678"


# ---------------------------------------------------------------- data
def make_row(rng: random.Random, n_pairs: int) -> dict:
    letters = rng.sample(list(KEYS), n_pairs)
    values = rng.sample(list(VALS), n_pairs)
    key = rng.choice(letters)
    facts = " ".join(k + "=" + v for k, v in zip(letters, values))
    return {"prompt": facts + "; " + key + "=?", "answer": values[letters.index(key)]}


def parse_curriculum(spec: str | None, steps: int):
    """'1:500,2:1500,4' -> pair count by step. Last stage has no end."""
    if not spec:
        return lambda step: 4
    stages = []
    for part in spec.split(","):
        if ":" in part:
            n, end = part.split(":")
            stages.append((int(n), int(end)))
        else:
            stages.append((int(part), steps + 1))

    def f(step):
        for n, end in stages:
            if step < end:
                return n
        return stages[-1][0]

    return f


def make_batch(rows, rng, loss_mode: str, offset_rng=None, max_offset: int = 0):
    """Baseline make_batch (same RNG draw order) with dynamic padding.

    loss_mode:
      masked     : baseline; loss on masked answer tokens (value and/or EOS)
      value_only : loss only on the VALUE token when it is masked (EOS still
                   corrupted exactly as baseline, just unsupervised)
      value_always: value is always masked+supervised; EOS corrupted as baseline
    max_offset > 0: prepend U{0..max_offset} PAD tokens on the LEFT of each row
      (drawn from offset_rng, so row sampling / corruption RNG is unchanged).
      PAD keys are masked, so this only shifts absolute positions.
    """
    enc = []
    for row in rows:
        prompt, target = encode(row["prompt"]) + [SEP], encode(row["answer"]) + [EOS]
        rate = rng.uniform(0.15, 1.0)
        selected = [rng.random() < rate for _ in target]
        selected[rng.randrange(len(target))] = True
        if loss_mode == "value_always":
            selected[0] = True
        enc.append((prompt, target, selected))
    offs = [offset_rng.randint(0, max_offset) if max_offset else 0 for _ in enc]
    L = max(o + len(p) + len(t) for o, (p, t, _) in zip(offs, enc))
    ids, labels, masks = [], [], []
    for off, (prompt, target, selected) in zip(offs, enc):
        prompt = [PAD] * off + prompt
        corrupted = [MASK if hide else tok for tok, hide in zip(target, selected)]
        pad = L - len(prompt) - len(target)
        ids.append(prompt + corrupted + [PAD] * pad)
        labels.append([PAD] * len(prompt) + target + [PAD] * pad)
        m = list(map(int, selected))
        if loss_mode in ("value_only", "value_always"):
            m = [m[0]] + [0] * (len(m) - 1)
        masks.append([0] * len(prompt) + m + [0] * pad)
    return mx.array(ids), mx.array(labels), mx.array(masks, dtype=mx.float32)


# ---------------------------------------------------------------- main
def build_model(args):
    cfg = baseline_train.Config(width=args.width, heads=args.heads, loops=args.loops, max_length=64)
    model = models.build(args.pos, cfg)
    mx.eval(model.parameters())
    return cfg, model


def lr_at(step, args):
    if args.warmup and step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if args.schedule == "cosine":
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, p)))
    return args.lr


def run(args):
    t_start = time.time()
    splits = prepare.build_splits()
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    cfg, model = build_model(args)
    nparams = sum(v.size for _, v in tree_flatten(model.parameters()))
    assert nparams < prepare.MAX_PARAMS, nparams

    train_rows = splits["train"]
    forbidden = None
    if args.fresh:
        # never train on val / sealed / archival prompts
        forbidden = {r["prompt"] for r in splits["val"]} | {r["prompt"] for r in splits["sealed_test"]}
        from data import synthetic
        forbidden |= {r["prompt"] for r in synthetic(20000, 7)} | {r["prompt"] for r in synthetic(250, 92831)} | {r["prompt"] for r in synthetic(600, 20261130)}
        data_rng = random.Random(args.seed + 1_000_003)
    pairs_at = parse_curriculum(args.curriculum, args.steps)
    offset_rng = random.Random(args.seed + 2_000_003)

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.wd, bias_correction=args.bias_correction)
    grad_fn = nn.value_and_grad(model, baseline_train.loss_fn)
    val = splits["val"]
    curve = []
    smooth = 0.0
    model.train()
    t_train = time.time()
    for step in range(args.steps):
        n_pairs = pairs_at(step)
        if n_pairs == 4 and not args.fresh:
            batch_rows = rng.choices(train_rows, k=args.batch)
        else:
            src = data_rng if args.fresh else rng
            batch_rows = []
            while len(batch_rows) < args.batch:
                r = make_row(src, n_pairs)
                if forbidden is not None and n_pairs == 4 and r["prompt"] in forbidden:
                    continue
                batch_rows.append(r)
        x, y, m = make_batch(batch_rows, rng, args.loss, offset_rng, args.pos_offset)
        optimizer.learning_rate = lr_at(step, args)
        loss, grads = grad_fn(model, x, y, m)
        if args.clip:
            grads, _ = optim.clip_grad_norm(grads, args.clip)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        lf = float(loss.item())
        if not math.isfinite(lf) or lf > 100:
            raise RuntimeError(f"divergent loss {lf} at step {step}")
        smooth = 0.98 * smooth + 0.02 * lf
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            model.eval()
            fe = fast_eval(model, val)
            model.train()
            curve.append({"step": step + 1, "train_loss_ema": round(smooth / (1 - 0.98 ** (step + 1)), 5),
                          "val_em": round(fe["em"], 4), "val_value_nll": round(fe["value_nll"], 5),
                          "val_in_prompt": round(fe["in_prompt"], 4), "pairs": n_pairs,
                          "t": round(time.time() - t_train, 1)})
            print(json.dumps(curve[-1]), flush=True)
    train_seconds = time.time() - t_train
    model.eval()
    ckpt = HERE / "checkpoints" / args.run_id
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt / "weights.safetensors"))
    (ckpt / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (ckpt / "binding_meta.json").write_text(json.dumps({"pos": args.pos, "args": vars(args)}, indent=2))

    # Official frozen harness on VAL (fixed-depth decoding is the headline EM).
    vm = prepare.evaluate_candidate(model, val, "val", eval_depths=False)
    sealed = None
    if args.eval_sealed_test:
        sealed = prepare.evaluate_candidate(model, splits["sealed_test"], "sealed_test", eval_depths=False)
    return {
        "status": "ok",
        "num_params": nparams,
        "train_seconds": round(train_seconds, 1),
        "wall_seconds": round(time.time() - t_start, 1),
        "val_em": vm["fixed"]["exact_match"],
        "val_em_ci95": vm["fixed"]["wilson_ci_95"],
        "val_value_nll": vm["val_value_nll"],
        "val_in_prompt": vm["fixed"]["in_prompt_value_rate"],
        "val_eos_acc": vm["val_eos_acc"],
        "val_adaptive_em": vm["adaptive_t0.8"]["exact_match"],
        "sealed": None if sealed is None else {
            "em": sealed["fixed"]["exact_match"], "correct": sealed["fixed"]["correct"],
            "n": sealed["n"], "ci95": sealed["fixed"]["wilson_ci_95"],
            "value_nll": sealed["val_value_nll"], "in_prompt": sealed["fixed"]["in_prompt_value_rate"],
            "eos_acc": sealed["val_eos_acc"], "adaptive_em": sealed["adaptive_t0.8"]["exact_match"],
            "p_vs_25": sealed["fixed"]["exact_binomial_p_vs_25pct"],
        },
        "curve": curve,
        "checkpoint": str(ckpt.relative_to(HERE.parent)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--group", default="")
    ap.add_argument("--factor", default="baseline", help="human label of the single factor changed")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=0.0)
    ap.add_argument("--schedule", choices=["const", "cosine"], default="const")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bias-correction", action="store_true")
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--loss", choices=["masked", "value_only", "value_always"], default="masked")
    ap.add_argument("--curriculum", default=None)
    ap.add_argument("--fresh", action="store_true", help="fresh random rows each step instead of the 100k pool")
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pos", choices=["abs", "rope"], default="abs")
    ap.add_argument("--pos-offset", type=int, default=0, help="train-time random left PAD shift (abs positions)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-sealed-test", action="store_true")
    args = ap.parse_args()

    record = {"run_id": args.run_id, "group": args.group, "factor": args.factor,
              "config": {k: v for k, v in vars(args).items() if k not in ("run_id", "group", "factor")},
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        record.update(run(args))
    except Exception as e:  # log failures too
        record.update({"status": "failed", "error": repr(e), "traceback": traceback.format_exc()[-2000:]})
        print(record["traceback"], file=sys.stderr)
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a") as f:
        f.write(json.dumps(record) + "\n")
    summ = {k: record.get(k) for k in ("run_id", "status", "num_params", "val_em", "val_value_nll", "val_in_prompt", "train_seconds", "sealed")}
    print("RESULT", json.dumps(summ), flush=True)
    if record["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
