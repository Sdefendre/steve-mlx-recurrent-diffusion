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

import hashlib

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EOS, MASK, PAD, SEP, encode, fast_eval, next_token_batch, prepare  # noqa: E402
import train as baseline_train  # autoresearch/train.py  # noqa: E402
import models  # noqa: E402
import tasks  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "runs.jsonl"
KEYS, VALS = "abcdefgh", "12345678"


# ---------------------------------------------------------------- data
def make_row(rng: random.Random, n_pairs: int, alphabet: str = "8") -> dict:
    return tasks.make_row(rng, n_pairs, alphabet)  # identical draws to the original for alphabet "8"


def parse_curriculum(spec: str | None, steps: int):
    """'1:500,2:1500,4' -> pair count by step. Last stage has no end.
    Fractional ends ('1:0.05,2:0.25,4') are fractions of the step budget."""
    if not spec:
        return lambda step: 4
    stages = []
    for part in spec.split(","):
        if ":" in part:
            n, end = part.split(":")
            end = int(round(float(end) * steps)) if "." in end else int(end)
            stages.append((int(n), end))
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
    cfg = baseline_train.Config(width=args.width, heads=args.heads, loops=args.loops, max_length=args.max_length)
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
    arm = getattr(args, "round5_arm", None)
    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
    models.DET["embed"], models.DET["attn"] = args.det_embed, args.det_attn
    splits = prepare.build_splits()
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    cfg, model = build_model(args)
    if arm == "B":
        model.causal = True
    if args.init_from:
        # warm start (same variant/config); the init checkpoint's own steps are NOT counted in --steps
        model.load_weights(str(Path(args.init_from) / "weights.safetensors"))
        mx.eval(model.parameters())
    nparams = sum(v.size for _, v in tree_flatten(model.parameters()))
    assert nparams < prepare.MAX_PARAMS, nparams

    train_rows = splits["train"]
    # never train on ANY eval prompt (frozen 4-pair val/sealed/archival + every binding N-split)
    forbidden = tasks.forbidden_prompts()
    if args.fresh:
        data_rng = random.Random(args.seed + 1_000_003)
    eval_ns = [int(n) for n in args.eval_ns.split(",")]
    target_n = args.target_n or max(eval_ns)
    val_sets = {n: list(tasks.split("val", n, args.alphabet)) for n in eval_ns}
    pairs_at = parse_curriculum(args.curriculum, args.steps)
    gate = None
    mix_ns = [int(x) for x in args.mix_ns.split(",")] if args.mix_ns else None
    if args.gate:
        # accuracy-gated curriculum: --curriculum is a plain stage list "1,2,4,8"; advance to the next stage
        # once EM on a fresh TRAIN-distribution probe (256 generated rows at the current N, never val) >= gate.
        gate = {"stages": [int(x) for x in args.curriculum.split(",")], "i": 0, "since": 0, "transitions": []}
        pairs_at = lambda step: gate["stages"][gate["i"]]  # noqa: E731
        probe_rng = random.Random(args.seed + 3_000_017)
    offset_rng = random.Random(args.seed + 2_000_003)

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.wd, bias_correction=args.bias_correction)
    objective = baseline_train.loss_fn
    if arm == "C":
        import jepa
        view_rng = random.Random(args.seed + 4_000_037)
        objective = jepa.loss_fn
    grad_fn = nn.value_and_grad(model, objective)
    val = splits["val"]
    curve = []
    smooth = 0.0
    model.train()
    t_train = time.time()
    eval_seconds = 0.0
    batch_hash = hashlib.sha256()
    gnorm_window, gnorm_all = [], []  # pre-clip grad norms (only when --clip)  # identical across repeats <=> identical data order + corruption
    loss_head = []  # exact per-step losses for the first 50 steps (repeat-divergence check)
    for step in range(args.steps):
        n_pairs = pairs_at(step)
        if mix_ns:
            # mixed-length training: every row draws its own pair count uniformly from --mix-ns
            src = data_rng if args.fresh else rng
            batch_rows = []
            while len(batch_rows) < args.batch:
                r = make_row(src, src.choice(mix_ns), args.alphabet)
                if r["prompt"] not in forbidden:
                    batch_rows.append(r)
        elif args.replay > 0 and n_pairs > 1:
            # replay: each row is the current stage N w.p. 1-replay, else N ~ U{1..stage N}
            batch_rows = []
            while len(batch_rows) < args.batch:
                n_row = rng.randint(1, n_pairs) if rng.random() < args.replay else n_pairs
                if n_row == 4 and args.alphabet == "8" and not args.fresh:
                    batch_rows.append(rng.choice(train_rows))  # same frozen 4-pair pool as the baseline
                    continue
                r = make_row(rng, n_row, args.alphabet)
                if r["prompt"] not in forbidden:
                    batch_rows.append(r)
        elif n_pairs == 4 and args.alphabet == "8" and not args.fresh:
            batch_rows = rng.choices(train_rows, k=args.batch)
        else:
            src = data_rng if args.fresh else rng
            batch_rows = []
            while len(batch_rows) < args.batch:
                r = make_row(src, n_pairs, args.alphabet)
                if r["prompt"] in forbidden:
                    continue
                batch_rows.append(r)
        x, y, m = make_batch(batch_rows, rng, args.loss, offset_rng, args.pos_offset)
        # Fingerprint the common draw, including the corruption B discards.
        batch_hash.update(np.array(x).tobytes())
        optimizer.learning_rate = lr_at(step, args)
        if arm == "B":
            x, y, m = next_token_batch(batch_rows)
        if arm == "C":
            views = jepa.masked_views(batch_rows, args.alphabet, view_rng, forbidden)
            (loss, supervised, j, v, k), grads = grad_fn(model, x, y, m, *views)
        else:
            loss, grads = grad_fn(model, x, y, m)
        if args.clip:
            grads, gnorm = optim.clip_grad_norm(grads, args.clip)
            gn = float(gnorm.item())  # PRE-clip global norm
            gnorm_window.append(gn)
            gnorm_all.append(gn)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        lf = float(loss.item())
        if not math.isfinite(lf) or lf > 100:
            raise RuntimeError(f"divergent loss {lf} at step {step}")
        smooth = 0.98 * smooth + 0.02 * lf
        if step < 50:
            loss_head.append(lf)
        if gate is not None and gate["i"] < len(gate["stages"]) - 1:
            gate["since"] += 1
            if gate["since"] >= args.gate_min_steps and (step + 1) % args.gate_every == 0:
                t_ev = time.time()
                probe = []
                while len(probe) < 256:
                    r = make_row(probe_rng, n_pairs, args.alphabet)
                    if r["prompt"] not in forbidden:
                        probe.append(r)
                model.eval()
                pem = fast_eval(model, probe)["em"]
                model.train()
                eval_seconds += time.time() - t_ev
                if pem >= args.gate:
                    gate["transitions"].append({"step": step + 1, "from": n_pairs, "to": gate["stages"][gate["i"] + 1], "probe_em": round(pem, 3)})
                    print(json.dumps({"gate": gate["transitions"][-1]}), flush=True)
                    gate["i"] += 1
                    gate["since"] = 0
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            t_ev = time.time()
            model.eval()
            fes = {n: fast_eval(model, rows) for n, rows in val_sets.items()}
            model.train()
            eval_seconds += time.time() - t_ev
            fe = fes[target_n]
            curve.append({"step": step + 1, "train_loss_ema": round(smooth / (1 - 0.98 ** (step + 1)), 5),
                          "val_em": round(fe["em"], 4), "val_value_nll": round(fe["value_nll"], 5),
                          "val_in_prompt": round(fe["in_prompt"], 4), "pairs": n_pairs,
                          "val_em_by_n": {str(n): round(v["em"], 4) for n, v in fes.items()},
                          **({"preclip_gnorm_mean": round(sum(gnorm_window) / len(gnorm_window), 4),
                              "preclip_gnorm_max": round(max(gnorm_window), 4),
                              "frac_clipped": round(sum(g > args.clip for g in gnorm_window) / len(gnorm_window), 4)}
                             if gnorm_window else {}),
                          "t": round(time.time() - t_train, 1)})
            if arm == "C":
                curve[-1]["last_batch"] = dict(supervised=supervised.item(), j=j.item(), v=v.item(), k=k.item())
            print(json.dumps(curve[-1]), flush=True)
            gnorm_window = []
    loop_seconds = time.time() - t_train
    train_seconds = loop_seconds - eval_seconds  # pure training time (periodic val evals excluded)
    model.eval()
    ckpt = HERE / "checkpoints" / args.run_id
    save = not arm or args.steps == 12000
    if save:
        ckpt.mkdir(parents=True, exist_ok=not arm)
        model.save_weights(str(ckpt / "weights.safetensors"))
        (ckpt / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        (ckpt / "binding_meta.json").write_text(json.dumps({"pos": args.pos, "args": vars(args)}, indent=2))
    ph = hashlib.sha256()
    for k, v in sorted(tree_flatten(model.parameters()), key=lambda kv: kv[0]):
        ph.update(np.array(v).tobytes())

    # Per-N val (batched decoder, verified identical to prepare.generate_answer).
    val_by_n = {}
    for n, rows in val_sets.items():
        fe = fes[n] if arm else fast_eval(model, rows)
        k = int(round(fe["em"] * len(rows)))
        val_by_n[str(n)] = {"em": round(fe["em"], 4), "ci95": prepare._wilson_ci(k, len(rows)), "n": len(rows),
                            "value_nll": round(fe["value_nll"], 5), "in_prompt": round(fe["in_prompt"], 4),
                            **{f"baseline_{b}": round(v, 4) for b, v in tasks.baselines(n, args.alphabet).items()}}
    if not arm and target_n == 4 and args.alphabet == "8":
        # Official frozen harness on VAL (fixed-depth decoding is the headline EM).
        vm = prepare.evaluate_candidate(model, val, "val", eval_depths=False)
        head = {"val_em": vm["fixed"]["exact_match"], "val_em_ci95": vm["fixed"]["wilson_ci_95"],
                "val_value_nll": vm["val_value_nll"], "val_in_prompt": vm["fixed"]["in_prompt_value_rate"],
                "val_eos_acc": vm["val_eos_acc"], "val_adaptive_em": vm["adaptive_t0.8"]["exact_match"],
                "val_harness": "prepare.evaluate_candidate"}
    else:
        t = val_by_n[str(target_n)]
        head = {"val_em": t["em"], "val_em_ci95": t["ci95"], "val_value_nll": t["value_nll"],
                "val_in_prompt": t["in_prompt"], "val_harness": f"binding fast_eval, N={target_n}, alphabet {args.alphabet}"}
    sealed = None
    if args.eval_sealed_test:
        sealed = prepare.evaluate_candidate(model, splits["sealed_test"], "sealed_test", eval_depths=False)
    return {
        "status": "ok",
        "num_params": nparams,
        "train_seconds": round(train_seconds, 1),
        "loop_seconds_incl_periodic_eval": round(loop_seconds, 1),
        "wall_seconds": round(time.time() - t_start, 1),
        "target_n": target_n,
        "device": args.device,
        "det_embed": args.det_embed, "det_attn": args.det_attn,
        "preclip_gnorm": None if not gnorm_all else {
            "mean": round(sum(gnorm_all) / len(gnorm_all), 4), "max": round(max(gnorm_all), 4),
            "frac_clipped": round(sum(g > args.clip for g in gnorm_all) / len(gnorm_all), 4)},
        "batch_sha256": batch_hash.hexdigest(),
        "param_sha256": ph.hexdigest(),
        "loss_head": loss_head,
        "gate_transitions": None if gate is None else gate["transitions"],
        "final_stage_pairs": pairs_at(args.steps - 1),
        "alphabet": args.alphabet,
        **head,
        "val_by_n": val_by_n,
        "sealed": None if sealed is None else {
            "em": sealed["fixed"]["exact_match"], "correct": sealed["fixed"]["correct"],
            "n": sealed["n"], "ci95": sealed["fixed"]["wilson_ci_95"],
            "value_nll": sealed["val_value_nll"], "in_prompt": sealed["fixed"]["in_prompt_value_rate"],
            "eos_acc": sealed["val_eos_acc"], "adaptive_em": sealed["adaptive_t0.8"]["exact_match"],
            "p_vs_25": sealed["fixed"]["exact_binomial_p_vs_25pct"],
        },
        "curve": curve,
        "checkpoint": str(ckpt.relative_to(HERE.parent)) if save else None,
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
    ap.add_argument("--alphabet", choices=sorted(tasks.ALPHABETS), default="8", help="key/value alphabet (binding/tasks.py)")
    ap.add_argument("--max-length", type=int, default=64, help="config max_length (params only matter for --pos abs)")
    ap.add_argument("--eval-ns", default="4", help="comma list of pair counts evaluated on val during training")
    ap.add_argument("--target-n", type=int, default=0, help="pair count used as the headline val metric (default: max eval-n)")
    ap.add_argument("--gate", type=float, default=0.0, help="accuracy-gated curriculum threshold (0 = fixed schedule)")
    ap.add_argument("--gate-every", type=int, default=250)
    ap.add_argument("--gate-min-steps", type=int, default=500)
    ap.add_argument("--mix-ns", default=None, help="mixed-length training: comma list of pair counts sampled per row (overrides --curriculum)")
    ap.add_argument("--replay", type=float, default=0.0, help="prob. a row draws N ~ U{1..stage N} instead of the stage N")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--det-embed", action="store_true", help="determinism probe: one-hot matmul embedding")
    ap.add_argument("--det-attn", action="store_true", help="determinism probe: explicit (non-fused) attention")
    ap.add_argument("--init-from", default=None, help="warm-start checkpoint dir")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-sealed-test", action="store_true")
    ap.add_argument("--round5-arm", choices=("A", "B", "C"), default=argparse.SUPPRESS)
    args = ap.parse_args()
    arm = getattr(args, "round5_arm", None)
    if arm:
        import round5
        if (args.eval_sealed_test or args.device != "gpu" or args.pos != "rope" or not args.det_embed
                or args.clip != 1.0 or not mx.metal.is_available()):
            ap.error("round 5 requires Metal, RoPE, --det-embed, --clip 1.0 and validation only")
        dest = round5.RESULTS / f"{args.run_id}.json"
        if dest.exists():
            ap.error("round 5 result already exists")

    record = {"run_id": args.run_id, "group": args.group, "factor": args.factor,
              "config": {k: v for k, v in vars(args).items() if k not in ("run_id", "group", "factor")},
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if arm:
            with round5.training_slot():
                record.update(run(args))
            record["mlx_version"] = mx.__version__
            if arm == "C":
                import jepa
                record.update(jepa_lambda=jepa.LAMBDA, reg_weight=jepa.REG_WEIGHT)
        else:
            record.update(run(args))
    except Exception as e:  # log failures too
        tb = traceback.format_exc()[-2000:].replace(str(HERE.parent), ".")  # repo-relative paths only
        record.update({"status": "failed", "error": repr(e).replace(str(HERE.parent), "."), "traceback": tb})
        print(record["traceback"], file=sys.stderr)
    if arm:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x") as f:
            f.write(json.dumps(record, indent=2) + "\n")
    else:
        RUNS.parent.mkdir(parents=True, exist_ok=True)
        with RUNS.open("a") as f:
            f.write(json.dumps(record) + "\n")
    summ = {k: record.get(k) for k in ("run_id", "status", "num_params", "val_em", "val_value_nll", "val_in_prompt", "train_seconds", "sealed")}
    print("RESULT", json.dumps(summ), flush=True)
    if record["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
