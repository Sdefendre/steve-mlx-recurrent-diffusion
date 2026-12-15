"""Shared helpers for the key->value binding study (binding/).

Reuses the frozen autoresearch harness (autoresearch/prepare.py splits) and the
baseline ResearchModel from autoresearch/train.py so every number here is
comparable with the earlier hill-climb.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "autoresearch"))

import prepare  # noqa: E402
from data import EOS, MASK, PAD, SEP, encode  # noqa: E402

DIGITS = [ord(c) for c in "12345678"]


def parse(prompt: str):
    facts, query = prompt.split("; ")
    pairs = [p.split("=") for p in facts.split()]
    keys = [k for k, _ in pairs]
    vals = [v for _, v in pairs]
    qkey = query.split("=")[0]
    return keys, vals, qkey


def batch_ids(prompts: list[str], tail: list[list[int]] | None = None):
    """[prompt, SEP] + tail (default [MASK, MASK]), right-padded to the batch max."""
    seqs = []
    for i, p in enumerate(prompts):
        t = tail[i] if tail is not None else [MASK, MASK]
        seqs.append(encode(p) + [SEP] + t)
    L = max(len(s) for s in seqs)
    return mx.array([s + [PAD] * (L - len(s)) for s in seqs]), [len(encode(p)) + 1 for p in prompts]


def restrict(scores):
    """Mirror prepare.generate_answer: forbid PAD/MASK/SEP, keep bytes + EOS."""
    n = scores.shape[0]
    return mx.concatenate([scores[..., :256], mx.full((*scores.shape[:-1], 3), -1e9), scores[..., 259:260]], axis=-1)


def generate_batch(model, prompts: list[str], loops: int | None = None):
    """Batched replica of prepare.generate_answer(length=2, steps=2).

    Step 1 reveals the more confident of the two masked positions; step 2 fills
    the other. Returns the decoded answer strings (decode stops at EOS).
    """
    ids, ctx = batch_ids(prompts)
    out, _ = model(ids, loops=loops)
    lg = out[-1]
    B = len(prompts)
    bi = mx.arange(B)
    c = mx.array(ctx)
    s = restrict(mx.stack([lg[bi, c], lg[bi, c + 1]], axis=1))  # [B,2,V]
    pr = mx.softmax(s, axis=-1)
    pred = mx.argmax(pr, axis=-1).tolist()
    conf = mx.max(pr, axis=-1).tolist()
    tokens = []
    for i in range(B):
        first = 0 if conf[i][0] >= conf[i][1] else 1  # sorted(..., reverse=True) is stable
        t = [MASK, MASK]
        t[first] = pred[i][first]
        tokens.append(t)
    ids2, _ = batch_ids(prompts, tokens)
    out2, _ = model(ids2, loops=loops)
    lg2 = out2[-1]
    s2 = restrict(mx.stack([lg2[bi, c], lg2[bi, c + 1]], axis=1))
    pred2 = mx.argmax(s2, axis=-1).tolist()
    answers = []
    for i in range(B):
        t = tokens[i]
        for j in range(2):
            if t[j] == MASK:
                t[j] = pred2[i][j]
        chars = []
        for tok in t:
            if tok == EOS:
                break
            if 0 <= tok < 256:
                chars.append(chr(tok))
        answers.append("".join(chars))
    return answers


def next_token_batch(rows):
    """Teacher force the value. Only SEP -> value and value -> EOS carry loss."""
    prompts = [row["prompt"] for row in rows]
    values = [encode(row["answer"]) for row in rows]
    ids, ctx = batch_ids(prompts, values)
    labels = [[PAD] * (c - 1) + v + [EOS] + [PAD] * (ids.shape[1] - c - 1)
              for c, v in zip(ctx, values)]
    labels = mx.array(labels)
    return ids, labels, (labels != PAD).astype(mx.float32)


def greedy_batch(model, prompts, loops=None):
    """Arm B. Read SEP, then feed only the prediction back for the EOS step."""
    ids, ctx = batch_ids(prompts, [[] for _ in prompts])
    bi, c = mx.arange(len(prompts)), mx.array(ctx)
    outputs, _ = model(ids, loops=loops)
    logits = outputs[-1][bi, c - 1]
    first = mx.argmax(restrict(logits), axis=-1).tolist()
    ids, _ = batch_ids(prompts, [[t] for t in first])
    outputs, _ = model(ids, loops=loops)
    second = mx.argmax(restrict(outputs[-1][bi, c]), axis=-1).tolist()
    answers = ["" if a == EOS else chr(a) + ("" if b == EOS else chr(b)) for a, b in zip(first, second)]
    return answers, logits


def value_logits(model, prompts: list[str], loops: int | None = None, depth: int = -1):
    """Logits at the value position for [prompt, SEP, MASK, MASK]."""
    ids, ctx = batch_ids(prompts)
    out, _ = model(ids, loops=loops)
    bi = mx.arange(len(prompts))
    return out[depth][bi, mx.array(ctx)]


def fast_eval(model, rows: list[dict], bs: int = 250, loops: int | None = None) -> dict:
    """Batched val metrics: EM (2-step decode), in-prompt rate, value NLL."""
    correct = inp = 0
    nll = 0.0
    for s in range(0, len(rows), bs):
        chunk = rows[s : s + bs]
        prompts = [r["prompt"] for r in chunk]
        if getattr(model, "causal", False):
            preds, vl = greedy_batch(model, prompts, loops=loops)
        else:
            preds = generate_batch(model, prompts, loops=loops)
            vl = value_logits(model, prompts, loops=loops)
        for r, p in zip(chunk, preds):
            correct += int(p == r["answer"])
            inp += int(p in parse(r["prompt"])[1])
        y = mx.array([encode(r["answer"])[0] for r in chunk])
        l = nn.losses.cross_entropy(vl, y, reduction="sum")
        mx.eval(l)
        nll += float(l.item())
    n = len(rows)
    return {"em": correct / n, "in_prompt": inp / n, "value_nll": nll / n}


def wilson(k: int, n: int):
    return prepare._wilson_ci(k, n)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
