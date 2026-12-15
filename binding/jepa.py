"""Round 5 training-only prompt views and JEPA objective."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from common import batch_ids, parse
import tasks
import train as baseline_train

LAMBDA = 0.10
REG_WEIGHT = 0.05
ALTERNATE = str.maketrans("= ;", ":|!")


def view_pair(prompt, alphabet, rng, forbidden):
    """Independently permute facts. Check collisions *before* changing syntax."""
    if prompt in forbidden:
        raise ValueError("held-out source prompt")
    keys, values, query = parse(prompt)
    letters = tasks.ALPHABETS[alphabet][0]

    def render(rename):
        pairs = [rename.get(k, k) + "=" + v for k, v in zip(keys, values)]
        rng.shuffle(pairs)
        return " ".join(pairs) + "; " + rename.get(query, query) + "=?"

    first = render({})
    while first in forbidden:
        first = render({})
    while True:
        bijection = dict(zip(letters, rng.sample(letters, len(letters))))
        second = render(bijection)
        if second not in forbidden:
            return first, second.translate(ALTERNATE), bijection


def masked_views(rows, alphabet, rng, forbidden):
    # Never pass the labels or the partially corrupted supervised input here.
    pairs = [view_pair(r["prompt"], alphabet, rng, forbidden) for r in rows]
    return batch_ids([p[0] for p in pairs])[0], batch_ids([p[1] for p in pairs])[0]


def unit(x):
    return x / mx.sqrt(mx.maximum(mx.sum(x * x, axis=-1, keepdims=True), 1e-12))


def latent_terms(adapter, context, target):
    # Reuse the text-idle 32 -> 128 projection in both directions (tied MLP).
    prediction = adapter(nn.gelu(context @ adapter.weight))
    cosine_loss = mx.mean(1 - mx.sum(unit(prediction) * unit(mx.stop_gradient(target)), axis=-1))

    m, d = context.shape
    centered = context - mx.mean(context, axis=0)
    covariance = (centered.T @ centered) / (m - 1)
    variance_loss = mx.mean(mx.maximum(0, 1 - mx.sqrt(mx.diagonal(covariance) + 1e-4)))
    off_diag = covariance * (1 - mx.eye(d))
    covariance_loss = mx.sum(off_diag * off_diag) / d
    return cosine_loss, variance_loss, covariance_loss


def loss_fn(model, ids, labels, mask, first, second):
    supervised = baseline_train.loss_fn(model, ids, labels, mask)
    context = model(first, latent=True)
    target = model(second, latent=True)
    j, v, k = latent_terms(model.audio_adapter, context, target)
    total = supervised + LAMBDA * j + REG_WEIGHT * (v + 0.04 * k)
    return total, supervised, j, v, k
