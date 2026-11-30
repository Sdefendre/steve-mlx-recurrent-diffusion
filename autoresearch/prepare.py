"""Immutable data split, budget constants, and evaluation harness for steve_mlx autoresearch.

Adapted from:
- karpathy/autoresearch (commit 228791fb499afffb54b46200aca536f79142f117)
- trevin-creator/autoresearch-mlx (commit 766a25ff22afa799efd8d0aa450a4348e4749df2)

DO NOT MODIFY THIS FILE DURING AUTORESEARCH TRIALS.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data import EOS, MASK, PAD, SEP, decode, encode, synthetic  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen constants (60s local default; set AUTORESEARCH_TIME_BUDGET=300 for
# upstream 5-minute parity).
# ---------------------------------------------------------------------------
DEFAULT_TIME_BUDGET = float(os.environ.get("AUTORESEARCH_TIME_BUDGET", "60.0"))
STARTUP_EXCLUDE_STEPS = 1
MAX_PARAMS = 1_000_000
DEFAULT_SEED = 7

# Fresh seeds disjoint from ALL archival splits:
#   - archival train_pool_20k: seed=7 (20,000 rows)
#   - archival pilot_pool:     seed=92831 (250 rows)
#   - archival final_test:     seed=20261130 (600 rows)
TRAIN_SEED = 42001
TRAIN_SIZE = 100_000
VAL_SEED = 52002
VAL_SIZE = 1_000
SEALED_TEST_SEED = 62003
SEALED_TEST_SIZE = 1_000

_SPLITS_CACHE = None


def harness_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def get_peak_memory_mb() -> float:
    if hasattr(mx, "get_peak_memory"):
        return float(mx.get_peak_memory()) / (1024.0 * 1024.0)
    if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
        return float(mx.metal.get_peak_memory()) / (1024.0 * 1024.0)
    return 0.0


def build_splits() -> dict:
    """Build deterministic, strictly disjoint train / val / sealed_test splits."""
    global _SPLITS_CACHE
    if _SPLITS_CACHE is not None:
        return _SPLITS_CACHE

    archival_forbidden = (
        {r["prompt"] for r in synthetic(20000, 7)}
        | {r["prompt"] for r in synthetic(250, 92831)}
        | {r["prompt"] for r in synthetic(600, 20261130)}
    )

    val_rows = []
    val_prompts = set()
    for r in synthetic(1500, VAL_SEED):
        p = r["prompt"]
        if p not in archival_forbidden and p not in val_prompts:
            val_rows.append(r)
            val_prompts.add(p)
            if len(val_rows) == VAL_SIZE:
                break

    sealed_test_rows = []
    sealed_prompts = set()
    for r in synthetic(1500, SEALED_TEST_SEED):
        p = r["prompt"]
        if p not in archival_forbidden and p not in val_prompts and p not in sealed_prompts:
            sealed_test_rows.append(r)
            sealed_prompts.add(p)
            if len(sealed_test_rows) == SEALED_TEST_SIZE:
                break

    forbidden_for_train = archival_forbidden | val_prompts | sealed_prompts
    train_rows = []
    for r in synthetic(105_000, TRAIN_SEED):
        if r["prompt"] not in forbidden_for_train:
            train_rows.append(r)
            if len(train_rows) == TRAIN_SIZE:
                break

    train_prompts = {r["prompt"] for r in train_rows}
    assert len(val_rows) == VAL_SIZE
    assert len(sealed_test_rows) == SEALED_TEST_SIZE
    assert len(train_rows) == TRAIN_SIZE
    assert len(val_prompts & archival_forbidden) == 0
    assert len(sealed_prompts & archival_forbidden) == 0
    assert len(val_prompts & sealed_prompts) == 0
    assert len(train_prompts & val_prompts) == 0
    assert len(train_prompts & sealed_prompts) == 0
    assert len(train_prompts & archival_forbidden) == 0

    meta = {
        "train_seed": TRAIN_SEED,
        "train_size": len(train_rows),
        "train_unique_prompts": len(train_prompts),
        "val_seed": VAL_SEED,
        "val_size": len(val_rows),
        "sealed_test_seed": SEALED_TEST_SEED,
        "sealed_test_size": len(sealed_test_rows),
        "archival_forbidden_unique_prompts": len(archival_forbidden),
        "overlap_val_vs_train": 0,
        "overlap_sealed_vs_train": 0,
        "overlap_sealed_vs_val": 0,
        "overlap_all_vs_archival": 0,
    }
    _SPLITS_CACHE = {
        "train": train_rows,
        "val": val_rows,
        "sealed_test": sealed_test_rows,
        "meta": meta,
    }
    return _SPLITS_CACHE


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _binom_p_ge(k: int, n: int, p0: float) -> float:
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lgamma_n1 = math.lgamma(n + 1)
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    log_terms = [
        (lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1)) + i * log_p + (n - i) * log_q
        for i in range(k, n + 1)
    ]
    m = max(log_terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(t - m) for t in log_terms)))


def _prompt_values(prompt: str) -> set[str]:
    facts = prompt.split("; ")[0]
    return {pair.split("=")[1] for pair in facts.split()}


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def generate_answer(
    model,
    prompt: str,
    length: int = 2,
    steps: int = 2,
    adaptive: bool = False,
    threshold: float = 0.8,
    loops: int | None = None,
) -> tuple[str, list[dict]]:
    """Standard 2-step masked-diffusion decoding (mirrors run.py:generate)."""
    context = encode(prompt) + [SEP]
    if len(context) + length > model.config.max_length:
        raise ValueError("Prompt and answer exceed context")
    tokens = [MASK] * length
    trace = []
    n_steps = min(steps, length)
    for step in range(n_steps):
        ids = mx.array([context + tokens])
        logits, q = model(ids, adaptive=adaptive, threshold=threshold, loops=loops)
        scores = logits[-1][0, len(context) :]
        scores = mx.concatenate(
            [scores[:, :256], mx.full((length, 3), -1e9), scores[:, 259:260]],
            axis=-1,
        )
        probs = mx.softmax(scores, axis=-1)
        predictions = mx.argmax(probs, axis=-1).tolist()
        confidence = mx.max(probs, axis=-1).tolist()
        remaining = [i for i, token in enumerate(tokens) if token == MASK]
        n = max(1, (len(remaining) + n_steps - step - 1) // (n_steps - step))
        for i in sorted(remaining, key=lambda idx: confidence[idx], reverse=True)[:n]:
            tokens[i] = predictions[i]
        trace.append(
            {
                "step": step + 1,
                "loops": len(logits),
                "quality": float(q[-1].item()),
                "remaining_masks": tokens.count(MASK),
            }
        )
    return decode(tokens), trace


def _eval_generation(
    model,
    rows: list[dict],
    adaptive: bool = False,
    threshold: float = 0.8,
    loops: int | None = None,
    warmup: int = 3,
) -> dict:
    for r in rows[:warmup]:
        generate_answer(model, r["prompt"], adaptive=adaptive, threshold=threshold, loops=loops)

    correct = 0
    in_prompt_hits = 0
    loop_counts = []
    qualities = []
    latencies_ms = []

    t0_all = time.perf_counter()
    for r in rows:
        t0 = time.perf_counter()
        pred, trace = generate_answer(
            model, r["prompt"], adaptive=adaptive, threshold=threshold, loops=loops
        )
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        correct += int(pred == r["answer"])
        in_prompt_hits += int(pred in _prompt_values(r["prompt"]))
        loop_counts.extend(t["loops"] for t in trace)
        qualities.extend(t["quality"] for t in trace)
    t1_all = time.perf_counter()

    n = len(rows)
    p = correct / n
    se = math.sqrt(p * (1.0 - p) / n)
    return {
        "n": n,
        "correct": correct,
        "exact_match": round(p, 6),
        "binomial_se": round(se, 6),
        "wilson_ci_95": _wilson_ci(correct, n),
        "in_prompt_value_count": in_prompt_hits,
        "in_prompt_value_rate": round(in_prompt_hits / n, 6),
        "in_prompt_value_wilson_ci_95": _wilson_ci(in_prompt_hits, n),
        "exact_binomial_p_vs_25pct": _binom_p_ge(correct, n, 0.25),
        "exact_binomial_p_vs_12_5pct": _binom_p_ge(correct, n, 0.125),
        "mean_loops": round(sum(loop_counts) / len(loop_counts), 6),
        "min_loops": min(loop_counts),
        "max_loops": max(loop_counts),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 4),
        "p50_latency_ms": round(_percentile(latencies_ms, 0.50), 4),
        "p95_latency_ms": round(_percentile(latencies_ms, 0.95), 4),
        "total_time_s": round(t1_all - t0_all, 4),
        "mean_predicted_quality": round(sum(qualities) / len(qualities), 6),
    }


def evaluate_candidate(model, rows: list[dict], split_name: str, eval_depths: bool = False) -> dict:
    """Immutable evaluation protocol.

    Primary objective (val_value_nll, lower is better):
      Mean cross-entropy loss (nats) on the masked answer VALUE position only
      (excluding the trivial EOS token), given [prompt, SEP, MASK, MASK].
    """
    model.eval()
    n = len(rows)
    total_val_nll = 0.0
    total_eos_correct = 0
    depth_nll_sums = [0.0] * model.config.loops

    batch_size = 100
    for start in range(0, n, batch_size):
        chunk = rows[start : start + batch_size]
        ids_list, val_targets, val_positions = [], [], []
        max_len = model.config.max_length
        for r in chunk:
            ctx = encode(r["prompt"]) + [SEP]
            ans = encode(r["answer"])
            assert len(ans) == 1
            seq = ctx + [MASK, MASK]
            pad = max_len - len(seq)
            ids_list.append(seq + [PAD] * pad)
            val_positions.append(len(ctx))
            val_targets.append(ans[0])

        x = mx.array(ids_list)
        outputs, _ = model(x)
        pos_idx = mx.array(val_positions)
        batch_idx = mx.arange(len(chunk))
        y_val = mx.array(val_targets)

        for d, logits in enumerate(outputs):
            val_logits = logits[batch_idx, pos_idx]
            nll = nn.losses.cross_entropy(val_logits, y_val, reduction="sum")
            mx.eval(nll)
            depth_nll_sums[d] += float(nll.item())
            if d == len(outputs) - 1:
                total_val_nll += float(nll.item())
                eos_logits = logits[batch_idx, pos_idx + 1]
                eos_acc = (mx.argmax(eos_logits, axis=-1) == EOS).sum()
                mx.eval(eos_acc)
                total_eos_correct += int(eos_acc.item())

    val_value_nll = total_val_nll / n
    val_eos_acc = total_eos_correct / n
    nll_by_depth = [round(s / n, 6) for s in depth_nll_sums]

    fixed_eval = _eval_generation(model, rows, adaptive=False)
    adaptive_eval = _eval_generation(model, rows, adaptive=True, threshold=0.8)

    result = {
        "split": split_name,
        "n": n,
        "val_value_nll": round(val_value_nll, 6),
        "val_value_nll_by_depth": nll_by_depth,
        "val_eos_acc": round(val_eos_acc, 6),
        "fixed": fixed_eval,
        "adaptive_t0.8": adaptive_eval,
    }

    if eval_depths:
        result["depth_sweep"] = {
            str(d): _eval_generation(model, rows, adaptive=False, loops=d)
            for d in [1, 2, 3, 4, 6, 8]
        }

    return result
