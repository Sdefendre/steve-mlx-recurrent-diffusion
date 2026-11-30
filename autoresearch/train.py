"""Mutable candidate training script for steve_mlx Karpathy-style autoresearch.

Starts from the baseline ResearchModel architecture (prelude, shared recurrent
core, coda, quality controller, masked-diffusion objective, optional untrained
image/audio feature adapters) and trains for a fixed wall-clock budget defined
in prepare.py (60s local default, configurable via AUTORESEARCH_TIME_BUDGET=300).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare  # noqa: E402
from data import EOS, MASK, PAD, SEP, encode  # noqa: E402

# ---------------------------------------------------------------------------
# Candidate Hyperparameters & Architecture (mutable in subsequent trials)
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.01


@dataclass
class Config:
    width: int = 128
    heads: int = 4
    max_length: int = 64
    loops: int = 4
    vocab: int = 260
    patch_size: int = 48
    audio_features: int = 32


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attention = nn.MultiHeadAttention(c.width, c.heads)
        self.up, self.down = nn.Linear(c.width, c.width * 4), nn.Linear(c.width * 4, c.width)

    def __call__(self, x, mask):
        z = self.norm1(x)
        x = x + self.attention(z, z, z, mask=mask)
        return x + self.down(nn.gelu(self.up(self.norm2(x))))


class ResearchModel(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tokens = nn.Embedding(c.vocab, c.width)
        self.positions = nn.Embedding(c.max_length, c.width)
        self.modality = nn.Embedding(3, c.width)
        self.image_adapter = nn.Linear(c.patch_size, c.width)
        self.audio_adapter = nn.Linear(c.audio_features, c.width)
        self.prelude, self.core, self.coda = Block(c), Block(c), Block(c)
        self.norm = nn.LayerNorm(c.width)
        self.output = nn.Linear(c.width, c.vocab)
        self.controller = nn.Linear(c.width, 1)

    def __call__(self, ids, image=None, audio=None, adaptive=False, threshold=0.8, loops=None):
        c = self.config
        total_loops = c.loops if loops is None else loops
        if total_loops < 1:
            raise ValueError("loops must be positive")
        text = self.tokens(ids) + self.modality(mx.array(0))
        streams = []
        if image is not None:
            streams.append(self.image_adapter(image) + self.modality(mx.array(1)))
        if audio is not None:
            streams.append(self.audio_adapter(audio) + self.modality(mx.array(2)))
        prefix = sum(s.shape[1] for s in streams)
        x = mx.concatenate(streams + [text], axis=1) if streams else text
        if x.shape[1] > c.max_length:
            raise ValueError("Input plus modality tokens exceeds max_length")
        x = x + self.positions(mx.arange(x.shape[1]))
        valid = ids != PAD
        if prefix:
            valid = mx.concatenate([mx.ones((ids.shape[0], prefix), dtype=mx.bool_), valid], axis=1)
        attention_mask = mx.where(valid[:, None, None, :], 0.0, -1e9)
        x = self.prelude(x, attention_mask)
        outputs, quality = [], []
        answer = (ids == MASK).astype(mx.float32)
        for depth in range(total_loops):
            x = self.core(x, attention_mask)
            z = self.norm(self.coda(x, attention_mask))[:, prefix:]
            logits = self.output(z)
            pooled = mx.sum(z * answer[..., None], axis=1) / mx.maximum(
                answer.sum(axis=1, keepdims=True), 1
            )
            q = mx.sigmoid(self.controller(pooled)).squeeze(-1)
            outputs.append(logits)
            quality.append(q)
            if adaptive and depth >= 1 and float(mx.min(q).item()) >= threshold:
                break
        return outputs, quality


def make_batch(rows: list[dict], c: Config, rng: random.Random):
    ids, labels, masks = [], [], []
    for row in rows:
        prompt, target = encode(row["prompt"]) + [SEP], encode(row["answer"]) + [EOS]
        rate = rng.uniform(0.15, 1.0)
        selected = [rng.random() < rate for _ in target]
        selected[rng.randrange(len(target))] = True
        corrupted = [MASK if hide else token for token, hide in zip(target, selected)]
        pad = c.max_length - len(prompt) - len(target)
        ids.append(prompt + corrupted + [PAD] * pad)
        labels.append([PAD] * len(prompt) + target + [PAD] * pad)
        masks.append([0] * len(prompt) + list(map(int, selected)) + [0] * pad)
    return mx.array(ids), mx.array(labels), mx.array(masks, dtype=mx.float32)


def loss_fn(model: ResearchModel, ids, labels, mask):
    outputs, quality = model(ids)
    total = mx.array(0.0)
    count = mx.maximum(mask.sum(), 1)
    for logits, q in zip(outputs, quality):
        token_loss = nn.losses.cross_entropy(logits, labels, reduction="none")
        accuracy = mx.stop_gradient(
            ((mx.argmax(logits, axis=-1) == labels) * mask).sum(axis=1)
            / mx.maximum(mask.sum(axis=1), 1)
        )
        total = total + (token_loss * mask).sum() / count + 0.1 * mx.mean((q - accuracy) ** 2)
    return total / len(outputs)


def main():
    parser = argparse.ArgumentParser(description="Autoresearch candidate trainer")
    parser.add_argument("--seed", type=int, default=prepare.DEFAULT_SEED)
    parser.add_argument("--trial-id", default="manual")
    parser.add_argument("--hypothesis", default="baseline")
    parser.add_argument("--save-checkpoint", default=None)
    parser.add_argument("--eval-only", default=None, help="Load checkpoint and run evaluation only")
    parser.add_argument("--eval-sealed-test", action="store_true")
    parser.add_argument("--eval-depths", action="store_true")
    parser.add_argument("--log-json", default=None)
    args = parser.parse_args()

    t_start = time.time()
    train_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    prep_sha = prepare.harness_sha256()
    splits = prepare.build_splits()

    if args.eval_only:
        ckpt_dir = Path(args.eval_only)
        cfg = Config(**json.loads((ckpt_dir / "config.json").read_text()))
        model = ResearchModel(cfg)
        model.load_weights(str(ckpt_dir / "weights.safetensors"))
        model.eval()
        num_params = sum(v.size for _, v in tree_flatten(model.parameters()))
        val_metrics = prepare.evaluate_candidate(model, splits["val"], "val", eval_depths=False)
        sealed_metrics = (
            prepare.evaluate_candidate(
                model, splits["sealed_test"], "sealed_test", eval_depths=args.eval_depths
            )
            if args.eval_sealed_test
            else None
        )
        payload = {
            "trial_id": args.trial_id,
            "seed": args.seed,
            "train_sha256": train_sha,
            "prepare_sha256": prep_sha,
            "num_params": num_params,
            "val": val_metrics,
            "sealed_test": sealed_metrics,
        }
        if args.log_json:
            Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.log_json).write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    cfg = Config()
    model = ResearchModel(cfg)
    mx.eval(model.parameters())
    num_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    assert num_params < prepare.MAX_PARAMS, f"Parameter cap exceeded: {num_params} >= {prepare.MAX_PARAMS}"

    train_rows = splits["train"]
    optimizer = optim.AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    grad_fn = nn.value_and_grad(model, loss_fn)

    budget = prepare.DEFAULT_TIME_BUDGET
    total_training_time = 0.0
    step = 0
    smooth_loss = 0.0
    t_compiled = None

    model.train()
    while True:
        t0 = time.time()
        batch_rows = rng.choices(train_rows, k=BATCH_SIZE)
        x, y, mask = make_batch(batch_rows, cfg, rng)
        loss, grads = grad_fn(model, x, y, mask)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        t1 = time.time()
        if t_compiled is None:
            t_compiled = t1

        loss_f = float(loss.item())
        if not (loss_f == loss_f) or loss_f > 100.0:
            print(f"FAIL: divergent loss={loss_f} at step={step}", flush=True)
            raise SystemExit(1)

        dt = t1 - t0
        if step >= prepare.STARTUP_EXCLUDE_STEPS:
            total_training_time += dt

        ema_beta = 0.9
        smooth_loss = ema_beta * smooth_loss + (1.0 - ema_beta) * loss_f
        debiased_loss = smooth_loss / (1.0 - ema_beta ** (step + 1))

        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 2000 == 0:
            gc.collect()

        if step % 200 == 0:
            print(
                f"step {step:05d} | loss: {debiased_loss:.6f} | dt: {dt*1000:.1f}ms | elapsed: {total_training_time:.1f}s",
                flush=True,
            )

        step += 1
        if step >= prepare.STARTUP_EXCLUDE_STEPS and total_training_time >= budget:
            break

    gc.enable()
    gc.collect()
    t_train_end = time.time()

    if args.save_checkpoint:
        ckpt_dir = Path(args.save_checkpoint)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(ckpt_dir / "weights.safetensors"))
        (ckpt_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    val_metrics = prepare.evaluate_candidate(model, splits["val"], "val", eval_depths=False)
    sealed_metrics = (
        prepare.evaluate_candidate(
            model, splits["sealed_test"], "sealed_test", eval_depths=args.eval_depths
        )
        if args.eval_sealed_test
        else None
    )
    t_eval_end = time.time()
    peak_vram_mb = prepare.get_peak_memory_mb()

    summary = {
        "trial_id": args.trial_id,
        "hypothesis": args.hypothesis,
        "seed": args.seed,
        "budget_seconds": budget,
        "training_seconds": round(total_training_time, 4),
        "compile_seconds": round((t_compiled - t_start) if t_compiled else 0.0, 4),
        "total_seconds": round(t_eval_end - t_start, 4),
        "peak_vram_mb": round(peak_vram_mb, 3),
        "peak_mem_gb": round(peak_vram_mb / 1024.0, 4),
        "num_steps": step,
        "num_params": num_params,
        "final_smooth_loss": round(debiased_loss, 6),
        "train_sha256": train_sha,
        "prepare_sha256": prep_sha,
        "splits": splits["meta"],
        "val": val_metrics,
        "sealed_test": sealed_metrics,
    }
    if args.log_json:
        Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_json).write_text(json.dumps(summary, indent=2))

    print("---")
    print(f"val_value_nll:      {val_metrics['val_value_nll']:.6f}")
    print(f"val_exact_match:    {val_metrics['fixed']['exact_match']:.6f}")
    print(f"val_in_prompt_rate: {val_metrics['fixed']['in_prompt_value_rate']:.6f}")
    print(f"val_eos_acc:        {val_metrics['val_eos_acc']:.6f}")
    print(f"training_seconds:   {total_training_time:.1f}")
    print(f"total_seconds:      {t_eval_end - t_start:.1f}")
    print(f"peak_vram_mb:       {peak_vram_mb:.1f}")
    print(f"num_steps:          {step}")
    print(f"num_params:         {num_params}")
    print(f"prepare_sha256:     {prep_sha}")
    print(f"train_sha256:       {train_sha}")


if __name__ == "__main__":
    main()
