"""Model variants for the binding study.

* "abs"  : the unchanged baseline ResearchModel (learned absolute positions).
* "rope" : identical except positions enter through rotary embeddings on q/k
           inside every attention (relative positions) instead of the learned
           absolute position table, which is removed. Same prelude / shared
           recurrent core / coda / quality controller / masked-diffusion head.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

import train as baseline_train  # autoresearch/train.py (on sys.path via common)
from data import MASK, PAD, SEP

Config = baseline_train.Config
# Round-4 determinism-probe toggles (identical parameters and math; only the kernels differ).
DET = {"embed": False, "attn": False}


class RopeAttention(nn.MultiHeadAttention):
    def __init__(self, dims, num_heads):
        super().__init__(dims, num_heads)
        self.rope = nn.RoPE(dims // num_heads)

    def __call__(self, queries, keys, values, mask=None):
        q = mx.unflatten(self.query_proj(queries), -1, (self.num_heads, -1)).transpose(0, 2, 1, 3)
        k = mx.unflatten(self.key_proj(keys), -1, (self.num_heads, -1)).transpose(0, 2, 1, 3)
        v = mx.unflatten(self.value_proj(values), -1, (self.num_heads, -1)).transpose(0, 2, 1, 3)
        q, k = self.rope(q), self.rope(k)
        if DET["attn"]:
            # explicit attention (no fused SDPA kernel): round-4 determinism probe
            s = (q * math.sqrt(1 / q.shape[-1])) @ k.transpose(0, 1, 3, 2)
            if mask is not None:
                s = s + mask
            o = mx.softmax(s, axis=-1) @ v
        else:
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=math.sqrt(1 / q.shape[-1]), mask=mask)
        return self.out_proj(o.transpose(0, 2, 1, 3).flatten(-2, -1))


class RopeBlock(baseline_train.Block):
    def __init__(self, c):
        super().__init__(c)
        self.attention = RopeAttention(c.width, c.heads)


class RopeResearchModel(baseline_train.ResearchModel):
    causal = False

    def __init__(self, c):
        super().__init__(c)
        del self.positions  # relative positions only
        self.prelude, self.core, self.coda = RopeBlock(c), RopeBlock(c), RopeBlock(c)

    def __call__(self, ids, image=None, audio=None, adaptive=False, threshold=0.8, loops=None, *, latent=False):
        c = self.config
        total_loops = c.loops if loops is None else loops
        if DET["embed"]:
            # one-hot matmul instead of gather: its backward is a matmul, not a scatter-add (round-4 probe)
            oh = (ids[..., None] == mx.arange(c.vocab)).astype(self.tokens.weight.dtype)
            x = oh @ self.tokens.weight
            x = x + (mx.array([1.0, 0.0, 0.0]) @ self.modality.weight)
        else:
            x = self.tokens(ids) + self.modality(mx.array(0))
        if image is not None or audio is not None:
            raise NotImplementedError("rope variant: text only")
        mask = mx.where((ids != PAD)[:, None, None, :], 0.0, -1e9)
        if self.causal:
            positions = mx.arange(ids.shape[1])
            mask = mask + mx.where(positions[:, None] >= positions[None, :], 0.0, -1e9)
        x = self.prelude(x, mask)
        outputs, quality = [], []
        answer = (ids == (SEP if self.causal else MASK)).astype(mx.float32)
        for depth in range(total_loops):
            x = self.core(x, mask)
            if latent and depth + 1 < total_loops:
                continue
            z = self.norm(self.coda(x, mask))
            if latent:
                # One SEP per row. Avoid a gather/scatter backward on Metal.
                return mx.sum(z * (ids == SEP)[..., None], axis=1)
            logits = self.output(z)
            pooled = mx.sum(z * answer[..., None], axis=1) / mx.maximum(answer.sum(axis=1, keepdims=True), 1)
            q = mx.sigmoid(self.controller(pooled)).squeeze(-1)
            outputs.append(logits)
            quality.append(q)
            if adaptive and depth >= 1 and float(mx.min(q).item()) >= threshold:
                break
        return outputs, quality


def build(variant: str, cfg):
    if variant == "abs":
        return baseline_train.ResearchModel(cfg)
    if variant == "rope":
        return RopeResearchModel(cfg)
    raise ValueError(variant)


def load(ckpt) -> nn.Module:
    ckpt = Path(ckpt)
    cfg = Config(**json.loads((ckpt / "config.json").read_text()))
    meta_p = ckpt / "binding_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    m = build(meta.get("pos", "abs"), cfg)
    if meta.get("args", {}).get("round5_arm") == "B":
        m.causal = True
    m.load_weights(str(ckpt / "weights.safetensors"))
    m.eval()
    return m
