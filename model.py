"""Small experimental recurrent masked-diffusion model, native MLX."""
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn

PAD, MASK, SEP, EOS = 256, 257, 258, 259

@dataclass
class Config:
    width: int = 128
    heads: int = 4
    max_length: int = 256
    loops: int = 4
    vocab: int = 260
    patch_size: int = 48
    audio_features: int = 32

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attention = nn.MultiHeadAttention(c.width, c.heads)
        self.up, self.down = nn.Linear(c.width, c.width * 4), nn.Linear(c.width * 4, c.width)

    def __call__(self, x, mask):
        z = self.norm1(x)
        x = x + self.attention(z, z, z, mask=mask)
        return x + self.down(nn.gelu(self.up(self.norm2(x))))

class ResearchModel(nn.Module):
    def __init__(self, c):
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
        """Controller estimates answer-token accuracy at each recurrent depth.

        Training uses every depth. Adaptive inference may halt after >=2 loops.
        Image is [B, patches, 48]; audio is [B, frames, 32].
        """
        c = self.config
        total_loops = c.loops if loops is None else loops
        if total_loops < 1:
            raise ValueError('loops must be positive')
        text = self.tokens(ids) + self.modality(mx.array(0))
        streams = []
        if image is not None:
            streams.append(self.image_adapter(image) + self.modality(mx.array(1)))
        if audio is not None:
            streams.append(self.audio_adapter(audio) + self.modality(mx.array(2)))
        prefix = sum(s.shape[1] for s in streams)
        x = mx.concatenate(streams + [text], axis=1) if streams else text
        if x.shape[1] > c.max_length:
            raise ValueError('Input plus modality tokens exceeds max_length')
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
            pooled = mx.sum(z * answer[..., None], axis=1) / mx.maximum(answer.sum(axis=1, keepdims=True), 1)
            q = mx.sigmoid(self.controller(pooled)).squeeze(-1)
            outputs.append(logits)
            quality.append(q)
            if adaptive and depth >= 1 and float(mx.min(q).item()) >= threshold:
                break
        return outputs, quality
