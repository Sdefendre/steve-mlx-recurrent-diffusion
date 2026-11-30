import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
import numpy as np
from data import encode, decode, synthetic, read_rows, Memory, PAD, MASK, SEP, EOS

# Import only after parsing so --help and memory commands work without Metal.
def runtime():
    global mx, nn, optim, Config, ResearchModel
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from model import Config, ResearchModel

def batch(rows, c, rng):
    ids, labels, masks = [], [], []
    for row in rows:
        prompt, target = encode(row['prompt']) + [SEP], encode(row['answer']) + [EOS]
        if len(prompt) + len(target) > c.max_length:
            raise ValueError('Training example exceeds context; shorten it explicitly')
        # Uniform corruption level; guarantee at least one supervised position.
        rate = rng.uniform(0.15, 1.0)
        selected = [rng.random() < rate for _ in target]
        selected[rng.randrange(len(target))] = True
        corrupted = [MASK if hide else token for token, hide in zip(target, selected)]
        pad = c.max_length - len(prompt) - len(target)
        ids.append(prompt + corrupted + [PAD] * pad)
        labels.append([PAD] * len(prompt) + target + [PAD] * pad)
        masks.append([0] * len(prompt) + list(map(int, selected)) + [0] * pad)
    return mx.array(ids), mx.array(labels), mx.array(masks, dtype=mx.float32)

def loss_fn(model, ids, labels, mask):
    outputs, quality = model(ids)
    total = mx.array(0.0)
    count = mx.maximum(mask.sum(), 1)
    for logits, q in zip(outputs, quality):
        token_loss = nn.losses.cross_entropy(logits, labels, reduction='none')
        accuracy = mx.stop_gradient(((mx.argmax(logits, axis=-1) == labels) * mask).sum(axis=1) / mx.maximum(mask.sum(axis=1), 1))
        # Supervised quality estimator, not a claim of metacognition.
        total = total + (token_loss * mask).sum() / count + 0.1 * mx.mean((q - accuracy) ** 2)
    return total / len(outputs)

def load(directory):
    directory = Path(directory)
    model = ResearchModel(Config(**json.loads((directory / 'config.json').read_text())))
    model.load_weights(str(directory / 'weights.safetensors'))
    model.eval()
    return model

def generate(model, prompt, length=8, steps=8, adaptive=False, image=None, audio=None, threshold=0.8, loops=None):
    if length < 1 or steps < 1:
        raise ValueError('length and steps must be positive')
    context = encode(prompt) + [SEP]
    prefix = (0 if image is None else image.shape[1]) + (0 if audio is None else audio.shape[1])
    if len(context) + length + prefix > model.config.max_length:
        raise ValueError('Prompt, answer and modality tokens exceed context')
    tokens = [MASK] * length
    trace = []
    for step in range(min(steps, length)):
        ids = mx.array([context + tokens])
        logits, q = model(ids, image=image, audio=audio, adaptive=adaptive, threshold=threshold, loops=loops)
        # Output can be any byte or EOS; never PAD/MASK/SEP.
        scores = logits[-1][0, len(context):]
        scores = mx.concatenate([scores[:, :256], mx.full((length, 3), -1e9), scores[:, 259:260]], axis=-1)
        probs = mx.softmax(scores, axis=-1)
        predictions = mx.argmax(probs, axis=-1).tolist()
        confidence = mx.max(probs, axis=-1).tolist()
        remaining = [i for i, token in enumerate(tokens) if token == MASK]
        # Monotone masked discrete diffusion: reveal most confident positions.
        n = max(1, (len(remaining) + min(steps, length) - step - 1) // (min(steps, length) - step))
        for i in sorted(remaining, key=lambda i: confidence[i], reverse=True)[:n]:
            tokens[i] = predictions[i]
        trace.append({'step': step + 1, 'loops': len(logits), 'quality': float(q[-1].item()), 'remaining_masks': tokens.count(MASK)})
    return decode(tokens), trace

def train(args):
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    if args.resume:
        model = load(args.resume)
    else:
        model = ResearchModel(Config(width=args.width, max_length=args.context, loops=args.loops))
    model.train()
    rows = read_rows(args.data) if args.data else synthetic(2000, args.seed)
    optimizer = optim.AdamW(learning_rate=args.lr)
    grad = nn.value_and_grad(model, loss_fn)
    for step in range(args.steps):
        x, y, mask = batch(rng.choices(rows, k=args.batch), model.config, rng)
        value, gradients = grad(model, x, y, mask)
        optimizer.update(model, gradients)
        mx.eval(model.parameters(), optimizer.state, value)
        if step == 0 or (step + 1) % 20 == 0:
            print(json.dumps({'step': step + 1, 'loss': float(value.item())}), flush=True)
    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(directory / 'weights.safetensors'))
    (directory / 'config.json').write_text(json.dumps(asdict(model.config), indent=2))
    print('Saved checkpoint:', directory)
    print('Resume updates weights from experiences; optimizer starts fresh.')

def main():
    p = argparse.ArgumentParser(description='Steve MLX experimental recurrent diffusion model')
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data'); t.add_argument('--resume'); t.add_argument('--out', default='checkpoints/tiny')
    t.add_argument('--steps', type=int, default=200); t.add_argument('--batch', type=int, default=8)
    t.add_argument('--width', type=int, default=128); t.add_argument('--context', type=int, default=64)
    t.add_argument('--loops', type=int, default=4); t.add_argument('--lr', type=float, default=0.0003)
    t.add_argument('--seed', type=int, default=7)
    g = sub.add_parser('generate'); g.add_argument('prompt'); g.add_argument('--checkpoint', default='checkpoints/tiny')
    g.add_argument('--length', type=int, default=2); g.add_argument('--steps', type=int, default=2)
    g.add_argument('--adaptive', action='store_true'); g.add_argument('--memory')
    g.add_argument('--threshold', type=float, default=0.8)
    g.add_argument('--loops', type=int, default=None)
    g.add_argument('--image-features', help='NumPy [patches,48] float32 array')
    g.add_argument('--audio-features', help='NumPy [frames,32] float32 array')
    e = sub.add_parser('evaluate'); e.add_argument('--checkpoint', default='checkpoints/tiny'); e.add_argument('--count', type=int, default=50)
    m = sub.add_parser('remember'); m.add_argument('text'); m.add_argument('--memory', default='memory.sqlite')
    sub.add_parser('smoke')
    args = p.parse_args()
    if args.command == 'remember':
        memory = Memory(args.memory); memory.add(args.text); memory.close(); print('Saved memory.'); return
    runtime()
    if args.command == 'train':
        if min(args.steps, args.batch, args.loops, args.width, args.context) < 1 or args.width % 4:
            p.error('Positive sizes required; width must be divisible by 4')
        train(args)
    elif args.command == 'generate':
        if args.loops is not None and args.loops < 1:
            p.error('loops must be positive')
        prompt = args.prompt
        if args.memory:
            memory = Memory(args.memory)
            recalled = memory.retrieve(prompt); memory.close()
            prompt = '\n'.join(recalled + [prompt])
        def features(path, width):
            if path is None: return None
            array = np.load(path, allow_pickle=False)
            if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
                raise ValueError('Invalid feature array shape or values')
            return mx.array(array.astype(np.float32))[None]
        text, trace = generate(load(args.checkpoint), prompt, args.length, args.steps, args.adaptive,
                               features(args.image_features, 48), features(args.audio_features, 32),
                               threshold=args.threshold, loops=args.loops)
        print(json.dumps({'text': text, 'trace': trace}, indent=2))
    elif args.command == 'evaluate':
        if args.count < 1: p.error('count must be positive')
        model = load(args.checkpoint)
        # Held-out seed, both fixed and learned-halting modes; no promised score.
        for adaptive in [False, True]:
            correct, loops = 0, []
            for row in synthetic(args.count, 92831):
                text, trace = generate(model, row['prompt'], 2, 2, adaptive)
                correct += text == row['answer']
                loops.extend(t['loops'] for t in trace)
            print(json.dumps({'adaptive': adaptive, 'exact_match': correct / args.count, 'mean_loops': sum(loops) / len(loops)}))
    else:
        from mlx.utils import tree_flatten
        model = ResearchModel(Config(width=32, max_length=48, loops=3))
        x, y, mask = batch(synthetic(2, 9), model.config, random.Random(1))
        value, grad = nn.value_and_grad(model, loss_fn)(model, x, y, mask)
        opt = optim.Adam(learning_rate=0.001); opt.update(model, grad)
        mx.eval(model.parameters(), opt.state, value)
        assert np.isfinite(value.item())
        outputs, _ = model(x[:, :-2], image=mx.zeros((2, 1, 48)), audio=mx.zeros((2, 1, 32)))
        assert outputs[-1].shape == (2, 46, 260)
        full, _ = model(x, adaptive=True, threshold=1.1)
        assert len(full) == model.config.loops
        halted, _ = model(x, adaptive=True, threshold=-1.0)
        assert len(halted) == 2
        text, trace = generate(model, 'a=1; a=?', 2, 2)
        assert trace[-1]['remaining_masks'] == 0
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            model.save_weights(str(Path(d) / 'weights.safetensors'))
            (Path(d) / 'config.json').write_text(json.dumps(asdict(model.config)))
            restored = load(d)
            before, _ = model(x); after, _ = restored(x)
            assert bool(mx.allclose(before[-1], after[-1]).item())
        print(json.dumps({'smoke': 'passed', 'loss': value.item(), 'parameters': sum(v.size for _, v in tree_flatten(model.parameters()))}))

if __name__ == '__main__':
    main()
