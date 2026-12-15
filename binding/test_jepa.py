"""Run with python3.11 binding/test_jepa.py -v on the MLX host."""
import random
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from common import MASK, PAD, SEP, parse, prepare
import jepa
import models
import tasks
import train_exp


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forbidden = tasks.forbidden_prompts()
        cls.frozen = prepare.build_splits()["train"]

    def test_frozen_four_pair_pool_excludes_all_forbidden_prompts(self):
        self.assertTrue(self.forbidden.isdisjoint(row["prompt"] for row in self.frozen))

    def test_bijection_answers_and_held_out_exclusion(self):
        rows_rng = random.Random(99)
        views_rng = random.Random(4_000_136)
        undo = str.maketrans(":|!", "= ;")
        held = {r["prompt"] for a, ns in tasks.EVAL_NS.items() for n in ns
                for split in ("sealed_test", "val") for r in tasks.split(split, n, a)}
        for alphabet, limit in (("8", 8), ("16", 16)):
            letters = set(tasks.ALPHABETS[alphabet][0])
            for n in range(1, limit + 1):  # includes replay lengths
                for _ in range(64):
                    if n == 4 and alphabet == "8":
                        row = rows_rng.choice(self.frozen)
                    else:
                        row = tasks.make_row(rows_rng, n, alphabet)
                        while row["prompt"] in self.forbidden:
                            row = tasks.make_row(rows_rng, n, alphabet)
                    a, b, rename = jepa.view_pair(row["prompt"], alphabet, views_rng, self.forbidden)
                    standard = b.translate(undo)
                    self.assertTrue(held.isdisjoint((a, b, standard)))
                    self.assertEqual(set(rename), letters)
                    self.assertEqual(set(rename.values()), letters)
                    k, v, q = parse(row["prompt"])
                    ka, va, qa = parse(a)
                    kb, vb, qb = parse(standard)
                    self.assertCountEqual(zip(k, v), zip(ka, va))
                    self.assertCountEqual(((rename[key], val) for key, val in zip(k, v)), zip(kb, vb))
                    self.assertEqual((qa, qb), (q, rename[q]))
                    self.assertEqual(dict(zip(ka, va))[qa], row["answer"])
                    self.assertEqual(dict(zip(kb, vb))[qb], row["answer"])
                    self.assertIn("!|", b)

    def test_suffixes_masked_even_with_replay_padding(self):
        rows = [{"prompt": r["prompt"]} for r in self.frozen[:2]] + [{"prompt": "a=1; a=?"}]
        for batch in jepa.masked_views(rows, "8", random.Random(99), self.forbidden):
            for ids in batch.tolist():
                self.assertEqual([t for t in ids[ids.index(SEP) + 1:] if t != PAD], [MASK, MASK])

    def test_reject_held_out_source(self):
        with self.assertRaises(ValueError):
            jepa.view_pair(tasks.split("sealed_test", 4)[0]["prompt"], "8", random.Random(99), self.forbidden)


class LossTests(unittest.TestCase):
    def test_target_detached_context_live(self):
        mx.random.seed(99)
        adapter = models.build("rope", models.Config()).audio_adapter
        x, y = mx.random.normal((32, 128)), mx.random.normal((32, 128))
        dx, dy = mx.grad(lambda a, b: jepa.latent_terms(adapter, a, b)[0], argnums=(0, 1))(x, y)
        self.assertGreater(mx.max(mx.abs(dx)).item(), 0)
        self.assertEqual(mx.max(mx.abs(dy)).item(), 0)

    def test_total_and_predictor_gradient(self):
        mx.random.seed(99)
        model = models.build("rope", models.Config())
        rows = [{"prompt": f"a={v}; a=?", "answer": v} for v in "12345678"]
        batch = train_exp.make_batch(rows, random.Random(99), "masked")
        views = jepa.masked_views(rows, "8", random.Random(99), set())
        values, grads = nn.value_and_grad(model, jepa.loss_fn)(model, *batch, *views)
        total, supervised, j, v, k = [t.item() for t in values]
        self.assertAlmostEqual(total, supervised + 0.10 * j + 0.05 * (v + 0.04 * k), places=5)
        self.assertGreater(mx.max(mx.abs(grads["audio_adapter"]["weight"])).item(), 0)

    def test_terms_against_numpy(self):
        mx.random.seed(99)
        adapter = models.build("rope", models.Config()).audio_adapter
        x, y = mx.random.normal((32, 128)), mx.random.normal((32, 128))
        j, v, k = jepa.latent_terms(adapter, x, y)
        p = np.array(adapter(nn.gelu(x @ adapter.weight)))
        def unit(t):
            return t / np.linalg.norm(t, axis=1, keepdims=True)
        expected_j = 1 - (unit(p) * unit(np.array(y))).sum(1).mean()
        cov = np.cov(np.array(x), rowvar=False)
        expected_v = np.maximum(0, 1 - np.sqrt(np.diag(cov) + 1e-4)).mean()
        np.fill_diagonal(cov, 0)
        np.testing.assert_allclose([j.item(), v.item(), k.item()],
                                   [expected_j, expected_v, (cov ** 2).sum() / 128], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
