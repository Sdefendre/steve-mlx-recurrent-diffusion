"""Shift, causality and free-running next-token decoding checks."""
import unittest

import mlx.core as mx
import numpy as np

from common import EOS, PAD, SEP, greedy_batch, next_token_batch
import models


class NextTokenTests(unittest.TestCase):
    def test_shift_and_padding(self):
        rows = [{"prompt": "a=1; a=?", "answer": "1"}, {"prompt": "a=2 b=3; b=?", "answer": "3"}]
        ids, labels, mask = next_token_batch(rows)
        for row, x, y, weights in zip(rows, ids.tolist(), labels.tolist(), mask.tolist()):
            at = x.index(SEP)
            value = ord(row["answer"])
            self.assertEqual(x[at + 1], value)
            self.assertEqual(y[at:at + 2], [value, EOS])
            self.assertTrue(all(t == PAD for t in y[:at] + y[at + 2:]))
            self.assertEqual([i for i, w in enumerate(weights) if w], [at, at + 1])

    def test_future_cannot_change_any_prefix_logit_or_quality(self):
        mx.random.seed(99)
        model = models.build("rope", models.Config())
        model.causal = True
        ids = mx.array([[97, 61, 49, SEP, 49], [97, 61, 49, SEP, 50]])
        logits, quality = model(ids)
        for out, q in zip(logits, quality):
            np.testing.assert_array_equal(np.array(out[0, :-1]), np.array(out[1, :-1]))
            self.assertEqual(q[0].item(), q[1].item())
            self.assertGreater(mx.max(mx.abs(out[0, -1] - out[1, -1])).item(), 0)

    def test_greedy_feedback_and_eos(self):
        calls = []

        def model(ids, loops):
            calls.append(ids.tolist())
            next_ids = [49, EOS, 50] if len(calls) == 1 else [EOS, 51, 52]
            expected = mx.array(next_ids)[:, None, None]
            return [mx.broadcast_to((mx.arange(260) == expected).astype(mx.float32), (*ids.shape, 260))], []

        answers, _ = greedy_batch(model, ["a", "bb", "ccc"])
        self.assertEqual(answers, ["1", "", "24"])
        for row, value in zip(calls[1], [49, EOS, 50]):
            self.assertEqual(row[row.index(SEP) + 1], value)


if __name__ == "__main__":
    unittest.main()
