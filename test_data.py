import tempfile
import unittest
from pathlib import Path
from data import encode, decode, synthetic, Memory, EOS, read_rows

class DataTests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(decode(encode('Steve 🧠') + [EOS] + encode('ignored')), 'Steve 🧠')
    def test_task(self):
        for row in synthetic(100, 3):
            facts, question = row['prompt'].split('; ')
            lookup = dict(pair.split('=') for pair in facts.split())
            self.assertEqual(lookup[question[0]], row['answer'])
        self.assertNotEqual(synthetic(10, 3), synthetic(10, 4))
    def test_jsonl_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'examples.jsonl'
            valid = '{"prompt":"Hello","answer":"Hi"}'
            path.write_text(valid + '\n\n')
            self.assertEqual(read_rows(path), [{'prompt': 'Hello', 'answer': 'Hi'}])
            for bad in ('null', '42', '[]', '"text"', '{"prompt":1,"answer":"Hi"}'):
                with self.subTest(row=bad):
                    path.write_text(valid + '\n' + bad)
                    with self.assertRaisesRegex(ValueError, 'prompt and answer'):
                        read_rows(path)

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'memory.sqlite'
            m = Memory(path); m.add('Steve likes blue'); m.add('Steve likes blue'); m.close()
            m = Memory(path)
            self.assertEqual(m.retrieve('blue'), ['Steve likes blue'])
            self.assertEqual(m.retrieve('zebra'), [])
            m.close()

if __name__ == '__main__': unittest.main()
