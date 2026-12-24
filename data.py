"""UTF-8 byte tokenizer, synthetic task and durable episodic memory."""
import json
import random
import re
import sqlite3
from pathlib import Path
PAD, MASK, SEP, EOS = 256, 257, 258, 259

def encode(text):
    return list(text.encode('utf-8'))

def decode(ids):
    result = []
    for i in ids:
        if i == EOS:
            break
        if 0 <= i < 256:
            result.append(i)
    return bytes(result).decode('utf-8', errors='replace')

def synthetic(count, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        letters = rng.sample(list('abcdefgh'), 4)
        values = rng.sample(list('12345678'), 4)
        key = rng.choice(letters)
        facts = ' '.join(k + '=' + v for k, v in zip(letters, values))
        rows.append({'prompt': facts + '; ' + key + '=?', 'answer': values[letters.index(key)]})
    return rows

def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(
        not isinstance(r, dict)
        or not isinstance(r.get('prompt'), str)
        or not isinstance(r.get('answer'), str)
        for r in rows
    ):
        raise ValueError('JSONL requires string prompt and answer fields')
    return rows

class Memory:
    """External lexical retrieval, not neural weight learning. Explicit writes only."""
    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.execute('CREATE TABLE IF NOT EXISTS episodes (text TEXT UNIQUE)')
    def add(self, text):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO episodes VALUES (?)', (text,))
    def retrieve(self, query, limit=2):
        words = set(re.findall(r'\w+', query.lower()))
        ranked = []
        for (text,) in self.db.execute('SELECT text FROM episodes'):
            terms = set(re.findall(r'\w+', text.lower()))
            score = len(words & terms) / max(len(words | terms), 1)
            if score:
                ranked.append((score, text))
        return [text for _, text in sorted(ranked, reverse=True)[:limit]]
    def close(self):
        self.db.close()
