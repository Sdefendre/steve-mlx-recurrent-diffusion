"""Rewrite absolute paths in binding/ logs and results to repo-relative form (run before every commit)."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = os.path.expanduser("~")
pat = re.compile(r"/(?:Users|home)/[^/\s\"']+")
n = 0
for p in list((ROOT / "binding" / "logs").glob("*")) + list((ROOT / "binding" / "results").glob("*")) + list((ROOT / "binding" / "checkpoints").glob("*/binding_meta.json")):
    if not p.is_file() or p.suffix not in {".log", ".out", ".json", ".jsonl", ".md", ".txt"}:
        continue
    s = p.read_text(errors="replace")
    t = s.replace(str(ROOT), ".").replace(HOME, "~")
    t = pat.sub("~", t)
    if t != s:
        p.write_text(t)
        n += 1
print(f"scrubbed {n} file(s)")
