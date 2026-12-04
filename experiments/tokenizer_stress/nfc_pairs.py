"""usage: nfc_pairs.py MODEL   (cwd = repo root, on a box). Targeted normalization stress: every combining mark (and the unassigned code
points of recent combining-mark blocks) in every pair after a starter, precomposed characters, their decompositions and every starter
that composes, in sequence; the HF tokenizer's ids against the native encoder's. Prints the number of differing documents and the
distinct (code point, code point) pairs involved."""
import itertools, os, random, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]
_argv = sys.argv; sys.argv = ["fuzz", "names"]
import fuzz
sys.argv = _argv
import numpy as np
from transformers import AutoTokenizer
from halo.data.pipeline.native_library import load_native
d = fuzz.mdir(fuzz.M[name]); tok = AutoTokenizer.from_pretrained(d); bt = tok.backend_tokenizer
def compact(j):
    out, ins, esc = [], False, False
    for c in j:
        if ins: esc, ins = (not esc and c == "\\"), (esc or c != '"')
        elif c in " \n\r\t": continue
        else: ins = c == '"'
        out.append(c)
    return "".join(out)
enc = load_native("fused_tokenize").start_build(os.path.join(d, "tokenizer.json")).finish(compact(open(os.path.join(d, "tokenizer.json"), encoding="utf-8").read()))
RANGES = [(0x300, 0x36f), (0x483, 0x489), (0x591, 0x5bd), (0x5bf, 0x5c7), (0x610, 0x61a), (0x64b, 0x65f), (0x670, 0x670), (0x6d6, 0x6ed), (0x711, 0x711), (0x730, 0x74a),
          (0x7eb, 0x7f3), (0x7fd, 0x7fd), (0x816, 0x82d), (0x859, 0x85b), (0x897, 0x89f), (0x8ca, 0x8ff), (0x900, 0xdff), (0xe31, 0xe3a), (0xe47, 0xe4e), (0xeb1, 0xebc), (0xec8, 0xece),
          (0xf18, 0xf19), (0xf35, 0xf39), (0xf71, 0xf84), (0xf86, 0xfbc), (0x1037, 0x103a), (0x135d, 0x135f), (0x1714, 0x1734), (0x17c9, 0x17d3), (0x18a9, 0x18a9), (0x1939, 0x193b),
          (0x1a17, 0x1a1b), (0x1a60, 0x1a7f), (0x1ab0, 0x1aff), (0x1b34, 0x1b44), (0x1b6b, 0x1b73), (0x1baa, 0x1bab), (0x1be6, 0x1bf3), (0x1c37, 0x1c37), (0x1cd0, 0x1cff), (0x1dc0, 0x1dff),
          (0x20d0, 0x20ff), (0x2cef, 0x2cf1), (0x2d7f, 0x2d7f), (0x2de0, 0x2dff), (0x302a, 0x302f), (0x3099, 0x309a), (0xa66f, 0xa66f), (0xa674, 0xa67d), (0xa69e, 0xa69f), (0xa6f0, 0xa6f1),
          (0xa806, 0xa806), (0xa82c, 0xa82c), (0xa8c4, 0xa8c4), (0xa8e0, 0xa8f1), (0xa92b, 0xa92d), (0xa953, 0xa953), (0xa9b3, 0xa9b3), (0xa9c0, 0xa9c0), (0xaab0, 0xaabf), (0xaaf6, 0xaaf6),
          (0xabed, 0xabed), (0xfb1e, 0xfb1e), (0xfe20, 0xfe2f), (0x101fd, 0x101fd), (0x102e0, 0x102e0), (0x10376, 0x1037a), (0x10a0d, 0x10a3f), (0x10ae5, 0x10ae6), (0x10d24, 0x10d27),
          (0x10d69, 0x10d6d), (0x10eab, 0x10eac), (0x10efc, 0x10eff), (0x10f46, 0x10f50), (0x10f82, 0x10f85), (0x11000, 0x11fff), (0x16ac0, 0x16b36), (0x16d40, 0x16d7f),
          (0x16f4f, 0x16f4f), (0x16f8f, 0x16f92), (0x16ff0, 0x16ff1), (0x1bc9d, 0x1bc9e), (0x1cf00, 0x1cf46), (0x1d165, 0x1d1ad), (0x1d242, 0x1d244), (0x1e000, 0x1e02a), (0x1e08f, 0x1e08f),
          (0x1e130, 0x1e136), (0x1e2ae, 0x1e2ae), (0x1e2ec, 0x1e2ef), (0x1e4ec, 0x1e4ef), (0x1e5ee, 0x1e5ef), (0x1e8d0, 0x1e8d6), (0x1e944, 0x1e94a)]
cand = [c for a, b in RANGES for c in range(a, b + 1)]
marks = [chr(c) for c in cand if unicodedata.combining(chr(c)) or unicodedata.category(chr(c)) in ("Mn", "Me", "Cn") or 0xd7b0 <= c]
marks = [m for m in marks if not 0xd800 <= ord(m) <= 0xdfff]
print("MODEL", name, "marks", len(marks), "ccc>0 (py15)", sum(1 for m in marks if unicodedata.combining(m)), flush=True)
pre = [chr(c) for c in range(0x80, 0x30000) if unicodedata.decomposition(chr(c)) and not unicodedata.decomposition(chr(c)).startswith("<")]
firsts = sorted({chr(int(unicodedata.decomposition(p).split()[0], 16)) for p in pre})
rng = random.Random(3)
docs = ["a" + x + y for x in marks for y in marks]
docs += [s + m for s in firsts for m in marks]
docs += [p + m for p in pre for m in rng.sample(marks, 3)]
docs += [unicodedata.normalize("NFD", p) + m for p in pre for m in rng.sample(marks, 3)]
docs += ["".join(rng.choice(marks + firsts + ["a", " ", "\n"]) for _ in range(rng.randint(2, 8))) for _ in range(300000)]
docs += [chr(c) + "e" + chr(c) for c in range(0x110000) if not 0xd800 <= c <= 0xdfff and c != 0]
print("DOCS", len(docs), "pre", len(pre), "firsts", len(firsts), flush=True)
bad = []
for lo in range(0, len(docs), 100000):
    part = docs[lo:lo + 100000]
    ref = [e.ids for e in bt.encode_batch(part, add_special_tokens=False)]
    flat, counts = enc.encode_texts(part); ends = np.cumsum(counts)
    bad += [part[i] for i in range(len(part)) if flat[ends[i] - counts[i]:ends[i]].tolist() != ref[i]]
print("RESULT", name, "docs", len(docs), "mismatched", len(bad), flush=True)
pairs = {}
for t in bad: pairs.setdefault(" ".join(f"U+{ord(c):04X}" for c in t[:4]), 0); pairs[" ".join(f"U+{ord(c):04X}" for c in t[:4])] += 1
print("PAIRS", len(pairs), list(pairs.items())[:12], flush=True)
bymark = {}
for t in bad:
    ch = [c for c in t if ord(c) > 127]
    for c in ch: bymark[c] = bymark.get(c, 0) + 1
print("CHARS", " ".join(f"U+{ord(c):04X}:{n}" for c, n in sorted(bymark.items(), key=lambda kv: -kv[1])[:30]), flush=True)
