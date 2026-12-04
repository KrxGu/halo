"""usage: diag.py MODEL [DOCS_NAME]   (cwd = repo root, on a box). Generates fuzz.py's documents, encodes them with the HF tokenizer
and with the native encoder, and explains each differing document: code points at the first difference and which step differs."""
import os, pickle, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]
_argv = sys.argv; sys.argv = ["fuzz", "names"]
import fuzz
sys.argv = _argv
import numpy as np, tokenizers
from transformers import AutoTokenizer
from halo.data.pipeline.native_library import load_native
m = fuzz.M[name]
if not os.path.exists(f"{fuzz.W}/{name}.docs"): fuzz.gen(name, m)
docs = pickle.load(open(f"{fuzz.W}/{name}.docs", "rb"))
d = fuzz.mdir(m)
tok = AutoTokenizer.from_pretrained(d)
bt = tok.backend_tokenizer
print("MODEL", name, "tokenizers", tokenizers.__version__, "python unicode", unicodedata.unidata_version, "docs", len(docs), flush=True)
native = load_native("fused_tokenize")
b = native.start_build(os.path.join(d, "tokenizer.json"))
def compact(j):
    out, ins, esc = [], False, False
    for c in j:
        if ins: esc, ins = (not esc and c == "\\"), (esc or c != '"')
        elif c in " \n\r\t": continue
        else: ins = c == '"'
        out.append(c)
    return "".join(out)
enc = b.finish(compact(open(os.path.join(d, "tokenizer.json"), encoding="utf-8").read()))  # the file itself, whatever the loaded tokenizer differs in
ref = [e.ids for e in bt.encode_batch(docs, add_special_tokens=False)]
flat, counts = enc.encode_texts(docs)
ends = np.cumsum(counts)
got = [flat[e - c:e].tolist() for e, c in zip(ends, counts)]
assert len(got) == len(ref)
bad = [i for i in range(len(docs)) if got[i] != ref[i]]
print("RESULT", name, "docs", len(docs), "mismatched", len(bad), flush=True)
norm = bt.normalizer
for i in bad:
    doc = docs[i]; r, g = ref[i], got[i]
    k = next((j for j, (x, y) in enumerate(zip(r, g)) if x != y), min(len(r), len(g)))
    e = bt.encode(doc, add_special_tokens=False)
    lo = e.offsets[min(k, len(e.offsets) - 1)][0] if e.offsets else 0
    ctx = doc[max(0, lo - 6):lo + 10]
    hfn = norm.normalize_str(doc) if norm else doc
    # step test: feed native the HF-normalized text; and compare HF's normalizer with python's
    g2 = enc.encode_texts([hfn])
    g2 = g2[0][:g2[1][0]].tolist()
    pyn = {f: unicodedata.normalize(f, doc) for f in ("NFC", "NFD", "NFKC", "NFKD")}
    stage = "normalize" if g2 == r else "split/merge"
    print(f"DIFF doc {i} len {len(doc)} ref {len(r)} got {len(g)} first_diff_tok {k} ref {r[k:k+4]} got {g[k:k+4]} stage={stage} "
          f"hf_norm==pyNFC {hfn == pyn['NFC']} hf_norm==doc {hfn == doc}")
    print("   ctx", " ".join(f"U+{ord(c):04X}/ccc{unicodedata.combining(c)}/{unicodedata.category(c)}" for c in ctx))
    # smallest culprit: shrink the doc while still differing
    cur = doc
    while len(cur) > 1:
        for cut in (len(cur) // 2, len(cur) // 4, 1):
            if cut < 1: continue
            moved = False
            for cand in (cur[cut:], cur[:-cut]):
                if not cand: continue
                a = bt.encode(cand, add_special_tokens=False).ids; f2, c2 = enc.encode_texts([cand])
                if a != f2[:c2[0]].tolist(): cur = cand; moved = True; break
            if moved: break
        else: break
    print("   minimal", len(cur), " ".join(f"U+{ord(c):04X}" for c in cur[:30]), "hf", bt.encode(cur, add_special_tokens=False).ids[:12],
          "native", [int(x) for x in enc.encode_texts([cur])[0][:12]], flush=True)
