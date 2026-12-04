"""usage: jsondiff.py MODEL. Prints the paths where the loaded tokenizer's JSON differs from its tokenizer.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]; _a = sys.argv; sys.argv = ["fuzz", "names"]
import fuzz
sys.argv = _a
from transformers import AutoTokenizer
d = fuzz.mdir(fuzz.M[name]); a = json.load(open(os.path.join(d, "tokenizer.json"), encoding="utf-8"))
b = json.loads(AutoTokenizer.from_pretrained(d).backend_tokenizer.to_str())
def walk(x, y, p):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if k not in x: print("DIFF", name, p + "/" + k, "only loaded:", json.dumps(y[k])[:80])
            elif k not in y: print("DIFF", name, p + "/" + k, "only file:", json.dumps(x[k])[:80])
            else: walk(x[k], y[k], p + "/" + k)
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f"{p}[{i}]")
    elif x != y: print("DIFF", name, p, json.dumps(x)[:80], "->", json.dumps(y)[:80])
walk(a, b, "")
print("DONE", name)
