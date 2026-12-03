"""Box check: gigatoken (the image's version) with and without the awkward stand-in: same ids, and the import avoided."""
import glob, os, sys, time

import numpy as np

tok = os.path.dirname(sorted(glob.glob("/mnt/halo/hf/**/tokenizer.json", recursive=True), key=os.path.getsize)[-1])
import gigatoken  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from halo.model_loading.tokenizer_backend import _GigatokenIdsEncoder  # noqa: E402

print("gigatoken", gigatoken.__version__ if hasattr(gigatoken, "__version__") else "?", flush=True)
enc = _GigatokenIdsEncoder(AutoTokenizer.from_pretrained(tok))
texts = ["hello world " * 50, "a", "x y z " * 300, "日本語 🚀 café\n\n"] * 500
t0 = time.perf_counter(); flat, counts = enc.encode_flat(texts); stub_s = time.perf_counter() - t0
print("stub flat", round(stub_s, 3), flat.dtype, counts.dtype, "awkward loaded:", "awkward" in sys.modules)
t0 = time.perf_counter(); import awkward as ak; print("import awkward", round(time.perf_counter() - t0, 3))
res = enc._encoder.encode_batch(texts)
assert np.array_equal(flat, np.asarray(ak.flatten(res))) and np.array_equal(counts, np.asarray(ak.num(res)))
assert [list(map(int, x)) for x in ak.to_list(res)] == enc(texts)
print("ids equal with and without the stand-in")
