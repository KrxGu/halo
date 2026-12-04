"""usage: big.py base|head MODEL FILE | big.py cmp MODEL. The token ids halo's tokenize_dataset makes for a whole parquet file (cwd = the
tree under test), saved as int32 under /mnt/halo/wilhand/out; cmp compares the two sides exactly and reports the first differing rows."""
import os, sys, time
sys.path.insert(0, os.getcwd())
O = "/mnt/halo/wilhand/out"; os.makedirs(O, exist_ok=True)
side, name = sys.argv[1], sys.argv[2]
_a = sys.argv; sys.argv = ["fuzz", "names"]; sys.path.insert(0, "/root/ws/experiments/tokenizer_stress")
import fuzz
sys.argv = _a
import numpy as np
if side == "cmp":
    la, lb = (np.load(f"{O}/{name}.{s}.len.npy") for s in ("base", "head"))
    a, b = (np.load(f"{O}/{name}.{s}.ids.npy", mmap_mode="r") for s in ("base", "head"))
    same = la.shape == lb.shape and bool((la == lb).all()) and a.shape == b.shape
    bad = 0 if same else -1
    if same:
        for lo in range(0, len(a), 1 << 26):
            if not np.array_equal(a[lo:lo + (1 << 26)], b[lo:lo + (1 << 26)]): bad += 1
    print("BIG", name, "rows", len(la), len(lb), "tokens", int(a.shape[0]), int(b.shape[0]), "IDENTICAL" if same and bad == 0 else f"MISMATCH chunks={bad} lengths_equal={same}", flush=True)
    for s in ("base", "head"):
        for k in ("ids", "len"): os.remove(f"{O}/{name}.{s}.{k}.npy")
    sys.exit(0)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
c = PreprocessingConfig(model_name_or_path=fuzz.mdir(fuzz.M[name]), mode="text", num_proc=16, tokenizer_backend="hf", max_length=1000000, pack_sequences=False, append_eos=False)
t0 = time.perf_counter()
tok = load_tokenizer(c)
ds = load_input_dataset(PrepareDatasetArguments(input=sys.argv[3], output="unused"))["train"]
fused = getattr(ds, "_halo_fused", None) is not None
out = tokenize_dataset(ds, tok, c, "train")
col = out["input_ids"]
lens, ids = [], []
for ch in col.data.chunks if hasattr(col, "data") else col.chunks:
    lens.append(np.diff(ch.offsets.to_numpy()).astype(np.int64)); v = ch.flatten().to_numpy(zero_copy_only=False); assert v.max() < 2**31; ids.append(v.astype(np.int32))
np.save(f"{O}/{name}.{side}.len.npy", np.concatenate(lens)); np.save(f"{O}/{name}.{side}.ids.npy", np.concatenate(ids))
print("BIGRUN", side, name, "fused" if fused else "NOT-FUSED", "rows", len(col), "tokens", sum(len(i) for i in ids), f"{time.perf_counter() - t0:.0f}s", flush=True)
