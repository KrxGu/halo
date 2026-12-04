"""usage: fuzz.py gen|run|cmp ... ; run = one process, cwd = the tree under test"""
import glob, json, os, pickle, random, sys, unicodedata
sys.path.insert(0, os.getcwd())
W = "/tmp/fuzz"; os.makedirs(W, exist_ok=True)

def models():
    import yaml
    out = {}
    for r in yaml.safe_load(open("/root/ws/scripts/benchmarks/reference/rows.yaml"))["rows"]:
        if r["id"].endswith("-tokenization-cpu16"): out[r["id"][:-len("-tokenization-cpu16")]] = r["model"]
    return out

def mdir(m):
    from huggingface_hub import snapshot_download
    return snapshot_download(m["id"], revision=m["revision"], ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "original/*", "metal/*"])

def gen(name, m):
    from transformers import AutoTokenizer
    import pyarrow as pa, pyarrow.parquet as pq
    rng = random.Random(7); tok = AutoTokenizer.from_pretrained(mdir(m))
    special = sorted(set(tok.all_special_tokens) | set(tok.get_added_vocab()))
    R = [(0x20, 0x7e), (0xa0, 0x24f), (0x300, 0x36f), (0x370, 0x5ff), (0x600, 0x6ff), (0x900, 0xdff), (0xe00, 0xe7f), (0x1100, 0x11ff), (0x2000, 0x206f),
         (0x2070, 0x2bff), (0x3000, 0x30ff), (0x4e00, 0x9fff), (0xac00, 0xd7a3), (0xe000, 0xe0ff), (0xfb00, 0xfdff), (0xfe00, 0xfeff), (0xff00, 0xffef),
         (0x1d400, 0x1d7ff), (0x1f300, 0x1faff), (0x20000, 0x200ff), (0xe0000, 0xe007f), (1, 0x1f), (0x7f, 0x9f)]
    ch = lambda: chr(rng.randint(*rng.choice(R)))
    ws = [" ", "  ", "\n", "\n\n", "\t", "\r\n", "\r", " ", "　", " ", "​", "﻿", "\x0b", "\x0c", "\x85"]
    bits = ["'s", "'S", "’s", "'ll", "'LL", "don't", "I'VE", "12345678901234567890", "3.14", "1,000,000", "http://a.b/c?d=e&f=%20", "x_y-z", "!!!???", "...", "\U0001f469‍\U0001f469‍\U0001f467", "\U0001f1ee\U0001f1f3", "é", "é", "ﬁ", "ẞ", "İ", "def f(x):\n    return x", "</s>", "<s>", "<|endoftext|>", "الع", "กำ"]
    d = []
    d += ["".join(ch() for _ in range(rng.randint(1, 200))) for _ in range(10000)]
    d += ["".join(rng.choice([ch(), rng.choice(ws), rng.choice(bits), rng.choice("abcXYZ 019")]) for _ in range(rng.randint(1, 120))) for _ in range(9000)]
    d += ["".join(rng.choice(ws) for _ in range(rng.randint(1, 30))) for _ in range(1000)]
    d += ["".join(rng.choice([rng.choice(special), rng.choice(special)[:-1], rng.choice(ws), "word", ch()]) for _ in range(rng.randint(1, 25))) for _ in range(3000)]
    f = glob.glob("/mnt/halo/ref-q/data/samples/HuggingFaceFW--fineweb-edu*.parquet")
    real = pq.ParquetFile(f[0]).read_row_group(0, columns=["text"])["text"].slice(0, 6000).to_pylist() if f else []
    for t in real:
        t = list(t[:6000])
        for _ in range(8): t.insert(rng.randrange(len(t) + 1), rng.choice([ch(), rng.choice(ws), rng.choice(bits)]))
        d.append(unicodedata.normalize(rng.choice(["NFC", "NFD", "NFKC", "NFKD"]), "".join(t)))
    d += ["a" * 100000, " " * 50000, "\n" * 50000, "word " * 40000, "0123456789" * 10000, "日本" * 30000, "ab" * 50000, "!?" * 30000, "\U0001f680" * 20000,
          "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(100000)), "é" * 20000]
    d = [x.replace("\0", "") for x in d]
    for _ in range(300): d.insert(rng.randrange(len(d)), rng.choice(["", None]))
    rng.shuffle(d)
    pq.write_table(pa.table({"text": pa.array(d, pa.string())}), f"{W}/{name}.parquet", row_group_size=10**7)
    pickle.dump([x for x in d if x], open(f"{W}/{name}.docs", "wb"))
    print("GEN", name, len(d), "docs,", len(real), "from real text,", len(special), "special tokens", flush=True)

CFG = {"full": dict(max_length=1000000, pack_sequences=False, append_eos=False), "trunc_eos": dict(max_length=64, pack_sequences=False, append_eos=True),
       "pack": dict(max_length=4096, pack_sequences=True, append_eos=True)}

def run(side, name, m, which):
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer
    from halo.data.preprocessed.tokenization import tokenize_dataset
    c = PreprocessingConfig(model_name_or_path=mdir(m), mode="text", num_proc=16, tokenizer_backend="hf", **CFG[which])
    tok = load_tokenizer(c)
    ds = load_input_dataset(PrepareDatasetArguments(input=f"{W}/{name}.parquet", output="unused"))["train"]
    fused = getattr(ds, "_halo_fused", None) is not None
    out = tokenize_dataset(ds, tok, c, "train")
    pickle.dump((fused, [list(x) for x in out["input_ids"]]), open(f"{W}/{name}.{which}.{side}", "wb"))

def cmp(name, which):
    try: (_, a), (fused, b) = (pickle.load(open(f"{W}/{name}.{which}.{s}", "rb")) for s in ("base", "head"))
    except Exception as e: print("CMP", name, which, "MISSING", repr(e)[:200], flush=True); return
    docs = pickle.load(open(f"{W}/{name}.docs", "rb"))
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    print("CMP", name, which, "fused" if fused else "NOT-FUSED", "rows", len(a), len(b), "tokens", sum(map(len, a)), "MISMATCH" if bad or len(a) != len(b) else "identical", len(bad), flush=True)
    for i in bad[:3]:
        k = next((j for j, (x, y) in enumerate(zip(a[i], b[i])) if x != y), min(len(a[i]), len(b[i])))
        print("   row", i, "len", len(a[i]), len(b[i]), "at", k, a[i][k:k+5], b[i][k:k+5], ascii(docs[i][:100]) if len(docs) == len(a) else "", flush=True)

M = models(); cmd = sys.argv[1]
if __name__ == "__main__":
    if cmd == "names": print(*M)
    elif cmd == "gen": gen(sys.argv[2], M[sys.argv[2]])
    elif cmd == "run": run(sys.argv[2], sys.argv[3], M[sys.argv[3]], sys.argv[4])
    elif cmd == "cmp": cmp(sys.argv[2], sys.argv[3])
