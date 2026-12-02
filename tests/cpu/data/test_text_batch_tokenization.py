#!/usr/bin/env python
"""Raw-text tokenization in batches: the fast tokenizer's Rust batch encoder gives the ids of a per-text
``tokenizer(text, add_special_tokens=False, truncation=False)`` call whatever state the backend was left in, any other
tokenizer is called per text, and ``tokenize_dataset`` drops the documents a per-row map would reject, in order."""

import pickle
import random

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import resolve_text_ids_encoder

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "Ünïcodé", "🚀", "tab\there", "new\nline", "  spaced  "]
EOS = "<eos>"
SPECIAL = "<special>"


def _texts(rows: int) -> list[str]:
    rng = random.Random(0)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randrange(1, 40))) for _ in range(rows)]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.fixture(scope="module")
def tokenizer():
    """A byte-level BPE tokenizer trained here, with a special token the texts spell out; no network."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=[EOS, "<pad>", SPECIAL], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_texts(200), trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token=EOS, pad_token="<pad>", additional_special_tokens=[SPECIAL]
    )


def _called_ids(tokenizer, texts: list[str]) -> list[list[int]]:
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_fast_encoder_matches_the_call_after_any_backend_state(tokenizer, split_special_tokens):
    """Truncation and padding left on the backend, and the special-token split, read as the call reads them."""
    texts = [*_texts(64), f"before {SPECIAL} after", SPECIAL, " ", "x" * 500]
    tokenizer.split_special_tokens = split_special_tokens
    expected = _called_ids(tokenizer, texts)
    tokenizer.backend_tokenizer.enable_truncation(4)
    tokenizer.backend_tokenizer.enable_padding(length=64)
    try:
        assert resolve_text_ids_encoder(tokenizer)(texts) == expected
    finally:
        tokenizer.backend_tokenizer.no_truncation()
        tokenizer.backend_tokenizer.no_padding()
        tokenizer.split_special_tokens = False
    assert any(len(ids) > 4 for ids in expected)


def test_fast_encoder_skips_the_call(tokenizer, monkeypatch):
    """A stock fast tokenizer encodes through its backend, never through its own call path."""

    def refuse(*args, **kwargs):
        raise AssertionError("the fast encoder called the tokenizer")

    encode = resolve_text_ids_encoder(tokenizer)
    monkeypatch.setattr(PreTrainedTokenizerFast, "_encode_plus", refuse)
    assert encode(["alpha beta"]) == [tokenizer.backend_tokenizer.encode("alpha beta", add_special_tokens=False).ids]


def test_overridden_call_path_is_called_per_text(tokenizer):
    """A class that changes its call path keeps its own ids: the encoder calls it."""

    class Reversed(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            encoding = super()._encode_plus(*args, **kwargs)
            encoding["input_ids"] = encoding["input_ids"][::-1]
            return encoding

    reversed_tokenizer = Reversed(tokenizer_object=tokenizer.backend_tokenizer, eos_token=EOS)
    texts = _texts(8)
    assert resolve_text_ids_encoder(reversed_tokenizer)(texts) == _called_ids(reversed_tokenizer, texts)
    assert _called_ids(reversed_tokenizer, texts) != _called_ids(tokenizer, texts)


def test_gigatoken_encoder_matches_the_backend_and_pickles(tokenizer):
    """Installed gigatoken is chosen, returns the HF backend's ids and rebuilds in a map worker."""
    pytest.importorskip("gigatoken")
    texts = [*_texts(64), f"before {SPECIAL} after", SPECIAL, " ", "x" * 500]
    encode = resolve_text_ids_encoder(tokenizer)
    assert isinstance(encode, tokenizer_backend._GigatokenIdsEncoder)
    expected = _called_ids(tokenizer, texts)
    assert encode(texts) == expected
    assert pickle.loads(pickle.dumps(encode))(texts) == expected


def test_encoder_falls_back_when_gigatoken_is_absent(tokenizer, monkeypatch):
    monkeypatch.setattr(tokenizer_backend, "gigatoken", None)
    texts = _texts(16)
    encode = resolve_text_ids_encoder(tokenizer)
    assert not isinstance(encode, tokenizer_backend._GigatokenIdsEncoder)
    assert encode(texts) == _called_ids(tokenizer, texts)


def test_encoder_falls_back_when_gigatoken_ids_differ(tokenizer, monkeypatch, caplog):
    """A divergent id on any probe keeps the HF ids, with a warning."""
    pytest.importorskip("gigatoken")
    real_call = tokenizer_backend._GigatokenIdsEncoder.__call__

    def shifted(self, texts):
        return [[*ids[:-1], ids[-1] + 1] if ids else ids for ids in real_call(self, texts)]

    monkeypatch.setattr(tokenizer_backend._GigatokenIdsEncoder, "__call__", shifted)
    texts = _texts(16)
    with caplog.at_level("WARNING"):
        encode = resolve_text_ids_encoder(tokenizer)
    assert "differ" in caplog.text
    assert not isinstance(encode, tokenizer_backend._GigatokenIdsEncoder)
    assert encode(texts) == _called_ids(tokenizer, texts)


def test_encoder_falls_back_when_gigatoken_raises(tokenizer, monkeypatch):
    class Broken:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("unsupported tokenizer")

    monkeypatch.setattr(tokenizer_backend, "gigatoken", type("Module", (), {"Tokenizer": Broken}))
    texts = _texts(16)
    assert resolve_text_ids_encoder(tokenizer)(texts) == _called_ids(tokenizer, texts)


def test_encoder_skips_gigatoken_when_special_tokens_split(tokenizer):
    tokenizer.split_special_tokens = True
    try:
        encode = resolve_text_ids_encoder(tokenizer)
        assert not isinstance(encode, tokenizer_backend._GigatokenIdsEncoder)
        assert encode([f"a {SPECIAL} b"]) == _called_ids(tokenizer, [f"a {SPECIAL} b"])
    finally:
        tokenizer.split_special_tokens = False


def _list_path_batch(tokenizer, texts, *, cap, add_eos):
    """The batch as plain Python lists: the ids of a per-text call, cut to ``cap``, a trailing EOS, empties dropped."""
    input_ids = []
    for ids in _called_ids(tokenizer, [t for t in texts if isinstance(t, str) and t]):
        ids = ids[:cap]
        if add_eos:
            ids.append(tokenizer.eos_token_id)
        if ids:
            input_ids.append(ids)
    return {"input_ids": input_ids, "attention_mask": [[1] * len(ids) for ids in input_ids]}


def _reversed_tokenizer(tokenizer):
    class Reversed(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            encoding = super()._encode_plus(*args, **kwargs)
            encoding["input_ids"] = encoding["input_ids"][::-1]
            return encoding

    return Reversed(tokenizer_object=tokenizer.backend_tokenizer, eos_token=EOS)


@pytest.mark.parametrize("fallback", [False, True], ids=["fast_encoder", "per_text_fallback"])
@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("add_eos", [True, False])
@pytest.mark.parametrize(
    "texts", [[*_texts(40), "", None, 7, "x" * 300], ["", None], []], ids=["mixed", "all_empty", "none"]
)
def test_text_batch_processor_matches_the_list_path(tokenizer, fallback, truncate, add_eos, texts):
    """The Arrow batch holds the list path's ids, mask and row order, as ``list<int64>`` columns, even when empty."""
    tokenizer = _reversed_tokenizer(tokenizer) if fallback else tokenizer
    process = build_text_batch_processor(
        resolve_text_ids_encoder(tokenizer),
        tokenizer.eos_token_id,
        max_length=16,
        append_eos=add_eos,
        truncate=truncate,
    )
    table = process({"text": texts})
    cap = (15 if add_eos else 16) if truncate else None
    expected = _list_path_batch(tokenizer, texts, cap=cap, add_eos=add_eos)
    assert isinstance(table, pa.Table)
    assert table.schema == pa.schema([("input_ids", pa.list_(pa.int64())), ("attention_mask", pa.list_(pa.int64()))])
    assert table.to_pydict() == expected


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("num_proc", [1, 3])
def test_tokenize_dataset_text_keeps_the_per_row_rows(tokenizer, pack_sequences, num_proc):
    """Every kept document in order, with its cap and EOS; empty and missing texts dropped; int64 columns."""
    max_length = 16
    texts = _texts(300)
    for index in range(0, 300, 7):
        texts[index] = "" if index % 2 else None
    dataset = Dataset.from_dict({"text": texts, "other": list(range(300))})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=max_length,
        num_proc=num_proc,
        pack_sequences=pack_sequences,
    )

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    cap = None if pack_sequences else max_length - 1
    expected = [ids[:cap] + [tokenizer.eos_token_id] for ids in _called_ids(tokenizer, [t for t in texts if t])]
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    for column in ("input_ids", "attention_mask"):
        assert tokenized.data.schema.field(column).type == pa.list_(pa.int64())


def test_tokenize_dataset_text_all_rejected_batch_casts(tokenizer):
    """A worker whose batches drop every document still casts against the real shards."""
    dataset = Dataset.from_dict({"text": [""] * 2500 + ["alpha beta"] * 500})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    assert len(tokenized) == 500


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
