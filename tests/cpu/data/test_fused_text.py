#!/usr/bin/env python
"""The fused text bake (native parquet decode + one-buffer gigatoken encode): over synthetic parquet files its ids are
the ordinary load-and-tokenize path's, and every file shape the native decoder does not read falls back to that path."""

import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.pipeline import fused_text
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.native_library import load_native
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend

pytestmark = pytest.mark.skipif(
    load_native("fused_tokenize") is None or tokenizer_backend.gigatoken is None,
    reason="needs the built fused_tokenize extension and gigatoken",
)

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "Ünïcodé", "🚀", "tab\there", "new\nline", "  spaced  ", "日本語"]
EOS = "<eos>"


def _texts(rows: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randrange(1, 60))) for _ in range(rows)]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    monkeypatch.setattr(fused_text, "_handoff", fused_text._Handoff())
    monkeypatch.setenv("HALO_FUSED_TEXT", "1")  # the tests that bake the ordinary way set it to 0


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=[EOS, "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_texts(200, seed=1), trainer)
    path = tmp_path_factory.mktemp("tok")
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>").save_pretrained(path)
    return str(path)


def _write(path, docs, **kwargs):
    table = pa.table({"id": [str(i) for i in range(len(docs))], "text": pa.array(docs, pa.string())})
    pq.write_table(table, path, **kwargs)
    return str(path)


def _config(tokenizer_dir, **knobs):
    return PreprocessingConfig(
        model_name_or_path=tokenizer_dir, mode="text", max_length=64, num_proc=2, tokenizer_backend="hf", **knobs
    )


def _bake(path, config, monkeypatch, fused: bool):
    """``(ids, mask, fused_load_ran)`` of ``load_tokenizer``, ``load_input_dataset``, ``tokenize_dataset`` in order."""
    monkeypatch.setenv("HALO_FUSED_TEXT", "1" if fused else "0")
    tokenizer = load_tokenizer(config)
    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output="unused"))["train"]
    ran = getattr(loaded, "_halo_fused", None) is not None
    out = tokenize_dataset(loaded, tokenizer, config, "train")
    return out["input_ids"], out["attention_mask"] if "attention_mask" in out.column_names else None, ran


def _assert_same_as_ordinary(path, config, monkeypatch, *, fused_expected: bool):
    ids, mask, ran = _bake(path, config, monkeypatch, fused=True)
    ref_ids, ref_mask, ref_ran = _bake(path, config, monkeypatch, fused=False)
    assert ran is fused_expected and not ref_ran
    assert ids == ref_ids
    assert mask == (
        None if fused_expected and config.pack_sequences else ref_mask
    )  # the fused packed bake has no mask
    assert ids


def _mixed_docs():
    docs = _texts(300)
    docs[3] = ""
    docs[10] = None
    docs[11] = None
    docs[50] = "x" * 5000  # over max_length: truncated, or kept whole when packing
    docs[51] = "Ünïcodé 🚀 日本語 " * 40
    docs[120:140] = ["repeated document"] * 20  # a dictionary-encodable run
    return docs


@pytest.mark.parametrize("pack", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
def test_mixed_documents_match_the_ordinary_path(tmp_path, tokenizer_dir, monkeypatch, pack, append_eos):
    path = _write(tmp_path / "a.parquet", _mixed_docs(), data_page_size=4096)  # many pages
    config = _config(tokenizer_dir, pack_sequences=pack, append_eos=append_eos)
    _assert_same_as_ordinary(path, config, monkeypatch, fused_expected=True)


def test_dictionary_encoded_pages(tmp_path, tokenizer_dir, monkeypatch):
    docs = [f"doc {i % 7} " + "word " * (i % 5) for i in range(500)]  # few distinct values: one dictionary
    path = _write(tmp_path / "d.parquet", docs, use_dictionary=True)
    assert "RLE_DICTIONARY" in str(pq.ParquetFile(path).metadata.row_group(0).column(1).encodings)
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)


def test_dictionary_that_falls_back_to_plain_mid_column(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "p.parquet", _texts(2000, seed=5), dictionary_pagesize_limit=2048, data_page_size=2048)
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)


def test_uncompressed_column_is_read(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "u.parquet", _mixed_docs(), compression="none")
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)


def test_text_as_the_only_column(tmp_path, tokenizer_dir, monkeypatch):
    path = str(tmp_path / "o.parquet")
    pq.write_table(pa.table({"text": pa.array(_mixed_docs(), pa.string())}), path)
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)


def test_every_document_null_or_empty_still_fails_like_the_ordinary_path(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "e.parquet", ["", None, ""])
    for fused in (True, False):
        with pytest.raises(ValueError, match="dropped"):
            _bake(path, _config(tokenizer_dir), monkeypatch, fused=fused)


@pytest.mark.parametrize(
    ("name", "docs", "kwargs"),
    [
        ("nul_byte", [*_texts(50), "a\0b", *_texts(50, seed=3)], {}),
        ("gzip", _texts(100), {"compression": "gzip"}),
        ("page_v2", _texts(100), {"data_page_version": "2.0"}),
    ],
)
def test_unsupported_files_fall_back(tmp_path, tokenizer_dir, monkeypatch, name, docs, kwargs):
    path = _write(tmp_path / f"{name}.parquet", docs, **kwargs)
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=False)


def _write_groups(path, groups, **kwargs):
    """One row group per list of documents, empty lists included."""
    schema = pa.schema([("id", pa.string()), ("text", pa.string())])
    with pq.ParquetWriter(path, schema, **kwargs) as writer:
        for docs in groups:
            ids = pa.array([str(i) for i in range(len(docs))], pa.string())
            writer.write_table(pa.table({"id": ids, "text": pa.array(docs, pa.string())}, schema=schema))
    return str(path)


def _mixed_groups():
    """Row groups of very different sizes and encodings: one row, empty, nulls only, dictionary, plain, large."""
    return [
        ["a single row"],
        [],
        [None, None, None],
        ["repeated document"] * 400 + ["other"] * 100,  # dictionary
        _texts(700, seed=7),  # mostly distinct: plain after the dictionary overflows
        _mixed_docs(),
        ["", "x"],
    ]


@pytest.mark.parametrize("pack", [True, False])
def test_many_row_groups_match_the_ordinary_path(tmp_path, tokenizer_dir, monkeypatch, pack):
    path = _write_groups(tmp_path / "g.parquet", _mixed_groups(), dictionary_pagesize_limit=2048, data_page_size=2048)
    assert 0 in [pq.ParquetFile(path).metadata.row_group(i).num_rows for i in range(7)]
    _assert_same_as_ordinary(path, _config(tokenizer_dir, pack_sequences=pack), monkeypatch, fused_expected=True)


def test_many_equal_row_groups_and_uncompressed_ones(tmp_path, tokenizer_dir, monkeypatch):
    for kwargs in ({"row_group_size": 10}, {"row_group_size": 33, "compression": "none"}):
        path = _write(tmp_path / "r.parquet", _texts(100), **kwargs)
        _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)


@pytest.mark.parametrize("level", [1, 19])
def test_zstd_row_groups_match_the_ordinary_path(tmp_path, tokenizer_dir, monkeypatch, level):
    path = _write_groups(tmp_path / "z.parquet", _mixed_groups(), compression="zstd", compression_level=level)
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)
    path = _write(tmp_path / "zs.parquet", _mixed_docs(), compression="zstd", data_page_size=2048)  # many pages
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=True)


def test_more_than_2_gib_of_text_loads_with_64_bit_offsets(tmp_path, tokenizer_dir, monkeypatch):
    monkeypatch.setattr(fused_text, "_LARGE_TEXT", 1000)  # stands in for 2 GiB of text
    path = _write_groups(tmp_path / "l.parquet", _mixed_groups())
    config = _config(tokenizer_dir)
    _assert_same_as_ordinary(path, config, monkeypatch, fused_expected=True)
    monkeypatch.setenv("HALO_FUSED_TEXT", "1")  # the line above left it at 0
    load_tokenizer(config)
    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output="unused"))["train"]
    assert loaded.data.schema.field("text").type == pa.large_string()
    assert loaded["text"] == pq.read_table(path)["text"].to_pylist()


def test_a_nul_byte_in_a_later_row_group_falls_back(tmp_path, tokenizer_dir, monkeypatch):
    path = _write_groups(tmp_path / "n.parquet", [_texts(20), ["a\0b"], _texts(20, seed=2)])
    _assert_same_as_ordinary(path, _config(tokenizer_dir), monkeypatch, fused_expected=False)


def test_a_file_without_rows_falls_back(tmp_path, tokenizer_dir, monkeypatch):
    path = _write_groups(tmp_path / "z.parquet", [[], []])
    outcomes = []
    for fused in (True, False):
        try:
            outcomes.append(_bake(path, _config(tokenizer_dir), monkeypatch, fused)[0])
        except Exception as exc:
            outcomes.append(type(exc))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("seed", range(6))
def test_a_damaged_file_gives_the_ordinary_result_or_error(tmp_path, tokenizer_dir, monkeypatch, seed):
    path = _write_groups(tmp_path / "c.parquet", [_texts(80, seed=s) for s in range(4)], data_page_size=1024)
    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    rng = random.Random(seed)
    size = len(data) - 600  # leave the footer alone
    for _ in range(3):
        data[rng.randrange(4, size)] = rng.randrange(256)
    if seed == 5:
        del data[len(data) // 2 :]  # truncated: no footer
    with open(path, "wb") as handle:
        handle.write(data)
    outcomes = []
    for fused in (True, False):
        try:
            outcomes.append(_bake(path, _config(tokenizer_dir), monkeypatch, fused)[0])
        except Exception as exc:
            outcomes.append(type(exc))
    assert outcomes[0] == outcomes[1]


def test_test_size_and_hub_style_inputs_fall_back(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "t.parquet", _texts(100))
    load_tokenizer(_config(tokenizer_dir))
    split = load_input_dataset(PrepareDatasetArguments(input=path, output="unused", test_size=0.2))
    assert getattr(split["train"], "_halo_fused", None) is None and "test" in split


def test_load_tokenizer_twice_uses_the_latest_and_a_stale_one_is_ignored(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "m.parquet", _mixed_docs())
    config = _config(tokenizer_dir)
    stale = load_tokenizer(config)
    current = load_tokenizer(config)
    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output="unused"))["train"]
    assert loaded._halo_fused.tokenizer is current
    # Tokenizing with the earlier object does not take the fused ids, and still gives the ordinary ones.
    stale_ids = tokenize_dataset(loaded, stale, config, "train")["input_ids"]
    assert loaded._halo_fused is not None
    assert stale_ids == tokenize_dataset(loaded, current, config, "train")["input_ids"]
    assert loaded._halo_fused is None  # the fused ids were taken once


def test_encoder_built_from_the_tokenizer_file_is_used_only_while_it_describes_the_loaded_tokenizer(
    tmp_path, tokenizer_dir, monkeypatch
):
    path = _write(tmp_path / "b.parquet", _mixed_docs())
    config = _config(tokenizer_dir)
    args = PrepareDatasetArguments(input=path, output="unused")
    load_tokenizer(config)
    assert load_input_dataset(args)["train"]._halo_fused.encoder._native is not None
    load_tokenizer(config).add_tokens(["<added after the load>"])
    changed = load_input_dataset(args)["train"]
    assert changed._halo_fused.encoder._native is None  # built the usual way, from the loaded tokenizer


def test_the_backend_pickle_state_is_the_bytes_of_to_str(tokenizer_dir):
    """The encoder check compares the loaded tokenizer's pickle state with the file; it proves what ``to_str()`` would."""
    backend = load_tokenizer(_config(tokenizer_dir)).backend_tokenizer
    assert backend.__getstate__() == backend.to_str().encode()


def test_nfc_follows_tokenizers_unicode_tables_and_a_decoder_change_keeps_the_encoder(tmp_path, monkeypatch):
    """``tokenizers`` normalizes with Unicode 9.0 tables, so a mark added since (U+0D3B, U+0C3C) is not reordered behind
    a mark that precedes it; the native NFC matches. A decoder or ``trim_offsets`` edit, which a tokenizer class makes on
    loading, leaves the file's encoder in use, but a changed normalizer does not."""
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=500, special_tokens=[EOS], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_texts(200, seed=1), trainer)
    directory = tmp_path / "tok"
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS).save_pretrained(directory)
    docs = _mixed_docs() + ["a\u032c\u0d3b b\u0333\u0d3c c\u031d\u0c3c", "e\u0301 e\u0323\u0301 \u1e0b\u0323"]
    path = _write(tmp_path / "n.parquet", docs)
    config = _config(str(directory))
    args = PrepareDatasetArguments(input=path, output="unused")
    tokenizer = load_tokenizer(config)
    tokenizer.backend_tokenizer.decoder = decoders.Metaspace()
    fused = load_input_dataset(args)["train"]
    assert fused._halo_fused.encoder._native is not None
    ids = tokenize_dataset(fused, tokenizer, config, "train")["input_ids"]
    monkeypatch.setenv("HALO_FUSED_TEXT", "0")
    assert ids == _bake(path, config, monkeypatch, fused=False)[0]
    monkeypatch.setenv("HALO_FUSED_TEXT", "1")
    load_tokenizer(config).backend_tokenizer.normalizer = normalizers.NFD()
    state = getattr(load_input_dataset(args)["train"], "_halo_fused", None)
    assert state is None or state.encoder._native is None


def test_load_input_dataset_without_load_tokenizer_first(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "n.parquet", _mixed_docs())
    config = _config(tokenizer_dir)
    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output="unused"))["train"]
    assert getattr(loaded, "_halo_fused", None) is None
    tokenizer = load_tokenizer(config)
    monkeypatch.setenv("HALO_FUSED_TEXT", "0")
    ref = tokenize_dataset(loaded, tokenizer, config, "train")["input_ids"]
    assert tokenize_dataset(loaded, tokenizer, config, "train")["input_ids"] == ref


def _early_bake(path, config, monkeypatch, change=None):
    """``(ids, early_ids_used)`` of a bake whose arguments exist before ``load_tokenizer``, so the Rust threads read the
    input beside the load; ``change`` runs between that load and the dataset load."""
    monkeypatch.setenv("HALO_FUSED_TEXT", "1")  # an ordinary bake before it left it at 0
    args = PrepareDatasetArguments(input=path, output="unused")
    tokenizer = load_tokenizer(config)
    if change:
        change(tokenizer)
    loaded = load_input_dataset(args)["train"]
    early = loaded._halo_fused.ids is not None
    return tokenize_dataset(loaded, tokenizer, config, "train")["input_ids"], early


@pytest.mark.parametrize("pack", [True, False])
def test_early_read_gives_the_ordinary_ids(tmp_path, tokenizer_dir, monkeypatch, pack):
    path = _write(tmp_path / "e.parquet", _mixed_docs(), data_page_size=4096)
    config = _config(tokenizer_dir, pack_sequences=pack)
    ids, early = _early_bake(path, config, monkeypatch)
    assert early
    assert ids == _bake(path, config, monkeypatch, fused=False)[0]


def test_early_read_is_dropped_when_the_file_changes_or_the_tokenizer_does(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "c.parquet", _mixed_docs())
    config = _config(tokenizer_dir)
    docs = _texts(120, seed=9)
    ids, early = _early_bake(path, config, monkeypatch, lambda _: _write(tmp_path / "c.parquet", docs))
    assert not early and ids == _bake(path, config, monkeypatch, fused=False)[0]
    ids, early = _early_bake(path, config, monkeypatch, lambda tok: tok.add_tokens(["<added after the load>"]))
    assert not early and ids == _bake(path, config, monkeypatch, fused=False)[0]


@pytest.mark.parametrize("pack", [True, False])
def test_ids_are_int32_and_only_an_unpacked_bake_keeps_the_mask(tmp_path, tokenizer_dir, monkeypatch, pack):
    path = _write(tmp_path / "w.parquet", _mixed_docs())
    config = _config(tokenizer_dir, pack_sequences=pack)
    tokenizer = load_tokenizer(config)
    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output="unused"))["train"]
    out = tokenize_dataset(loaded, tokenizer, config, "train")
    assert out.features["input_ids"].feature.dtype == "int32"
    assert ("attention_mask" in out.column_names) is (not pack)


@pytest.mark.parametrize(("biggest", "dtype"), [(2**31 - 1, "int32"), (2**31, "int64")])
def test_ids_widen_to_int64_only_when_one_does_not_fit_int32(biggest, dtype):
    flat, counts = np.array([1, biggest], dtype=np.uint32), np.array([2], dtype=np.int64)
    values, _, _ = load_native("fused_tokenize").assemble(flat, counts, -1, 5, False)
    assert values.dtype == dtype


def test_packed_rows_of_int32_ids_match_the_ordinary_pack_and_collate(tmp_path, tokenizer_dir, monkeypatch):
    path = _write(tmp_path / "k.parquet", _mixed_docs())
    config = _config(tokenizer_dir, pack_sequences=True)
    packed = {}
    for fused in (True, False):
        monkeypatch.setenv("HALO_FUSED_TEXT", "1" if fused else "0")
        tokenizer = load_tokenizer(config)
        loaded = load_input_dataset(PrepareDatasetArguments(input=path, output="unused"))["train"]
        rows = tokenize_dataset(loaded, tokenizer, config, "train")
        packed[fused] = coordinated_pack(rows, seq_length=64, strategy="bfd", num_proc=2)
    assert packed[True]["input_ids"] == packed[False]["input_ids"]
    assert packed[True]["seq_lengths"] == packed[False]["seq_lengths"]
    assert packed[True].features["input_ids"].feature.dtype == "int32"
    batch = DataCollatorWithPacking(tokenizer)([packed[True][i] for i in range(3)])
    assert batch["input_ids"].dtype.is_floating_point is False and "attention_mask" not in batch
    assert batch["labels"].dtype == batch["input_ids"].dtype


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
