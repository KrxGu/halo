#!/usr/bin/env python
"""A multi-worker map under the fork start method hands its workers the parent's callable, whatever tokenizer it holds:
the ids match a one-process run, and the task carries a digest where another start method carries the bytes."""

import multiprocess
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

import halo.data.pipeline.coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.model_loading.tokenizer_backend import resolve_text_ids_encoder

_TEXTS = [f"document {i} holds the words alpha beta gamma {i * 7} and more {'x' * (i % 5)}" for i in range(40)]


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.train_from_iterator(_TEXTS, trainers.BpeTrainer(vocab_size=200, special_tokens=["<unk>", "<eos>"]))
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")


def _tokenize(tokenizer: PreTrainedTokenizerFast, num_proc: int, cache_dir: str, monkeypatch) -> list[list[int]]:
    monkeypatch.setenv("HF_DATASETS_CACHE", cache_dir)
    processor = build_text_batch_processor(
        resolve_text_ids_encoder(tokenizer), eos_token_id=tokenizer.eos_token_id, max_length=64
    )
    tokenized = coordinated_map(
        Dataset.from_dict({"text": _TEXTS}),
        processor,
        desc=f"tokenizing with {num_proc} workers",
        num_proc=num_proc,
        batched=True,
        batch_size=8,
        remove_columns=["text"],
    )
    return tokenized["input_ids"]


def test_forked_workers_produce_the_one_process_ids(tmp_path, monkeypatch):
    tokenizer = _tokenizer()
    single = _tokenize(tokenizer, 1, str(tmp_path / "one"), monkeypatch)
    forked = _tokenize(tokenizer, 3, str(tmp_path / "three"), monkeypatch)
    assert forked == single
    assert not coordinated_map_module._inherited_callables


@pytest.mark.parametrize("method, carries_bytes", [("fork", False), ("spawn", True)])
def test_task_carries_bytes_only_off_fork(method, carries_bytes, monkeypatch):
    monkeypatch.setattr(multiprocess, "get_start_method", lambda: method)
    wrapped = coordinated_map_module._PickledOnceCallable(max, {"key": len}, "key-of-the-test")
    try:
        loader, args = wrapped.__reduce__()
        assert any(isinstance(arg, bytes) for arg in args) is carries_bytes
        assert loader(*args)(["a", "bcd"]) == "bcd"
    finally:
        coordinated_map_module._inherited_callables.pop("key-of-the-test")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
