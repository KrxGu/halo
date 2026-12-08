"""The bake raises glibc's heap growth step before it loads the tokenizer, and leaves an operator's setting alone."""

import ctypes

from halo.data.preprocessed import prepare_dataset_tool as tool


def test_sets_top_pad_unless_the_operator_did(monkeypatch):
    calls = []

    class FakeLibc:
        def mallopt(self, param, value):
            calls.append((param, value))
            return 1

    monkeypatch.setattr(ctypes, "CDLL", lambda name: FakeLibc())
    monkeypatch.setattr(tool.sys, "platform", "linux")
    monkeypatch.delenv("MALLOC_TOP_PAD_", raising=False)
    tool.grow_heap_in_large_steps()
    assert calls == [(-2, 64 << 20)]

    monkeypatch.setenv("MALLOC_TOP_PAD_", "131072")
    tool.grow_heap_in_large_steps()
    assert len(calls) == 1


def test_missing_mallopt_is_not_an_error(monkeypatch):
    monkeypatch.setattr(ctypes, "CDLL", lambda name: object())
    monkeypatch.setattr(tool.sys, "platform", "linux")
    monkeypatch.delenv("MALLOC_TOP_PAD_", raising=False)
    tool.grow_heap_in_large_steps()
