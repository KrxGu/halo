#!/usr/bin/env python
"""A prebuilt extension that is missing or does not load gives None, and the raw-text bake warns and takes the Python
path."""

import logging
from types import SimpleNamespace

import pytest

from halo.data.pipeline import fused_text
from halo.data.pipeline import native_library as native


@pytest.fixture(autouse=True)
def _fresh_loader_cache():
    native.load_native.cache_clear()
    yield
    native.load_native.cache_clear()


def test_missing_and_corrupt_libraries_give_none(tmp_path, monkeypatch):
    (tmp_path / "broken.so").write_bytes(b"not an ELF file")
    monkeypatch.setattr(native, "_LIBRARY_DIR", tmp_path)
    assert native.load_native("broken") is None
    assert native.load_native("absent") is None


def test_the_bake_warns_when_the_library_does_not_load(tmp_path, monkeypatch, caplog):
    path = tmp_path / "text.parquet"
    path.write_bytes(b"")
    monkeypatch.setattr(fused_text, "load_native", lambda name: None)
    args = SimpleNamespace(input=str(path), test_size=None)
    config = SimpleNamespace(mode="text", tokenizer_backend="hf", text_field="text")
    with caplog.at_level(logging.WARNING):
        assert fused_text.expects_fused(args, config) is False
    assert "does not load" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
