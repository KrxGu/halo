#!/usr/bin/env python
"""A local data file prefetched in a forked child leaves its decoded datasets cache behind, so the load that follows
returns the same rows from it; any other source starts no child, and a child that fails raises nothing."""

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import halo.data.sources.loading as loading
from halo.data.sources.loading import load_dataset_from_source, prefetching_data_file

_ROWS = {"text": [f"document {i} " * (i % 7 + 1) for i in range(50)]}


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    cache = tmp_path / "datasets-cache"
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    return cache


def _cached_arrow_files(cache) -> list:
    return sorted(cache.rglob("*.arrow")) if cache.exists() else []


def test_prefetched_file_is_decoded_into_the_cache_before_the_body_ends(tmp_path, cache_dir) -> None:
    sample = tmp_path / "sample.parquet"
    pq.write_table(pa.table(_ROWS), sample)
    with prefetching_data_file(str(sample)):
        pass
    assert _cached_arrow_files(cache_dir), "the child left no decoded cache behind"
    loaded = load_dataset_from_source(str(sample))["train"]
    assert loaded["text"] == _ROWS["text"]


@pytest.mark.parametrize("source", ["org/name", "s3://bucket/key.parquet", "a/directory"])
def test_other_sources_start_no_child(source, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("a child was started")

    monkeypatch.setattr(loading.multiprocessing, "get_context", refuse)
    with prefetching_data_file(source):
        pass


def test_a_failing_child_raises_nothing_and_the_load_raises_the_error(tmp_path, cache_dir) -> None:
    missing = tmp_path / "missing.parquet"
    with prefetching_data_file(str(missing)):
        pass
    with pytest.raises(FileNotFoundError):
        load_dataset_from_source(str(missing))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
