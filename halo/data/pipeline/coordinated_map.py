"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import contextlib
import functools
import hashlib
import inspect
import logging
import os
import shutil
import types
import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import datasets
import multiprocess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, load_from_disk
from datasets import fingerprint as hf_fingerprint
from datasets.table import InMemoryTable
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _check_if_columns_can_be_packed, _pack_bfd, _pack_wrapped

from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.native_library import load_native
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count, available_host_ram_bytes
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


def _best_fit_decreasing_bins(lengths: np.ndarray, seq_length: int) -> list[list]:
    """TRL's best-fit-decreasing bins as ``[document ids, total length]``: documents longest first (ties in input
    order), each into the fullest bin it fits, the oldest such bin first, else a new bin. TRL finds the fullest fit in
    a segment tree; here the open spaces are the set bits of one int, so a search is a shift and a lowest-bit read."""
    open_spaces = 1 << seq_length
    bins_by_space: dict[int, deque] = defaultdict(deque)
    bins: list[list] = []
    for idx in np.argsort(-lengths, kind="stable").tolist():
        length = int(lengths[idx])
        above = open_spaces >> length
        space = (above & -above).bit_length() - 1 + length
        if space < seq_length:
            bin_ = bins_by_space[space].popleft()
            if not bins_by_space[space]:
                open_spaces ^= 1 << space
        else:
            bin_ = [[], 0]
            bins.append(bin_)
        bin_[0].append(idx)
        bin_[1] += length
        space -= length
        bins_by_space[space].append(bin_)
        if space > 0:
            open_spaces |= 1 << space
    return bins


def _pack_bfd_truncating(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's ``_pack_bfd`` with ``on_seq_length_overflow="truncate"``, row for row, without its per-batch Arrow passes
    where a batch holds no empty or overlong document."""
    columns = [column.chunks[0] for column in examples.combine_chunks().columns]
    _check_if_columns_can_be_packed(columns)
    lengths = pc.list_value_length(columns[0])
    if lengths.null_count or pc.any(pc.equal(lengths, 0)).as_py():
        non_empty = pc.greater(lengths, 0)
        columns = [pc.filter(column, non_empty) for column in columns]
        lengths = pc.filter(lengths, non_empty)
    if pc.any(pc.greater(lengths, seq_length)).as_py():
        columns = [pc.list_slice(column, 0, seq_length) for column in columns]
        lengths = pc.list_value_length(columns[0])
    bins = _best_fit_decreasing_bins(lengths.to_numpy(), seq_length)
    order = np.fromiter((idx for ids, _ in bins for idx in ids), dtype=np.int64, count=len(lengths))
    bin_lengths = np.cumsum([0] + [total for _, total in bins])
    packed_columns = []
    for column in columns:
        taken = pc.take(column, order)
        dtype = taken.offsets.type.to_pandas_dtype()
        packed_columns.append(type(taken).from_arrays(bin_lengths.astype(dtype), taken.values))
    documents_per_bin = np.cumsum([0] + [len(ids) for ids, _ in bins], dtype=np.int32)
    seq_lengths = pa.ListArray.from_arrays(documents_per_bin, pc.take(lengths, order))
    return pa.Table.from_arrays(packed_columns + [seq_lengths], names=examples.column_names + ["seq_lengths"])


_TRL_PACKERS = {
    "bfd": _pack_bfd_truncating,
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def _pack_bfd_native(table: pa.Table, seq_length: int) -> pa.Table | None:
    """:func:`_pack_bfd_truncating` of every ``_PACK_BATCH_ROWS`` rows of a table of one int32 id column, packed on all
    cores by the native extension; None where the extension is missing or the table is another shape."""
    native = load_native("fused_tokenize")
    if native is None or table.schema.names != ["input_ids"] or table.schema.types != [pa.list_(pa.int32())]:
        return None
    ids = table.combine_chunks().column("input_ids").chunk(0)
    if ids.null_count or ids.values.null_count:
        return None
    try:
        values, id_offsets, document_offsets, lengths = native.pack_bfd(
            ids.values.to_numpy(zero_copy_only=False), ids.offsets.to_numpy(), seq_length, _PACK_BATCH_ROWS
        )
    except ValueError:  # ids too many for int32 offsets: the Arrow packer takes them
        return None
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(id_offsets, pa.array(values)),
            "seq_lengths": pa.ListArray.from_arrays(document_offsets, pa.array(lengths)),
        }
    )


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


# Callables of the map operations running in this process, by cache key, with the digest of their pickle: pool workers
# forked after registration hold them.
_inherited_callables: dict[str, tuple[str, Callable]] = {}


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_PickledOnceCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


def _load_inherited_callable(digest: str, cache_key: str) -> Callable:
    """The callable a forked worker holds from its parent, which registered it under ``cache_key`` before the pool
    forked; a mismatch raises, as the worker has no payload to rebuild it from."""
    inherited = _inherited_callables.get(cache_key)
    if inherited is None or inherited[0] != digest:
        raise RuntimeError(
            f"The map worker holds no inherited callable for {cache_key!r}: it was not forked after the map "
            f"registered its callable."
        )
    return inherited[1]


class _PickledOnceCallable:
    """A multi-worker map callable that pickles itself once: ``datasets`` pickles the callable into each task serially,
    about a second each for a captured tokenizer. Under the fork start method the workers take the parent's own copy,
    registered here before the pool forks, so a task carries only the pickle's digest and no worker rebuilds the
    tokenizer; other start methods send the bytes. ``cache_key`` rides along so the fingerprint ``datasets`` takes of
    the task, which holds no helper's source, changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
        self._payload = bytes(ForkingPickler.dumps(self._fn))
        self._digest = hashlib.sha256(self._payload).hexdigest()
        _inherited_callables[cache_key] = (self._digest, self._fn)

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if multiprocess.get_start_method() == "fork":
            return _load_inherited_callable, (self._digest, self._cache_key)
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _map_with_columns_by_split(
    dataset: DatasetDict,
    fn: Callable,
    *,
    remove_columns: dict[str, list[str]],
    cache_file_names: dict[str, str],
    **map_kwargs,
) -> DatasetDict:
    """``DatasetDict.map`` per split, not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type column
    into JSON where ``DatasetDict.map`` raises."""
    return DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fn, remove_columns=remove_columns[name], cache_file_names={name: cache_file_names[name]}, **map_kwargs
            )[name]
            for name, split in dataset.items()
        }
    )


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    cache_file_name = map_cache_file_name(operation, fn, dataset, desc, op_kwargs, cache_key_extras=cache_key_extras)
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _PickledOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    run_operation = getattr(dataset, operation)
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            run_operation = functools.partial(_map_with_columns_by_split, dataset)
            op_kwargs = {**op_kwargs, "remove_columns": by_split}

    return coordinated_dataset_operation(
        lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs),
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    try:
        result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)
    finally:
        # The workers are gone: drop the callable (a tokenizer) a pickled-once map registered for them.
        _inherited_callables.pop(cache_file_name, None)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
    )

    filtered = coordinated_filter(
        processed,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _packed_batches(batch_at: Callable[[int], pa.Table], num_rows: int, strategy: str, seq_length: int, threads: int):
    """Each ``_PACK_BATCH_ROWS``-row batch of ``num_rows`` rows (``batch_at(first row)``) packed alone, as in TRL's map, a
    few batches per thread at a time (Arrow's kernels release the GIL), the packed tables yielded in order."""
    packer = _TRL_PACKERS[strategy]
    starts = range(0, num_rows, _PACK_BATCH_ROWS)
    with ThreadPoolExecutor(threads) as pool:
        for first in range(0, len(starts), 4 * threads):
            yield from pool.map(lambda start: packer(batch_at(start), seq_length), starts[first : first + 4 * threads])


def _write_packed_file(rows: Dataset, seq_length: int, strategy: str, threads: int, path: str) -> Dataset:
    """The packed ``rows`` in one Arrow stream file at ``path``, which a crashed writer never leaves half written."""
    temporary = f"{path}.tmp-{uuid.uuid4().hex}"
    with pa.OSFile(temporary, "wb") as sink:
        writer = None
        for table in _packed_batches(
            lambda start: rows[start : start + _PACK_BATCH_ROWS], len(rows), strategy, seq_length, threads
        ):
            writer = writer or pa.ipc.new_stream(sink, table.schema)
            writer.write_table(table)
        writer.close()
    os.replace(temporary, path)
    return Dataset.from_file(path)


# Share of the host's available RAM a table kept in memory may take, by its estimated size. The same idea as
# ``datasets.config.IN_MEMORY_MAX_SIZE``, which is a fixed byte limit that is off by default.
_IN_MEMORY_RAM_SHARE = 0.25


def fits_in_memory(estimated_bytes: int) -> bool:
    """Whether a table of ``estimated_bytes`` is small next to the host's available RAM; unknown RAM says no."""
    available = available_host_ram_bytes()
    return available is not None and estimated_bytes <= available * _IN_MEMORY_RAM_SHARE


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    in_memory = (
        not is_multi_rank_run()
        and len(documents)
        and documents._indices is None
        and documents.format["type"] is None
        and fits_in_memory(documents.data.nbytes)  # the packed rows are no bigger than the documents
    )
    if in_memory:
        # One process, no cache file: the packed rows stay a table, and the artifact write is the only write.
        threads = max(1, min(num_proc, -(-len(documents) // _PACK_BATCH_ROWS)))
        logger.info(f"[{operation_name}] Main (rank {get_global_rank()})...")
        source = documents.data.table
        table = _pack_bfd_native(source, seq_length) if strategy == "bfd" else None
        if table is None:
            batches = _packed_batches(
                lambda start: source.slice(start, _PACK_BATCH_ROWS), len(documents), strategy, seq_length, threads
            )
            table = pa.concat_tables(batches)
        logger.info(f"[{operation_name}] Main (rank {get_global_rank()}) completed")
        packed = Dataset(InMemoryTable(table), fingerprint=cache_file_name)
        stamp_cache_key(packed, cache_file_name)
        return packed
    rows = documents.with_format("arrow")
    threads = max(1, min(num_proc, -(-len(dataset) // _PACK_BATCH_ROWS)))

    def pack_rows(cache_file_name: str, **_) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        if os.path.exists(cache_file_name):
            return Dataset.from_file(cache_file_name)
        return _write_packed_file(rows, seq_length, strategy, threads, cache_file_name)

    packed = coordinated_dataset_operation(
        pack_rows, dataset=dataset, operation_name=operation_name, num_proc=None, cache_file_name=cache_file_name
    )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
