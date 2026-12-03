"""Raw-text bake through the native ``fused_tokenize`` extension: the parquet text column is decoded page by page on
Rust threads while the gigatoken encoder builds, then encoded from one buffer. Every step that cannot be proven exact
returns None, and the caller runs the ordinary load and tokenize."""

import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from transformers import PreTrainedTokenizer

from halo._native import load as load_native
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.model_loading.tokenizer_backend import resolve_text_ids_encoder, verify_document_encoding

logger = logging.getLogger(__name__)

_remembered: tuple[PreTrainedTokenizer, Any] | None = None


def remember_tokenizer(tokenizer: PreTrainedTokenizer, config: Any) -> None:
    """Called by ``load_tokenizer``: the sample load that follows builds this tokenizer's encoder while it decodes."""
    global _remembered
    _remembered = (tokenizer, config)


@dataclass
class _Decoded:
    """What the load leaves for ``tokenize_dataset``: the documents NUL-terminated, the encoder built beside the decode."""

    tokenizer: PreTrainedTokenizer
    text_field: str
    documents: bytes
    kept_rows: int
    encoder: Any


def _column_chunk(path: str, text_field: str):
    """``(offset, size, num_values, snappy, max_def, other_columns, all_columns)`` of a one-row-group file's string column, or None
    when it is not a shape the native decoder reads."""
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    names = pf.schema_arrow.names
    if (
        meta.num_row_groups != 1
        or text_field not in names
        or not pa.types.is_string(pf.schema_arrow.field(text_field).type)
    ):
        return None
    index = names.index(text_field)
    column, schema = meta.row_group(0).column(index), meta.schema.column(index)
    if (
        column.path_in_schema != text_field
        or column.physical_type != "BYTE_ARRAY"
        or column.compression not in ("SNAPPY", "UNCOMPRESSED")
        or schema.max_repetition_level != 0
        or schema.max_definition_level > 1
        or column.num_values != meta.num_rows
    ):
        return None
    offset = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
    return (
        offset,
        column.total_compressed_size,
        column.num_values,
        column.compression == "SNAPPY",
        schema.max_definition_level,
        [name for name in names if name != text_field],
        names,
    )


def _eligible(args: Any, config: Any):
    """``(native, path, chunk)`` when the load can take the native route for ``config``, else None. Everything but the
    tokenizer, which only ``load_fused`` has seen, is decided here."""
    if os.environ.get("HALO_FUSED_TEXT") == "0" or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return None
    if config.mode != "text" or config.tokenizer_backend != "hf" or args.test_size:
        return None
    kind, _bucket, path = parse_dataset_source(args.input)
    if kind != "local" or data_file_builder(path) != "parquet" or not os.path.isfile(path):
        return None
    native = load_native("fused_tokenize")
    if native is None:
        logger.warning(
            "halo/_native/fused_tokenize.so is missing or does not load on this machine (native/build.sh rebuilds it): "
            "reading and tokenizing the text with the Python path, which is several times slower."
        )
        return None
    try:
        chunk = _column_chunk(path, config.text_field)
    except Exception:
        return None
    return None if chunk is None else (native, path, chunk)


def native_ready() -> bool:
    """True when the fused load can run at all, so the encoder is not built on a thread from ``load_tokenizer``: that
    build holds the GIL, which would hold back the footer read that starts the native decode."""
    return os.environ.get("HALO_FUSED_TEXT") != "0" and load_native("fused_tokenize") is not None


def expects_fused(args: Any, config: Any) -> bool:
    """True when :func:`load_fused` will decode the input itself, so a prefetch of it by a forked child is wasted work."""
    return _eligible(args, config) is not None


def load_fused(args: Any) -> DatasetDict | None:
    """The input as a ``train`` DatasetDict whose text column came from the native decode, or None to load as usual."""
    if _remembered is None:
        return None
    tokenizer, config = _remembered
    entered = time.perf_counter()
    found = _eligible(args, config)
    if found is None:
        return None
    native, path, chunk = found
    offset, size, num_values, snappy, max_def, others, names = chunk
    box: dict[str, Any] = {}

    began = time.perf_counter()
    eligible = began - entered

    def decode() -> None:
        try:
            box["native"] = native.decode_text(path, offset, size, num_values, snappy, max_def)
            box["decoded"] = time.perf_counter() - began
            box["others"] = pq.read_table(path, columns=others) if others else None
            box["decode_thread"] = time.perf_counter() - began
        except BaseException as exc:  # reported on the main thread
            box["error"] = exc

    thread = threading.Thread(target=decode)
    thread.start()
    encoder = None
    try:
        encoder = resolve_text_ids_encoder(tokenizer)  # builds and probes while the decode runs (it holds no GIL)
    finally:
        built = time.perf_counter() - began
        thread.join()
        joined = time.perf_counter() - began
    if "error" in box or not hasattr(encoder, "encode_documents"):
        logger.info("Fused text load not used (%s).", box.get("error") or "no gigatoken encoder")
        return None
    text, documents, lengths, valid = box["native"]
    checking = time.perf_counter()
    if native.has_nul(text) or not verify_document_encoding(tokenizer, encoder):
        return None
    checked = time.perf_counter() - checking
    lengths = np.asarray(lengths)
    cumulative = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=cumulative[1:])
    if cumulative[-1] >= 2**31:
        return None
    offsets = cumulative.astype(np.int32)
    validity = pa.py_buffer(np.packbits(np.asarray(valid), bitorder="little")) if valid is not None else None
    nulls = int(len(lengths) - int(np.count_nonzero(valid))) if valid is not None else 0
    column = pa.Array.from_buffers(
        pa.string(), len(lengths), [validity, pa.py_buffer(offsets), pa.py_buffer(text)], null_count=nulls
    )
    table = box["others"] if box["others"] is not None else pa.table({})
    table = table.append_column(config.text_field, column)
    table = table.select(names)
    stat = os.stat(path)
    fingerprint = hashlib.sha1(
        f"fused|{path}|{stat.st_size}|{stat.st_mtime_ns}|{config.text_field}".encode()
    ).hexdigest()
    dataset = Dataset(table, fingerprint=fingerprint)
    logger.info(
        "Fused load: native decode %.2fs, decode thread %.2fs, encoder build+probe %.2fs, joined at %.2fs, "
        "NUL and buffer-path checks %.2fs, Arrow and Dataset %.2fs, footer %.2fs.",
        box["decoded"],
        box["decode_thread"],
        built,
        joined,
        checked,
        time.perf_counter() - began - joined - checked,
        eligible,
    )
    dataset._halo_fused = _Decoded(
        tokenizer=tokenizer,
        text_field=config.text_field,
        documents=documents,
        kept_rows=int(np.count_nonzero(lengths)),
        encoder=encoder,
    )
    return DatasetDict({"train": dataset})


def tokenize_fused(dataset: Dataset, tokenizer: PreTrainedTokenizer, config: Any) -> Dataset | None:
    """The ``input_ids`` / ``attention_mask`` Dataset ``_tokenize_text``'s map would build over ``dataset``, or None
    when ``dataset`` was not loaded by :func:`load_fused` for this tokenizer and column."""
    state = getattr(dataset, "_halo_fused", None)
    if state is None or state.tokenizer is not tokenizer or state.text_field != config.text_field:
        return None
    native = load_native("fused_tokenize")
    add_eos = config.append_eos and tokenizer.eos_token_id is not None
    cap = -1 if config.pack_sequences else (config.max_length - 1 if add_eos else config.max_length)
    try:
        flat, counts = state.encoder.encode_documents(state.documents)
        dataset._halo_fused = None
        if len(counts) != state.kept_rows:
            return None
        values, mask, offsets = native.assemble(flat, counts, cap, tokenizer.eos_token_id if add_eos else -1)
    except Exception as exc:
        logger.warning("Fused tokenization failed (%s: %s): tokenizing with the map.", type(exc).__name__, exc)
        return None
    offsets = pa.array(offsets)
    table = pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(offsets, pa.array(values)),
            "attention_mask": pa.ListArray.from_arrays(offsets, pa.array(mask)),
        }
    )
    return Dataset(
        table, fingerprint=hashlib.sha1(f"fused-ids|{dataset._fingerprint}|{cap}|{add_eos}".encode()).hexdigest()
    )
