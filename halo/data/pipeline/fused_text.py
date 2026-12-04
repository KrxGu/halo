"""Raw-text bake through the native ``fused_tokenize`` extension: the parquet text column is decoded page by page on
Rust threads while the gigatoken encoder builds, then encoded from one buffer. When ``load_tokenizer`` can see the input
(the tool's arguments announce it), the decode and the encode run on Rust threads while the tokenizer still loads, and
the ids are used only if the loaded tokenizer then proves to be the file the encoder was built from. Every step that
cannot be proven exact returns None, and the caller runs the ordinary load and tokenize."""

import hashlib
import json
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

from halo.data.pipeline.native_library import load_native
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.env import env_flag
from halo.model_loading.tokenizer_backend import resolve_text_ids_encoder, verify_document_encoding

logger = logging.getLogger(__name__)

_remembered: tuple[PreTrainedTokenizer, Any] | None = None
_build: Any = None
_build_path: str | None = None
_announced: Any = None
_early_key: tuple | None = None


def announce_input(args: Any) -> None:
    """Called when the tool's arguments exist: the next ``load_tokenizer`` may read this input beside its load. Only
    remembers the arguments; nothing is read or started here."""
    global _announced
    _announced = args


def remember_tokenizer(tokenizer: PreTrainedTokenizer, config: Any) -> None:
    """Called by ``load_tokenizer``: the sample load that follows builds this tokenizer's encoder while it decodes."""
    global _remembered
    _remembered = (tokenizer, config)


def start_encoder_build(config: Any) -> None:
    """Called by ``load_tokenizer`` before it loads: builds the gigatoken encoder from the tokenizer.json on a Rust thread
    (no GIL), so it is ready when the load ends, and decodes and encodes the announced input beside it when the native
    route can take it. ``load_fused`` takes the encoder only if it matches the loaded tokenizer, and the ids only if
    the input is still the file read."""
    global _build, _build_path, _announced, _early_key
    args, _announced = _announced, None
    native = load_native("fused_tokenize")
    path = os.path.join(str(config.model_name_or_path), "tokenizer.json")
    _build, _build_path, _early_key = None, path, None
    if native and env_flag("HALO_FUSED_TEXT", True) and config.mode == "text" and os.path.isfile(path):
        found = _eligible(args, config) if args is not None else None
        if found:
            _early_key = _input_key(found, config)
            _build = native.start_build(path, (found[1], *found[2][:2]))
        else:
            _build = native.start_build(path)


def _input_key(found: tuple, config: Any) -> tuple:
    """What identifies the input an early read took: the file (and its stat before its footer was read), the column
    and the column chunk."""
    _native, path, chunk, stamp = found
    return path, config.text_field, stamp, chunk


def _ids_view(node: Any) -> Any:
    """A tokenizer JSON without what cannot change an id: the decoder, truncation and padding, and the offset-only
    ``trim_offsets`` flags (``Qwen2Tokenizer`` and the like set them on loading)."""
    if isinstance(node, dict):
        return {k: _ids_view(v) for k, v in node.items() if k not in ("decoder", "truncation", "padding", "trim_offsets")}
    return [_ids_view(v) for v in node] if isinstance(node, list) else node


def _prebuilt_encoder(tokenizer: PreTrainedTokenizer) -> Any:
    """The encoder :func:`start_encoder_build` built when the file it read is the loaded tokenizer's own JSON: byte for
    byte (as ``tokenizers`` saves it), or the same in everything that decides ids (normalizer, pre-tokenizer, model, added
    tokens, post-processor), as a tokenizer class that edits its backend on loading leaves it. Else None."""
    global _build, _build_path
    build, path, _build, _build_path = _build, _build_path, None, None
    try:
        if not build:
            return None
        loaded = tokenizer.backend_tokenizer.to_str(pretty=True)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        if text != loaded and _ids_view(json.loads(text)) != _ids_view(json.loads(loaded)):
            text = loaded  # the encoder is refused below: it was built from another file
        return build.finish(text)  # compares the text with the file it read, byte for byte
    except Exception as exc:  # the loaded tokenizer is not its file, or the file does not build: build the usual way
        logger.info("Encoder built from the tokenizer file not used (%s).", exc)
        return None


@dataclass
class _Decoded:
    """What the load leaves for ``tokenize_dataset``: the ids of the documents when the early read produced them, else the
    documents NUL-terminated and the encoder built beside the decode."""

    tokenizer: PreTrainedTokenizer
    text_field: str
    documents: bytes | None
    ids: tuple | None
    kept_rows: int
    encoder: Any


_LARGE_TEXT = 2**31  # bytes of text from which the loaded column has 64-bit offsets
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1, "ZSTD": 2}  # the native decoder's codec numbers


def _column_chunk(path: str, text_field: str):
    """``(chunks, max_def, other_columns, all_columns)`` of a file's string column, ``chunks`` being ``(offset, size,
    num_values, codec)`` of its non-empty row groups' column chunks, or None when it is not a shape the native decoder
    reads."""
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    names = pf.schema_arrow.names
    if text_field not in names or not pa.types.is_string(pf.schema_arrow.field(text_field).type):
        return None
    index = names.index(text_field)
    schema = meta.schema.column(index)
    if schema.max_repetition_level != 0 or schema.max_definition_level > 1:
        return None
    chunks = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        column = group.column(index)
        if (
            column.path_in_schema != text_field
            or column.physical_type != "BYTE_ARRAY"
            or column.compression not in _CODECS
            or column.num_values != group.num_rows
        ):
            return None
        if group.num_rows:
            offset = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
            chunks.append((offset, column.total_compressed_size, column.num_values, _CODECS[column.compression]))
    others = [name for name in names if name != text_field]
    return (chunks, schema.max_definition_level, others, names) if chunks else None


def _eligible(args: Any, config: Any):
    """``(native, path, chunk, stamp)`` when the load can take the native route for ``config``, else None, where ``stamp``
    is the file's size and mtime from before its footer was read. Everything but the tokenizer, which only
    ``load_fused`` has seen, is decided here."""
    if not env_flag("HALO_FUSED_TEXT", True) or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return None
    kind, _bucket, path = parse_dataset_source(args.input)
    if kind != "local" or data_file_builder(path) != "parquet" or not os.path.isfile(path):
        return None
    if config.mode != "text" or config.tokenizer_backend != "hf" or args.test_size:
        return None
    native = load_native("fused_tokenize")
    if native is None:
        logger.warning(
            "The fused_tokenize extension is missing or does not load on this machine (native/build.sh rebuilds it): "
            "reading and tokenizing the text with the Python path, which is several times slower."
        )
        return None
    try:
        stat = os.stat(path)
        chunk = _column_chunk(path, config.text_field)
    except Exception:
        return None
    return None if chunk is None else (native, path, chunk, (stat.st_size, stat.st_mtime_ns))


def expects_fused(args: Any, config: Any) -> bool:
    """True when :func:`load_fused` will decode the input itself, so a prefetch of it by a forked child is wasted work."""
    return _eligible(args, config) is not None


def load_fused(args: Any) -> DatasetDict | None:
    """The input as a ``train`` DatasetDict whose text column came from the native decode, or None to load as usual."""
    global _early_key
    if _remembered is None:
        return None
    tokenizer, config = _remembered
    found = _eligible(args, config)
    if found is None:
        return None
    native, path, (chunks, max_def, others, names), _stamp = found
    early_read, _early_key = _early_key == _input_key(found, config), None
    box: dict[str, Any] = {}

    def decode() -> None:
        try:
            if not early_read:
                box["native"] = native.decode_text(path, chunks, max_def)
            box["others"] = pq.read_table(path, columns=others) if others else None
        except BaseException as exc:  # reported on the main thread
            box["error"] = exc

    began = time.perf_counter()
    thread = threading.Thread(target=decode)
    thread.start()
    prebuilt = None
    try:
        # the prebuilt encoder's check and the probes run beside the decode
        prebuilt = _prebuilt_encoder(tokenizer)
        encoder = resolve_text_ids_encoder(tokenizer, prebuilt)
    finally:
        thread.join()
    if "error" in box or not hasattr(encoder, "encode_documents"):
        logger.info("Fused text load not used (%s).", box.get("error") or "no gigatoken encoder")
        return None
    # The text and ids the Rust threads made beside the tokenizer load (waits for them), unless the loaded tokenizer is
    # not its file or the read failed: then the column is decoded now, as without an early read.
    early = prebuilt.take_early() if early_read and prebuilt else None
    if early is not None:
        text, lengths, valid, *ids = early
        documents = None
    else:
        try:
            text, documents, lengths, valid = box.get("native") or native.decode_text(path, chunks, max_def)
        except Exception as exc:
            logger.info("Fused text load not used (%s).", exc)
            return None
        ids = None
        if native.has_nul(text):
            return None
    if not verify_document_encoding(tokenizer, encoder):
        return None
    lengths = np.asarray(lengths)
    cumulative = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=cumulative[1:])
    large = cumulative[-1] >= _LARGE_TEXT  # int64 offsets, which Arrow calls large_string
    offsets = cumulative if large else cumulative.astype(np.int32)
    validity = pa.py_buffer(np.packbits(np.asarray(valid), bitorder="little")) if valid is not None else None
    nulls = int(len(lengths) - int(np.count_nonzero(valid))) if valid is not None else 0
    column = pa.Array.from_buffers(
        pa.large_string() if large else pa.string(),
        len(lengths),
        [validity, pa.py_buffer(offsets), pa.py_buffer(text)],
        null_count=nulls,
    )
    others_table = box["others"]
    if others_table is None:  # the text is the only column
        table = pa.table({config.text_field: column})
    else:
        table = others_table.append_column(config.text_field, column).select(names)
    stat = os.stat(path)
    fingerprint = hashlib.sha1(
        f"fused|{path}|{stat.st_size}|{stat.st_mtime_ns}|{config.text_field}".encode()
    ).hexdigest()
    dataset = Dataset(table, fingerprint=fingerprint)
    logger.info(
        "Fused load: %d rows decoded natively beside the encoder check, %.2fs.",
        len(lengths),
        time.perf_counter() - began,
    )
    dataset._halo_fused = _Decoded(
        tokenizer=tokenizer,
        text_field=config.text_field,
        documents=documents,
        ids=tuple(ids) if ids else None,
        kept_rows=int(np.count_nonzero(lengths)),
        encoder=encoder,
    )
    return DatasetDict({"train": dataset})


def tokenize_fused(dataset: Dataset, tokenizer: PreTrainedTokenizer, config: Any) -> Dataset | None:
    """The ``input_ids`` (int32 when they fit) and, unless packing, ``attention_mask`` Dataset ``_tokenize_text``'s map would build over ``dataset``, or None
    when ``dataset`` was not loaded by :func:`load_fused` for this tokenizer and column."""
    state = getattr(dataset, "_halo_fused", None)
    if state is None or state.tokenizer is not tokenizer or state.text_field != config.text_field:
        return None
    native = load_native("fused_tokenize")
    add_eos = config.append_eos and tokenizer.eos_token_id is not None
    cap = -1 if config.pack_sequences else (config.max_length - 1 if add_eos else config.max_length)
    try:
        flat, counts = state.ids or state.encoder.encode_documents(state.documents)
        dataset._halo_fused = None
        if len(counts) != state.kept_rows:
            return None
        eos = tokenizer.eos_token_id if add_eos else -1
        # int32 ids (half the bytes to write and read) when every id fits; a packed artifact drops the mask first thing.
        wide = max(int(flat.max(initial=0)), eos) >= 2**31
        values, mask, offsets = native.assemble(flat, counts, cap, eos, wide, not config.pack_sequences)
    except Exception as exc:
        logger.warning("Fused tokenization failed (%s: %s): tokenizing with the map.", type(exc).__name__, exc)
        return None
    offsets = pa.array(offsets)
    columns = {"input_ids": pa.ListArray.from_arrays(offsets, pa.array(values))}
    if mask is not None:
        columns["attention_mask"] = pa.ListArray.from_arrays(offsets, pa.array(mask))
    return Dataset(
        pa.table(columns),
        fingerprint=hashlib.sha1(
            f"fused-ids|{dataset._fingerprint}|{cap}|{add_eos}|{values.dtype}|{mask is not None}".encode()
        ).hexdigest(),
    )
