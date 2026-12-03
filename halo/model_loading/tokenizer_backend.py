"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import functools
import itertools
import logging
import sys
import types
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from transformers import PreTrainedTokenizerFast

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
# Long and degenerate texts a short probe does not reach: chunked encoding, one huge pre-token, whitespace runs.
_BATCH_PROBE_TEXTS = (
    "word " * 3000,
    "x" * 20000,
    "Line one.\r\n\r\n  indented\t\ttabs 3.14159 12345678901234567890 \u00a0\u2003 e\u0301 \u65e5\u672c\u8a9e " * 50,
)
# The stock fast tokenizer's call path: a class overriding any of them may change the ids a call returns.
_FAST_CALL_PATH = ("__call__", "_encode_plus")


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def _uses_stock_fast_call(tokenizer: Any) -> bool:
    """``type()``, not ``isinstance()``: the gigatoken proxy spoofs ``__class__`` and encodes elsewhere."""
    cls = type(tokenizer)
    return issubclass(cls, PreTrainedTokenizerFast) and all(
        getattr(cls, name) is getattr(PreTrainedTokenizerFast, name) for name in _FAST_CALL_PATH
    )


def _encode_with_backend(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """The stock fast tokenizer's Rust batch encoder, set to the state an untruncated, unpadded call encodes in."""
    backend = tokenizer.backend_tokenizer
    if backend.truncation is not None:
        backend.no_truncation()
    if backend.padding is not None:
        backend.no_padding()
    backend.encode_special_tokens = tokenizer.split_special_tokens
    return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


class _GigatokenIdsEncoder:
    """Batch text-to-ids through gigatoken's Rust encoder. Pickles as the tokenizer alone, so a map worker rebuilds the
    encoder on its first batch."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        self._tokenizer = tokenizer
        self._encoder = gigatoken.Tokenizer(tokenizer)

    def _batch(self, texts: list[str], flat: bool):
        """gigatoken's batch encode. Its first call imports awkward (~0.75 s) to build the array result; with a stand-in
        module in place for the call it returns ``(flat ids, counts)`` and the lists need no awkward at all. The
        stand-in is only installed when awkward is not loaded, and is gone when the call returns."""
        if self._encoder is None:
            self._encoder = gigatoken.Tokenizer(self._tokenizer)
        call = self._encoder.encode_batch if flat else self._encoder.encode_batch_list
        if "awkward" in sys.modules:
            return call(texts)
        sys.modules["awkward"] = types.SimpleNamespace(
            Array=type("Array", (), {}), unflatten=lambda ids, counts: (ids, counts)
        )
        try:
            return call(texts)
        finally:
            del sys.modules["awkward"]

    def __call__(self, texts: list[str]) -> list[list[int]]:
        return self._batch(texts, flat=False)

    def encode_flat(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The ids of every text as one flat array, and each text's id count: no Python list per text."""
        try:
            result = self._batch(texts, flat=True)
            if isinstance(result, tuple):
                ids, counts = result
            else:  # awkward was already loaded: the real array
                import awkward as ak  # noqa: PLC0415 — only when awkward is already loaded

                ids, counts = np.asarray(ak.flatten(result)), np.asarray(ak.num(result))
            if isinstance(ids, np.ndarray) and isinstance(counts, np.ndarray) and ids.size == counts.sum():
                return ids, counts
        except Exception:  # an awkward result, or any binding that differs: the list path below
            pass
        lists = self._batch(texts, flat=False)
        counts = np.fromiter(map(len, lists), dtype=np.int64, count=len(lists))
        return np.fromiter(itertools.chain.from_iterable(lists), dtype=np.uint32, count=int(counts.sum())), counts

    def encode_documents(self, documents: bytes) -> tuple[np.ndarray, np.ndarray]:
        """Flat ids and per-document counts of NUL-separated, NUL-free ``documents`` (empty pieces are skipped). Raises
        unless gigatoken returned the stand-in's flat ``uint32`` ids and ``int64`` counts."""
        ids, counts = self._batch(gigatoken.BytesSource(documents, separator=b"\0"), flat=True)
        if ids.dtype != np.uint32 or counts.dtype != np.int64 or int(counts.sum()) != len(ids):
            raise TypeError("gigatoken returned an unexpected batch shape")
        return ids, counts

    def __reduce__(self):
        return _rebuild_ids_encoder, (self._tokenizer,)


def _rebuild_ids_encoder(tokenizer: PreTrainedTokenizer) -> _GigatokenIdsEncoder:
    """Unpickle hook: the encoder with its Rust side dropped (rebuilt lazily)."""
    encoder = _GigatokenIdsEncoder.__new__(_GigatokenIdsEncoder)
    encoder._tokenizer, encoder._encoder = tokenizer, None
    return encoder


def _find_gigatoken_encoder(tokenizer: PreTrainedTokenizer) -> _GigatokenIdsEncoder | None:
    """The gigatoken batch encoder when it is installed, builds for ``tokenizer`` and returns the Rust batch encoder's
    ids on every probe; None, with the reason logged, otherwise. Ids that differ would change a baked artifact."""
    if gigatoken is None:
        logger.info("gigatoken is not installed: encoding text with the tokenizer's own Rust batch encoder.")
        return None
    if tokenizer.split_special_tokens:
        logger.info("The tokenizer splits special tokens, which gigatoken does not: encoding with its own backend.")
        return None
    probes = [*_equivalence_probes(tokenizer), *_BATCH_PROBE_TEXTS]
    try:
        encoder = _GigatokenIdsEncoder(tokenizer)
        expected = _encode_with_backend(tokenizer, probes)
        actual = encoder(probes)
    except Exception as exc:  # any gigatoken failure leaves the stock path, whose ids are the reference
        logger.warning(
            "gigatoken failed on the probe texts (%s: %s): encoding with the HF backend.", type(exc).__name__, exc
        )
        return None
    if actual != expected:
        logger.warning("gigatoken's ids differ from the HF backend's on a probe text: encoding with the HF backend.")
        return None
    logger.info("Encoding text with gigatoken (ids verified against the HF backend on %d probe texts).", len(probes))
    return encoder


_PREFETCHED: dict[int, tuple[Future, PreTrainedTokenizer, tuple]] = {}


def _tokenizer_state(tokenizer: PreTrainedTokenizer) -> tuple:
    return len(tokenizer), tokenizer.split_special_tokens, tokenizer.eos_token_id


def prefetch_text_ids_encoder(tokenizer: PreTrainedTokenizer) -> None:
    """Start building and probing the gigatoken encoder on a thread, so the work overlaps whatever the caller does
    next (the sample's decode releases the GIL). :func:`resolve_text_ids_encoder` joins it; a tokenizer that changed
    since is encoded for afresh."""
    if gigatoken is None or not _uses_stock_fast_call(tokenizer):
        return
    pool = ThreadPoolExecutor(1)
    future = pool.submit(_find_gigatoken_encoder, tokenizer)
    _PREFETCHED[id(tokenizer)] = (future, tokenizer, _tokenizer_state(tokenizer))
    pool.shutdown(wait=False)


def resolve_text_ids_encoder(tokenizer: PreTrainedTokenizer) -> Callable[[list[str]], list[list[int]]]:
    """A batch encoder of texts to ids with no special tokens and no truncation, the ids of
    ``tokenizer(text, add_special_tokens=False, truncation=False)``. A stock fast tokenizer encodes through
    gigatoken's Rust encoder when it is installed and returns the Rust backend's ids on the probe texts, else through
    that backend's ``encode_batch_fast``, which skips the offsets and the per-text Python objects of the call; any
    other tokenizer is called once per text."""
    if not _uses_stock_fast_call(tokenizer):
        return lambda texts: [
            tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts
        ]
    future, _, state = _PREFETCHED.pop(id(tokenizer), (None, None, None))
    encoder = future.result() if future is not None and state == _tokenizer_state(tokenizer) else None
    return encoder or _find_gigatoken_encoder(tokenizer) or functools.partial(_encode_with_backend, tokenizer)


def verify_document_encoding(tokenizer: PreTrainedTokenizer, encoder: _GigatokenIdsEncoder) -> bool:
    """True when the buffer path returns the per-text path's ids on the probe texts, row by row."""
    probes = [*_equivalence_probes(tokenizer), *_BATCH_PROBE_TEXTS]
    if any("\0" in text for text in probes):
        return False
    try:
        ids, counts = encoder.encode_documents("\0".join(probes).encode() + b"\0")
        expected = [row for row in encoder(probes) if row]
    except Exception:
        return False
    ends = np.cumsum(counts)
    return len(expected) == len(counts) and all(
        ids[end - count : end].tolist() == row for row, end, count in zip(expected, ends, counts, strict=True)
    )
