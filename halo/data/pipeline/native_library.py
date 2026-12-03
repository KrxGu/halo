"""Loads a prebuilt Rust extension from ``halo/_native`` (rebuilt by ``native/build.sh`` from ``native/<name>/``)."""

import functools
import importlib.util
import sys
from pathlib import Path

_LIBRARY_DIR = Path(__file__).parents[2] / "_native"


@functools.cache
def load_native(name: str):
    """The compiled module ``name``, or None if its library is missing or fails to load."""
    try:
        spec = importlib.util.spec_from_file_location(name, _LIBRARY_DIR / f"{name}.so")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        return None
    sys.modules.setdefault(f"halo._native.{name}", module)
    return module
