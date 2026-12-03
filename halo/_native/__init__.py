"""Prebuilt Rust extensions (rebuilt by native/build.sh, built from native/<name>/)."""

import functools
import importlib.util
import sys
from pathlib import Path


@functools.cache
def load(name: str):
    """Return the compiled module `name`, or None if it is missing or fails to load."""
    try:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.so"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        return None
    sys.modules.setdefault(f"halo._native.{name}", module)
    return module
