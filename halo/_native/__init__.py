"""Prebuilt Rust extensions (rebuilt by native/build.sh, built from native/<name>/)."""

import functools
import importlib.machinery
import importlib.util
import sys
from pathlib import Path


@functools.cache
def load(name: str):
    """Return the compiled module `name`, or None if it is missing or fails to load."""
    path = Path(__file__).with_name(f"{name}.so")
    if not path.is_file():
        return None
    try:
        loader = importlib.machinery.ExtensionFileLoader(name, str(path))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path, loader=loader))
        loader.exec_module(mod)
    except Exception:
        return None
    sys.modules.setdefault(f"halo._native.{name}", mod)
    return mod
