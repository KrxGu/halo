"""Optional Rust extensions built by native/build.sh. Nothing here builds at import."""

import importlib.machinery
import importlib.util
import sys
from pathlib import Path


def load(name: str):
    """Return the compiled module `name` (native/<name>/), or None if it is not built or fails to load."""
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
