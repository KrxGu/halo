#!/usr/bin/env python
"""Inkling 2's Triton attention kernels under Triton's interpreter, against the dense computation: outputs and gradients
with a sliding window, packed documents, left padding, grouped KV heads and a relative extent shorter than the row."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "RELATIVE_ATTENTION_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.relative_attention_reference import interpreted_attention_findings
print({_MARKER!r} + "|".join(interpreted_attention_findings()))
"""


def test_the_kernels_match_the_dense_attention_in_outputs_and_gradients():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
