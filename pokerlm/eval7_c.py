"""Thin binding to the 7-card C evaluator (`eval/`).

This module is **never** used on the training or inference path — it is
a measurement tool, exactly like `equity.py`: a performance bench
(the C(7,5) enumerated over the DAG cache runs 5 to 9x faster than
`equity.eval7`, measured in `eval/README.md`), and
a **second, independent evaluator** — written in another language, proven
against `equity.eval7` on the ordering of hands (never the values: the two
evaluators encode their scores differently, only the ordering relation
is meaningful, see `tests/test_eval7_c.py`) — so that a corpus verifier
does not have to certify itself.

Python↔C boundary: batched, not one round trip per hand
--------------------------------------------------------
`libpokereval.so` exposes a single function, `eval7_batch(hands, n, out)`:
N hands go in, N classes come out, in a single crossing. Two
mechanisms were measured for this boundary (see the `eval/` README,
section "amortised cost"):

* shared library + `ctypes` (chosen here) — one `dlopen`,
  then a direct function call on a contiguous numpy buffer, with no
  subprocess;
* binary input on `stdin` (`pokereval eval7-batch`) — one subprocess
  per batch, writing/reading two pipes.

`ctypes` wins for repeated use within a single Python process
(the case in this repository): no fork/exec cost per batch, the initial `dlopen`
is amortised over the first call. The `stdin` mode remains in `eval/`
(`pokereval eval7-batch`) for use in a shell pipeline, but has no
Python binding here.

Availability detection
-----------------------
`is_available()` is THE check every caller must make before using
this module: binary absent or library not compiled → the caller falls
back to `pokerlm.equity.eval7`, without anything breaking. That is why
`tests/test_eval7_c.py` **skips loudly** (explicit message: what to
run to get the library) rather than being green by default — a
test that skips looks like a test that passes.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

# Search order for `libpokereval.so`:
#   1. the POKER_EVAL_DIR environment variable (directory that contains the
#      library), if it is set;
#   2. `eval/` at the repository root (where `make -C eval libpokereval.so`
#      builds it).
# An installed package (wheel) does not carry `eval/`: set POKER_EVAL_DIR then.
DEFAULT_EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def _eval_dir() -> Path:
    override = os.environ.get("POKER_EVAL_DIR")
    return Path(override) if override else DEFAULT_EVAL_DIR


def library_path() -> Path:
    return _eval_dir() / "libpokereval.so"


_lib: Optional[ctypes.CDLL] = None
_lib_path_loaded: Optional[Path] = None


def is_available() -> bool:
    """True iff `libpokereval.so` exists and loads. Never raises —
    that would be the opposite of a useful detection."""
    path = library_path()
    if not path.exists():
        return False
    try:
        ctypes.CDLL(str(path))
    except OSError:
        return False
    return True


def _load() -> ctypes.CDLL:
    global _lib, _lib_path_loaded
    path = library_path()
    if _lib is not None and _lib_path_loaded == path:
        return _lib
    if not is_available():
        raise RuntimeError(
            f"libpokereval.so missing or not loadable in {_eval_dir()} — "
            "run `make -C eval libpokereval.so` to build it (or point "
            "POKER_EVAL_DIR at a directory that contains it)."
        )
    lib = ctypes.CDLL(str(path))
    lib.eval7_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.eval7_batch.restype = None
    _lib = lib
    _lib_path_loaded = path
    return lib


def eval7_c(cards: np.ndarray) -> np.ndarray:
    """Evaluates 7-card hands via the C evaluator, in a single
    crossing of the `ctypes` boundary for the whole batch.

    `cards`: `(N, 7)` of indices 0..51, same convention as
    `pokerlm.equity.eval7`. Returns `(N,)` of `uint16` DAG classes, **1..7462
    with 1 = the best hand** — this is the **opposite** sense of
    `equity.eval7` (where larger = better hand). Never compare the raw
    values between the two evaluators, only the signs of the
    differences (inverted relative to each other): that is the ORDER
    gate of `tests/test_eval7_c.py`.
    """
    lib = _load()
    cards = np.ascontiguousarray(cards, dtype=np.uint8)
    if cards.ndim != 2 or cards.shape[1] != 7:
        raise ValueError(f"expected (N, 7), got {cards.shape}")
    n = cards.shape[0]
    out = np.empty(n, dtype=np.uint16)
    lib.eval7_batch(
        cards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_size_t(n),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    return out


__all__ = ["is_available", "library_path", "eval7_c"]
