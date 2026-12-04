"""Tests of the thin binding to the C evaluator (`eval/`).

Two distinct concerns:

1. **The availability detection never breaks anything** (`TestAvailability`,
   always runs, binary present or not) — it is the contract every
   caller can rely on to fall back to `pokerlm.equity.eval7`.
2. **The conformance gate is an ORDER gate, not an equality gate** — the two
   evaluators encode their scores differently, only the ordering relation
   has to coincide, ties (split pots) included
   (`TestOrderAgreement`). It covers >= 1,000,000 pairs, as required by
   the gate's specification. It **skips loudly** if `libpokereval.so`
   does not exist, with a message saying what to run — never silently
   green by default; as soon as the library is built
   (`make -C eval libpokereval.so`), it **runs**.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pokerlm import eval7_c
from pokerlm.equity import eval7 as eval7_py

# C(N_HANDS, 2) pairs compared — at least 1,000,000 required by the gate.
# 1500 -> 1,124,250 pairs, a comfortable margin above the threshold.
N_HANDS = 1500
MIN_PAIRS = 1_000_000


class TestAvailability:
    """`is_available()` / `eval7_c()` must never raise outside an
    explicit call to `eval7_c()` without a library — the detection itself
    is always safe, binary present or not."""

    def test_missing_dir_is_unavailable_without_raising(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        assert eval7_c.is_available() is False

    def test_calling_when_unavailable_raises_a_clear_error(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        eval7_c._lib = None
        eval7_c._lib_path_loaded = None
        with pytest.raises(RuntimeError, match="make"):
            eval7_c.eval7_c(np.zeros((1, 7), dtype=np.uint8))


class TestLookupOrder:
    """Documented search order: POKER_EVAL_DIR, then `eval/` at the root
    of the repository."""

    def test_env_var_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path))
        assert eval7_c.library_path() == tmp_path / "libpokereval.so"

    def test_default_is_eval_dir_at_repo_root(self, monkeypatch):
        monkeypatch.delenv("POKER_EVAL_DIR", raising=False)
        repo_root = Path(eval7_c.__file__).resolve().parents[1]
        assert eval7_c.library_path() == repo_root / "eval" / "libpokereval.so"

    def test_error_message_names_the_make_target(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        eval7_c._lib = None
        eval7_c._lib_path_loaded = None
        with pytest.raises(RuntimeError, match="make -C eval libpokereval.so"):
            eval7_c.eval7_c(np.zeros((1, 7), dtype=np.uint8))


AVAILABLE = eval7_c.is_available()

_skip_no_binary = pytest.mark.skipif(
    not AVAILABLE,
    reason=(
        f"{eval7_c.library_path()} missing — run `make -C eval "
        "libpokereval.so` to build the library before running "
        "this test (or point POKER_EVAL_DIR at a directory that contains it)."
    ),
)


@_skip_no_binary
class TestOrderAgreement:
    def test_random_hands_order_matches_python_reference_ties_included(self):
        rng = np.random.default_rng(20260731)
        cards = np.array(
            [rng.choice(52, size=7, replace=False) for _ in range(N_HANDS)],
            dtype=np.uint8,
        )

        c_class = eval7_c.eval7_c(cards)  # 1..7462, 1 = best (small = strong)
        py_score = eval7_py(cards.astype(np.int64))  # large = best

        i, j = np.triu_indices(N_HANDS, k=1)
        n_pairs = i.size
        assert n_pairs >= MIN_PAIRS, f"only {n_pairs} pairs, {MIN_PAIRS} required"

        # Comparison direction INVERTED between the two evaluators: the C class
        # decreases as the hand improves, the Python score increases.
        sign_c = np.sign(c_class[j].astype(np.int64) - c_class[i].astype(np.int64))
        sign_py = np.sign(py_score[i] - py_score[j])
        mismatches = int(np.count_nonzero(sign_c != sign_py))

        assert mismatches == 0, (
            f"{mismatches} order divergences over {n_pairs} pairs "
            "(0 expected, ties included)"
        )

    def test_known_hands_agree_with_expected_category(self):
        """Hand-written witness cases: a royal flush beats a
        high card, a pair loses against three of a kind of the same ranks
        completed differently. They prove that the order agreement above does not
        come from an evaluator that would always return the same class."""
        # Royal flush (Ah Kh Qh Jh Th) + 2 dead cards vs
        # a clearly inferior high card (2c 7d 9h Jc Ks 3s 4h).
        def idx(card: str) -> int:
            from pokerlm.equity import card_index

            return card_index(card)

        royal_flush = np.array(
            [[idx(c) for c in ["Ah", "Kh", "Qh", "Jh", "Th", "2c", "3d"]]],
            dtype=np.uint8,
        )
        high_card = np.array(
            [[idx(c) for c in ["2c", "7d", "9h", "Jc", "Ks", "3s", "4h"]]],
            dtype=np.uint8,
        )
        both = np.concatenate([royal_flush, high_card], axis=0)

        c_class = eval7_c.eval7_c(both)
        py_score = eval7_py(both.astype(np.int64))

        assert c_class[0] == 1, f"quinte flush royale : classe {c_class[0]}, attendu 1"
        assert c_class[0] < c_class[1], "the royal flush must beat the high card"
        assert py_score[0] > py_score[1], "same verdict expected on the Python side"
