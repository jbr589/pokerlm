"""Tests of the CPN language: `pokerlm.lang.{buckets,vocab,tokenizer}`.

Three families of tests:

  (a) zero out-of-vocabulary `[UNK]` on 100,000 lines of the ACPC corpus (when
      `data/train.jsonl` is built), on the 1,000 lines of the 6-max
      synthetic fixture (see `SIX_MAX_CORPUS`), + the 52 `expected` of the
      easy benchmark — `[RESULT_UNKNOWN]` never counts in this total
      (see `TestUnkVsResultUnknown` for the proof that the mechanism
      does distinguish the two);
  (b) idempotence `encode(decode(encode(s))) == encode(s)` on 100,000 ACPC
      hands and 1,000 synthetic decision points (strict equality
      `decode(encode(s)) == s` is false *by construction*: the bucketing
      rounds);
  (c) the snapping itself (`buckets.closest_bucket`), at the unit level.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from pokerlm.lang.buckets import ALLIN_LABEL, closest_bucket
from pokerlm.lang.tokenizer import RESULT_UNKNOWN_TOKEN, UNK_TOKEN, get_default_tokenizer
from pokerlm.lang.vocab import VOCAB_SIZE

REPO_ROOT = Path(__file__).resolve().parent.parent
# ACPC corpus: `data/train.jsonl`, produced by `make data` from
# `data/acpc/2009/`. Not versioned: these tests skip explicitly
# (with a message) when it is not built.
ACPC_CORPUS = REPO_ROOT / "data" / "train.jsonl"
# Committed fixture (1,000 lines of 6-max 100 BB decision points, of
# variable length, all ending with `[SHOWDOWN] [UNK]`): it is what
# exercises the rewriting of `[SHOWDOWN] [UNK]` into `[RESULT_UNKNOWN]` at
# scale and the `[6MAX] [100BB]` / `BTN CO UTG` tags that the heads-up
# corpus does not have. It is **synthetic** (no external data): see
# `tests/fixtures/make_synthetic_fixtures.py` to regenerate it
# (`python tests/fixtures/make_synthetic_fixtures.py`, fixed seed).
SIX_MAX_CORPUS = REPO_ROOT / "tests" / "fixtures" / "synthetic_6max_decisions.jsonl"
BENCH_EASY_PATH = REPO_ROOT / "pokerlm" / "bench" / "bench_easy.py"

CORPUS_SAMPLE_SIZE = 100_000
# The 6-max fixture is deliberately smaller than the full corpora
# (1,000 lines, committed — see SIX_MAX_CORPUS above).
SIX_MAX_SAMPLE_SIZE = 1_000


def _read_texts(path: Path, limit: int) -> list[str]:
    texts: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= limit:
                break
            texts.append(json.loads(line)["text"])
    return texts


def _load_bench_easy_benchmark() -> list[dict]:
    spec = importlib.util.spec_from_file_location("bench_easy", BENCH_EASY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BENCHMARK


# ── (c) snapping to a bucket ────────────────────────────────────────────────


class TestClosestBucket:
    def test_bb_amount_rounds_to_nearest_bucket(self):
        assert closest_bucket(2.3, "x") == "2.5x"

    def test_pot_amount_rounds_up_to_nearest_bucket(self):
        assert closest_bucket(0.7, "p") == "0.67p"

    def test_pot_amount_below_smallest_bucket_still_snaps_to_nearest(self):
        assert closest_bucket(0.2, "p") == "0.33p"

    def test_exact_bucket_values_are_stable(self):
        assert closest_bucket(2.5, "x") == "2.5x"
        assert closest_bucket(1.0, "p") == "1p"

    def test_amount_far_beyond_largest_bucket_snaps_to_allin(self):
        # 37x is a plausible postflop bet on a 200 BB corpus (see
        # BB_BUCKETS, which goes up to 200x) — it is NOT an all-in, so it
        # must not snap to it (a regression guarded against: see the
        # note on ALLIN_RATIO in buckets.py).
        assert closest_bucket(37, "x") == "40x"
        assert closest_bucket(400, "x") == ALLIN_LABEL
        assert closest_bucket(4, "p") == ALLIN_LABEL

    def test_unknown_unit_is_rejected_not_cast_silently(self):
        with pytest.raises(ValueError):
            closest_bucket(2, "z")


# ── [UNK] / [RESULT_UNKNOWN] disambiguation ───────────────────────────────


class TestUnkVsResultUnknown:
    def test_legitimate_showdown_unk_becomes_result_unknown(self):
        tokenizer = get_default_tokenizer()
        text = (
            "[NLH] [CASH] [100BB] [HERO] BTN Ah Ad [PREFLOP] r 2.5 x f "
            "[SHOWDOWN] [UNK]"
        )
        encoded = tokenizer.encode(text)
        assert RESULT_UNKNOWN_TOKEN in encoded.tokens
        assert encoded.tokens.count(UNK_TOKEN) == 0

    def test_aberrant_sizing_yields_exactly_one_unk_alongside_result_unknown(self):
        """Proof that the mechanism does distinguish the two meanings of [UNK]:
        in the SAME string, a legitimate [SHOWDOWN] [UNK] (→ [RESULT_UNKNOWN],
        not counted) coexists with a fabricated sizing token that
        matches no bucket of the table (→ exactly 1 genuine [UNK])."""
        tokenizer = get_default_tokenizer()
        text = (
            "[NLH] [CASH] [100BB] [HERO] BTN Ah Ad [PREFLOP] r 2.5 x f "
            "[SHOWDOWN] [UNK] xyz_bucket_nonexistent"
        )
        encoded = tokenizer.encode(text)
        assert RESULT_UNKNOWN_TOKEN in encoded.tokens
        assert encoded.tokens.count(UNK_TOKEN) == 1


# ── (a) zero out-of-vocabulary UNK on the real corpora ──────────────────────


class TestZeroUnkOnCorpora:
    @pytest.mark.skipif(not ACPC_CORPUS.exists(), reason="ACPC corpus missing")
    def test_acpc_corpus_zero_unk(self):
        tokenizer = get_default_tokenizer()
        texts = _read_texts(ACPC_CORPUS, CORPUS_SAMPLE_SIZE)
        assert len(texts) == CORPUS_SAMPLE_SIZE
        encoded = tokenizer.encode_batch(texts)
        total_unk = sum(enc.tokens.count(UNK_TOKEN) for enc in encoded)
        assert total_unk == 0

    def test_synthetic_6max_corpus_zero_unk(self):
        tokenizer = get_default_tokenizer()
        texts = _read_texts(SIX_MAX_CORPUS, SIX_MAX_SAMPLE_SIZE)
        assert len(texts) == SIX_MAX_SAMPLE_SIZE
        encoded = tokenizer.encode_batch(texts)
        total_unk = sum(enc.tokens.count(UNK_TOKEN) for enc in encoded)
        assert total_unk == 0

        # Corollary: a decision point has no result — the
        # 1,000 lines of the fixture therefore ALL end with a
        # legitimate unknown result, not with a genuine vocabulary defect.
        total_result_unknown = sum(enc.tokens.count(RESULT_UNKNOWN_TOKEN) for enc in encoded)
        assert total_result_unknown == SIX_MAX_SAMPLE_SIZE

    @pytest.mark.skipif(not BENCH_EASY_PATH.exists(), reason="bench_easy.py missing")
    def test_bench_easy_expected_strings_zero_unk(self):
        benchmark = _load_bench_easy_benchmark()
        assert len(benchmark) == 52

        tokenizer = get_default_tokenizer()
        expected_strings = [item["expected"] for item in benchmark]
        encoded = tokenizer.encode_batch(expected_strings)
        total_unk = sum(enc.tokens.count(UNK_TOKEN) for enc in encoded)
        assert total_unk == 0


# ── regression lock: the BB table must cover the real depth ────────────────
#
# A `BB_BUCKETS` stopping at 20x (designed for 100 BB) would wrongly snap
# 3.43% of the ACPC 2009 sizing (200 BB heads-up, `starting_stacks =
# [400, 400]`) to "allin", although none of those bets was a literal
# all-in in the source (measured: 0 "a" token in the source on this corpus).
# This is exactly the silent loss this project exists to avoid.
# The table goes up to 200x — this test locks in that we do not regress
# to a massive snapping onto "allin".


class TestAllinFallbackRateRegression:
    @pytest.mark.skipif(not ACPC_CORPUS.exists(), reason="ACPC corpus missing")
    def test_acpc_corpus_allin_fallback_stays_under_one_per_mille(self):
        tokenizer = get_default_tokenizer()
        texts = _read_texts(ACPC_CORPUS, CORPUS_SAMPLE_SIZE)
        assert len(texts) == CORPUS_SAMPLE_SIZE

        encoded = tokenizer.encode_batch(texts)

        sizing_total = 0
        allin_fallback = 0
        for enc in encoded:
            for tok in enc.tokens:
                if tok.startswith("b_") or tok.startswith("r_"):
                    sizing_total += 1
                elif tok == "a":
                    # On this corpus, a literal `a` (a real all-in in the
                    # source) never appears — verified by measurement: every
                    # `a` observed here comes from the snapping of a bet/raise
                    # onto the "allin" bucket (buckets.ALLIN_LABEL).
                    sizing_total += 1
                    allin_fallback += 1

        assert sizing_total > 0
        rate = allin_fallback / sizing_total
        assert rate < 0.001, (
            f"{allin_fallback}/{sizing_total} ({rate:.4%}) sizing tokens "
            "snapped to allin — the BB table probably no longer covers "
            "the real stack depth of the corpus (see buckets.py)"
        )


# ── (b) idempotence encode(decode(encode(s))) == encode(s) ─────────────────


class TestIdempotence:
    @pytest.mark.skipif(not ACPC_CORPUS.exists(), reason="ACPC corpus missing")
    def test_acpc_corpus_idempotent(self):
        tokenizer = get_default_tokenizer()
        texts = _read_texts(ACPC_CORPUS, CORPUS_SAMPLE_SIZE)
        assert len(texts) == CORPUS_SAMPLE_SIZE

        ids_before = [enc.ids for enc in tokenizer.encode_batch(texts)]
        decoded = tokenizer.decode_batch(ids_before)
        ids_after = [enc.ids for enc in tokenizer.encode_batch(decoded)]

        assert ids_before == ids_after

    def test_synthetic_6max_corpus_idempotent(self):
        tokenizer = get_default_tokenizer()
        texts = _read_texts(SIX_MAX_CORPUS, SIX_MAX_SAMPLE_SIZE)
        assert len(texts) == SIX_MAX_SAMPLE_SIZE

        ids_before = [enc.ids for enc in tokenizer.encode_batch(texts)]
        decoded = tokenizer.decode_batch(ids_before)
        ids_after = [enc.ids for enc in tokenizer.encode_batch(decoded)]

        assert ids_before == ids_after

    def test_decode_encode_is_not_identity_by_construction(self):
        """Strict equality decode(encode(s)) == s is false *by
        construction*: the bucketing snaps 2.0 to 2x, not to itself
        identically. It is idempotence that we guarantee, not identity."""
        tokenizer = get_default_tokenizer()
        s = "[NLH] [CASH] [100BB] [HERO] BTN Ah Ad [PREFLOP] r 2.0 x f"
        ids = tokenizer.encode(s).ids
        decoded = tokenizer.decode(ids)
        assert decoded != s
        assert tokenizer.encode(decoded).ids == ids


# ── vocabulary ───────────────────────────────────────────────────────────


class TestVocabulary:
    def test_vocab_size_is_around_150_tokens(self):
        assert 100 <= VOCAB_SIZE <= 200
