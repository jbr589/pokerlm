"""Tests of the **full** corpus converter (anti-flush-blindness study,
`data/anti-flush-blindness/DECISION-conversion.md` § 7.2-7.3):
`pokerlm.flushcorpus.auxsignal.convert_full` / `validate_sample` /
`sha256_file`.

These tests run on **made-up fixtures** (a few lines, written to
`tmp_path`) — never on the whole of `data/train.jsonl` (5,760,000
lines / ~1.6 GB, out of reach of a quick `pytest` suite). The invariants
that require the complete real file (I4 — exact volume 7,527,526, md5 of the
protected splits unchanged, non-versionability of the output path) are
proved separately, on the real file, and recorded in
`data/anti-flush-blindness/REPORT-augmented-corpus.md` — not replayed here.

The expected counts on the fixtures are **computed by hand** below,
never copied from the output of the code under test.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from pokerlm.flushcorpus.auxsignal import (
    AUX_CLASS_TO_ID,
    DEFAULT_TRAIN_AUX_PATH,
    EXPECTED_POSITION_COUNTS,
    EXPECTED_POSITIONS_TOTAL,
    EXPECTED_TRAIN_LINES,
    REPO_ROOT,
    build_aux_row,
    convert_full,
    sha256_file,
    validate_aux_row,
    validate_sample,
)
from pokerlm.model import load_model

# ── 6-line fixture, counts computed by hand ─────────────────────────────────
#
# line 1: FLOP+TURN+RIVER present                   → 3 positions (F,T,R)
# line 2: preflop fold, no board                     → 0 positions (aux={})
# line 3: FLOP only (fold afterwards)                → 1 position (F)
# line 4: FLOP+TURN (fold after the turn)            → 2 positions (F,T)
# line 5: MALFORMED — flop with 2 cards instead of 3 → 0 positions, 2 WARN
#            (the incomplete flop AND the streets that follow, not
#            prefix-closed after a rejected flop, are two errors
#            accumulated by `analyze_cpn` — the module's "accumulate rather
#            than stop at the first one" pattern).
# line 6: FLOP+TURN+RIVER present (distinct hands)   → 3 positions (F,T,R)
#
# Expected total: rows=6, rows_with_aux=4 (lines 1,3,4,6),
# positions_by_street = {FLOP: 4, TURN: 3, RIVER: 2}, total = 9,
# warning_count = 2 (the two accumulated errors of line 5).
FIXTURE_ROWS = [
    {
        "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kh [PREFLOP] r 3 x c "
        "[FLOP] Qh Jh 2c x b 2.5 x c [TURN] Th x x [RIVER] 2d x x [SHOWDOWN] [WIN]",
        "src": "fixture", "hand_id": "1", "seat": 0,
    },
    {
        "text": "[NLH] [CASH] [200BB] [HU] [HERO] SB Kh 2d [PREFLOP] f [SHOWDOWN] [LOSE]",
        "src": "fixture", "hand_id": "2", "seat": 1,
    },
    {
        "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB 9c 9d [PREFLOP] c c "
        "[FLOP] 5s 4h 2c x b 2 x f [SHOWDOWN] [LOSE]",
        "src": "fixture", "hand_id": "3", "seat": 0,
    },
    {
        "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB 3c 3d [PREFLOP] c c "
        "[FLOP] 5s 4h 2c x b 2 x c [TURN] 9h x b 2 x f [SHOWDOWN] [LOSE]",
        "src": "fixture", "hand_id": "4", "seat": 0,
    },
    {
        # Flop truncated to 2 cards: `analyze_cpn` must raise an error;
        # `build_aux_row` must therefore discard (aux={}) and warn, never
        # crash nor drop the line.
        "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kh [PREFLOP] c c "
        "[FLOP] Qh Jh [TURN] Th x x [RIVER] 2d x x [SHOWDOWN] [WIN]",
        "src": "fixture", "hand_id": "5", "seat": 0,
    },
    {
        "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB Th Td [PREFLOP] c c "
        "[FLOP] 9h 8h 7c x b 2 x c [TURN] 2s x x [RIVER] 3d x x [SHOWDOWN] [WIN]",
        "src": "fixture", "hand_id": "6", "seat": 0,
    },
]


def _write_fixture(path, rows=FIXTURE_ROWS):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# Alias for line 1 of the fixture (FLOP+TURN+RIVER) for the `train.py`
# wiring tests below — same text as `FULL_LINE` in
# `tests/test_flushcorpus_auxsignal.py`, redefined here so as not to depend
# on an import between test files.
FULL_LINE = FIXTURE_ROWS[0]["text"]


class TestConvertFull:
    def test_exact_count_on_hand_computed_fixture(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)

        stats = convert_full(train_path=train, out_path=out)

        assert stats.rows == 6
        assert stats.rows_with_aux == 4
        assert dict(stats.positions_by_street) == {"FLOP": 4, "TURN": 3, "RIVER": 2}
        assert stats.positions_total == 9
        assert stats.warning_count == 2
        assert len(stats.warning_samples) == 1
        assert "line 5" in stats.warning_samples[0]

    def test_line_order_and_count_preserved_malformed_line_kept(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)

        convert_full(train_path=train, out_path=out)
        out_rows = _read_jsonl(out)

        assert len(out_rows) == len(FIXTURE_ROWS)
        assert [r["hand_id"] for r in out_rows] == [r["hand_id"] for r in FIXTURE_ROWS]
        # The malformed line (index 4, hand_id "5") is kept, aux={}.
        assert out_rows[4]["aux"] == {}
        assert out_rows[4]["text"] == FIXTURE_ROWS[4]["text"]

    def test_i1_byte_for_byte_identity_of_the_text_field(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)

        stats = convert_full(train_path=train, out_path=out)

        # The internal sha256 (computed while streaming) confirms the identity...
        assert stats.text_sha256_in == stats.text_sha256_out
        # ... and an independent re-read of the output file reconfirms it:
        # no `text` field was modified by the conversion.
        out_rows = _read_jsonl(out)
        assert [r["text"] for r in out_rows] == [r["text"] for r in FIXTURE_ROWS]
        # All the other original fields are preserved identically.
        for original, produced in zip(FIXTURE_ROWS, out_rows):
            for key in ("src", "hand_id", "seat"):
                assert produced[key] == original[key]

    def test_i2_the_source_train_is_never_opened_for_writing(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)
        before = train.read_bytes()

        convert_full(train_path=train, out_path=out)

        assert train.read_bytes() == before

    def test_i5_idempotence_two_runs_same_file_byte_for_byte(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out_a = tmp_path / "out-a.jsonl"
        out_b = tmp_path / "out-b.jsonl"
        _write_fixture(train)

        convert_full(train_path=train, out_path=out_a)
        convert_full(train_path=train, out_path=out_b)

        assert sha256_file(out_a) == sha256_file(out_b)
        assert out_a.read_bytes() == out_b.read_bytes()

    def test_i7_error_case_malformed_line_discarded_with_warn_never_silent_cast(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)

        stats = convert_full(train_path=train, out_path=out)

        # A malformed line produces an explicit, countable and reported WARN
        # — never an exception that would interrupt the streaming, never an
        # invented class silently cast.
        assert stats.warning_count == 2
        out_rows = _read_jsonl(out)
        malformed = out_rows[4]
        assert malformed["aux"] == {}
        # It stays within the expected closed vocabulary: empty dict, not None
        # nor a value outside the table.
        assert isinstance(malformed["aux"], dict)


class TestValidateSample:
    def test_i3_systematic_sample_without_error_on_well_formed_fixture(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)
        convert_full(train_path=train, out_path=out)

        checked, errors = validate_sample(out, stride=1)

        assert checked == 6
        assert errors == []

    def test_stride_does_check_1_line_in_n(self, tmp_path):
        train = tmp_path / "train-fixture.jsonl"
        out = tmp_path / "train-aux-fixture.jsonl"
        _write_fixture(train)
        convert_full(train_path=train, out_path=out)

        checked, _ = validate_sample(out, stride=2)
        # Lines 1, 3, 5 (1-indexed): 3 out of 6.
        assert checked == 3


class TestI4ReferenceCountsCitedByTheDecision:
    """The counts measured by the local pre-test and hardened into invariant I4
    (`DECISION-conversion.md` § 1 and § 7.3), re-verified by the full
    conversion with the same command just before the real conversion (see the
    report). This test only protects the constant against a copy regression."""

    def test_constants_match_the_decision(self):
        assert EXPECTED_POSITION_COUNTS == {"FLOP": 3472192, "TURN": 2360874, "RIVER": 1694460}
        assert EXPECTED_POSITIONS_TOTAL == 7_527_526
        assert EXPECTED_TRAIN_LINES == 5_760_000

    def test_grep_c_on_the_real_file_lands_on_i4(self):
        """Recount actually run on the complete `data/legacy/train.jsonl` (the
        legacy split the decision counted on), with the same command as the decision (§ 7.3: never a sample
        extrapolation). Skipped if the real file is not present (CI without
        the large data)."""
        train_path = REPO_ROOT / "data" / "legacy" / "train.jsonl"
        if not train_path.exists():
            pytest.skip("data/legacy/train.jsonl absent (large data not present)")

        counts = {}
        for street in ("FLOP", "TURN", "RIVER"):
            out = subprocess.run(
                ["grep", "-c", f"\\[{street}\\]", str(train_path)],
                capture_output=True, text=True, check=True,
            )
            counts[street] = int(out.stdout.strip())

        assert counts == EXPECTED_POSITION_COUNTS
        assert sum(counts.values()) == EXPECTED_POSITIONS_TOTAL

    def test_convert_full_on_the_real_file_lands_exactly_on_i4(self):
        """`convert_full()` itself, replayed on the complete
        `data/legacy/train.jsonl` (the legacy split the decision counted on)
        and written to `tmp_path` (never to the dedicated path — this test must
        neither depend on, nor overwrite, the output already produced for the
        report). Skipped if the real file is absent."""
        train_path = REPO_ROOT / "data" / "legacy" / "train.jsonl"
        if not train_path.exists():
            pytest.skip("data/legacy/train.jsonl absent (large data not present)")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "train-aux-recount.jsonl"
            stats = convert_full(train_path=train_path, out_path=out_path)

        assert stats.rows == EXPECTED_TRAIN_LINES
        assert dict(stats.positions_by_street) == EXPECTED_POSITION_COUNTS
        assert stats.positions_total == EXPECTED_POSITIONS_TOTAL
        assert stats.warning_count == 0
        assert stats.text_sha256_in == stats.text_sha256_out


class TestNoLeakOnTheProducedCorpus:
    """`train.py::check_no_leak` raises an `assert` on any textual train/val
    overlap. The `text` field of the augmented corpus
    is, by construction (I1), the exact multiset of
    `data/train.jsonl` — so the same guarantees as the reference run
    apply. We prove it here by replaying `check_no_leak` on the
    **produced** corpus (`train-aux.jsonl`), not only on `train.jsonl`."""

    def test_check_no_leak_does_not_raise_on_train_aux_vs_val(self):
        from pokerlm.train import check_no_leak, load_split

        train_aux_path = DEFAULT_TRAIN_AUX_PATH
        val_path = REPO_ROOT / "data" / "val.jsonl"
        if not train_aux_path.exists() or not val_path.exists():
            pytest.skip("train-aux.jsonl or val.jsonl absent (corpus not (re)generated locally)")

        train_texts, train_srcs = load_split(train_aux_path)
        val_texts, val_srcs = load_split(val_path)

        # `check_no_leak` raises an AssertionError on a leak: not raising
        # here IS the assertion.
        check_no_leak(train_texts, train_srcs, val_texts, val_srcs)

        # Belt and braces: the textual intersection is explicitly empty
        # (train/val no-leak invariant).
        assert set(train_texts) & set(val_texts) == set()


class TestNotVersionable:
    def test_i6_the_default_output_path_is_ignored_by_git(self):
        """`git check-ignore -v` must catch `DEFAULT_TRAIN_AUX_PATH` via
        the `*.jsonl` rule of `.gitignore` (invariant I6) — never via
        the `!data/token-maxing/**/*.jsonl` exception, which does not apply to
        this path."""
        if not (REPO_ROOT / ".git").exists():
            pytest.skip("no git repository here (archive or copy without .git)")
        result = subprocess.run(
            ["git", "check-ignore", "-v", str(DEFAULT_TRAIN_AUX_PATH)],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, (
            f"git check-ignore should succeed (file ignored): {result.stdout!r} {result.stderr!r}"
        )
        # The rule's line number is not pinned: all that matters is that it is
        # indeed the `*.jsonl` rule of `.gitignore` that catches the path.
        import re

        assert re.search(r"\.gitignore:\d+:\*\.jsonl", result.stdout)
        assert "token-maxing" not in result.stdout


class TestBuildAuxRowAndValidateAuxRowOnTheMalformedFixture:
    """Deliberately redundant with `test_flushcorpus_auxsignal.py` (which tests
    the core in isolation): here we check that the error case of THIS fixture
    (truncated flop) is indeed the one that `convert_full` meets in practice."""

    def test_line_5_is_indeed_the_expected_malformed_case(self):
        aux_row, warnings = build_aux_row(FIXTURE_ROWS[4])
        assert aux_row["aux"] == {}
        assert len(warnings) == 2
        assert "FLOP" in warnings[0]

    def test_well_formed_lines_pass_validate_aux_row_without_error(self):
        for row in (FIXTURE_ROWS[0], FIXTURE_ROWS[1], FIXTURE_ROWS[2], FIXTURE_ROWS[3], FIXTURE_ROWS[5]):
            aux_row, warnings = build_aux_row(row)
            assert warnings == []
            assert validate_aux_row(aux_row) == []


# ── `pokerlm/train.py` wiring (anti-flush-blindness study,
# `DECISION-conversion.md` § 7.4): detection of the `aux` field, recomputation
# of the positions by `analyze_cpn`, construction of the batches with
# `aux_targets`. ────


class TestLoadAuxField:
    def test_none_when_the_aux_key_is_absent(self, tmp_path):
        train = tmp_path / "witness.jsonl"
        _write_fixture(train, [
            {"text": "x", "src": "s", "hand_id": "1", "seat": 0},
        ])
        from pokerlm.train import load_aux_field

        assert load_aux_field(train) == [None]

    def test_dict_even_empty_when_the_aux_key_is_present(self, tmp_path):
        train = tmp_path / "treated.jsonl"
        _write_fixture(train, [
            {"text": "x", "src": "s", "hand_id": "1", "seat": 0, "aux": {}},
            {"text": "y", "src": "s", "hand_id": "2", "seat": 0, "aux": {"FLOP": "none"}},
        ])
        from pokerlm.train import load_aux_field

        assert load_aux_field(train) == [{}, {"FLOP": "none"}]

    def test_respects_max_lines_like_load_split(self, tmp_path):
        train = tmp_path / "treated.jsonl"
        _write_fixture(train, FIXTURE_ROWS)
        from pokerlm.train import load_aux_field, load_split

        aux_fields = load_aux_field(train, max_lines=3)
        texts, _srcs = load_split(train, max_lines=3)
        assert len(aux_fields) == len(texts) == 3


class TestBuildAuxTargets:
    def test_positions_and_classes_computed_by_hand_on_the_fixture(self):
        """Reuses `FIXTURE_ROWS` (counts already computed by hand at the top
        of this file): `build_aux_targets` must land, hand by hand, on the
        same streets that `build_aux_row` produces for these texts."""
        from pokerlm.train import build_aux_targets

        texts = [row["text"] for row in FIXTURE_ROWS]
        # The real `aux` of each line, as `build_aux_row` (the
        # converter) would produce them — recomputed here independently of
        # `build_aux_targets`, never copied from its own output.
        aux_fields = [build_aux_row(row)[0]["aux"] for row in FIXTURE_ROWS]

        result = build_aux_targets(texts, aux_fields)

        assert len(result) == 6
        # Line 1 (FLOP+TURN+RIVER): 3 positions.
        assert len(result[0]) == 3
        # Line 2 (preflop fold, no board): 0 positions.
        assert result[1] == []
        # Line 3 (FLOP only): 1 position.
        assert len(result[2]) == 1
        # Line 4 (FLOP+TURN): 2 positions.
        assert len(result[3]) == 2
        # Line 5 (malformed, aux={}): 0 positions.
        assert result[4] == []
        # Line 6 (FLOP+TURN+RIVER): 3 positions.
        assert len(result[5]) == 3
        assert sum(len(r) for r in result) == 9

    def test_class_id_matches_the_closed_vocabulary(self):
        from pokerlm.train import build_aux_targets

        texts = [FULL_LINE]
        aux_fields = [{"FLOP": "backdoor", "TURN": "flush_draw", "RIVER": "flush_made"}]
        result = build_aux_targets(texts, aux_fields)
        assert len(result) == 1
        classes = {klass for _pos, klass in result[0]}
        assert classes == {
            AUX_CLASS_TO_ID["backdoor"], AUX_CLASS_TO_ID["flush_draw"], AUX_CLASS_TO_ID["flush_made"]
        }

    def test_aux_none_or_empty_returns_an_empty_list(self):
        from pokerlm.train import build_aux_targets

        result = build_aux_targets([FULL_LINE, FULL_LINE], [None, {}])
        assert result == [[], []]


class TestMakeBatchAux:
    def test_shape_and_ignore_index_outside_supervised_positions(self):
        from pokerlm.ablation import IGNORE_INDEX
        from pokerlm.train import build_aux_targets, make_batch_aux
        from pokerlm.lang.tokenizer import get_default_tokenizer

        tokenizer = get_default_tokenizer()
        hands = [tokenizer.encode(FULL_LINE, add_special_tokens=True).ids]
        aux_positions = build_aux_targets([FULL_LINE], [{"FLOP": "none", "TURN": "none", "RIVER": "none"}])

        rng = random.Random(0)
        inputs, targets, aux_targets = make_batch_aux(hands, aux_positions, rng, batch_size=4, device="cpu")

        assert inputs.shape == targets.shape == aux_targets.shape
        # The 3 supervised positions (one per street) carry a valid class;
        # everything else is IGNORE_INDEX.
        n_supervised = int((aux_targets != IGNORE_INDEX).sum())
        assert n_supervised == 4 * 3  # 4 rows of the batch, the same hand drawn each time

    def test_empty_list_supervises_no_position(self):
        from pokerlm.ablation import IGNORE_INDEX
        from pokerlm.train import make_batch_aux
        from pokerlm.lang.tokenizer import get_default_tokenizer

        tokenizer = get_default_tokenizer()
        hands = [tokenizer.encode(FULL_LINE, add_special_tokens=True).ids]
        aux_positions = [[]]  # hand without any supervised position

        rng = random.Random(0)
        _inputs, _targets, aux_targets = make_batch_aux(hands, aux_positions, rng, batch_size=2, device="cpu")
        assert bool((aux_targets == IGNORE_INDEX).all())


class TestRunIntegrationOnTheProducedCorpus:
    """`python -m pokerlm train --fast --train-path
    data/anti-flush-blindness/train-aux.jsonl` (treated) vs `--train-path
    data/train.jsonl` (control) — outside `runs/` (`--out-dir` in
    `tmp_path`), only a few steps. Skipped if the produced corpus (not
    versioned) is absent locally."""

    def _args(self, tmp_path, train_path):
        return argparse.Namespace(
            fast=True,
            train_path=str(train_path),
            val_path=str(REPO_ROOT / "data" / "val.jsonl"),
            out_dir=str(tmp_path),
            device="cpu",
            seed=0,
            batch_size=8,
            target_tokens=60_000_000,
            steps=10,
            max_train_lines=2000,
            max_val_lines=500,
            eval_interval=None,
            resume=None,
        )

    def test_treated_activates_the_signal_and_adds_the_head(self, tmp_path):
        train_aux = DEFAULT_TRAIN_AUX_PATH
        val_path = REPO_ROOT / "data" / "val.jsonl"
        if not train_aux.exists() or not val_path.exists():
            pytest.skip("train-aux.jsonl or val.jsonl absent (corpus not (re)generated locally)")

        from pokerlm.train import run

        code = run(self._args(tmp_path, train_aux))
        assert code == 0

        run_dirs = list(tmp_path.iterdir())
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]

        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["aux_active"] is True
        assert summary["aux_positions_total"] > 0
        assert summary["n_params"] == 2_737_536 + 192 * 4  # dim(192, default) * 4 classes, bias=False

        header = (run_dir / "metrics.csv").read_text().splitlines()[0].split(",")
        assert "aux_loss" in header

        reloaded = load_model(str(run_dir / "best.pt"))
        assert reloaded.config.aux_classes == 4
        assert reloaded.aux_head is not None

    def test_control_changes_nothing(self, tmp_path):
        train_path = REPO_ROOT / "data" / "train.jsonl"
        val_path = REPO_ROOT / "data" / "val.jsonl"
        if not train_path.exists() or not val_path.exists():
            pytest.skip("data/{train,val}.jsonl absent locally")

        from pokerlm.train import run

        code = run(self._args(tmp_path, train_path))
        assert code == 0

        run_dirs = list(tmp_path.iterdir())
        run_dir = run_dirs[0]
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["aux_active"] is False
        assert summary["aux_positions_total"] == 0
        assert summary["aux_loss_final"] is None
        assert summary["n_params"] == 2_737_536

        reloaded = load_model(str(run_dir / "best.pt"))
        assert reloaded.config.aux_classes == 0
        assert reloaded.aux_head is None
