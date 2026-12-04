"""Tests of the ACPC corpus built by `pokerlm.data.build`.

These tests read `data/{train,val,test}.jsonl` — produced by
`python -m pokerlm build-data` (target `make data`) — rather than
re-parsing on every run: re-parsing takes ~3-4 minutes, and the point of these
tests is to check the *guarantees of the split already built*, not to
re-run the parse.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

SPLITS = ("train", "val", "test")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        pytest.skip(
            f"{path} missing — run `make data` (or `python -m pokerlm build-data`) "
            "before running these tests."
        )
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def splits() -> dict[str, list[dict]]:
    return {split: _read_jsonl(DATA_DIR / f"{split}.jsonl") for split in SPLITS}


@pytest.fixture(scope="module")
def all_rows(splits: dict[str, list[dict]]) -> list[dict]:
    return splits["train"] + splits["val"] + splits["test"]


class TestHeroSeatRepair:
    def test_hero_position_split_between_45_and_55_percent(self, all_rows):
        """(a) Hero SB/BB breakdown within [45%, 55%] — the absence
        of SB bias (a parser that only generated `p1`'s perspective
        would tag 100% of the hands [HERO] SB) must produce a breakdown close to 50/50."""
        counts = {"SB": 0, "BB": 0}
        for row in all_rows:
            marker = row["text"].find("[HERO] ")
            assert marker != -1, f"no [HERO] tag in: {row['text']!r}"
            pos = row["text"][marker + len("[HERO] ") :].split(" ", 1)[0]
            assert pos in counts, f"unexpected hero position: {pos!r}"
            counts[pos] += 1

        total = counts["SB"] + counts["BB"]
        assert total > 0
        sb_pct = counts["SB"] / total * 100
        bb_pct = counts["BB"] / total * 100
        assert 45.0 <= sb_pct <= 55.0, f"SB = {sb_pct:.1f} % (attendu [45,55])"
        assert 45.0 <= bb_pct <= 55.0, f"BB = {bb_pct:.1f} % (attendu [45,55])"


class TestStructuralUniqueness:
    def test_no_duplicate_src_hand_id_seat_triplet(self, all_rows):
        """(b) Structural uniqueness: (src, hand_id, seat) is the natural
        identity of a line (one file, one hand, one seat) — it must
        be unique, unlike the textual identity which
        legitimately collides (see test_textual_collision_is_measured)."""
        seen: set[tuple[str, str, int]] = set()
        duplicates = []
        for row in all_rows:
            key = (row["src"], row["hand_id"], row["seat"])
            if key in seen:
                duplicates.append(key)
            seen.add(key)

        assert not duplicates, f"duplicated (src, hand_id, seat) triplets: {duplicates[:10]}"


class TestSplitByFile:
    def test_src_sets_are_disjoint_across_splits(self, splits):
        """(c) A source file never appears in two splits — the
        split is done by file, never by hand (hands from the same
        match are correlated: same two bots, same seed)."""
        src_sets = {split: {row["src"] for row in rows} for split, rows in splits.items()}

        assert src_sets["train"].isdisjoint(src_sets["val"]), (
            "files present in both train and val: "
            f"{sorted(src_sets['train'] & src_sets['val'])[:5]}"
        )
        assert src_sets["train"].isdisjoint(src_sets["test"]), (
            "files present in both train and test: "
            f"{sorted(src_sets['train'] & src_sets['test'])[:5]}"
        )
        assert src_sets["val"].isdisjoint(src_sets["test"]), (
            "files present in both val and test: "
            f"{sorted(src_sets['val'] & src_sets['test'])[:5]}"
        )


class TestTextualDedupValTest:
    def test_no_textual_overlap_between_train_and_val_or_test(self, splits):
        """(d) Empty textual intersection between train and val/test.

        The bot-vs-bot corpus has a real textual collision rate
        (~28% measured, see docs/0-the-data.md): this is not a defect
        in itself (two distinct hands often produce the same short
        CPN sequence once the amounts are snapped to BB), but leaving
        such lines in val/test would turn memorisation
        into false generalisation. `build.py` already removes them; this test
        checks that the delivered result holds this guarantee."""
        train_texts = {row["text"] for row in splits["train"]}
        val_texts = {row["text"] for row in splits["val"]}
        test_texts = {row["text"] for row in splits["test"]}

        overlap_val = train_texts & val_texts
        overlap_test = train_texts & test_texts

        assert not overlap_val, f"{len(overlap_val)} val lines overlap train (e.g. {next(iter(overlap_val))!r})"
        assert not overlap_test, f"{len(overlap_test)} test lines overlap train (e.g. {next(iter(overlap_test))!r})"


class TestTagsHeadsUp:
    def test_no_mtt_or_6max_tag(self, all_rows):
        """(e) No occurrence of [MTT] or [6MAX] — the ACPC files
        are 200 BB heads-up (`starting_stacks = [400, 400]`,
        `blinds_or_straddles = [1, 2]`), never 6-max nor tournament."""
        for row in all_rows:
            assert "[MTT]" not in row["text"], row["text"]
            assert "[6MAX]" not in row["text"], row["text"]


class TestVolume:
    def test_at_least_three_million_lines_total(self, all_rows):
        """(f) >= 3,000,000 lines in total (2 perspectives x ~3.6 M hands
        over 1,200 ACPC 2009 files, far beyond the volume needed
        for a model of 2.7 M parameters)."""
        assert len(all_rows) >= 3_000_000, f"{len(all_rows):,} lignes (attendu >= 3 000 000)"
