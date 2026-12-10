"""Tests of the ACPC corpus built by `pokerlm/data/build.py`.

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

from pokerlm.data import build as data_build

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


def _match_files(n_matches: int, pairing: str = "p.A.B") -> list[Path]:
    return [
        Path(f"{pairing}.match{i}{direction}.phhs")
        for i in range(n_matches)
        for direction in ("fwd", "rev")
    ]


class TestGroupKey:
    def test_fwd_and_rev_of_a_match_share_a_group(self):
        assert data_build.group_key(Path("p.A.B.match7fwd.phhs")) == data_build.group_key(
            Path("p.A.B.match7rev.phhs")
        )

    def test_group_is_pairing_plus_match_number(self):
        assert data_build.group_key(Path("p.A.B.match7fwd.phhs")) == "p.A.B.match7"
        assert data_build.pairing_key(Path("p.A.B.match7fwd.phhs")) == "p.A.B"
        # match 1 is not match 17, and the same number under another pairing is another match
        assert data_build.group_key(Path("p.A.B.match1fwd.phhs")) != data_build.group_key(
            Path("p.A.B.match17fwd.phhs")
        )
        assert data_build.group_key(Path("p.A.B.match1fwd.phhs")) != data_build.group_key(
            Path("p.A.C.match1fwd.phhs")
        )

    def test_number_key_is_shared_across_pairings(self):
        assert data_build.number_key(Path("p.A.B.match7fwd.phhs")) == data_build.number_key(
            Path("p.A.C.match7rev.phhs")
        )
        assert data_build.number_key(Path("p.A.B.match7fwd.phhs")) != data_build.number_key(
            Path("p.A.B.match17fwd.phhs")
        )

    def test_a_file_off_the_pattern_is_its_own_group(self):
        assert data_build.group_key(Path("odd.phhs")) == "odd.phhs"


def _corpus_files(n_numbers: int, n_pairings: int = 10) -> list[Path]:
    """`n_pairings` pairings x `n_numbers` match numbers x (fwd, rev), like the ACPC corpus."""
    return [
        file
        for k in range(n_pairings)
        for file in _match_files(n_numbers, pairing=f"p.A{k}.B{k}")
    ]


class TestGroupedSplit:
    def test_a_match_number_is_never_spread_over_two_splits(self):
        """Same number = same deals under every pairing, fwd and rev alike."""
        files = _corpus_files(40)
        parts = data_build.split_files_grouped(files, data_build.DEFAULT_SEED)
        numbers = [{data_build.number_key(f) for f in part} for part in parts]
        assert numbers[0].isdisjoint(numbers[1])
        assert numbers[0].isdisjoint(numbers[2])
        assert numbers[1].isdisjoint(numbers[2])

    def test_every_file_lands_in_exactly_one_split_with_all_its_siblings(self):
        files = _corpus_files(40)
        parts = data_build.split_files_grouped(files, data_build.DEFAULT_SEED)
        assert sorted(f.name for part in parts for f in part) == sorted(f.name for f in files)
        for part in parts:
            # a split holds every file (all 10 pairings, fwd and rev) of each of its numbers
            by_number: dict[str, int] = {}
            for f in part:
                by_number[data_build.number_key(f)] = by_number.get(data_build.number_key(f), 0) + 1
            assert set(by_number.values()) <= {20}

    def test_proportions_are_80_10_10_of_the_match_numbers(self):
        parts = data_build.split_files_grouped(_corpus_files(60), data_build.DEFAULT_SEED)
        assert [len(p) for p in parts] == [960, 120, 120]
        assert [len({data_build.number_key(f) for f in p}) for p in parts] == [48, 6, 6]

    def test_split_is_deterministic_and_does_not_depend_on_the_input_order(self):
        files = _corpus_files(40)
        first = data_build.split_files_grouped(files, 1)
        second = data_build.split_files_grouped(list(reversed(files)), 1)
        assert first == second
        assert first != data_build.split_files_grouped(files, 2)

    def test_the_legacy_split_can_spread_a_match(self):
        """The reason for the change: by file, a match is often cut in two."""
        files = _match_files(60)
        parts = data_build._split_files(files, data_build.DEFAULT_SEED)
        owner = {f.name: i for i, part in enumerate(parts) for f in part}
        cut = [i for i in range(60) if owner[f"p.A.B.match{i}fwd.phhs"] != owner[f"p.A.B.match{i}rev.phhs"]]
        assert cut


class TestLegacySplitSwitch:
    def test_select_split_legacy_is_the_original_order(self):
        files = [Path(f"f{i}.phhs") for i in range(10)]
        train, val, test = data_build._select_split(files, 20260730, legacy_split=True)
        # Pinned from the original `_split_files` (seed 20260730): the order matters
        # because it fixes the line order of `train.jsonl` and hence its SHA-256.
        assert [f.name for f in train] == ["f5.phhs", "f6.phhs", "f8.phhs", "f3.phhs", "f0.phhs", "f1.phhs", "f7.phhs", "f4.phhs"]
        assert [f.name for f in val] == ["f2.phhs"]
        assert [f.name for f in test] == ["f9.phhs"]

    def test_select_split_defaults_to_grouped(self):
        files = _corpus_files(40)
        assert data_build._select_split(files, 3, legacy_split=False) == data_build.split_files_grouped(files, 3)

    def test_cli_exposes_the_legacy_switch(self):
        from pokerlm.__main__ import build_parser

        parser = build_parser()
        assert parser.parse_args(["build-data"]).legacy_split is False
        assert parser.parse_args(["build-data", "--legacy-split"]).legacy_split is True

    def test_build_end_to_end_on_a_tiny_corpus(self, tmp_path):
        source = tmp_path / "src"
        source.mkdir()
        hand = (
            "[1]\nvariant = 'NT'\nante_trimming_status = false\nantes = [0, 0]\n"
            "blinds_or_straddles = [1, 2]\nmin_bet = 2\nstarting_stacks = [400, 400]\n"
            "actions = ['d dh p1 {a}', 'd dh p2 {b}', 'p2 cbr 7', 'p1 f']\nhand = 0\n"
            "players = ['A', 'B']\n_results = [-2, 2]\n"
        )
        cards = ["AhKd", "2c7s", "QhQd", "8c8s", "JhTd", "5c4s", "9h9d", "3c3s", "AcKs", "6d7h"]
        for pairing in ("p.A.B", "p.A.C"):
            for i in range(10):
                for direction in ("fwd", "rev"):
                    (source / f"{pairing}.match{i}{direction}.phhs").write_text(
                        hand.format(a=cards[i], b=cards[(i + 1) % 10])
                    )
        for legacy in (False, True):
            out = tmp_path / ("legacy" if legacy else "grouped")
            summary = data_build.build(source_dir=source, out_dir=out, legacy_split=legacy)
            assert sum(summary["n_files"].values()) == 40
            srcs = {
                split: {json.loads(line)["src"] for line in (out / f"{split}.jsonl").read_text().splitlines()}
                for split in SPLITS
            }
            numbers = {s: {data_build.number_key(Path(n)) for n in names} for s, names in srcs.items()}
            if not legacy:
                assert numbers["train"].isdisjoint(numbers["val"])
                assert numbers["train"].isdisjoint(numbers["test"])
                assert numbers["val"].isdisjoint(numbers["test"])
            else:
                expected = data_build._split_files(sorted(source.glob("*.phhs")), data_build.DEFAULT_SEED)
                assert [len(p) for p in expected] == [summary["n_files"][s] for s in SPLITS]


class TestGroupedCorpus:
    def test_match_numbers_are_disjoint_across_splits(self, splits):
        """(g) No match number appears in two splits: the matches that carry the same
        number replay the same deals under every pairing, `fwd` and `rev` alike, so a
        split by file (or by pairing + number) leaks deals (see `data/acpc-overlap/`).
        Fails on a corpus built with `--legacy-split`."""
        number_sets = {
            split: {data_build.number_key(Path(row["src"])) for row in rows}
            for split, rows in splits.items()
        }
        assert number_sets["train"].isdisjoint(number_sets["val"])
        assert number_sets["train"].isdisjoint(number_sets["test"])
        assert number_sets["val"].isdisjoint(number_sets["test"])


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "CHECKSUMS.txt").is_file()
    or not (REPO_ROOT / "data" / "weight-edit" / "preregistration.toml").is_file(),
    reason="data/ is not in the source distribution (a clone always has it)",
)
class TestChecksumsFile:
    """`data/CHECKSUMS.txt` has two blocks (default split, `--legacy-split`)."""

    @staticmethod
    def _blocks() -> list[dict[str, str]]:
        path = Path(__file__).resolve().parents[1] / "data" / "CHECKSUMS.txt"
        blocks: list[dict[str, str]] = []
        for line in path.read_text().splitlines():
            if line.startswith("# --- Block"):
                blocks.append({})
            parts = line.split()
            if len(parts) == 2 and not line.startswith("#"):
                blocks[-1][parts[1]] = parts[0]
        return blocks

    def test_two_blocks_of_three_fingerprints(self):
        blocks = self._blocks()
        assert len(blocks) == 2
        for block in blocks:
            assert sorted(block) == ["test.jsonl", "train.jsonl", "val.jsonl"]
        assert blocks[0] != blocks[1]

    def test_legacy_block_is_last_and_pinned_by_the_weight_edit_preregistration(self):
        """`pokerlm/weightedit` keeps the last fingerprint per file name: the legacy
        block must come last so that it still reads the corpus the experiment pins."""
        legacy = self._blocks()[1]
        prereg = (Path(__file__).resolve().parents[1] / "data" / "weight-edit" / "preregistration.toml").read_text()
        assert legacy["val.jsonl"] in prereg
        assert legacy["test.jsonl"] in prereg
