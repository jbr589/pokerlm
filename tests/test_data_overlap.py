"""Tests of `pokerlm.data.overlap` on synthetic `.phhs` fixtures.

No real corpus is read: each fixture is a few hand-written TOML hands, so the
expected counts are known by construction.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pokerlm.data import overlap
from pokerlm.data.overlap import FileInfo, analyse, make_index, parse_deals


def _hand(number: int, p1: str, p2: str, boards: list[str]) -> str:
    actions = [f"d dh p1 {p1}", f"d dh p2 {p2}", "p2 cc", "p1 cc"]
    for cards in boards:
        actions += [f"d db {cards}", "p1 cc", "p2 cc"]
    quoted = ", ".join(f"'{a}'" for a in actions)
    return (
        f"[{number + 1}]\nvariant = 'NT'\nblinds_or_straddles = [1, 2]\n"
        f"starting_stacks = [400, 400]\nactions = [{quoted}]\nhand = {number}\n"
        "players = ['A', 'B']\n_results = [0, 0]\n"
    )


def _file(*hands: tuple[str, str, list[str]]) -> str:
    return "\n".join(_hand(i, *h) for i, h in enumerate(hands))


def _analyse(files: dict[str, str], splits: dict[str, str]) -> dict:
    infos = []
    per_file = []
    for name in sorted(files):
        deals, skipped = parse_deals(files[name])
        assert skipped == 0
        per_file.append(deals)
        infos.append(
            FileInfo(
                name,
                splits[name],
                overlap.group_key(Path(name)),
                overlap.pairing_key(Path(name)),
                overlap.number_key(Path(name)),
            )
        )
    return analyse(make_index(per_file), infos)


PAIR = "x.A.B.match"

_DECK = [r + su for su in "cdhs" for r in "23456789TJQKA"]


def _distinct_deal(i: int) -> tuple[str, str]:
    """Two hands of 2 cards, different for every i < 48 (no key shared by two matches)."""
    return _DECK[i] + _DECK[i + 1], _DECK[i + 2] + _DECK[i + 3]


class TestPrimitives:
    def test_board_roundtrip(self):
        for board in [(), (0, 5, 51), (3, 9, 40, 12), (1, 2, 3, 4, 51)]:
            assert overlap.decode_board(overlap.encode_board(board)) == board

    def test_flop_order_is_ignored_turn_order_is_not(self):
        flop_a = overlap.board_tuple([40, 3, 17, 8])
        flop_b = overlap.board_tuple([3, 17, 40, 8])
        assert flop_a == flop_b
        assert overlap.board_tuple([3, 17, 40, 8, 9]) != overlap.board_tuple([3, 17, 40, 9, 8])

    def test_key_is_independent_of_seat_and_card_order(self):
        a, b = [overlap._card("Ah"), overlap._card("Kd")], [overlap._card("2c"), overlap._card("7s")]
        assert overlap.deal_key(a, b) == overlap.deal_key(b, a)
        assert overlap.deal_key(a, b) == overlap.deal_key(a[::-1], b[::-1])

    def test_classification(self):
        flop = (1, 2, 3)
        assert overlap.classify(flop + (9,), flop) == "confirmed"
        assert overlap.classify(flop, flop) == "confirmed"
        assert overlap.classify((), flop) == "no_board"
        assert overlap.classify((), ()) == "no_board"
        assert overlap.classify((1, 2, 4), flop) == "conflict"


class TestParse:
    def test_hand_without_both_hole_cards_is_skipped(self):
        text = _file(("AhKd", "2c7s", ["9h4c3s"])) + "\n[9]\nactions = ['d dh p1 AhKd']\nhand = 8\n"
        deals, skipped = parse_deals(text)
        assert len(deals) == 1 and skipped == 1


class TestCounts:
    def test_fwd_rev_replay_is_one_confirmed_pair_even_when_one_side_folds_early(self):
        # rev: the seats hold the same cards; one side stops at the flop, the other plays the turn.
        files = {
            PAIR + "1fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s", "Qs"])),
            PAIR + "1rev.phhs": _file(("AhKd", "2c7s", ["3s9h4c"])),
            PAIR + "2fwd.phhs": _file(("JhJd", "5c5s", [])),
        }
        splits = {PAIR + "1fwd.phhs": "train", PAIR + "1rev.phhs": "val", PAIR + "2fwd.phhs": "test"}
        result = _analyse(files, splits)
        row = result["counts"]["fwdrev/confirmed"]
        assert row["all"] == 1 and row["same_index"] == 1 and row["train|val"] == 1
        assert result["deals_with_confirmed_twin"]["val|train"] == 1
        assert result["deals_with_confirmed_twin"]["train|val"] == 1
        assert result["deals_with_confirmed_twin"]["test|train"] == 0
        assert result["counts"]["distinct_number/confirmed"] == {}

    def test_swapped_seats_do_not_hide_a_replay(self):
        files = {
            PAIR + "1fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s"])),
            PAIR + "1rev.phhs": _file(("2c7s", "AhKd", ["9h4c3s"])),
        }
        splits = {PAIR + "1fwd.phhs": "train", PAIR + "1rev.phhs": "test"}
        result = _analyse(files, splits)
        assert result["counts"]["fwdrev/confirmed"]["train|test"] == 1

    def test_both_sides_folded_before_the_flop_is_reported_apart(self):
        files = {
            PAIR + "1fwd.phhs": _file(("AhKd", "2c7s", [])),
            PAIR + "1rev.phhs": _file(("AhKd", "2c7s", [])),
        }
        splits = {PAIR + "1fwd.phhs": "train", PAIR + "1rev.phhs": "val"}
        result = _analyse(files, splits)
        assert result["counts"]["fwdrev/no_board"]["all"] == 1
        assert result["counts"]["fwdrev/no_board"]["train|val"] == 1
        assert result["counts"]["fwdrev/confirmed"] == {}
        assert result["deals_with_confirmed_twin"]["val|train"] == 0

    def test_no_overlap_when_the_keys_differ(self):
        files = {
            PAIR + "1fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s"])),
            PAIR + "1rev.phhs": _file(("AhKd", "2c7h", ["9h4c3s"])),
        }
        splits = {PAIR + "1fwd.phhs": "train", PAIR + "1rev.phhs": "val"}
        result = _analyse(files, splits)
        assert result["keys_shared"] == 0
        assert all(v == {} for v in result["counts"].values())

    def test_matches_of_different_numbers_sharing_a_key_are_the_null_not_an_overlap(self):
        # Same hands in two different matches: a coincidence. Same flop: counted as a
        # (null) confirmed pair; a different flop: a conflict. Neither is a fwd/rev pair.
        files = {
            PAIR + "1fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s"]), ("QhQd", "8c8s", ["9h4c3s"])),
            PAIR + "2fwd.phhs": _file(("AhKd", "2c7s", ["3s9h4c"]), ("QhQd", "8c8s", ["Th5c2s"])),
        }
        splits = {PAIR + "1fwd.phhs": "train", PAIR + "2fwd.phhs": "val"}
        result = _analyse(files, splits)
        assert result["counts"]["distinct_number/confirmed"]["all"] == 1
        assert result["counts"]["distinct_number/confirmed"]["train|val"] == 1
        assert result["counts"]["distinct_number/conflict"]["all"] == 1
        assert result["counts"]["fwdrev/confirmed"] == {}

    def test_same_match_number_under_another_pairing_is_a_replay_of_the_deck_not_the_null(self):
        # The corpus replays one deck under several pairings: same number, other bots.
        files = {
            "x.A.B.match7fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s"])),
            "x.A.C.match7fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s"])),
        }
        splits = {"x.A.B.match7fwd.phhs": "train", "x.A.C.match7fwd.phhs": "val"}
        result = _analyse(files, splits)
        assert result["counts"]["same_number/confirmed"]["train|val"] == 1
        assert result["counts"]["distinct_number/confirmed"] == {}
        assert result["counts"]["fwdrev/confirmed"] == {}

    def test_two_deals_of_one_file_are_not_a_replay(self):
        files = {
            PAIR + "1fwd.phhs": _file(("AhKd", "2c7s", ["9h4c3s"]), ("AhKd", "2c7s", ["9h4c3s"])),
        }
        result = _analyse(files, {PAIR + "1fwd.phhs": "train"})
        assert result["counts"]["same_file/confirmed"]["all"] == 1
        assert result["counts"]["fwdrev/confirmed"] == {}


class TestReport:
    def _corpus(self, directory: Path) -> None:
        for number in range(1, 6):
            for direction in ("fwd", "rev"):
                (directory / f"x.A.B.match{number}{direction}.phhs").write_text(
                    _file(("AhKd", "2c7s", ["9h4c3s"]), ("JhJd", "5c5s", []))
                )

    def test_report_is_deterministic_and_has_the_four_counts(self, tmp_path):
        self._corpus(tmp_path)
        text_1, results = overlap.run(tmp_path, "legacy")
        text_2, _ = overlap.run(tmp_path, "legacy")
        assert text_1 == text_2
        for marker in ("(i) ", "(ii) ", "(iii) ", "(iv) ", "(v) "):
            assert marker in text_1
        assert results["legacy"]["deals"]["train"] + results["legacy"]["deals"]["val"] + results["legacy"]["deals"]["test"] == 20

    def test_grouped_split_has_no_confirmed_cross_split_pair_where_legacy_has_some(self, tmp_path):
        for number in range(1, 41):
            for direction in ("fwd", "rev"):
                (tmp_path / f"x.A.B.match{number}{direction}.phhs").write_text(
                    _file((*_distinct_deal(number), ["9h4c3s"]))
                )
        _, results = overlap.run(tmp_path, "both")

        def cross(result):
            row = result["counts"]["fwdrev/confirmed"]
            return row.get("train|val", 0) + row.get("train|test", 0) + row.get("val|test", 0)

        assert cross(results["legacy"]) > 0
        assert cross(results["grouped"]) == 0
        assert results["grouped"]["files"] == {"train": 64, "val": 8, "test": 8}

    def test_main_writes_the_json(self, tmp_path, capsys):
        self._corpus(tmp_path)
        out = tmp_path / "out" / "overlap.json"
        assert overlap.main(["--source-dir", str(tmp_path), "--split", "legacy", "--json-out", str(out)]) == 0
        assert out.exists()
        assert "ACPC deal overlap - split: legacy" in capsys.readouterr().out

    def test_missing_corpus_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            overlap.run(tmp_path, "legacy")
