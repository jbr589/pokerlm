"""Judges of the Claude bench's REPLAY and REPORT layer (contract: `replay_deal`,
`--verify-journals`, `--report <dir> --matrix`).

The whole module is skipped until phase 4 implements these features; the ONLY
change allowed later is the removal of the `pytestmark` line below. Everything
is fabricated: journals written by hand (or by playing the engine with scripted
agents), no agent, no API, no checkpoint, no network.

Hand-computed values:

  - BB/100 = 100 * (sum of pair scores) / (2 * pairs): four pairs scoring +1.5
    each -> 100 * 6 / 8 = 75.0; four pairs scoring -1.0 -> -50.0; the pokerlm
    row is the exact opposite of the witness row (+50.0);
  - paired comparison on common seeds EXCLUDING any seed that has an `aborted`
    line in a compared cell: small = [1, aborted, 3, 4], large = [3, 5, 3, 3]
    -> differences (large - small) on seeds {1000, 1002, 1003} = [2, 0, -1],
    mean 1/3 per pair -> 100 * (1/3) / 2 = 16.667 BB/100; had the aborted seed
    been kept as a 0 score for small, its difference would be 5 - 0 = 5 and the
    mean (2 + 5 + 0 - 1) / 4 = 1.5 per pair -> 75.0. 75.0 is no bootstrap atom:
    resampling 3 differences gives means sum/3, and 1.5 would need a sum of 4.5
    (the earlier forbidden 50.0 WAS an atom: the all-1 resample of the small
    cell's own CI, so the judge failed whatever the code did);
  - degenerate Holm case: paired differences identically 0 give a two-sided
    bootstrap p = 1.0, and Holm leaves 1.0 at 1.0.

Failure witnesses: `test_j10_a_clean_row_is_not_flagged` (the "falsified row
detected" checks are only meaningful if a clean row passes) and
`test_j13_verify_journals_ok_then_ko` (OK and KO on the same data, one row apart).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")

SMALL, LARGE = "bench-small-1", "bench-large-1"


# ── Engine-played rows (J10, J13) ─────────────────────────────────────────────


class _Decision:
    def __init__(self, applied):
        self.applied = applied


class _CheckCall:
    def decide(self, engine, seat):
        legal = engine.legal_actions(seat)
        return _Decision(engine.apply_action("x" if "x" in legal else "c"))


class _MaxAggression:
    def decide(self, engine, seat):
        legal = engine.legal_actions(seat)
        aggressive = [t for t in legal if t == "a" or t.startswith(("b_", "r_"))]
        return _Decision(engine.apply_action(aggressive[-1] if aggressive else ("x" if "x" in legal else "c")))


def _played_row(seed, orientation="direct", model=SMALL, opponent="always-fold"):
    from pokerlm.league.match import play_deal

    agents = {0: _MaxAggression(), 1: _CheckCall()}
    deal = play_deal(seed, agents, orientation=orientation)
    nets = list(deal.net_bb)
    return {
        "idempotency_key": f"{model}|{seed}|{orientation}", "model": model, "opponent": opponent,
        "seed": seed, "orientation": orientation, "status": "ok",
        "actions": [[e.seat, e.token] for e in deal.action_log],
        "net_bb_llm_seat0": nets[0], "net_bb_llm_seat1": nets[1], "net_bb": nets,
    }


def _detected(row) -> bool:
    """True if `replay_deal` raises on `row`, or replays to a net different from the row's own."""
    from pokerlm.league.bench import replay_deal

    try:
        replayed = replay_deal(row)
    except Exception:  # noqa: BLE001 — any refusal counts as a detection
        return True
    return tuple(replayed) != (row["net_bb_llm_seat0"], row["net_bb_llm_seat1"])


def test_j10_replay_deal_gives_back_the_net_bb_of_the_row():
    from pokerlm.league.bench import replay_deal

    checked = 0
    for seed in range(40):
        row = _played_row(seed)
        assert len(row["actions"]) >= 2, "an engine-played row with real actions"
        assert tuple(replay_deal(row)) == (row["net_bb_llm_seat0"], row["net_bb_llm_seat1"])
        checked += 1
    assert checked == 40


def test_j10_a_clean_row_is_not_flagged():
    assert not _detected(_played_row(3))


def test_j10_falsified_actions_or_net_are_detected():
    row = _played_row(11)
    # An illegal action (a check facing the blind) at the first decision.
    illegal = dict(row, actions=[[row["actions"][0][0], "x"]] + row["actions"][1:])
    assert _detected(illegal)
    # A legal but different first action (fold) changes the whole hand: the logged tail no longer fits.
    different = dict(row, actions=[[row["actions"][0][0], "f"]] + row["actions"][1:])
    assert _detected(different)
    # A falsified net_bb on an untouched action list.
    falsified = dict(row, net_bb_llm_seat0=row["net_bb_llm_seat0"] + 1.0, net_bb_llm_seat1=row["net_bb_llm_seat1"] - 1.0,
                     net_bb=[row["net_bb"][0] + 1.0, row["net_bb"][1] - 1.0])
    assert _detected(falsified)


# ── CLI helper ────────────────────────────────────────────────────────────────


def _cli(argv, flags=()):
    import argparse

    from pokerlm.league.run import add_league_arguments, run

    parser = argparse.ArgumentParser(prog="pokerlm league")
    add_league_arguments(parser)
    missing = [f for f in flags if f not in parser._option_string_actions]
    assert not missing, f"`pokerlm league` does not know the flag(s) {missing}"
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code
    return run(args)


# ── J13. --verify-journals ────────────────────────────────────────────────────


def _write_journal(directory: Path, rows, name=f"bench-{SMALL}.jsonl"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def test_j13_verify_journals_ok_then_ko(tmp_path, capsys):
    rows = [_played_row(seed) for seed in range(5)]
    _write_journal(tmp_path / "good" / "vs-always-fold", rows)
    assert _cli(["--verify-journals", str(tmp_path / "good")], ("--verify-journals",)) == 0
    ok_out = capsys.readouterr().out
    assert re.search(r"\b5\b", ok_out) and not re.search(r"\bKO\b\D{0,5}[1-9]", ok_out)

    bad = [dict(r) for r in rows]
    bad[2] = dict(bad[2], net_bb_llm_seat0=bad[2]["net_bb_llm_seat0"] + 1.0, net_bb=[bad[2]["net_bb"][0] + 1.0, bad[2]["net_bb"][1]])
    _write_journal(tmp_path / "bad" / "vs-always-fold", bad)
    assert _cli(["--verify-journals", str(tmp_path / "bad")], ("--verify-journals",)) != 0
    ko_out = capsys.readouterr().out
    assert re.search(r"KO\D{0,5}1\b|\b1\b\D{0,5}KO", ko_out), ko_out


# ── J12. The matrix report ────────────────────────────────────────────────────


def _config(tmp_path) -> Path:
    path = tmp_path / "campaign.toml"
    path.write_text(
        "[campaign]\nseed_base = 1000\npairs = 4\n\n"
        f"[[models]]\nid = \"{SMALL}\"\nsize = \"small\"\n\n[[models]]\nid = \"{LARGE}\"\nsize = \"large\"\n\n"
        "[analysis]\nprimary = [\"C1\", \"C2\", \"C3\", \"C4\"]\nalpha = 0.05\n",
        encoding="utf-8",
    )
    return path


def _cell_rows(model, opponent, scores, *, aborted=(), prior_aborted=()):
    """`scores[i]` = pair score of seed 1000 + i for `model`: direct line carries it, mirror line carries 0."""
    rows = []
    for i, score in enumerate(scores):
        seed = 1000 + i
        for orientation in ("direct", "mirror"):
            key = f"{model}|{seed}|{orientation}"
            base = {"idempotency_key": key, "model": model, "opponent": opponent, "seed": seed,
                    "orientation": orientation, "actions": [], "calls": [], "cost_usd": 0.0}
            if seed in prior_aborted:
                rows.append(dict(base, status="aborted", net_bb_llm_seat0=None, net_bb_llm_seat1=None))
            if seed in aborted:
                rows.append(dict(base, status="aborted", net_bb_llm_seat0=None, net_bb_llm_seat1=None))
                continue
            nets = (score, -score) if orientation == "direct" else (0.0, 0.0)
            rows.append(dict(base, status="ok", net_bb_llm_seat0=nets[0], net_bb_llm_seat1=nets[1]))
    return rows


def _write_cells(root: Path, cells, *, fragments=1):
    """`cells` = [(model, opponent, scores, kwargs)]; each journal split in `fragments` run ids."""
    for model, opponent, scores, kwargs in cells:
        rows = _cell_rows(model, opponent, scores, **kwargs)
        step = -(-len(rows) // fragments)
        for n in range(fragments):
            _write_journal(root / f"vs-{opponent}", rows[n * step:(n + 1) * step], name=f"frag{n}-{model}.jsonl")


def _report(tmp_path, root, capsys) -> str:
    code = _cli(["--report", str(root), "--matrix", "--config", str(_config(tmp_path))], ("--report", "--matrix"))
    assert code == 0
    return capsys.readouterr().out


def _numbers_on_row(text, label):
    numbers = []
    for line in text.splitlines():
        if re.match(rf"^[\s|]*{re.escape(label)}\b", line):
            numbers += [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", line)]
    assert numbers, f"no matrix row starting with {label!r} in:\n{text}"
    return numbers


def _has(numbers, value, tol=0.01):
    return any(abs(n - value) <= tol for n in numbers)


BASE_CELLS = [
    (SMALL, "always-fold", [1.5] * 4, {}),
    ("always-fold", "pokerlm", [-1.0] * 4, {}),
]


def test_j12_matrix_has_hand_computed_bb_per_100_and_pokerlm_is_the_witness_opposite(tmp_path, capsys):
    _write_cells(tmp_path / "d", BASE_CELLS)
    out = _report(tmp_path, tmp_path / "d", capsys)
    assert _has(_numbers_on_row(out, SMALL), 75.0)
    assert _has(_numbers_on_row(out, "always-fold"), -50.0)
    assert _has(_numbers_on_row(out, "pokerlm"), 50.0), "the pokerlm row is the opposite of the witness row"


def test_j12_report_is_byte_identical_across_two_calls(tmp_path, capsys):
    _write_cells(tmp_path / "d", BASE_CELLS + [(LARGE, "always-fold", [1.0, 2.0, -1.0, 3.0], {})])
    assert _report(tmp_path, tmp_path / "d", capsys) == _report(tmp_path, tmp_path / "d", capsys)


def test_j12_last_line_per_key_and_fragments_do_not_change_the_report(tmp_path, capsys):
    _write_cells(tmp_path / "plain", BASE_CELLS)
    reference = _report(tmp_path, tmp_path / "plain", capsys)

    # An earlier `aborted` line replayed later: only the LAST line of the key counts.
    _write_cells(tmp_path / "replayed", [(SMALL, "always-fold", [1.5] * 4, {"prior_aborted": (1001,)}), BASE_CELLS[1]])
    assert _report(tmp_path, tmp_path / "replayed", capsys) == reference

    # One cell spread over three fragments (several run ids): all are read.
    _write_cells(tmp_path / "frag", BASE_CELLS, fragments=3)
    assert _report(tmp_path, tmp_path / "frag", capsys) == reference


def test_j12_paired_comparison_excludes_seeds_with_an_aborted_line(tmp_path, capsys):
    _write_cells(tmp_path / "d", [
        (SMALL, "pokerlm", [1.0, 0.0, 3.0, 4.0], {"aborted": (1001,)}),
        (LARGE, "pokerlm", [3.0, 5.0, 3.0, 3.0], {}),
        ("always-fold", "pokerlm", [-2.0] * 4, {}),
    ])
    out = _report(tmp_path, tmp_path / "d", capsys)
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", out)]
    assert _has(numbers, 100 * (1 / 3) / 2), "paired difference on the 3 common seeds: 16.667 BB/100"
    assert not _has(numbers, 75.0), "the aborted seed must not be kept as a zero"
    assert re.search(r"aborted|excluded", out, re.IGNORECASE), "the exclusion is published"


def test_j12_gap_is_inconclusive_as_soon_as_the_ci_contains_zero(tmp_path, capsys):
    _write_cells(tmp_path / "noisy", [(SMALL, "always-fold", [2.0, -2.0] * 10, {}), ("always-fold", "pokerlm", [-1.0] * 20, {})])
    out = _report(tmp_path, tmp_path / "noisy", capsys)
    assert re.search(r"\binconclusive\b", out, re.IGNORECASE)
    assert not re.search(r"\bequal", out, re.IGNORECASE), "inconclusive is never rendered as `equal`"

    _write_cells(tmp_path / "clear", [(SMALL, "always-fold", [1.5] * 20, {}), ("always-fold", "pokerlm", [-1.0] * 20, {})])
    out = _report(tmp_path, tmp_path / "clear", capsys)
    assert not re.search(r"\binconclusive\b", out, re.IGNORECASE)
    assert re.search(r"\bconclusive\b", out, re.IGNORECASE)


def test_j12_holm_leaves_a_degenerate_p_of_one_at_one(tmp_path, capsys):
    # small = large = always-fold: the paired differences C2 and C3 are identically 0 -> p = 1.0, Holm-adjusted 1.0.
    _write_cells(tmp_path / "d", [
        (SMALL, "pokerlm", [1.0] * 10, {}),
        (LARGE, "pokerlm", [1.0] * 10, {}),
        ("always-fold", "pokerlm", [1.0] * 10, {}),
    ])
    out = _report(tmp_path, tmp_path / "d", capsys)
    assert re.search(r"holm", out, re.IGNORECASE)
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", out)]
    assert _has(numbers, 1.0, tol=1e-9)
