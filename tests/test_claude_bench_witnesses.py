"""`--play-witnesses` writes replayable journals.

The free controls (always-fold, random-legal) play pokerlm locally; their
journal lines must carry the same `actions` and `opponent` fields as the bench
rows so that `--verify-journals` replays them (and the head-to-head comparison
C4 is auditable). Adding those two fields must not change the game: same seeds,
same sampling stream, same `net_bb`.

pokerlm is replaced by a tiny deterministic fake (a seeded random choice among
the legal tokens, reseeded on every deal like the real `PokerLMAgent`): no
checkpoint, no API, no key, no network.

Pinned values: `EXPECTED_NET` was recorded by running `--play-witnesses` on the
code BEFORE the change (journal lines without `actions`), with this very fake
and `--seed-base 1000 --deals 4`. A mutation that perturbs the stream of draws
(e.g. building the witness agent once instead of one fresh agent per pair) or
the nets turns `test_witness_net_bb_is_unchanged_by_the_replayable_fields` red.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pytest

pytest.importorskip("torch")

SEED_BASE, DEALS = 1000, 4

#: net_bb[seat0, seat1] per (witness, seed, orientation), recorded before the change.
EXPECTED_NET: dict = {
    "always-fold|1000|direct": [-0.5, 0.5],
    "always-fold|1000|mirror": [1.0, -1.0],
    "always-fold|1001|direct": [-0.5, 0.5],
    "always-fold|1001|mirror": [-0.5, 0.5],
    "always-fold|1002|direct": [-0.5, 0.5],
    "always-fold|1002|mirror": [1.0, -1.0],
    "always-fold|1003|direct": [-0.5, 0.5],
    "always-fold|1003|mirror": [1.0, -1.0],
    "random-legal|1000|direct": [90.0, -90.0],
    "random-legal|1000|mirror": [80.0, -80.0],
    "random-legal|1001|direct": [1.0, -1.0],
    "random-legal|1001|mirror": [-0.5, 0.5],
    "random-legal|1002|direct": [1.0, -1.0],
    "random-legal|1002|mirror": [200.0, -200.0],
    "random-legal|1003|direct": [1.0, -1.0],
    "random-legal|1003|mirror": [-80.0, 80.0],
}


class _FakePokerLM:
    """Deterministic stand-in for `PokerLMAgent`: uniform among the legal tokens."""

    def __init__(self, model, *, device="cpu", temperature=None):
        self._rng = None

    def reset_for_deal(self, seed):
        self._rng = random.Random(seed * 7919 + 13)

    def decide(self, engine, seat):
        from pokerlm.league.agents import SimpleDecision

        legal = sorted(engine.legal_actions(seat))
        return SimpleDecision(seat=seat, applied=engine.apply_action(self._rng.choice(legal)))


def _play_witnesses(tmp_path, monkeypatch, *argv):
    import pokerlm.league.run as run_module
    import pokerlm.sample as sample_module

    monkeypatch.setattr(sample_module, "resolve_model", lambda checkpoint, seed, device: (object(), "fake pokerlm"))
    monkeypatch.setattr(run_module, "PokerLMAgent", _FakePokerLM)
    parser = argparse.ArgumentParser(prog="pokerlm league")
    run_module.add_league_arguments(parser)
    out = tmp_path / "out"
    args = parser.parse_args([
        "--play-witnesses", "--seed-base", str(SEED_BASE), "--deals", str(DEALS),
        "--out", str(out), "--run-id", "w", "--env-path", "/nonexistent.env", *argv,
    ])
    assert run_module.run(args) == 0
    return out


def _rows(out: Path):
    rows = []
    for path in sorted(out.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def test_witness_lines_carry_actions_and_opponent(tmp_path, monkeypatch, capsys):
    rows = _rows(_play_witnesses(tmp_path, monkeypatch))
    assert len(rows) == 2 * DEALS * 2  # 2 witnesses x 4 pairs x 2 orientations
    assert {r["model"] for r in rows} == {"always-fold", "random-legal"}
    for row in rows:
        assert row["opponent"] == "pokerlm"
        assert row["actions"], "a played hand has at least one action"
        assert all(len(a) == 2 and a[0] in (0, 1) and isinstance(a[1], str) for a in row["actions"])
    # always-fold sits at seat 0 in the direct orientation, seat 1 in the mirror: whatever it does is a fold.
    for row in (r for r in rows if r["model"] == "always-fold"):
        witness_seat = 0 if row["orientation"] == "direct" else 1
        assert {tok for seat, tok in row["actions"] if seat == witness_seat} <= {"f"}


def test_verify_journals_replays_the_witness_lines(tmp_path, monkeypatch, capsys):
    from pokerlm.league.bench import verify_journals

    out = _play_witnesses(tmp_path, monkeypatch)
    result = verify_journals(out)
    assert (result.ok, result.ko, result.skipped_no_actions) == (2 * DEALS * 2, 0, 0), result.failures

    # Failure witness: one falsified net is a KO, so the OK above is a real replay.
    path = sorted(out.glob("*random-legal.jsonl"))[0]
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["net_bb_llm_seat0"] += 1.0
    path.write_text("\n".join([json.dumps(row, sort_keys=True)] + lines[1:]) + "\n", encoding="utf-8")
    assert verify_journals(out).ko == 1


def test_witness_net_bb_is_unchanged_by_the_replayable_fields(tmp_path, monkeypatch, capsys):
    rows = _rows(_play_witnesses(tmp_path, monkeypatch))
    got = {f'{r["model"]}|{r["seed"]}|{r["orientation"]}': [r["net_bb_llm_seat0"], r["net_bb_llm_seat1"]] for r in rows}
    assert got == EXPECTED_NET


def test_witness_run_is_deterministic_across_two_runs(tmp_path, monkeypatch, capsys):
    first = _rows(_play_witnesses(tmp_path / "a", monkeypatch))
    second = _rows(_play_witnesses(tmp_path / "b", monkeypatch))
    assert [r["actions"] for r in first] == [r["actions"] for r in second]
    assert [r["net_bb_llm_seat0"] for r in first] == [r["net_bb_llm_seat0"] for r in second]
