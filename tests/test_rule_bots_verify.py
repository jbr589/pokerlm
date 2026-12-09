"""J10 — `--verify-journals` replays the decisions of the rule-based seats.

A journal line whose `model` is a rule-based profile carries the `actions` of both
seats. Besides the engine replay of the other judges (legal, in turn, same net),
the verification reconstructs the profile (`RuleBotAgent(model)`), calls
`reset_for_deal(seed)`, replays the engine action by action and demands that the
token the bot would play is the token that was journaled; otherwise the line is a
KO whose failure text says `bot decision mismatch`. No torch is needed to verify.

Everything is local and fabricated by playing the engine: no PokerLM, no network.
The rows follow the format of `--play-witnesses` (`model` = the profile, `opponent`
= `pokerlm`, the profile is `agent_a`: seat 0 in the direct deal, seat 1 in the
mirror one).

Failure witnesses (a "KO" is only meaningful if a clean row is OK):

- clean journals of the three profiles: every line OK, no KO;
- an impostor (an always-folding seat labelled `maniac`) is a KO on a deal where
  the maniac would raise (small blind with `AA`) and is OK on a deal where the
  maniac folds too (small blind with `32o`): the verdict follows the bot's decision,
  not the label;
- the same data through the command line: no `torch` in `sys.modules`, exit 1 on a KO.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # only to PLAY the deals below; the verification itself needs none

from pokerlm.equity import canonical_hand_of
from pokerlm.league.agents import AlwaysFoldAgent, RandomLegalAgent
from pokerlm.league.match import play_deal, play_duplicate
from pokerlm.table.engine import Engine

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("tight-passive", "tight-aggressive", "maniac")


def _row(model: str, deal) -> dict:
    return {
        "idempotency_key": f"{model}|{deal.seed}|{deal.orientation}",
        "model": model,
        "opponent": "pokerlm",
        "seed": deal.seed,
        "orientation": deal.orientation,
        "status": "ok",
        "actions": [[entry.seat, entry.token] for entry in deal.action_log],
        "net_bb_llm_seat0": deal.net_bb[0],
        "net_bb_llm_seat1": deal.net_bb[1],
    }


def _write(directory: Path, name: str, rows) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"j10-witness-{name}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )


def _profile_rows(profile: str, seeds, *, label: str | None = None):
    """Both orientations of each seed, the profile being agent_a against a seeded random-legal seat."""
    from pokerlm.league.rulebots import RuleBotAgent

    bot = RuleBotAgent(profile)
    rows = []
    for seed in seeds:
        first, second = play_duplicate(seed, bot, RandomLegalAgent(seed))
        rows.extend([_row(label or profile, first), _row(label or profile, second)])
    return rows


def _seed_with_small_blind_hand(hand: str) -> int:
    for seed in range(40_000):
        engine = Engine(seed=seed)
        engine.start_new_hand()
        if canonical_hand_of(*engine.cpn_view(engine.to_act)[6:8]) == hand:
            return seed
    raise AssertionError(f"no seed with {hand} on the small blind")


def test_j10_verify_ok_on_clean_profile_journals(tmp_path):
    from pokerlm.league.bench import verify_journals

    for profile in PROFILES:
        _write(tmp_path, profile, _profile_rows(profile, range(12)))
    result = verify_journals(tmp_path)
    assert (result.files, result.lines) == (3, 3 * 24)
    assert (result.ok, result.ko) == (3 * 24, 0), result.failures
    assert result.skipped_no_actions == 0


def test_j10_an_impostor_is_a_ko_where_the_bot_would_have_raised_and_ok_where_it_folds_too(tmp_path):
    from pokerlm.league.bench import verify_journals

    aces, trash = _seed_with_small_blind_hand("AA"), _seed_with_small_blind_hand("32o")
    rows = []
    for seed in (aces, trash):
        # An always-folding seat 0 labelled `maniac`: the engine replay is perfectly legal.
        deal = play_deal(seed, {0: AlwaysFoldAgent(), 1: RandomLegalAgent(seed)}, orientation="direct")
        assert [tuple(a) for a in _row("maniac", deal)["actions"]] == [(0, "f")]
        rows.append(_row("maniac", deal))
    _write(tmp_path, "maniac", rows)
    result = verify_journals(tmp_path)
    assert (result.ok, result.ko) == (1, 1), result.failures
    assert "bot decision mismatch" in result.failures[0]
    assert f"|{aces}|" in result.failures[0]


def test_j10_a_line_is_judged_by_the_bot_it_names_not_by_another_profile(tmp_path):
    from pokerlm.league.bench import verify_journals

    # Rows played by `tight-passive` but labelled `maniac`: the two profiles open a different share of hands.
    _write(tmp_path, "maniac", _profile_rows("tight-passive", range(30), label="maniac"))
    result = verify_journals(tmp_path)
    assert result.ko >= 10 and result.ok + result.ko == 60, (result.ok, result.ko)
    assert all("bot decision mismatch" in failure for failure in result.failures)


def _verify_cli(directory: Path) -> subprocess.CompletedProcess:
    script = (
        "import argparse, sys\n"
        "from pokerlm.league import run as league_run\n"
        "parser = argparse.ArgumentParser(prog='pokerlm league')\n"
        "league_run.add_league_arguments(parser)\n"
        "args = parser.parse_args(['--verify-journals', sys.argv[1]])\n"
        "code = getattr(league_run, 'run')(args)\n"
        "assert 'torch' not in sys.modules, 'torch was loaded to verify journals'\n"
        "sys.exit(code)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", script, str(directory)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180
    )


def test_j10_command_line_verifies_without_torch_and_exits_1_on_a_ko(tmp_path):
    clean = tmp_path / "clean"
    _write(clean, "tight-aggressive", _profile_rows("tight-aggressive", range(8)))
    done = _verify_cli(clean)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "OK: 16" in done.stdout and "KO: 0" in done.stdout

    bad = tmp_path / "bad"
    aces = _seed_with_small_blind_hand("AA")
    deal = play_deal(aces, {0: AlwaysFoldAgent(), 1: RandomLegalAgent(aces)}, orientation="direct")
    _write(bad, "maniac", [_row("maniac", deal)])
    done = _verify_cli(bad)
    assert done.returncode == 1, (done.stdout, done.stderr[-2000:])
    assert "bot decision mismatch" in done.stdout
