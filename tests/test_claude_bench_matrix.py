"""Tests of the Claude bench's matrix report and journal replay beyond the
acceptance judges of `tests/test_claude_bench_report.py` (which they never touch).

Every value is hand-computed or follows from a stated law; every journal is
fabricated or played locally on the engine with scripted agents. No agent, no
API, no checkpoint, no network.

What they pin, and the mutation that turns each one red:

  - Holm step-down: adjusted p and the `None` that ranks last                  <- plain Bonferroni
  - minimum detectable difference = (z(0.975) + z(0.8)) * SE, SE = 50 * sd/sqrt(n)  <- wrong constant
  - a degenerate p (all-zero differences) is 1.0, a constant non-zero gap is tiny  <- p from the wrong tail
  - an aborted seed is excluded from a cell and from both sides of a comparison, and counted
  - an `ok` line is never replaced by a later `aborted` one (fragments in any order)
  - a witness journal without `opponent` (the free controls' `--play-witnesses`) lands in `vs pokerlm`
  - an unknown `opponent` is set aside and published, never cast
  - `--report --matrix` imports neither torch nor a network client, and prints the same bytes twice
  - `--matrix` without `--report` / `--config`, and an out-of-vocabulary config, exit 2
  - replay: an out-of-turn action, an action after the end of the hand and an unfinished hand are KO
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pokerlm.league.report import (
    BOOTSTRAP_RESAMPLES,
    compute_stat,
    holm_adjust,
    load_analysis_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL, MEDIUM, LARGE = "m-small", "m-medium", "m-large"

CONFIG = (
    "[campaign]\nseed_base = 1000\npairs = 4\n\n"
    f'[[models]]\nid = "{SMALL}"\nsize = "small"\n\n'
    f'[[models]]\nid = "{MEDIUM}"\nsize = "medium"\n\n'
    f'[[models]]\nid = "{LARGE}"\nsize = "large"\n\n'
    '[analysis]\nprimary = ["C1", "C2", "C3", "C4"]\nalpha = 0.05\n'
)


def _cli(argv):
    import argparse

    from pokerlm.league.run import add_league_arguments, run

    parser = argparse.ArgumentParser(prog="pokerlm league")
    add_league_arguments(parser)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code
    return run(args)


def _line(model, opponent, seed, orientation, status="ok", net0=0.0, net1=0.0, **extra):
    row = {"idempotency_key": f"{model}|{seed}|{orientation}", "model": model, "seed": seed, "orientation": orientation,
           "status": status, "net_bb_llm_seat0": None if status == "aborted" else net0,
           "net_bb_llm_seat1": None if status == "aborted" else net1, "cost_usd": 0.0, "calls": [], "actions": []}
    if opponent is not None:
        row["opponent"] = opponent
    row.update(extra)
    return row


def _pair_lines(model, opponent, seed, score, **kw):
    return [_line(model, opponent, seed, "direct", net0=score, net1=-score, **kw),
            _line(model, opponent, seed, "mirror", **kw)]


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _config(tmp_path: Path, text: str = CONFIG) -> Path:
    path = tmp_path / "campaign.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _matrix(tmp_path, root, capsys, text: str = CONFIG) -> str:
    assert _cli(["--report", str(root), "--matrix", "--config", str(_config(tmp_path, text))]) == 0
    return capsys.readouterr().out


def _row_cells(out: str, prefix: str):
    for line in out.splitlines():
        if line.startswith(f"| {prefix} "):
            return [c.strip() for c in line.strip("|").split("|")]
    raise AssertionError(f"no row {prefix!r} in\n{out}")


# ── Statistics ────────────────────────────────────────────────────────────────


def test_holm_adjusted_p_values_by_hand():
    # sorted: 0.01 -> 4 * 0.01 = 0.04 ; 0.03 -> max(0.04, 3 * 0.03) = 0.09 ; 0.04 -> max(0.09, 2 * 0.04) = 0.09
    # an uncomputable comparison ranks last and stays None; the family size stays 4.
    assert holm_adjust([0.01, 0.04, 0.03, None]) == pytest.approx([0.04, 0.09, 0.09, None])
    assert holm_adjust([0.4, 0.9]) == pytest.approx([0.8, 0.9])  # 2 * 0.4 = 0.8 then max(0.8, 0.9)
    assert holm_adjust([0.9, 0.6]) == pytest.approx([1.0, 1.0])  # 0.6 -> min(1, 2 * 0.6) = 1.0, then 0.9 -> max(1.0, 0.9)
    assert holm_adjust([None, None]) == [None, None]


def test_holm_never_exceeds_one_and_never_shrinks_below_the_raw_p():
    for ps in ([0.5, 0.5, 0.5], [0.001, 0.2, 0.9], [1.0, 1.0]):
        adjusted = holm_adjust(ps)
        assert all(raw <= adj <= 1.0 for raw, adj in zip(ps, adjusted))


def test_minimum_detectable_difference_is_z_sum_times_the_observed_standard_error():
    # Two pair scores 1 and 3: mean 2 -> BB/100 = 100 * 4 / 4 = 100; sd = sqrt(2); SE of the mean pair score = 1;
    # in BB/100 (a pair is 2 hands, so BB/100 = 50 * mean pair score): SE = 50.
    # (z(0.975) + z(0.8)) = 1.959964 + 0.841621 = 2.801585  ->  MDE = 140.0792
    stat = compute_stat([1.0, 3.0], alpha=0.05)
    assert stat.bb_per_100 == pytest.approx(100.0)
    assert stat.se == pytest.approx(50.0)
    assert stat.mde == pytest.approx(140.0792, abs=1e-3)
    # a stricter alpha demands a larger difference
    assert compute_stat([1.0, 3.0], alpha=0.01).mde > stat.mde


def test_bootstrap_p_is_one_for_a_zero_gap_and_tiny_for_a_constant_gap():
    zero = compute_stat([0.0] * 12, alpha=0.05)
    assert zero.p == 1.0 and zero.verdict == "inconclusive gap"
    constant = compute_stat([1.0] * 12, alpha=0.05)
    assert constant.p == pytest.approx(2.0 / (BOOTSTRAP_RESAMPLES + 1))
    assert constant.verdict == "conclusive"


def test_a_single_pair_has_a_value_but_no_interval():
    stat = compute_stat([2.0], alpha=0.05)
    assert stat.bb_per_100 == pytest.approx(100.0)
    assert (stat.ci_low, stat.p, stat.se, stat.mde) == (None, None, None, None)
    assert stat.verdict == "n/a"


# ── Matrix: reading the journals ──────────────────────────────────────────────


def test_a_free_control_journal_without_opponent_at_the_root_is_read_against_pokerlm(tmp_path, capsys):
    rows = []
    for i in range(4):
        rows += _pair_lines("always-fold", None, 1000 + i, -1.5)  # no `opponent` field: `--play-witnesses` style
    _write(tmp_path / "d" / "league-witness-always-fold.jsonl", rows)
    out = _matrix(tmp_path, tmp_path / "d", capsys)
    assert _row_cells(out, "always-fold")[1].startswith("-75.00")  # 100 * (4 * -1.5) / 8
    assert _row_cells(out, "pokerlm")[2].startswith("75.00")  # the opposite, against always-fold


def test_aborted_seed_is_excluded_from_the_cell_and_counted(tmp_path, capsys):
    rows = []
    for i, score in enumerate([2.0, 2.0, 2.0, 2.0]):
        rows += _pair_lines(LARGE, "pokerlm", 1000 + i, score, **({"status": "aborted"} if i == 1 else {}))
    _write(tmp_path / "d" / "vs-pokerlm" / f"run-{LARGE}.jsonl", rows)
    out = _matrix(tmp_path, tmp_path / "d", capsys)
    cells = _row_cells(out, f"{LARGE} (large)")
    assert cells[1].startswith("100.00")  # 3 scored pairs of 2.0: 100 * 6 / 6 (an aborted pair kept as 0 would give 75)
    detail = [line for line in out.splitlines() if line.startswith(f"| {LARGE} | pokerlm |")][0]
    columns = [c.strip() for c in detail.strip("|").split("|")]
    assert columns[2] == "3" and columns[9] == "2" and columns[10] == "1"  # pairs, aborted lines, aborted seeds


def test_an_ok_line_is_never_replaced_by_an_aborted_one_whatever_the_fragment_order(tmp_path, capsys):
    ok = _pair_lines(SMALL, "always-fold", 1000, 1.0) + _pair_lines(SMALL, "always-fold", 1001, 1.0)
    stale = [_line(SMALL, "always-fold", 1001, "direct", status="aborted"),
             _line(SMALL, "always-fold", 1001, "mirror", status="aborted")]
    reference = tmp_path / "ref"
    _write(reference / "vs-always-fold" / "a.jsonl", ok)
    for order, root in (("stale-last", tmp_path / "x"), ("stale-first", tmp_path / "y")):
        _write(root / "vs-always-fold" / ("a.jsonl" if order == "stale-first" else "b.jsonl"), stale)
        _write(root / "vs-always-fold" / ("b.jsonl" if order == "stale-first" else "a.jsonl"), ok)
    expected = _matrix(tmp_path, reference, capsys)
    assert _matrix(tmp_path, tmp_path / "x", capsys) == expected
    assert _matrix(tmp_path, tmp_path / "y", capsys) == expected


def test_an_unknown_opponent_is_set_aside_and_published(tmp_path, capsys):
    rows = _pair_lines(SMALL, "pokerlm", 1000, 1.0) + _pair_lines(SMALL, "gto-solver", 1000, 9.0)
    _write(tmp_path / "d" / "vs-pokerlm" / "r.jsonl", rows)
    out = _matrix(tmp_path, tmp_path / "d", capsys)
    assert "gto-solver" in out and "Lines set aside" in out
    assert _row_cells(out, f"{SMALL} (small)")[1].startswith("50.00")


def test_off_format_and_fallback_rates_and_duration_come_from_the_calls(tmp_path, capsys):
    calls = [{"outcome": "ok", "latency_s": 30.0}, {"outcome": "off_format", "latency_s": 30.0},
             {"outcome": "fallback", "latency_s": 60.0}, {"outcome": "error", "latency_s": 0.0}]
    rows = _pair_lines(SMALL, "always-fold", 1000, 1.0)
    rows[0]["calls"] = calls
    rows[0]["cost_usd"] = 0.25
    _write(tmp_path / "d" / "vs-always-fold" / "r.jsonl", rows)
    out = _matrix(tmp_path, tmp_path / "d", capsys)
    detail = [line for line in out.splitlines() if line.startswith(f"| {SMALL} | always-fold |")][0]
    columns = [c.strip() for c in detail.strip("|").split("|")]
    # 3 answered calls (the `error` one is not): 2 were not a legal token, 1 ended on the fallback.
    assert columns[7] == "66.7%" and columns[8] == "33.3%"
    assert columns[12] == "0.2500" and columns[13] == "2.0"  # 120 s of calls


def test_primary_comparisons_report_exclusions_and_the_holm_correction(tmp_path, capsys):
    # C1 constant gap -> p tiny; C2 exact tie -> p 1.0 -> Holm 1.0; C3/C4 have no data -> n/a.
    root = tmp_path / "d"
    for model in (SMALL, LARGE):
        rows = []
        for i in range(10):
            rows += _pair_lines(model, "pokerlm", 1000 + i, 1.0)
        _write(root / "vs-pokerlm" / f"r-{model}.jsonl", rows)
    out = _matrix(tmp_path, root, capsys)
    c1, c2, c3 = (_row_cells(out, f"C{n}") for n in (1, 2, 3))
    assert c1[7] == "0.0002" and c1[8] == "0.0008" and c1[9] == "yes"  # Holm: 4 * 0.0002
    assert c2[2] == "10" and c2[7] == "1.0000" and c2[8] == "1.0000" and c2[9] == "no"
    assert c3[2] == "0" and c3[12] == "n/a"


# ── The report is pure and deterministic ──────────────────────────────────────


def test_report_matrix_imports_no_torch_and_prints_the_same_bytes_twice(tmp_path):
    rows = []
    for i in range(6):
        rows += _pair_lines(LARGE, "pokerlm", 1000 + i, [1.0, -2.0, 3.0][i % 3])
        rows += _pair_lines("always-fold", "pokerlm", 1000 + i, -1.0)
    _write(tmp_path / "d" / "vs-pokerlm" / "r.jsonl", rows)
    config = _config(tmp_path)
    code = (
        "import sys, argparse\n"
        "from pokerlm.league.run import add_league_arguments, run\n"
        "parser = argparse.ArgumentParser()\n"
        "add_league_arguments(parser)\n"
        f"args = parser.parse_args(['--report', {str(tmp_path / 'd')!r}, '--matrix', '--config', {str(config)!r}])\n"
        "assert run(args) == 0\n"
        "bad = [m for m in ('torch', 'anthropic') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    outputs = []
    for _ in range(2):
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1] and "Primary comparisons" in outputs[0]


def test_matrix_misuse_and_bad_configs_exit_2(tmp_path, capsys):
    _write(tmp_path / "d" / "vs-pokerlm" / "r.jsonl", _pair_lines(SMALL, "pokerlm", 1000, 1.0))
    config = _config(tmp_path)
    assert _cli(["--matrix", "--config", str(config)]) == 2  # no --report
    assert _cli(["--report", str(tmp_path / "d"), "--matrix"]) == 2  # no --config
    assert _cli(["--report", str(tmp_path / "empty"), "--matrix", "--config", str(config)]) == 2  # no journal
    bad_size = CONFIG.replace('size = "large"', 'size = "huge"')
    assert _cli(["--report", str(tmp_path / "d"), "--matrix", "--config", str(_config(tmp_path, bad_size))]) == 2
    bad_primary = CONFIG.replace('"C4"', '"C9"')
    assert _cli(["--report", str(tmp_path / "d"), "--matrix", "--config", str(_config(tmp_path, bad_primary))]) == 2
    assert "huge" in capsys.readouterr().err
    with pytest.raises(Exception, match="C9"):
        load_analysis_config(bad_primary)


def test_the_legacy_report_without_matrix_is_unchanged(tmp_path, capsys):
    _write(tmp_path / "d" / "r.jsonl", _pair_lines("always-fold", None, 1000, 1.0))
    assert _cli(["--report", str(tmp_path / "d")]) == 0
    assert capsys.readouterr().out.startswith("| Model | N pairs |")


# ── Replay ────────────────────────────────────────────────────────────────────


def _played(seed):
    from pokerlm.league.match import play_deal

    class _Decision:
        def __init__(self, applied):
            self.applied = applied

    class _Check:
        def decide(self, engine, seat):
            legal = engine.legal_actions(seat)
            return _Decision(engine.apply_action("x" if "x" in legal else "c"))

    deal = play_deal(seed, {0: _Check(), 1: _Check()})
    return {"idempotency_key": f"m|{seed}|direct", "model": "m", "seed": seed, "orientation": "direct", "status": "ok",
            "actions": [[e.seat, e.token] for e in deal.action_log], "net_bb_llm_seat0": deal.net_bb[0],
            "net_bb_llm_seat1": deal.net_bb[1], "net_bb": list(deal.net_bb)}


def test_replay_refuses_what_the_engine_would_never_have_played():
    from pokerlm.league.bench import ReplayError, replay_deal

    row = _played(5)
    assert tuple(replay_deal(row)) == (row["net_bb_llm_seat0"], row["net_bb_llm_seat1"])
    first_seat = row["actions"][0][0]

    out_of_turn = dict(row, actions=[[1 - first_seat, row["actions"][0][1]]] + row["actions"][1:])
    with pytest.raises(ReplayError, match="turn"):
        replay_deal(out_of_turn)
    with pytest.raises(ReplayError, match="after the end"):
        replay_deal(dict(row, actions=row["actions"] + [[0, "c"]]))
    with pytest.raises(ReplayError, match="not over"):
        replay_deal(dict(row, actions=row["actions"][:-1]))
    with pytest.raises(ReplayError, match="actions"):
        replay_deal({k: v for k, v in row.items() if k != "actions"})
    with pytest.raises(ReplayError, match="aborted"):
        replay_deal(dict(row, status="aborted"))
    with pytest.raises(ReplayError, match="net_bb"):
        replay_deal(dict(row, net_bb=[row["net_bb"][0] + 0.5, row["net_bb"][1] - 0.5]))
    with pytest.raises(ReplayError):
        replay_deal(dict(row, actions=[[first_seat, "zzz"]] + row["actions"][1:]))


def test_replay_refuses_a_token_the_engine_would_have_rewritten():
    # Facing a raise to 10x, `r_15x` is below the minimum re-raise (to 19 BB): the engine plays it as `r_20x`. A line
    # that logs `r_15x` is not what the engine would have written; replaying it with the applied token ignored would
    # still end on the same net BB, so only the token check can refuse it.
    from pokerlm.league.bench import ReplayError, replay_deal
    from pokerlm.table.engine import Engine

    engine = Engine(seed=5)
    engine.start_new_hand()
    assert engine.to_act == 0
    assert engine.apply_action("r_10x").token == "r_10x"
    assert engine.apply_action("r_15x").token == "r_20x"  # rewritten by the engine
    engine.apply_action("f")
    net = [float(v) for v in engine.net_bb]
    assert net == [-10.0, 10.0]
    row = {"idempotency_key": "m|5|direct", "model": "m", "seed": 5, "orientation": "direct", "status": "ok",
           "actions": [[0, "r_10x"], [1, "r_15x"], [0, "f"]], "net_bb_llm_seat0": net[0], "net_bb_llm_seat1": net[1],
           "net_bb": net}
    with pytest.raises(ReplayError, match="not applied as logged"):
        replay_deal(row)
    # the same hand logged with the token the engine really wrote replays
    canonical = dict(row, actions=[[0, "r_10x"], [1, "r_20x"], [0, "f"]])
    assert tuple(replay_deal(canonical)) == (-10.0, 10.0)


def test_verify_journals_counts_ok_ko_aborted_prefixes_and_skips(tmp_path, capsys):
    from pokerlm.league.bench import verify_journals

    good = _played(1)
    bad = dict(_played(2), net_bb_llm_seat0=99.0)
    aborted_ok = dict(_played(3), status="aborted", net_bb_llm_seat0=None, net_bb_llm_seat1=None,
                      actions=_played(3)["actions"][:2])
    aborted_ko = dict(_played(4), status="aborted", actions=[[0, "x"]])  # `x` is never legal facing the blind
    no_actions = {k: v for k, v in _played(5).items() if k != "actions"}
    _write(tmp_path / "d" / "vs-always-fold" / "r.jsonl", [good, bad, aborted_ok, aborted_ko, no_actions, {"kind": "reserve"}])
    with open(tmp_path / "d" / "vs-always-fold" / "r.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"torn": \n')

    result = verify_journals(tmp_path / "d")
    assert (result.ok, result.ko, result.aborted_prefix_ok, result.skipped_no_actions, result.skipped_other) == (1, 2, 1, 1, 2)
    assert len(result.failures) == 2 and all(f.startswith("vs-always-fold/r.jsonl:") for f in result.failures)

    assert _cli(["--verify-journals", str(tmp_path / "d")]) == 1
    assert "KO: 2" in capsys.readouterr().out
    assert _cli(["--verify-journals", str(tmp_path / "nothing")]) == 2


# ── Primary comparisons: the sign and the value of C3 and C4 ─────────────────


def _c3_c4_journals(root: Path) -> None:
    # Pair scores (direct seat-0 net + mirror seat-1 net; `_pair_lines` puts the whole score on the direct line).
    for opponent, model, scores in (
        ("pokerlm", LARGE, [4.0, 6.0, 5.0, 7.0]),
        ("always-fold", LARGE, [1.0, 1.0, 1.0, 2.0]),
        ("pokerlm", "always-fold", [-3.0, -1.0, -2.0, -2.0]),  # the free control, read against pokerlm
    ):
        rows = []
        for i, score in enumerate(scores):
            rows += _pair_lines(model, opponent, 1000 + i, score)
        _write(root / f"vs-{opponent}" / f"r-{model}.jsonl", rows)


def test_c3_and_c4_have_the_hand_computed_sign_and_value(tmp_path, capsys):
    # BB/100 = 50 * mean pair score.
    #   C1 = large vs pokerlm              : mean 5.5            -> +275.00
    #   C3 = (large vs pokerlm) - (large vs always-fold), per pair [3, 5, 4, 5] : mean 4.25 -> +212.50
    #   C4 = pokerlm vs always-fold, read on the always-fold control (which LOSES: mean -2 per pair)
    #        -> pokerlm wins +2 per pair -> +100.00, positive (the opposite of the control's -100.00)
    root = tmp_path / "d"
    _c3_c4_journals(root)
    out = _matrix(tmp_path, root, capsys)
    assert _row_cells(out, "C1")[5].startswith("+275.00")
    assert _row_cells(out, "C3")[5].startswith("+212.50")
    c4 = _row_cells(out, "C4")
    assert c4[5].startswith("+100.00") and c4[2] == "4"
    assert _row_cells(out, "always-fold")[1].startswith("-100.00")  # the control row is the opposite of C4
    assert _row_cells(out, "pokerlm")[2].startswith("100.00")


def test_c3_and_c4_flip_sign_when_the_control_wins_and_the_large_model_does_worse_vs_pokerlm(tmp_path, capsys):
    # Same journals with the roles reversed: the control wins (+2 per pair) -> C4 = -100.00 ; large vs pokerlm
    # [1,1,1,2] below large vs always-fold [4,6,5,7] -> C3 = (1.25 - 5.5) * 50 = -212.50.
    root = tmp_path / "d"
    for opponent, model, scores in (
        ("pokerlm", LARGE, [1.0, 1.0, 1.0, 2.0]),
        ("always-fold", LARGE, [4.0, 6.0, 5.0, 7.0]),
        ("pokerlm", "always-fold", [3.0, 1.0, 2.0, 2.0]),
    ):
        rows = []
        for i, score in enumerate(scores):
            rows += _pair_lines(model, opponent, 1000 + i, score)
        _write(root / f"vs-{opponent}" / f"r-{model}.jsonl", rows)
    out = _matrix(tmp_path, root, capsys)
    assert _row_cells(out, "C3")[5].startswith("-212.50")
    assert _row_cells(out, "C4")[5].startswith("-100.00")
