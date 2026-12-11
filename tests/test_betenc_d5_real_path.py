"""Judge DJ-real (D5, real path): what the stub judges of the runner could not see.

The pilot crashed on its first non-identical pair: `Context.ranges_of` called `ranges.load_reference`, a name the D5 `ranges` module did
not have (the stubs replaced `ranges_of` altogether). These judges run the REAL reference model on a short token line and, when the sealed
validation corpus is at hand, the real `_pair_result` / `_witness_result` on real pilot items with ONLY the solver (and the dump reader and
the evaluator behind it) replaced: no tree of the population is solved.

Skipped when the reference checkpoint (the file named by `POKERLM_BETENC_CKPT`) or the corpus (`POKERLM_CORPUS_DIR/val.jsonl`) is absent.

Mutations these judges must catch: `ranges.load_reference` missing or not the reader of `distill.ranges`, `ranges_of` returning a range
that depends on A or B, a range holding a combo blocked by the board, a solver configuration the pre-solver steps cannot build.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pokerlm.betenc.d5 import evaluator as EV
from pokerlm.betenc.d5 import ranges as RG
from pokerlm.betenc.d5 import run, smoke, trees
from pokerlm.distill import ranges as distill_ranges

CKPT = Path(os.environ.get("POKERLM_BETENC_CKPT", "/nonexistent"))
CORPUS = Path(os.environ["POKERLM_CORPUS_DIR"]) / "val.jsonl" if os.environ.get("POKERLM_CORPUS_DIR") else None
needs_ckpt = pytest.mark.skipif(not CKPT.is_file(), reason="the reference checkpoint is absent (set POKERLM_BETENC_CKPT)")
needs_corpus = pytest.mark.skipif(CORPUS is None or not CORPUS.is_file(), reason="set POKERLM_CORPUS_DIR to the corpus holding val.jsonl")

BOARD = ["2c", "7d", "9h", "Ks"]
LINE = ("r_10x", "c", "x", "x", "x", "b_15x")  # the last token is the faced bet: `ranges_of` reads the line BEFORE it


def _decision():
    return SimpleNamespace(context=(None, (LINE[:2], LINE[2:4], LINE[4:])))


def test_the_module_exposes_the_reader_of_the_reference_model():
    """`run.Context.ranges_of` calls `ranges.load_reference`: it must exist on the D5 module and reach the reader of `distill.ranges`.
    Mutation: the name removed (the crash of the first real pair)."""
    assert callable(RG.load_reference)
    assert RG._ranges.load_reference is distill_ranges.load_reference


@needs_ckpt
def test_ranges_of_on_the_real_reference_model(tmp_path):
    """The real call: ranges of both seats on a short token line, no weight on a combo the board blocks, normalised, cached, and
    identical to the byte when recomputed by a fresh context. Mutation: any of those."""
    ctx = run.Context(None, tmp_path, "solver", "resources", CKPT, 1, 10)
    got = ctx.ranges_of(_decision(), BOARD)
    assert set(got) == {"ip", "oop"} and got["ip"] and got["oop"]
    for side in got.values():
        assert all(0.0 < w <= 1.0 for w in side.values()) and 0.0 < sum(side.values()) <= 1.0 + 1e-9  # normalised, then floored
        assert all(c[:2] not in BOARD and c[2:] not in BOARD and len(c) == 4 for c in side)
    assert ctx.ranges_of(_decision(), BOARD) is got  # cached on (tokens, board)
    again = run.Context(None, tmp_path, "solver", "resources", CKPT, 1, 10).ranges_of(_decision(), BOARD)
    assert json.dumps(got, sort_keys=True) == json.dumps(again, sort_keys=True)


# ── the real pilot items, the solver replaced ────────────────────────────────

def _stub_solver(monkeypatch, configs):
    def fake_run(binary, resources, scratch, config, *, nice, timeout_s):
        scratch.mkdir(parents=True, exist_ok=True)
        path = scratch / "dump.json"
        path.write_text("{}")
        configs.append(config)
        return smoke.SolverRun(seconds=1.0, rss_kb=1, exit_status=0, timed_out=False, dump=path,
                               log_text='{"iteration": 60, "exploitibility": 0.4}\n', solver_log_bytes=0)

    def fake_nodes(dump, **kw):
        bet, stack, pot = kw["bet_bb"], kw["stack_bb"], kw["pot_bb"]
        w = dict(kw["range_oop"])  # any real range will do: the numbers of the node are synthetic, the hands are real
        actions = ["FOLD", "CALL"]
        for pct in (50, 100):
            to = bet + pct / 100.0 * (pot + 2 * bet)
            if to < stack - 1e-6:
                actions.append(f"RAISE {to * 100:.6f}")
        actions.append(f"RAISE {stack * 100:.6f}")
        q = {a: {h: 0.0 if a == "FOLD" else 0.3 * (bet - 10.0) * (i + 1) for h in w} for i, a in enumerate(actions)}
        return [EV.NodeRecord(actions=actions, w=w, Q=q, strategy={h: [1.0 / len(actions)] * len(actions) for h in w})]

    monkeypatch.setattr(trees.smoke, "run_solver", fake_run)
    monkeypatch.setattr(trees.solver_io, "read_dump", lambda path: {})
    monkeypatch.setattr(trees.cfg, "amount_gap_bb", lambda dump, bet: 0.0)
    monkeypatch.setattr(trees.cfg, "responder_allin_count", lambda dump, bet, stack: 1)
    monkeypatch.setattr(trees.evaluator, "evaluate_nodes", fake_nodes)
    monkeypatch.setattr(trees.evaluator, "exploitability_pct", lambda dump, **kw: 0.3)


@pytest.fixture(scope="module")
def population():
    from pokerlm.betenc.__main__ import _iter_rows
    from pokerlm.betenc.d5 import population as P

    return P.build_population(_iter_rows(CORPUS))


@needs_ckpt
@needs_corpus
def test_the_first_non_identical_pilot_pair_and_the_three_witness_doses_run_on_real_data(monkeypatch, tmp_path, population):
    """Real population, real model, real ranges, real config text; only the solver is replaced. A non-identical pair builds two
    configurations whose ranges are the same to the byte, and a root of each dose builds two; none fails before the solver.
    Mutation: any pre-solver step that raises on real data."""
    configs: list = []
    _stub_solver(monkeypatch, configs)
    ctx = run.Context(population, tmp_path, "solver", "resources", CKPT, 1, 10)
    monkeypatch.setattr(run.Context, "tree", lambda self, spec, board, rng, tree_id, role: trees.solve_tree(
        spec, board, rng, tree_id=tree_id, role=role, work=tmp_path, binary="b", resources="r", threads=1, nice=10, timeout_s=1.0,
        free_gb=lambda: 99.0))
    item = next(p for p in run.plan_pairs(population, "pilot") if repr(population.decisions[tuple(p["a"])].raw) != repr(population.decisions[tuple(p["b"])].raw))
    got = run._pair_result(ctx, item, "pilot")
    assert not got.get("failed") and not got.get("discarded") and got["trees"] == 2 and len(configs) == 2
    ranges_of = lambda text, seat: [line for line in text.splitlines() if line.startswith(f"set_range_{seat} ")]  # noqa: E731
    assert ranges_of(configs[0], "ip") == ranges_of(configs[1], "ip") and ranges_of(configs[0], "oop") == ranges_of(configs[1], "oop")
    assert ranges_of(configs[0], "ip") and ranges_of(configs[0], "oop")
    json.dumps(got, sort_keys=True, allow_nan=False)
    for dose in ("null", "intermediate", "strong"):
        before = len(configs)
        (witness,) = run.witness_plan(population, dose, 1)
        result = run._witness_result(ctx, witness, "pilot")
        assert not result.get("failed") and len(configs) - before == 2, dose
        json.dumps(result, sort_keys=True, allow_nan=False)
