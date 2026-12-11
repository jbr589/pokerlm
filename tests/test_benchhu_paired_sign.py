"""Judge of the candidate's seat in `pokerlm.benchhu.paired` (external review of bench v1, section 5).

`run.play_cell` journals the OPPONENT bot as `model` (its seats are the llm seats) and writes to `pairs.tsv` the
candidate's pair score, `direct.net_bb_llm_seat1 + mirror.net_bb_llm_seat0`. The league's
`pair_scores_for_model` sums the llm seats, i.e. the bot's. `paired.pair_map` and `paired.paired_gain` must give the
candidate's score on those journals, and leave the lines of the league format (the subject on the llm seats) as they
were. Every test below goes red when the seats are no longer swapped (the gain reversed, the per-seed scores negated).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerlm.benchhu import bots, paired, run
from pokerlm.league.report import compute_stat, pair_scores_for_model

REPO_ROOT = Path(__file__).resolve().parents[1]


def bench_rows(candidate_scores: dict, *, bot: str = "maniac", candidate: str = "cand") -> list:
    """Bench journal lines for `{seed: the candidate's pair score}`: the bot is `model` and holds the llm seats, the
    candidate holds seat 1 in `direct` and seat 0 in `mirror`. The bot's own seats carry a different number on purpose
    (the game is not zero-sum here), so a reader that sums the wrong seats cannot land on the right score by negation."""
    out = []
    for seed, score in candidate_scores.items():
        out.append({"seed": seed, "orientation": "direct", "model": bot, "opponent": candidate,
                    "net_bb_llm_seat0": 100.0, "net_bb_llm_seat1": score - 1.25})
        out.append({"seed": seed, "orientation": "mirror", "model": bot, "opponent": candidate,
                    "net_bb_llm_seat0": 1.25, "net_bb_llm_seat1": -300.0})
    return out


CAND = {71000: 6.0, 71001: -1.0, 71002: 4.0, 71003: 3.0}
REF = {71000: 2.0, 71001: -3.0, 71002: 4.0, 71003: -1.0}


def test_a_signed_bench_gain_is_the_candidate_minus_the_reference():
    """Mutation caught: the bot's seats summed (the old reading: the gain is that of the bot, of the other sign).
    d = [4, 2, 0, 4], mean 2.5, gain +125 BB/100."""
    result = paired.paired_gain(bench_rows(CAND), bench_rows(REF, candidate="reference"))
    assert result.d == [4.0, 2.0, 0.0, 4.0]
    assert result.gain == 125.0 > 0
    assert result.stat == compute_stat([4.0, 2.0, 0.0, 4.0], alpha=paired.MDE_ALPHA)
    assert paired.pair_map(bench_rows(CAND), CAND) == CAND


def test_every_opponent_name_of_the_bench_is_read_on_the_other_seats():
    """Mutation caught: the swap keyed on one bot only, or on the league profiles only, or forgetting the free
    controls (a journal of `always-fold` would be read from the bot's side, one of `maniac` from the subject's)."""
    for bot in (*bots.DEVELOPMENT_OPPONENTS, bots.RESERVED_OPPONENT, "tight-passive", "always-fold", "random-legal"):
        assert paired.pair_map(bench_rows(CAND, bot=bot), CAND) == CAND, bot


@pytest.mark.skipif(not (REPO_ROOT / "data" / "rule-bots").is_dir(), reason="data/rule-bots is not in the sdist")
def test_the_adversary_journals_of_the_league_read_like_its_vs_pokerlm_report():
    """The league's adversary journals (`model` = the rule bot, `opponent` = pokerlm): `pair_map` gives PokerLM's
    pair score, the opposite of the bot's, as `league --report --vs-pokerlm` does, for every adversary alike."""
    files = sorted((REPO_ROOT / "data" / "rule-bots").glob("rule-bots-witness-*.jsonl"))
    assert len(files) >= 4
    for path in files:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if isinstance(r.get("seed"), int) and r.get("orientation") in ("direct", "mirror")]
        seeds = paired.complete_seeds(rows)
        mine = paired.pair_map(rows, seeds)
        league = pair_scores_for_model([r for r in rows if r["seed"] in seeds])[0]
        assert [mine[s] for s in sorted(seeds)] == [-x for x in league], path.name


def test_the_league_format_is_unchanged():
    """Mutation caught: the seats swapped for every line: a line whose `model` is the subject (an LLM of the league),
    or that has none, is the league's own pair."""
    rows = [
        {"seed": 5, "orientation": "direct", "model": "some/llm", "net_bb_llm_seat0": 3.0, "net_bb_llm_seat1": -3.0},
        {"seed": 5, "orientation": "mirror", "model": "some/llm", "net_bb_llm_seat0": 7.0, "net_bb_llm_seat1": 0.5},
    ]
    assert paired.pair_map(rows, [5]) == {5: 3.5} == {5: pair_scores_for_model(rows)[0][0]}
    no_model = [{k: v for k, v in row.items() if k != "model"} for row in rows]
    assert paired.pair_map(no_model, [5]) == {5: 3.5}


def test_lines_of_two_models_are_refused():
    """Mutation caught: a journal of two opponents (or a bench line among league lines) read with one seat convention."""
    with pytest.raises(ValueError):
        paired.pair_map(bench_rows(CAND, bot="maniac") + bench_rows({71009: 1.0}, bot="bluff-hi"), [*CAND, 71009])
    league = [{**row, "model": "some/llm"} for row in bench_rows({71009: 1.0})]
    with pytest.raises(ValueError):
        paired.pair_map(bench_rows(CAND) + league, [*CAND, 71009])


def _cell(tmp_path: Path, run_id: str, candidate: str, bot: str, seeds) -> tuple:
    """Plays one real cell with `run.play_cell` (rule bots on both sides, no checkpoint) and returns its journal lines
    and its `pairs.tsv`."""
    run.play_cell(run=run_id, role="pilot", candidate=candidate, bot_name=bot, agent=bots.make_opponent(candidate),
                  seeds=seeds, out_dir=tmp_path, resume=False, clock=lambda: 0.0)
    folder = tmp_path / f"vs-{run_id}"
    rows = [json.loads(line) for line in (folder / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return rows, paired.read_pairs_tsv(folder / "pairs.tsv")


def test_journal_and_pairs_tsv_agree_seed_by_seed(tmp_path):
    """Mutation caught: any reading of the journal other than the one `pairs.tsv` was written with. Two real cells
    (tight-passive and maniac as candidates against bluff-lo, seeds 70000-70039): every seed gives the same score from
    the journal and from `pairs.tsv`, to the bit, the nonzero pairs included; the paired gain read from the journals is
    the one read from the two TSV files."""
    seeds = range(70000, 70040)
    cand_rows, cand_tsv = _cell(tmp_path, "c", "tight-passive", "bluff-lo", seeds)
    ref_rows, ref_tsv = _cell(tmp_path, "r", "maniac", "bluff-lo", seeds)
    for rows, tsv in ((cand_rows, cand_tsv), (ref_rows, ref_tsv)):
        assert sorted(tsv) == list(seeds)
        assert sum(1 for v in tsv.values() if v != 0.0) >= 5  # signed: a sign error cannot hide behind zeros
        from_journal = paired.pair_map(rows, paired.complete_seeds(rows))
        assert {s: from_journal[s] for s in seeds} == tsv
    from_journals = paired.paired_gain(cand_rows, ref_rows)
    from_tsv = paired.paired_from_maps(cand_tsv, ref_tsv)
    assert from_journals.d == from_tsv.d and from_journals.gain == from_tsv.gain
    assert from_journals.gain != 0.0
