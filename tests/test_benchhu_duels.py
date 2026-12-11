"""Judge BJ9 (duels between model versions: gain, control (a), null-witness acceptance rule, draw offset) of
`pokerlm.benchhu.duels` and `pokerlm.benchhu.witness.DrawOffsetAgent`.

Contract BC10: the existing instrument `pokerlm.weightedit.duel.duel_agents` is reused (no copy), then
`compute_stat` is applied to its `pair_scores`. Control (a): two identical agents given the SAME draw stream on both
seats replay the same game in both orientations, so every pair is exactly `0.0`: a control of the harness, not a
statistic. Control (b): a different draw stream, judged by the AGGREGATED acceptance rule of BC12 (Bonferroni family
at the 1 percent level), not by "the interval contains 0" per cell. `DrawOffsetAgent(offset)` is the minimal
subclass of `PokerLMAgent` that seeds its draw stream with `seed ^ offset`.

API pinned by these judges:

- `pokerlm.benchhu.duels.duel_pairs(agent_a, agent_b, seeds, *, alpha=0.025)` -> object with `pair_scores`
  (those of `pokerlm.weightedit.duel.duel_agents`, called through the module attribute at call time with the same
  agents and the seeds as a list), `n_pairs`, `gain` (BB/100) and `stat` (`compute_stat(pair_scores, alpha=alpha)`);
- `pokerlm.benchhu.duels.control_a(agent_a, agent_b, seeds)` -> object with `logs_identical` (for every seed the
  `(seat, token)` action log of the direct orientation equals the mirror one), `pair_scores`, `exact_zero` (every
  pair `== 0.0`), `ok` (`logs_identical and exact_zero`), `gain`, `stat` (alpha 0.025);
- `pokerlm.benchhu.duels.null_threshold(k)` = `z(1 - 0.01 / (2 k))`;
- `pokerlm.benchhu.duels.accept_null(cells)`: `cells` is a list of `(gain, se)`; result with `accepted`,
  `threshold`, `z_values`, `pooled_z`, `cells_ok`, `pooled_ok`; accepted iff every `|gain_i| <= threshold * se_i` and
  the pooled mean (`mean(gain)`, standard error `sqrt(sum(se^2)) / k`) satisfies `|z| <= z(0.995)` (1 percent);
- `pokerlm.benchhu.witness.DrawOffsetAgent(model, *, offset=0, device="cpu", temperature=None)`.
"""

from __future__ import annotations

import random
from statistics import NormalDist

import pytest
import torch

from pokerlm.benchhu import duels, inventory
from pokerlm.benchhu.witness import DrawOffsetAgent
from pokerlm.league.agents import PokerLMAgent, SimpleDecision
from pokerlm.league.match import play_deal
from pokerlm.league.report import compute_stat
from pokerlm.model import build_model

SEEDS = list(range(70000, 70020))


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread():
    """A tiny model forward on many intra-op threads is dominated by synchronisation; one thread, restored."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class SeededStub:
    """A random legal player whose stream is `Random(seed ^ offset)`, rebuilt by `reset_for_deal`."""

    def __init__(self, offset: int = 0):
        self.offset = offset
        self._rng = None

    def reset_for_deal(self, seed):
        self._rng = random.Random(seed ^ self.offset)

    def decide(self, engine, seat):
        token = self._rng.choice(engine.legal_actions(seat))
        return SimpleDecision(seat=seat, applied=engine.apply_action(token))


class StaleStub(SeededStub):
    """A stream built once and never reset: the harness bug that control (a) must catch."""

    def __init__(self):
        super().__init__()
        self._rng = random.Random(5)

    def reset_for_deal(self, seed):
        pass


def tiny_model(seed: int = 0):
    model = build_model(seed=seed, context_len=128, dim=32, n_layers=2, n_heads=2)
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════
# BJ9 - the instrument is reused, not copied
# ══════════════════════════════════════════════════════════════════════════


def test_bj9_duel_pairs_calls_the_existing_instrument_then_compute_stat(monkeypatch):
    """BJ9. Mutation caught: a copy of the duplicate loop inside the benchmark (a second implementation that can
    drift), a statistic other than `compute_stat`, seeds passed as another type, a result that is not the one of
    the instrument."""
    from pokerlm.weightedit import duel as duel_module

    calls = []

    def fake(agent_a, agent_b, seeds):
        calls.append((agent_a, agent_b, list(seeds)))
        return {"pairs": 3, "net_bb100": 0.0, "ci": (0.0, 0.0), "pair_scores": [1.0, -2.0, 4.0]}

    monkeypatch.setattr(duel_module, "duel_agents", fake)
    a, b = object(), object()
    result = duels.duel_pairs(a, b, (71000, 71001, 71002))
    assert calls == [(a, b, [71000, 71001, 71002])]
    assert result.pair_scores == [1.0, -2.0, 4.0]
    assert result.n_pairs == 3
    assert result.stat == compute_stat([1.0, -2.0, 4.0], alpha=0.025)
    assert result.gain == result.stat.bb_per_100 == pytest.approx(50 * 1.0)


# ══════════════════════════════════════════════════════════════════════════
# BJ9 - control (a): the same draw stream on both seats
# ══════════════════════════════════════════════════════════════════════════


def test_bj9_control_a_identical_agents_give_identical_logs_and_zero_pairs():
    """BJ9. Mutation caught: a pair score that is not exactly zero (a floating residue, a seat mix-up), journals of
    the two orientations that differ. 20 pairs on 70000-70019: every pair `== 0.0`, gain 0, interval [0, 0]."""
    result = duels.control_a(SeededStub(), SeededStub(), SEEDS)
    assert result.logs_identical is True
    assert len(result.pair_scores) == 20
    assert all(score == 0.0 for score in result.pair_scores)
    assert result.exact_zero is True and result.ok is True
    assert result.gain == 0.0
    assert (result.stat.ci_low, result.stat.ci_high) == (0.0, 0.0)


def test_bj9_control_a_catches_a_shifted_draw_seed_on_one_seat():
    """BJ9. Mutation caught (in the harness): the draw seed of one seat shifted (`seed ^ offset`): the two
    orientations no longer replay the same game, so the control must FAIL (a control that cannot fail proves
    nothing)."""
    result = duels.control_a(SeededStub(), SeededStub(offset=inventory.BENCH_DRAW), SEEDS)
    assert result.ok is False
    assert result.logs_identical is False
    assert not result.exact_zero


def test_bj9_control_a_catches_a_stream_that_is_not_reset_between_deals():
    """BJ9. Mutation caught (in the harness): state carried over from one deal to the next (a generator built
    once, or shared): direct and mirror drift apart, so the control must FAIL."""
    result = duels.control_a(StaleStub(), StaleStub(), SEEDS)
    assert result.ok is False
    assert result.logs_identical is False


# ══════════════════════════════════════════════════════════════════════════
# BJ9 - the draw offset
# ══════════════════════════════════════════════════════════════════════════


def test_bj9_zero_offset_is_exactly_pokerlm_agent_on_a_stub_model():
    """BJ9. Mutation caught: a subclass that changes the behaviour at `offset = 0` (a different generator, a
    different temperature default). Same tiny model, same opponent stream, same seeds: identical action logs and
    net BB, deal by deal."""
    model = tiny_model()
    for seed in range(70000, 70006):
        plain = play_deal(seed, {0: PokerLMAgent(model), 1: SeededStub()})
        offset0 = play_deal(seed, {0: DrawOffsetAgent(model, offset=0), 1: SeededStub()})
        assert [(e.seat, e.token) for e in offset0.action_log] == [(e.seat, e.token) for e in plain.action_log]
        assert offset0.net_bb == plain.net_bb
        assert offset0.status == plain.status


def test_bj9_the_offset_xors_the_deal_seed_given_to_the_model_agent(monkeypatch):
    """BJ9. Mutation caught: an ignored offset, an offset added instead of xored, an offset applied to the
    temperature. The `ModelAgent` is built with `seed = deal_seed ^ offset` and the default temperature 0.8."""
    import pokerlm.ui.agent as agent_module

    built = []

    class Spy:
        def __init__(self, model, *, device, seed, temperature, **_):
            built.append((seed, temperature))

    monkeypatch.setattr(agent_module, "ModelAgent", Spy)
    model = tiny_model()
    DrawOffsetAgent(model, offset=0).reset_for_deal(70007)
    DrawOffsetAgent(model, offset=inventory.BENCH_DRAW).reset_for_deal(70007)
    DrawOffsetAgent(model, offset=5).reset_for_deal(7)
    assert built == [(70007, 0.8), (70007 ^ 20270108, 0.8), (2, 0.8)]


def test_bj9_a_non_zero_offset_changes_the_draw_stream():
    """BJ9. Mutation caught: an offset that has no effect on play. With the same model and seeds, the games of
    `offset = BENCH_DRAW` differ from those of `offset = 0` on at least one of 12 deals."""
    model = tiny_model()
    differing = 0
    for seed in range(70000, 70012):
        base = play_deal(seed, {0: DrawOffsetAgent(model, offset=0), 1: SeededStub()})
        moved = play_deal(seed, {0: DrawOffsetAgent(model, offset=inventory.BENCH_DRAW), 1: SeededStub()})
        differing += [(e.seat, e.token) for e in base.action_log] != [(e.seat, e.token) for e in moved.action_log]
    assert differing >= 1


def test_bj9_the_offset_agent_is_a_subclass_not_a_modification_of_the_league():
    """BJ9. Mutation caught: `league/agents.py` edited instead of subclassed (a parameter added to
    `PokerLMAgent`); the base class must keep its original signature."""
    import inspect

    assert issubclass(DrawOffsetAgent, PokerLMAgent)
    assert list(inspect.signature(PokerLMAgent.__init__).parameters) == ["self", "model", "device", "temperature"]


# ══════════════════════════════════════════════════════════════════════════
# BJ9 - control (b): the aggregated acceptance rule
# ══════════════════════════════════════════════════════════════════════════


def test_bj9_the_threshold_is_the_bonferroni_quantile():
    """BJ9. Mutation caught: a per-cell 5 percent threshold (1.96), a family size ignored, a one-sided quantile.
    k = 5: z(0.999) = 3.0902; k = 2: z(0.9975) = 2.8070."""
    assert duels.null_threshold(5) == pytest.approx(NormalDist().inv_cdf(0.999), abs=1e-9)
    assert duels.null_threshold(5) == pytest.approx(3.0902323, abs=1e-6)
    assert duels.null_threshold(2) == pytest.approx(2.8070338, abs=1e-6)


def test_bj9_five_ordinary_z_values_are_accepted():
    """BJ9. Mutation caught: the per-cell "interval contains 0" rule (about 5 percent spurious failure per cell:
    z = 2.0 and 2.9 would be refused), a threshold of 1.96. z = (0.4, -1.1, 2.0, -0.3, 2.9) with unit standard
    errors: every |z| <= 3.09 and the pooled effect (z = 1.74) is compatible with 0 at 1 percent."""
    z = [0.4, -1.1, 2.0, -0.3, 2.9]
    verdict = duels.accept_null([(v, 1.0) for v in z])
    assert verdict.accepted is True
    assert verdict.cells_ok is True and verdict.pooled_ok is True
    assert verdict.threshold == pytest.approx(3.0902323, abs=1e-6)
    assert list(verdict.z_values) == z
    assert verdict.pooled_z == pytest.approx(0.78 * 5 ** 0.5, abs=1e-9)


def test_bj9_one_cell_above_the_threshold_refuses_the_witness():
    """BJ9. Mutation caught: a threshold applied to the mean only, a threshold above 3.2. z = 3.2 on one cell."""
    z = [0.4, -1.1, 3.2, -0.3, 2.9]
    verdict = duels.accept_null([(v, 1.0) for v in z])
    assert verdict.accepted is False
    assert verdict.cells_ok is False


def test_bj9_a_pooled_effect_incompatible_with_zero_refuses_the_witness():
    """BJ9. Mutation caught: the pooled test forgotten. Five cells at z = 2.0 are each below 3.09 but they pool to
    z = 4.47 > 2.576: a small common bias, refused. Standard errors are used, not the gains alone: gains of 2.0
    with a standard error of 2.0 (z = 1) are accepted."""
    verdict = duels.accept_null([(2.0, 1.0)] * 5)
    assert verdict.cells_ok is True and verdict.pooled_ok is False and verdict.accepted is False
    assert verdict.pooled_z == pytest.approx(2.0 * 5 ** 0.5, abs=1e-9)
    assert duels.accept_null([(2.0, 2.0)] * 5).accepted is True
