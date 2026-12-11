"""Judge DJ1 (D5, population) of `pokerlm.betenc.d5.population` (contract DC1).

D5 measures the strategic cost of a bet-size collision on the S2 population of D1 (turn or river facing a first bet,
pot 20-80 BB). The population is recomputed from corpus rows by `benchhu.collide.collect(rows)` then
`summarize(collected, "S2")`; the rows are the real format `{"text", "src", "hand_id", "seat"}`.

API pinned by these judges (module `pokerlm.betenc.d5.population`):

- `CERTAINTY_GROUPS == 40`;
- `Group(gid, street, n_g, keys)` (a frozen dataclass; `street` is `"turn"` or `"river"`, `n_g = len(keys)`, `keys` =
  the `(match, hand_id, index)` keys of the members, `gid` = a unique int, the rank of the group in `Measure.groups`);
- `build_population(rows) -> Population` with `n_deals` (DISTINCT `(collide.match_of(src), hand_id)` over ALL the rows,
  parsed or not), `groups` (the TOUCHED groups only), `touched` (touched decisions), `f_tot` (touched decisions per 100
  deals), `f_joueur = f_tot / 2` (each deal appears twice, one seat per line: the unit is PER PLAYER), `f_rue[street]`
  (touched decisions of the street / (2 x deals) x 100), `t_r[street]` (sum of `n_g` of the touched groups of the
  street) and `kish()` = `(sum n_g)^2 / sum n_g^2` over the touched groups;
- `strata(groups, n_certainty) -> {(cell, street): [ids]}` with `cell` in `certainty` / `sampled`: the `n_certainty`
  biggest groups (ties broken by increasing `gid`) form the certainty cell, whatever their street; ids of a cell are
  in increasing order.

Mutations these judges must catch (each test names its own): decisions or lines counted instead of deals, the
`/ 2` forgotten, a certainty stratum made of the smallest groups, ties broken in the wrong order.
"""

from __future__ import annotations

import pytest

from pokerlm.betenc.d5 import population as P

_HEAD = "[NLH] [CASH] [{stack}BB] [HU] [HERO] {pos} {c1} {c2} [PREFLOP]"


def _turn(pre: int, stack: int, bet: float, flop: str = "x x") -> str:
    return (_HEAD.format(stack=stack, pos="SB", c1="Ah", c2="Kd")
            + f" r {pre} x c [FLOP] 2c 7d 9h {flop} [TURN] Ks x b {bet:g} x f")


def _river(pre: int, stack: int, bet: float) -> str:
    return (_HEAD.format(stack=stack, pos="SB", c1="Ah", c2="Kd")
            + f" r {pre} x c [FLOP] 2c 7d 9h x x [TURN] Ks x x [RIVER] 3d x b {bet:g} x f")


def _rows(deals):
    """Two rows (one per seat) per deal; `deals` = [(src, hand_id, text)]."""
    out = []
    for src, hand_id, text in deals:
        out.append({"text": text, "src": src, "hand_id": hand_id, "seat": 0})
        out.append({"text": text.replace("[HERO] SB Ah Kd", "[HERO] BB Qs Jd"), "src": src, "hand_id": hand_id, "seat": 1})
    return out


def _corpus():
    """16 deals. Touched groups (stack 200 vs 100 behind the same bucketed line): turn T1 (3 members), turn T2 (2),
    river R1 (4), river R2 (2). Untouched group (2 members, same stack, tiny spread), one singleton, one preflop fold,
    one unparseable line. The deal `h1` also appears as a `rev` copy (same match, same deal: counted once)."""
    d = [
        ("m1fwd.phhs", "h1", _turn(10, 200, 15)), ("m1fwd.phhs", "h2", _turn(10, 100, 14.5)),
        ("m2fwd.phhs", "h3", _turn(10, 200, 15.5)),
        ("m3fwd.phhs", "h4", _turn(10, 200, 20, "b 4 x c")), ("m3fwd.phhs", "h5", _turn(10, 100, 21, "b 4 x c")),
        ("m4fwd.phhs", "r1", _river(10, 200, 30)), ("m4fwd.phhs", "r2", _river(10, 100, 29)),
        ("m5fwd.phhs", "r3", _river(10, 200, 31)), ("m5fwd.phhs", "r4", _river(10, 100, 30.5)),
        ("m6fwd.phhs", "q1", _river(12, 200, 20)), ("m6fwd.phhs", "q2", _river(12, 100, 20.5)),
        ("m7fwd.phhs", "u1", _turn(15, 200, 20)), ("m7fwd.phhs", "u2", _turn(15, 200, 20.5)),
        ("m8fwd.phhs", "s1", _turn(25, 200, 30)),
        ("m9fwd.phhs", "f1", _HEAD.format(stack=200, pos="SB", c1="Ah", c2="Kd") + " r 10 x f"),
        ("m9fwd.phhs", "bad", _HEAD.format(stack=200, pos="SB", c1="Ah", c2="Kd") + " r 10 x c [FLOP] zzz"),
    ]
    rows = _rows(d)
    rows.append({"text": _turn(10, 200, 15), "src": "m1rev.phhs", "hand_id": "h1", "seat": 0})
    return rows


@pytest.fixture(scope="module")
def pop():
    return P.build_population(_corpus())


def test_certainty_groups_constant():
    """Mutation: the certainty stratum resized (the contract fixes the 40 biggest groups)."""
    assert P.CERTAINTY_GROUPS == 40


def test_denominator_is_distinct_deals_not_lines(pop):
    """Mutation: lines (33) or decisions counted instead of distinct `(match, hand_id)` deals. 16 deals, parsed or not;
    the `rev` copy of `h1` adds a line and no deal."""
    assert pop.n_deals == 16
    assert len(_corpus()) == 33


def test_touched_groups_and_members(pop):
    """The touched groups are exactly the four whose stack spread is >= 20 BB; the untouched pair and the singleton are
    not groups of the measure. A member key is `(match without fwd/rev, hand_id, index of the response)`."""
    by_size = sorted((g.street, g.n_g) for g in pop.groups)
    assert by_size == [("river", 2), ("river", 4), ("turn", 2), ("turn", 3)]
    river4 = next(g for g in pop.groups if g.n_g == 4)
    assert set(river4.keys) == {("m4", "r1", 8), ("m4", "r2", 8), ("m5", "r3", 8), ("m5", "r4", 8)}
    turn3 = next(g for g in pop.groups if g.n_g == 3)
    assert set(turn3.keys) == {("m1", "h1", 6), ("m1", "h2", 6), ("m2", "h3", 6)}
    assert len({g.gid for g in pop.groups}) == 4


def test_touched_decisions_and_frequencies(pop):
    """11 touched decisions over 16 deals: `f_tot = 68.75` per 100 deals; per PLAYER `f_joueur = 34.375` (mutation: `/ 2`
    forgotten); per street `turn 5 / 32 x 100 = 15.625`, `river 6 / 32 x 100 = 18.75`; the two streets add up to
    `f_joueur`."""
    assert pop.touched == 11
    assert pop.f_tot == pytest.approx(68.75)
    assert pop.f_joueur == pytest.approx(34.375)
    assert pop.f_rue["turn"] == pytest.approx(15.625)
    assert pop.f_rue["river"] == pytest.approx(18.75)
    assert pop.f_rue["turn"] + pop.f_rue["river"] == pytest.approx(pop.f_joueur)


def test_t_r_and_kish(pop):
    """`T_r` = sum of `n_g` per street (turn 3 + 2, river 4 + 2); Kish = `(sum n_g)^2 / sum n_g^2 = 121 / 33`."""
    assert pop.t_r == {"turn": 5, "river": 6}
    assert pop.kish() == pytest.approx(121 / 33)


def _g(i, street, n):
    return P.Group(gid=i, street=street, n_g=n, keys=tuple(("m", str(i), j) for j in range(n)))


def test_strata_take_the_biggest_groups_ties_by_id():
    """Sizes: g1 river 9, g4 turn 7, then a three-way tie at 5 (g0 turn, g2 turn, g5 river) and g3 river 2. With
    `n_certainty = 3` the certainty cell is g1, g4 and, by the lowest id among the tie, g0. Mutations: the smallest
    groups taken; the tie broken by decreasing id (g5)."""
    groups = [_g(0, "turn", 5), _g(1, "river", 9), _g(2, "turn", 5), _g(3, "river", 2), _g(4, "turn", 7), _g(5, "river", 5)]
    cells = P.strata(groups, 3)
    assert cells == {
        ("certainty", "turn"): [0, 4], ("certainty", "river"): [1],
        ("sampled", "turn"): [2], ("sampled", "river"): [3, 5],
    }


def test_strata_input_order_does_not_matter():
    """The cells depend on `(n_g, id)` only, never on the order the groups arrive in."""
    groups = [_g(0, "turn", 5), _g(1, "river", 9), _g(2, "turn", 5), _g(3, "river", 2), _g(4, "turn", 7), _g(5, "river", 5)]
    assert P.strata(list(reversed(groups)), 3) == P.strata(groups, 3)


def test_strata_fewer_groups_than_the_certainty_size():
    """Everything is certainty when there are fewer groups than `n_certainty`; the sampled cells are empty."""
    cells = P.strata([_g(7, "turn", 3), _g(8, "river", 2)], 40)
    assert cells[("certainty", "turn")] == [7] and cells[("certainty", "river")] == [8]
    assert cells[("sampled", "turn")] == [] and cells[("sampled", "river")] == []
