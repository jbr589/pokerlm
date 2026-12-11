"""Judge DJ2 (D5, pairs) of `pokerlm.betenc.d5.pairs` (contract DC2).

The PRIMARY pair of a group is RANDOM: for the pair `k` of the salvo `salt` (`main`, `pilot`) of group `g`, the decisions
of the group are ranked by `sha256(f"{D5_PAIR_SEED}|{salt}|{g}|{k}|{key}")` ascending (`key` is the decision key tuple
formatted by the f-string) and A and B are the first two: a draw WITHOUT replacement, A before B. When
`repr(A.raw) == repr(B.raw)` the pair costs 0 with NO tree and counts in the mean. The most-spread pair (the
`extreme` pair) is descriptive only: it never enters the estimator.

API pinned by these judges (module `pokerlm.betenc.d5.pairs`, seeds in `pokerlm.betenc.d5.constants`):

- `rank_of(salt, group, k, key) -> str` (the hex digest above);
- `draw_pair(keys, *, salt, group, k) -> (key_a, key_b)`;
- `draw_pairs(keys, *, salt, group, n, exclude=frozenset()) -> [(k, key_a, key_b)]`: tries `k = 0, 1, ...` in order,
  skips a draw whose UNORDERED couple is in `exclude` (a set of `frozenset({key_a, key_b})`), keeps the first `n`;
- `cost_of_pair(a, b, solve) -> (cost, identical)` with `a`, `b` `collide.Decision`s and `solve(a, b) -> float`;
- `extreme_score(a, b)` = `max(|d cote| / 0.02, |d tapis| / 20, 1 if can_raise differs else 0)`;
- `extreme_pair(members) -> (a, b)`: the argmax of the score over the unordered pairs; ties broken by the smallest
  `(A.amount, repr(A.raw), A.key, B.amount, repr(B.raw), B.key)`, `A` being the member with the smaller
  `(amount, repr(raw), key)`;
- `estimator_inputs(results) -> list`: the results whose `role` is `main` (never `pilot`, never `extreme`).

Mutations these judges must catch (named by each test): a draw with replacement, an identical pair sent to the solver,
the extreme pair used in the estimator, the pilot couples not excluded from the main draw.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pokerlm.benchhu import collide
from pokerlm.betenc.d5 import pairs as PR

K1, K2, K3, K4, K5 = (("m1", "h1", 6), ("m1", "h2", 6), ("m2", "h3", 6), ("m3", "h4", 6), ("m4", "h5", 6))
FIVE = [K1, K2, K3, K4, K5]


def test_rank_is_the_literal_digest():
    """The rule is the digest of the contract; mutation: another seed, separator or field order."""
    assert PR.rank_of("main", 3, 0, K1) == "9a2acb06e040421b1b97df0b486584df5ea8d948884532d7c74067dab9892e50"


def test_draw_pair_literal_sequence_main_and_pilot():
    """Literal draws of group 3 over five decisions. `k = 1` and `k = 2` return the same couple: the draws are independent,
    so a repeat is legitimate. Mutation: a salt or a pair index left out of the hashed string."""
    main = [PR.draw_pair(FIVE, salt="main", group=3, k=k) for k in range(5)]
    assert main == [(K3, K4), (K1, K4), (K1, K4), (K5, K1), (K3, K5)]
    assert PR.draw_pair(FIVE, salt="pilot", group=3, k=0) == (K3, K5)
    assert PR.draw_pair(FIVE, salt="pilot", group=3, k=1) == (K2, K5)


def test_draw_is_without_replacement_two_distinct_decisions():
    """A group of two members always yields both members, never the same one twice, in either order. Mutation: A and B
    drawn independently (with replacement) would repeat a member within 200 draws."""
    drawn = [PR.draw_pair([K1, K2], salt="main", group=0, k=k) for k in range(200)]
    assert all(a != b and {a, b} == {K1, K2} for a, b in drawn)
    assert {a for a, _ in drawn} == {K1, K2}  # both orders occur: A is not always the same member


def test_draw_is_deterministic_and_order_free():
    """The input order of the keys is irrelevant: the hash ranks them."""
    assert PR.draw_pair(list(reversed(FIVE)), salt="main", group=3, k=0) == PR.draw_pair(FIVE, salt="main", group=3, k=0)


def test_main_draw_excludes_the_pilot_couples():
    """Three members, three unordered couples. With the couples `{h1,h3}` and `{h1,h2}` excluded the only draw that
    survives in the first eight tries is `k = 7`, `(h2, h3)`. Mutation: the pilot not excluded (it would return `k = 0`)."""
    keys = [K1, K2, K3]
    pilot = frozenset({frozenset({K1, K3}), frozenset({K1, K2})})
    assert PR.draw_pairs(keys, salt="main", group=3, n=1, exclude=pilot) == [(7, K2, K3)]
    assert PR.draw_pairs(keys, salt="main", group=3, n=4) == [(0, K3, K1), (1, K1, K2), (2, K1, K3), (3, K1, K3)]
    assert PR.draw_pairs(keys, salt="main", group=3, n=3, exclude=frozenset({frozenset({K1, K3})})) == [
        (1, K1, K2), (6, K1, K2), (7, K2, K3),
    ]


def _dec(key, amount, cote, tapis, can_raise=True, raw=None):
    return collide.Decision(
        key=key, deal=key[:2], context=("BB", ()), context_refined=("BB", ()),
        raw=raw if raw is not None else (("TURN", "b", amount),), amount=amount, cote=cote, tapis=tapis,
        can_raise=can_raise, bucket="15x", street="TURN", strata=("S2",), actor="BB", pot=20.0,
    )


def test_identical_pair_costs_zero_without_a_tree():
    """`repr(A.raw) == repr(B.raw)`: cost 0, flagged, and the solver is NEVER called; the pair still counts in the mean
    (the caller averages the 0). Mutation: the identical pair sent to the solver."""
    calls = []
    a, b = _dec(("m", "1", 6), 15.0, 0.3, 100.0), _dec(("m", "2", 6), 15.0, 0.3, 100.0)
    assert PR.cost_of_pair(a, b, lambda x, y: calls.append(1) or 9.9) == (0.0, True)
    assert calls == []
    c = _dec(("m", "3", 6), 15.5, 0.31, 100.0)
    assert PR.cost_of_pair(a, c, lambda x, y: calls.append(1) or 0.75) == (0.75, False)
    assert calls == [1]


def test_identical_means_equal_repr_not_equal_amount():
    """The test is `repr(raw)`: `15` and `15.0` print differently, so these two are NOT identical."""
    a = _dec(("m", "1", 6), 15, 0.3, 100.0, raw=(("TURN", "b", 15),))
    b = _dec(("m", "2", 6), 15.0, 0.3, 100.0, raw=(("TURN", "b", 15.0),))
    assert PR.cost_of_pair(a, b, lambda x, y: 0.5) == (0.5, False)


A_ = _dec(("m", "a", 6), 15.0, 0.30, 100.0)
B_ = _dec(("m", "b", 6), 15.2, 0.31, 100.0)
C_ = _dec(("m", "c", 6), 15.5, 0.30, 140.0)
D_ = _dec(("m", "d", 6), 14.0, 0.38, 100.0)
E_ = _dec(("m", "e", 6), 16.0, 0.30, 100.0, can_raise=False)


def test_extreme_score_literals():
    """`max(|d cote| / 0.02, |d tapis| / 20, mask)`: 0.5 (cote), 2.0 (stack), 4.0 (cote), 1.0 (mask)."""
    assert PR.extreme_score(A_, B_) == pytest.approx(0.5)
    assert PR.extreme_score(A_, C_) == pytest.approx(2.0)
    assert PR.extreme_score(A_, D_) == pytest.approx(4.0)
    assert PR.extreme_score(A_, E_) == pytest.approx(1.0)
    assert PR.extreme_score(E_, A_) == pytest.approx(1.0)


def test_extreme_pair_argmax_and_tie_break():
    """`(d, a)` and `(d, c)` both score 4.0 (odds gap .08): the tie goes to the smaller `(A.amount, ..., B.amount, ...)`,
    that is `(14.0, ..., 15.0)`, `A` = the member with the smaller amount. Mutation: ties by input order, or A and B
    swapped."""
    a, b = PR.extreme_pair([A_, B_, C_, D_])
    assert (a.key, b.key) == (D_.key, A_.key)
    a, b = PR.extreme_pair([C_, D_, B_, A_])
    assert (a.key, b.key) == (D_.key, A_.key)


def test_extreme_pair_mask_criterion():
    """Without odds or stack gaps the mask difference (score 1) wins: `(a, e)` and `(b, e)` tie, `(a, e)` is the smaller."""
    a, b = PR.extreme_pair([A_, B_, E_])
    assert (a.key, b.key) == (A_.key, E_.key)


def test_extreme_never_enters_the_estimator():
    """Only `main` results feed the estimator. Mutation: the extreme (or pilot) results included."""
    results = [
        SimpleNamespace(role="main", cost=1.0), SimpleNamespace(role="extreme", cost=99.0),
        SimpleNamespace(role="pilot", cost=5.0), SimpleNamespace(role="main", cost=2.0),
    ]
    assert [r.cost for r in PR.estimator_inputs(results)] == [1.0, 2.0]
