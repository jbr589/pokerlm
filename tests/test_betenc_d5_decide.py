"""Judge DJ10 (D5, the pure verdict `decide_d5`) of `pokerlm.betenc.d5.decide` (contract DC8).

Order: (1) a missing precondition gives `indeterminate` with its causes in the FIXED order (`CAUSE_ORDER`); (2) `go` when the
LOWER bound of the 95 % interval of `K_floor` is `>= tau`; (3) `no-go` when the UPPER bound of `K_floor` is `< tau`, `scope` is
`turn+river` and the witnesses conform; (4) otherwise `indeterminate`. `K_cross` NEVER changes the verdict. `go` on one street
(`river-only`, `turn-only`) is a `go` with its scope written; `no-go` on one street is `indeterminate`.

API pinned by these judges (module `pokerlm.betenc.d5.decide`):

- `CAUSE_ORDER` = the ten cause names below; `HOURS_CAP == 6.0`; `SCOPES == ("turn+river", "river-only", "turn-only")`;
- `decide_d5(*, k_floor, k_cross=None, scope, tau, evaluator_validated, unconverged_share, pilot_noise, mde, null_ok, strong_alive,
  monotone, hours) -> {"verdict": ..., "scope": ..., "causes": [...]}`; `k_floor` / `k_cross` are `(low, high)` or `None`; a `scope`
  outside `SCOPES` raises `ValueError`.

Causes (a cause is present when): `missing-input` (`k_floor` is `None`), `evaluator-not-validated`, `unconverged-share` (share `> 0.05`),
`pilot-noise`, `mde` (`mde > tau / 2`), `null-nonconforming`, `strong-mute`, `monotonicity`, `hours-cap` (`hours >= 6.0`),
`invalid-interval` (`low > high`, or not a number).

Mutations these judges must catch: `K_cross` used in the verdict, `>` for `>=`, `no-go` on a single street, a cause out of order.
"""

from __future__ import annotations

import math

import pytest

from pokerlm.betenc.d5 import decide as D

OK = dict(k_floor=(6.0, 9.0), k_cross=None, scope="turn+river", tau=5.0, evaluator_validated=True, unconverged_share=0.02,
          pilot_noise=False, mde=2.0, null_ok=True, strong_alive=True, monotone=True, hours=4.0)


def _d(**kw):
    return D.decide_d5(**{**OK, **kw})


def test_constants():
    assert D.CAUSE_ORDER == ("missing-input", "evaluator-not-validated", "unconverged-share", "pilot-noise", "mde",
                             "null-nonconforming", "strong-mute", "monotonicity", "hours-cap", "invalid-interval")
    assert D.HOURS_CAP == 6.0 and D.SCOPES == ("turn+river", "river-only", "turn-only")


def test_go_when_the_lower_bound_reaches_tau():
    got = _d()
    assert got["verdict"] == "go" and got["scope"] == "turn+river" and got["causes"] == []


def test_go_bound_is_inclusive():
    """`low == tau` is a go. Mutation: `>` in place of `>=`."""
    assert _d(k_floor=(5.0, 9.0))["verdict"] == "go"
    assert _d(k_floor=(4.9999, 9.0))["verdict"] == "indeterminate"


def test_no_go_when_the_upper_bound_is_strictly_below_tau():
    """`high < tau` on both streets, witnesses conforming: `no-go`; `high == tau` is not."""
    assert _d(k_floor=(1.0, 4.99))["verdict"] == "no-go"
    assert _d(k_floor=(1.0, 5.0))["verdict"] == "indeterminate"


def test_no_go_needs_both_streets():
    """A `no-go` on one street is `indeterminate`; a `go` on one street stays a `go` with its scope. Mutation: `no-go` on a single
    street."""
    for scope in ("river-only", "turn-only"):
        assert _d(k_floor=(1.0, 4.0), scope=scope)["verdict"] == "indeterminate"
        got = _d(k_floor=(6.0, 9.0), scope=scope)
        assert got["verdict"] == "go" and got["scope"] == scope


def test_straddling_interval_is_indeterminate_without_a_precondition_cause():
    got = _d(k_floor=(2.0, 8.0))
    assert got["verdict"] == "indeterminate" and got["causes"] == []


def test_k_cross_never_changes_the_verdict():
    """Mutation: `K_cross` consulted (a wide or a negative `K_cross` would flip the answer)."""
    for k_floor in ((6.0, 9.0), (1.0, 4.0), (2.0, 8.0)):
        base = _d(k_floor=k_floor)["verdict"]
        for k_cross in (None, (100.0, 200.0), (-5.0, -1.0), (0.0, 1000.0)):
            assert _d(k_floor=k_floor, k_cross=k_cross)["verdict"] == base


@pytest.mark.parametrize("kw, cause", [
    (dict(k_floor=None), "missing-input"),
    (dict(evaluator_validated=False), "evaluator-not-validated"),
    (dict(unconverged_share=0.0501), "unconverged-share"),
    (dict(pilot_noise=True), "pilot-noise"),
    (dict(mde=2.5001), "mde"),
    (dict(null_ok=False), "null-nonconforming"),
    (dict(strong_alive=False), "strong-mute"),
    (dict(monotone=False), "monotonicity"),
    (dict(hours=6.0), "hours-cap"),
    (dict(k_floor=(9.0, 6.0)), "invalid-interval"),
    (dict(k_floor=(float("nan"), 6.0)), "invalid-interval"),
])
def test_each_cause_alone_makes_the_verdict_indeterminate(kw, cause):
    """A precondition failure beats a `go` interval: nothing is concluded on an unproven instrument."""
    got = _d(**kw)
    assert got["verdict"] == "indeterminate" and got["causes"] == [cause]


def test_cause_boundaries_are_exact():
    """5 % of non-converged trees, `mde = tau / 2` and 5.99 h are fine."""
    assert _d(unconverged_share=0.05)["causes"] == []
    assert _d(mde=2.5)["causes"] == []
    assert _d(hours=5.99)["causes"] == []


def test_causes_come_in_the_fixed_order():
    """Several failures at once are listed in `CAUSE_ORDER`, whatever the argument order. Mutation: causes out of order."""
    got = _d(hours=7.0, null_ok=False, pilot_noise=True, k_floor=(9.0, 6.0), evaluator_validated=False)
    assert got["causes"] == ["evaluator-not-validated", "pilot-noise", "null-nonconforming", "hours-cap", "invalid-interval"]
    worst = _d(k_floor=None, evaluator_validated=False, unconverged_share=0.5, pilot_noise=True, mde=9.0, null_ok=False,
               strong_alive=False, monotone=False, hours=9.0)
    assert worst["causes"] == list(D.CAUSE_ORDER[:-1])


def test_scope_is_a_closed_vocabulary():
    for scope in ("turn+river", "river-only", "turn-only"):
        assert _d(scope=scope)["scope"] == scope
    for bad in ("flop", "", "river", None):
        with pytest.raises(ValueError):
            _d(scope=bad)
