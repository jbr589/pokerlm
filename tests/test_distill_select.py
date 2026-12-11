"""Judge K2 of the solver-distillation experiment (tranche 2): the lexicographic selection on V.

Written BEFORE the implementation: RED until the module `select` of the package `pokerlm.distill` exists (each test imports it
inside its body, so a missing name never hides the others). Pre-registration `[selection]`, as echoed by the
Contract of tranche 2: among the grid configurations,

1. keep those that pass every veto on V (point estimate: degradation STRICTLY below the margin; a diverged
   configuration, or a NaN anywhere, never passes);
2. keep those whose V KL is within 5 % (relative, bound included) of the LOWEST V KL **among the survivors
   of step 1** (not of the whole grid);
3. take the one of lowest G2; ties: smallest layer, then smallest learning rate;
4. no survivor at step 1 -> STOP (an exception, no config is frozen).

Interface chosen by this judge (the contract of phase 2, `select` module; a pure function):

* `select_config(rows, margins) -> dict` with at least the keys `layer`, `lr`, `beta` of the chosen row;
  raises `NoConfigPasses` (a `RuntimeError`) when no row passes step 1. It mutates nothing and does not
  depend on the order of `rows`.
* a row is `{"layer", "lr", "beta", "kl_v", "G0", "G0b", "G1", "G2", "G9", "diverged"}`; the five `G*`
  fields are the DEGRADATIONS of the guards (already oriented: bigger = worse; G2 is itself a degradation),
  `kl_v` the V KL of the arm, `diverged` a bool.
* `margins = {"G0", "G0b", "G1", "G2", "G9"}`.

The tables below are written by hand from the rule, never produced by the code under test.
"""

from __future__ import annotations

import copy
import json
import math

import pytest

MARGINS = {"G0": 0.05, "G0b": 0.05, "G1": 0.02, "G2": 0.05, "G9": 0.03}


def _select():
    from pokerlm.distill import select

    return select


def _row(layer, lr, beta, kl_v, g2=0.01, **over):
    row = {"layer": layer, "lr": lr, "beta": beta, "kl_v": kl_v, "G0": 0.0, "G0b": 0.0, "G1": 0.0, "G2": g2,
           "G9": 0.0, "diverged": False}
    row.update(over)
    return row


def _key(chosen):
    return (chosen["layer"], chosen["lr"], chosen["beta"])


# The reference table: A has the lowest V KL of the grid but is vetoed on G9; D has the lowest G2 but its KL is
# 1.16 > 1.05 x 1.10; C and E tie on G2 (0.02) and C has the smaller layer; F diverged with a tempting KL.
def _table():
    return [
        _row(0, 3e-4, 0.5, 1.00, g2=0.001, G9=0.031),
        _row(1, 3e-4, 0.5, 1.10, g2=0.040),
        _row(2, 3e-4, 0.5, 1.12, g2=0.020),
        _row(3, 1e-3, 2.0, 1.16, g2=0.001),
        _row(4, 1e-3, 0.5, 1.11, g2=0.020),
        _row(5, 1e-3, 2.0, 0.50, g2=0.0, diverged=True),
    ]


def test_the_reference_table_selects_the_lowest_g2_inside_the_kl_band_of_the_survivors():
    """Mutation: the 5 % band measured from the lowest KL of the WHOLE grid (A, 1.00, vetoed, would fix the
    band at 1.05 and B and C would be out), the vetoes ignored (A would win), the diverged row kept (F would
    win), or the band dropped (D, G2 = 0.001, would win). Expected by hand: survivors B, C, D, E; best KL 1.10;
    band <= 1.155 keeps B, C, E; lowest G2 = 0.020 ties C and E; the smaller layer wins -> C."""
    chosen = _select().select_config(_table(), MARGINS)
    assert _key(chosen) == (2, 3e-4, 0.5)


def test_ties_on_g2_go_to_the_smaller_layer_then_to_the_smaller_learning_rate():
    """Mutation: the tie broken by the larger layer, by the order of the rows, by beta, or learning rate
    compared before the layer (the second table has the larger layer with the smaller lr)."""
    s = _select()
    rows = [_row(3, 3e-4, 0.5, 1.0, g2=0.02), _row(1, 1e-3, 0.5, 1.0, g2=0.02)]
    assert _key(s.select_config(rows, MARGINS)) == (1, 1e-3, 0.5)  # layer 1 beats 3 although its lr is larger
    assert _key(s.select_config(rows + [_row(1, 3e-4, 2.0, 1.0, g2=0.02)], MARGINS)) == (1, 3e-4, 2.0)
    same_layer = [_row(2, 1e-3, 0.5, 1.0, g2=0.02), _row(2, 3e-4, 0.5, 1.0, g2=0.02)]
    assert _key(s.select_config(same_layer, MARGINS)) == (2, 3e-4, 0.5)
    assert _key(s.select_config(list(reversed(same_layer)), MARGINS)) == (2, 3e-4, 0.5)


def test_the_band_is_relative_to_the_best_survivor_and_its_bound_is_included():
    """Mutation: an absolute band, a strict `<`, or a band of 5 points instead of 5 % (best KL 2.0: the bound is
    2.1; 2.1 is kept and wins on its G2, 2.2 is out although it is within 0.2 absolute)."""
    s = _select()
    inside = [_row(0, 3e-4, 0.5, 2.0, g2=0.04), _row(1, 3e-4, 0.5, 2.1, g2=0.01)]
    assert _key(s.select_config(inside, MARGINS)) == (1, 3e-4, 0.5)
    outside = [_row(0, 3e-4, 0.5, 2.0, g2=0.04), _row(1, 3e-4, 0.5, 2.1000001, g2=0.01)]
    assert _key(s.select_config(outside, MARGINS)) == (0, 3e-4, 0.5)


@pytest.mark.parametrize("guard", ["G0", "G0b", "G1", "G2", "G9"])
def test_a_degradation_equal_to_the_margin_does_not_pass_but_just_below_does(guard):
    """Mutation: a veto compared with `<=` (non-inferiority is shown only for a degradation STRICTLY below the
    margin), a missing guard in the veto loop (one parametrised case per guard), or a margin read from the
    wrong key."""
    s = _select()
    good = _row(2, 3e-4, 0.5, 1.5, g2=0.04)
    at_margin = _row(0, 3e-4, 0.5, 1.0, g2=0.001, **{guard: MARGINS[guard]})
    assert _key(s.select_config([at_margin, good], MARGINS)) == (2, 3e-4, 0.5)
    below = copy.deepcopy(at_margin)
    below[guard] = MARGINS[guard] * 0.999
    assert _key(s.select_config([below, good], MARGINS)) == (0, 3e-4, 0.5)


@pytest.mark.parametrize("field", ["kl_v", "G0", "G0b", "G1", "G2", "G9"])
def test_a_nan_never_passes_and_a_diverged_flag_never_passes(field):
    """Mutation: a veto written `not (d >= margin)` (NaN would pass), or the `diverged` flag not read. The NaN
    row has otherwise perfect numbers and the lowest KL, so any leak makes it win."""
    s = _select()
    good = _row(4, 1e-3, 2.0, 1.5, g2=0.04)
    poisoned = _row(0, 3e-4, 0.5, 1.0, g2=0.0)
    poisoned[field] = math.nan
    assert _key(s.select_config([poisoned, good], MARGINS)) == (4, 1e-3, 2.0)
    flagged = _row(0, 3e-4, 0.5, 1.0, g2=0.0, diverged=True)
    assert _key(s.select_config([flagged, good], MARGINS)) == (4, 1e-3, 2.0)


def test_no_survivor_is_a_stop_not_a_default():
    """Mutation: a fallback to the lowest-KL or the first row when every configuration is vetoed (the plan:
    'aucun candidat -> STOP'); an empty grid is a stop too."""
    s = _select()
    vetoed = [_row(0, 3e-4, 0.5, 1.0, G0=0.06), _row(1, 3e-4, 0.5, 1.1, G1=0.03), _row(2, 3e-4, 0.5, 1.2, diverged=True)]
    with pytest.raises(s.NoConfigPasses):
        s.select_config(vetoed, MARGINS)
    with pytest.raises(s.NoConfigPasses):
        s.select_config([], MARGINS)
    assert issubclass(s.NoConfigPasses, RuntimeError)


def test_the_selection_is_pure_order_free_and_repeatable_to_the_byte():
    """Mutation: a function that sorts or edits `rows` in place, depends on their order, or keeps state between
    calls (the plan replays the selection and requires an output identical to the byte)."""
    s = _select()
    rows = _table()
    snapshot = copy.deepcopy(rows)
    first = s.select_config(rows, MARGINS)
    assert rows == snapshot
    second = s.select_config(rows, MARGINS)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    shuffled = [rows[i] for i in (4, 2, 5, 0, 3, 1)]
    assert _key(s.select_config(shuffled, MARGINS)) == _key(first) == (2, 3e-4, 0.5)
