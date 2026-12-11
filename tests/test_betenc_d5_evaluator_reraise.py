"""D5 judge (new file, the existing judges are never edited): a RESPONDER decision node BELOW its own raise.

Targeted mutation: "the responder plays a best response under its raise instead of the resolved profile". In the evaluator, the value
of a responder action is computed with the responder's own later decisions taken from the strategy of the dump (the profile). When
no toy had a second decision node of the responder (raise, then re-raise, then the responder decides again), replacing the profile
by a best response for the responder at that node changed nothing. This toy has such a node, and the resolved profile there is NOT
optimal for the responder.

Toy (river, pot 1 BB = 0.5 committed by each player, stack 10 BB, accounting of the evaluator: a gain is counted from the fold,
so a fold is 0 and each player's net result is its gain minus its extra chips):

- OOP holds one hand, HERO = KhQh (pair of kings). IP holds VALUE = AdAc (pair of aces, beats HERO) with weight 0.6 and BLUFF = 6c5c
  (king-high board play, loses to HERO) with weight 0.4. IP bets 1 BB with both. Reaches at the node: R(HERO) = 1, r = (0.6, 0.4),
  no blocked pair, so Z = 1.
- HERO faces the bet and may raise to 3 BB. IP then re-raises to 7 BB with VALUE and folds BLUFF.
- HERO then decides AGAIN, facing the re-raise to 7 (it has 3 in, 4 more to call):
  * FOLD: HERO loses its 3 BB (net -3 against VALUE).
  * CALL: showdown for 7 BB each; HERO loses to VALUE (net -7).
  HERO's resolved profile is NON optimal here: it calls (probability 1 on CALL), whereas the best reply against VALUE alone is the fold.

Hand derivation of `Q(RAISE 300 | HERO)`, in BB per reached decision (net gain from the original decision, a fold at the root = 0):

- BLUFF (reach 0.4) folds to the raise: HERO wins the 1 BB bet of IP and the 1 BB of the pot, i.e. +2 -> contributes `0.4 x 2 = +0.8`.
- VALUE (reach 0.6) re-raises. Profile "HERO always calls": HERO loses 7 -> `0.6 x (-7) = -4.2`.
  `Q = -4.2 + 0.8 = -3.4`.
- Mixed profile "HERO folds half of the time, calls half of the time": against VALUE `0.5 x (-3) + 0.5 x (-7) = -5` ->
  `Q = 0.6 x (-5) + 0.8 = -2.2`.
- A best response of HERO at the second node would fold (-3 against VALUE): `Q = 0.6 x (-3) + 0.8 = -1.0`. This is the value a
  mutated evaluator returns for BOTH profiles, which is what the assertions below tell apart from -3.4 and -2.2.
- Untouched by the second node: `Q(CALL) = 0.4 x 2 - 0.6 x 1 = 0.2` (pot 1, bet 1, share of bluffs 0.4: the call wins the pot plus
  the bet against the bluff, loses the bet against the value) and `Q(FOLD) = 0`.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokerlm.betenc.d5 import evaluator as EV
from pokerlm.distill import solver_io as S

BOARD = ["2c", "7d", "9h", "Ks", "3d"]
HERO, VALUE, BLUFF = S.canon_combo("KhQh"), S.canon_combo("AdAc"), S.canon_combo("6c5c")


def _node(player, actions, rows, children=None):
    combos = list(rows)
    block = S.StrategyBlock(combos, np.array([rows[c] for c in combos], dtype=float))
    return {"node_type": "action_node", "player": player, "actions": actions,
            "strategy": {"actions": actions, "strategy": block}, "childrens": children or {}}


def _reraise_dump(hero_second_node):
    """OOP checks, IP bets 1 BB with both hands, OOP may raise to 3 BB, IP re-raises to 7 BB with VALUE and folds BLUFF, OOP decides
    again with the strategy `hero_second_node` over (FOLD, CALL)."""
    below = _node(S.OOP, ["FOLD", "CALL"], {HERO: hero_second_node})
    ip_vs_raise = _node(S.IP, ["FOLD", "CALL", "RAISE 700"], {VALUE: [0.0, 0.0, 1.0], BLUFF: [1.0, 0.0, 0.0]}, {"RAISE 700": below})
    resp = _node(S.OOP, ["FOLD", "CALL", "RAISE 300"], {HERO: [0.0, 0.0, 1.0]}, {"RAISE 300": ip_vs_raise})
    ip = _node(S.IP, ["CHECK", "BET 100"], {VALUE: [0.0, 1.0], BLUFF: [0.0, 1.0]}, {"BET 100": resp})
    return _node(S.OOP, ["CHECK"], {HERO: [1.0]}, {"CHECK": ip})


def _evaluate(hero_second_node):
    (node,) = EV.evaluate_nodes(_reraise_dump(hero_second_node), board=BOARD, pot_bb=1.0, stack_bb=10.0,
                                range_ip={VALUE: 0.6, BLUFF: 0.4}, range_oop={HERO: 1.0})
    return node


def test_responder_below_its_raise_follows_the_resolved_profile_not_a_best_response():
    """The responder always calls the re-raise (non optimal against the value hand): `Q(raise) = -3.4`, not the -1.0 of a best
    response (fold) at the second node. Mutation: responder in best response under its raise instead of the resolved profile."""
    node = _evaluate([0.0, 1.0])
    assert node.value("RAISE 300") == pytest.approx(-3.4)
    assert node.Q["RAISE 300"][HERO] == pytest.approx(-3.4)


def test_responder_below_its_raise_mixed_profile_is_the_weighted_average():
    """Half fold, half call at the second node: `Q(raise) = 0.6 x (0.5 x (-3) + 0.5 x (-7)) + 0.4 x 2 = -2.2`, strictly between the
    all-call value (-3.4) and the best-response value (-1.0). Mutation: responder in best response under its raise."""
    node = _evaluate([0.5, 0.5])
    assert node.value("RAISE 300") == pytest.approx(-2.2)


def test_the_other_actions_do_not_depend_on_the_node_below_the_raise():
    """`Q(call) = 0.2` and `Q(fold) = 0` whatever the responder does under its raise; the all-fold second node gives the value of a
    best response (`-1.0`), which a profile that happens to be optimal must also return."""
    for profile in ([0.0, 1.0], [0.5, 0.5], [1.0, 0.0]):
        node = _evaluate(profile)
        assert node.value("CALL") == pytest.approx(0.2) and node.value("FOLD") == 0.0
    assert _evaluate([1.0, 0.0]).value("RAISE 300") == pytest.approx(-1.0)
