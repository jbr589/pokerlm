"""Tests of `pokerlm.eval` — we put the **instrument** to the test before believing it.

Three families:

1. **The benchmark** (`pokerlm/equity.py`). The fast evaluator is checked
   against a slow, obvious one (max over the 21 five-card subsets) on
   thousands of randomly drawn hands, plus a handful of adversarial
   cases — precisely those where a vectorised evaluator goes wrong:
   two identical full houses wrongly separated by a dead card, a
   quads kicker stolen by a small pair, three pairs whose kicker is not the
   third pair.

2. **The probe** (`probe_hand_strength` + `spearman`). We feed it
   **fabricated** distributions whose answer is known: perfectly
   correlated with strength -> rho ≈ +1; perfectly anti-correlated -> rho ≈ -1;
   independent -> rho ≈ 0. A probe that cannot tell these three cases apart would
   prove nothing about the model. The anti-correlated case is there on purpose: a
   magnitude criterion alone would confuse +0.8 and -0.8, which are two
   opposite conclusions.

3. **The prompt**. `[BOS]` at the head, never an `[EOS]` at the end, and the
   bench score computed on action types — these two scoring bugs are
   tested by their counter-example.
"""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from pokerlm.bench.bench_easy import BENCHMARK
from pokerlm import equity as eq
from pokerlm import eval as ev
from pokerlm.lang.tokenizer import BOS_ID, EOS_ID
from pokerlm.lang.vocab import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE


# ── 1. The benchmark: the hand evaluator ────────────────────────────────────


def test_fast_evaluator_agrees_with_the_reference():
    """4,000 random 7-card hands, 50,000 pairwise comparisons:
    the fast one and the slow one must give **the same order**, ties
    included."""
    rng = np.random.default_rng(7)
    hands = np.array([rng.permutation(52)[:7] for _ in range(4000)])
    fast = [int(v) for v in eq.eval7(hands)]
    slow = [eq.eval7_reference([int(c) for c in h]) for h in hands]

    fast_categories = [f // 13**5 for f in fast]
    assert fast_categories == [s[0] for s in slow]

    def sign(a, b):
        return (a > b) - (a < b)

    pyrng = random.Random(0)
    for _ in range(50_000):
        i, j = pyrng.randrange(len(fast)), pyrng.randrange(len(fast))
        assert sign(fast[i], fast[j]) == sign(slow[i], slow[j])


@pytest.mark.parametrize(
    "hand_a, hand_b, expected",
    [
        # Two identical 9-8 full houses: the 7th card does not count -> tie.
        ("9h 9d 9s 8h 8d Kc 2c", "9c 9h 9d 8s 8c Ac 3c", 0),
        # Three pairs: the kicker is the Ace, not the third pair.
        ("5h 5d 4h 4d 3h 3d Ac", "5s 5c 4s 4c 3s 3c Kd", 1),
        # Quads + small pair: the kicker is the Ace, not the 2.
        ("3h 3d 3s 3c 2h 2d Ac", "3h 3d 3s 3c 2h 2d Kc", 1),
        # A straight flush beats quads.
        ("9h 8h 7h 6h 5h 2c 2d", "Ah Ad As Ac Kh Kd 2s", 1),
        # The wheel (A-2-3-4-5) is indeed a straight.
        ("Ah 2d 3c 4s 5h 9d Ks", "Ah Ad 2c 3s 9h Td Ks", 1),
        # Flush: the tiebreak goes down to the 5th rank.
        ("Ah Kh Qh Jh 9h 2c 3d", "Ah Kh Qh Jh 8h 2c 3d", 1),
        # Nines full of eights against eights full of nines: the trips decide.
        ("9h 9d 9s 8h 8d 2c 3d", "8h 8d 8s 9h 9d 2c 3d", 1),
    ],
)
def test_evaluator_adversarial_cases(hand_a, hand_b, expected):
    a = [eq.card_index(c) for c in hand_a.split()]
    b = [eq.card_index(c) for c in hand_b.split()]
    fa, fb = (int(v) for v in eq.eval7(np.array([a, b])))
    ra, rb = eq.eval7_reference(a), eq.eval7_reference(b)
    assert (fa > fb) - (fa < fb) == expected
    assert (ra > rb) - (ra < rb) == expected


def test_169_hands_and_their_combinations():
    hands = eq.canonical_hands()
    assert len(hands) == 169
    assert len(set(hands)) == 169
    assert sum(1 for h in hands if len(h) == 2) == 13
    assert sum(1 for h in hands if h.endswith("s")) == 78
    assert sum(1 for h in hands if h.endswith("o")) == 78
    # 13*6 + 78*4 + 78*12 = 1326 = C(52,2): the partition is complete.
    assert sum(len(eq.hand_combos(h)) for h in hands) == 1326
    for hand in hands:
        for a, b in eq.hand_combos(hand):
            assert eq.canonical_hand_of(eq.card_name(a), eq.card_name(b)) == hand


def test_equities_match_the_known_values():
    """Preflop equity against a random hand is a quantity published
    for twenty years: if the benchmark is right, it must land on it."""
    equities = eq.hand_equities(n_samples=20_000, seed=11)
    known = {"AA": 85.3, "KK": 82.4, "QQ": 79.9, "TT": 75.1, "22": 50.3, "AKs": 67.0}
    for hand, value in known.items():
        assert abs(equities[hand] * 100 - value) < 1.2, (hand, equities[hand])
    # Structural order: pairs decrease, suited beats offsuit.
    pairs = ["AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22"]
    values = [equities[p] for p in pairs]
    assert values == sorted(values, reverse=True)
    assert equities["AKs"] > equities["AKo"]
    assert min(equities, key=equities.get) == "32o"


# ── 1bis. The postflop benchmark: equity with a partially fixed board ───────
# `equity_vs_board` is the tool that validates the postflop experimental designs.
# Before asking it which cell of a 2×2 design is the strong cell, we
# put it to the test on values that can be **checked by hand**: two equities
# exact by construction (1.0 and 0.5), then an exhaustive enumeration.


def _cards(text):
    return tuple(eq.card_index(c) for c in text.split())


def test_equity_vs_board_royal_straight_flush_on_the_flop_is_exactly_1():
    """`As Ks` on `Qs Js Ts`: the royal straight flush is **already made** on
    the flop, and nothing can equal it — the two spade cards that
    make it up are in the hero's hand. Equity exactly 1.0, whatever the
    two board cards drawn and the villain's hand. A function that
    drew the **whole** board instead of completing the one it is given
    would not return 1.0: this is the counter-example to the bug we fear."""
    rng = np.random.default_rng(3)
    value = eq.equity_vs_board(_cards("As Ks"), _cards("Qs Js Ts"), 5_000, rng)
    assert value == 1.0


def test_equity_vs_board_quads_on_a_complete_board_is_exactly_1():
    """**Complete** board (all 5 cards): `As Ah` on `Ad Ac 7d 2h 9s` gives
    quad aces whose four copies are exhausted — no villain hand
    can do better or equal it."""
    rng = np.random.default_rng(4)
    value = eq.equity_vs_board(_cards("As Ah"), _cards("Ad Ac 7d 2h 9s"), 3_000, rng)
    assert value == 1.0


def test_equity_vs_board_when_the_board_plays_is_exactly_one_half():
    """`2c 3d` on `As Ks Qs Js Ts`: the royal straight flush is **on the board**,
    so both players play exactly the same hand. Every deal is a
    split: equity exactly 0.5."""
    rng = np.random.default_rng(5)
    value = eq.equity_vs_board(_cards("2c 3d"), _cards("As Ks Qs Js Ts"), 3_000, rng)
    assert value == 0.5


def test_equity_vs_board_agrees_with_an_exhaustive_enumeration():
    """Complete board: the exact equity can be enumerated — C(45,2) = 990 possible
    opposing hands. We compute it with the **reference** evaluator
    (slow, obvious), hence by a path independent of the one `equity_vs_board`
    takes. The Monte Carlo must land on it."""
    hero = _cards("Ah Kd")
    board = _cards("2c 7d 9h Ts Js")
    known = set(hero) | set(board)
    hero7 = eq.eval7_reference(list(hero) + list(board))
    wins = ties = total = 0
    remaining = [c for c in range(52) if c not in known]
    for a, b in itertools.combinations(remaining, 2):
        villain7 = eq.eval7_reference([a, b] + list(board))
        total += 1
        if hero7 > villain7:
            wins += 1
        elif hero7 == villain7:
            ties += 1
    exact = (wins + 0.5 * ties) / total
    assert total == 990
    rng = np.random.default_rng(6)
    approx = eq.equity_vs_board(hero, board, 60_000, rng)
    assert approx == pytest.approx(exact, abs=0.005)


def test_equity_vs_board_generalises_equity_vs_random():
    """`board=()` is exactly the case already covered by `equity_vs_random`:
    the two must give the same quantity, up to fluctuations."""
    hero = _cards("Ah Ad")
    a = eq.equity_vs_board(hero, (), 40_000, np.random.default_rng(7))
    b = eq.equity_vs_random(hero, 40_000, np.random.default_rng(8))
    assert a == pytest.approx(b, abs=0.006)


def test_equity_vs_board_rejects_a_duplicate_card():
    with pytest.raises(ValueError):
        eq.equity_vs_board(_cards("As Ks"), _cards("As Js Ts"), 10, np.random.default_rng(0))


# ── 1ter. The straight structure, computed from the rules ───────────────────


@pytest.mark.parametrize(
    "hero, board, made, outs",
    [
        # Open-ended draw: 9-8 on 7-6, a 5 or a T is missing.
        (("9", "8"), ("7", "6", "2"), False, ("5", "T")),
        # Straight made, and it does use the hero's cards.
        (("9", "8"), ("7", "6", "5"), True, ()),
        # Gutshot from the top: A-K-Q-J can only be completed by a T.
        (("A", "K"), ("Q", "J", "2"), False, ("T",)),
        # The wheel counts: 5-4-3-2 is completed by a 6 **or** by the Ace.
        (("5", "4"), ("3", "2", "K"), False, ("6", "A")),
        # Straight made from the top.
        (("K", "Q"), ("J", "T", "9"), True, ()),
        # Nothing at all: two cards with no usable neighbourhood.
        (("K", "2"), ("8", "5", "3"), False, ()),
    ],
)
def test_straight_structure_cases_verifiable_by_hand(hero, board, made, outs):
    assert eq.straight_structure(hero, board) == (made, outs)


def test_straight_structure_ignores_a_straight_that_is_entirely_on_the_board():
    """A straight that the hero does not play says **nothing** about their hand: the
    board 9-T-J-Q-K carries one, but `2 3` takes no part in it. Without this
    rule, an experimental design could declare "straight made" a
    cell where the hero has strictly nothing.

    The second case shows that the rule is indeed "uses a card of the hero"
    and not "the hero has nothing": with `2 7`, the 7 **can** enter a
    7-8-9-T-J, so a legitimate out is reported — but the straight already on the
    board still does not count as made."""
    assert eq.has_straight(("9", "T", "J", "Q", "K")) is True
    assert eq.straight_structure(("2", "3"), ("9", "T", "J", "Q", "K")) == (False, ())
    assert eq.straight_structure(("2", "7"), ("9", "T", "J", "Q", "K")) == (False, ("8",))


# ── 2. The statistic ────────────────────────────────────────────────────────


def test_student_p_value_against_two_exact_anchors():
    """Two degrees of freedom where the two-sided p-value has a closed form, hence
    no memorised table: dof=1 (Cauchy) and dof=2."""
    for t in (0.3, 1.0, 2.5, 7.0):
        cauchy = 1.0 - (2.0 / math.pi) * math.atan(abs(t))
        assert ev.student_t_two_sided_p(t, 1) == pytest.approx(cauchy, abs=1e-9)
        dof2 = 1.0 - abs(t) / math.sqrt(t * t + 2.0)
        assert ev.student_t_two_sided_p(t, 2) == pytest.approx(dof2, abs=1e-9)
    # Normal limit: t = 1.959964 gives p = 0.05.
    assert ev.student_t_two_sided_p(1.959964, 10**7) == pytest.approx(0.05, abs=1e-4)


def test_spearman_monotone_anti_monotone_and_ties():
    x = list(range(50))
    rho, p, n = ev.spearman(x, [v**3 for v in x])   # monotone increasing
    assert rho == pytest.approx(1.0) and p < 1e-12 and n == 50
    rho, p, _ = ev.spearman(x, [-(v**3) for v in x])  # monotone decreasing
    assert rho == pytest.approx(-1.0) and p < 1e-12
    # Ties: mean ranks, like scipy.
    rho, _, _ = ev.spearman([1, 2, 2, 3], [1, 2, 2, 3])
    assert rho == pytest.approx(1.0)
    # Independence: small rho, large p.
    rng = random.Random(3)
    rho, p, _ = ev.spearman(x, [rng.random() for _ in x])
    assert abs(rho) < 0.3 and p > 0.05


# ── 3. The probe, tested on witness cases ───────────────────────────────────


def _make_prob_fn(strength_by_hand, noise=0.0, seed=0):
    """Builds a dummy `prob_fn`: for each prompt, puts the mass
    `strength_by_hand[hand]` on an aggressive token (`r_3x`) and the rest on
    `f`. It goes through **exactly** the same path as the real model —
    building the prompts, aggregating by hand — so that the test covers the
    whole probe, not just the statistic."""
    rng = random.Random(seed)
    aggressive = TOKEN_TO_ID["r_3x"]
    fold = TOKEN_TO_ID["f"]

    def prob_fn(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        for i, prompt in enumerate(prompts):
            cards = prompt.split()[6:8]
            hand = eq.canonical_hand_of(*cards)
            p = strength_by_hand[hand] + (rng.uniform(-noise, noise) if noise else 0.0)
            p = min(1.0, max(0.0, p))
            out[i, aggressive] = p
            out[i, fold] = 1.0 - p
        return out

    return prob_fn


@pytest.fixture(scope="module")
def equities():
    return eq.hand_equities(n_samples=6_000, seed=1)


@pytest.fixture(scope="module")
def reference_strength(equities):
    """Fabricated strength ordered strictly like the equity, but **without
    ties**: two hands with identical Monte Carlo equity would give float
    means an ulp apart, and rho would no longer be exactly
    1 for a reason that has nothing to do with the probe."""
    ranked = sorted(eq.canonical_hands(), key=lambda h: equities[h])
    return {hand: (rank + 1) / 169.0 for rank, hand in enumerate(ranked)}


def test_witness_the_probe_sees_a_perfect_correlation(equities, reference_strength):
    probe = ev.probe_hand_strength(_make_prob_fn(reference_strength))
    hands = eq.canonical_hands()
    rho, p, n = ev.spearman(
        [reference_strength[h] for h in hands],
        [probe[h]["p_aggressive"] for h in hands],
    )
    assert n == 169
    assert rho == pytest.approx(1.0, abs=1e-9)
    assert p < 1e-12
    # Against the equity itself, rho stays above 0.999 without being
    # exactly 1: the Monte Carlo produces a few equity ties, and a
    # tie on the x axis mechanically bounds |rho| below 1. It is a
    # property of the reference, not a defect of the probe.
    rho_eq, _, _ = ev.spearman(
        [equities[h] for h in hands], [probe[h]["p_aggressive"] for h in hands]
    )
    assert rho_eq > 0.999


def test_witness_an_inverted_sign_is_seen(equities, reference_strength):
    """The counter-witness that matters: a probe that returned the same magnitude
    for an inverted behaviour would be unusable."""
    inverted = {h: 1.0 - v for h, v in reference_strength.items()}
    probe = ev.probe_hand_strength(_make_prob_fn(inverted))
    hands = eq.canonical_hands()
    rho, p, n = ev.spearman(
        [reference_strength[h] for h in hands],
        [probe[h]["p_aggressive"] for h in hands],
    )
    assert n == 169
    assert rho == pytest.approx(-1.0, abs=1e-9)
    assert p < 1e-12
    rho_eq, _, _ = ev.spearman(
        [equities[h] for h in hands], [probe[h]["p_aggressive"] for h in hands]
    )
    assert rho_eq < -0.999


def test_witness_no_link_does_not_produce_a_correlation():
    rng = random.Random(42)
    random_strength = {h: rng.random() for h in eq.canonical_hands()}
    probe = ev.probe_hand_strength(_make_prob_fn(random_strength))
    equities = eq.hand_equities(n_samples=6_000, seed=1)
    rho, p, n = ev.spearman(
        [equities[h] for h in eq.canonical_hands()],
        [probe[h]["p_aggressive"] for h in eq.canonical_hands()],
    )
    assert n == 169
    assert abs(rho) < 0.2
    assert p > 0.01


def test_the_probe_averages_over_all_the_realisations():
    pair_prompts = ev.probe_prompts("AA")
    suited_prompts = ev.probe_prompts("AKs")
    offsuit_prompts = ev.probe_prompts("AKo")
    assert (len(pair_prompts), len(suited_prompts), len(offsuit_prompts)) == (12, 8, 24)
    # Both writing orders are present: the corpus does not write
    # the cards sorted, an ordering artefact must not pass for a hand.
    assert any(p.endswith("As Ks [PREFLOP]") for p in suited_prompts)
    assert any(p.endswith("Ks As [PREFLOP]") for p in suited_prompts)
    assert any(p.endswith("Ah Ks [PREFLOP]") for p in offsuit_prompts)
    assert any(p.endswith("Ks Ah [PREFLOP]") for p in offsuit_prompts)
    for prompt in pair_prompts + suited_prompts + offsuit_prompts:
        assert prompt.startswith(ev.PROBE_PREFIX)
        assert prompt.endswith(ev.PROBE_SUFFIX)


# ── 4. The prompt: [BOS] yes, [EOS] no ──────────────────────────────────────


def test_the_prompt_starts_with_bos_and_does_not_end_with_eos():
    ids = ev.encode_prompt("[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Ad [PREFLOP]")
    assert ids[0] == BOS_ID == 1
    assert EOS_ID not in ids
    assert ID_TO_TOKEN[ids[-1]] == "[PREFLOP]"
    # All the bench and probe prompts, without exception.
    for item in BENCHMARK:
        for key in ("prompt", "prompt_corpus"):
            if key in item:
                assert ev.encode_prompt(item[key])[0] == BOS_ID
    for hand in ("AA", "72o", "JTs"):
        for prompt in ev.probe_prompts(hand):
            assert ev.encode_prompt(prompt)[0] == BOS_ID


# ── 5. The bench: the two scoring bugs, by their counter-example ────────────


def test_the_bench_is_complete_and_the_fold_baseline_is_16_out_of_52():
    assert len(BENCHMARK) == 52
    assert len({item["id"] for item in BENCHMARK}) == 52
    assert sum(1 for item in BENCHMARK if item["expected_type"] == "f") == ev.FOLD_BASELINE == 16
    for item in BENCHMARK:
        assert item["expected"] in TOKEN_TO_ID, item
        assert ev.action_type(item["expected"]) == item["expected_type"]


def test_bug_1_a_correct_raise_is_counted_right():
    """`predicted[0] in 'fxcb'` forgot `r`: the 15 expected raises of the
    bench were counted wrong even when the model answered correctly."""
    assert ev.action_type("r_2.5x") == "r"
    assert ev.action_type("b_0.5p") == "b"
    assert ev.action_type("a") == "a"
    assert ev.action_type("[FLOP]") == "?"
    assert ev.action_type("Ah") == "?"

    raises = [item for item in BENCHMARK if item["expected_type"] == "r"]
    assert len(raises) == 15

    def prob_fn_that_answers_correctly(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        for i, prompt in enumerate(prompts):
            expected = next(it["expected"] for it in raises if it["prompt"] == prompt)
            out[i, TOKEN_TO_ID[expected]] = 1.0
        return out

    report = ev.run_bench(prob_fn_that_answers_correctly, raises)
    assert report["type_correct"] == 15
    assert report["exact_correct"] == 15


def test_bug_2_the_error_list_contains_only_real_errors():
    """Comparing `expected[0]` (one character) with `predicted` (the whole string)
    is the bug: a correct answer such as `r_2.5x` appeared in
    the error list, because `'r' != 'r_2.5x'`."""
    situations = [item for item in BENCHMARK if item["expected_type"] in ("r", "b")]

    def prob_fn_that_answers_correctly(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        for i, prompt in enumerate(prompts):
            expected = next(it["expected"] for it in situations if it["prompt"] == prompt)
            out[i, TOKEN_TO_ID[expected]] = 1.0
        return out

    report = ev.run_bench(prob_fn_that_answers_correctly, situations)
    errors = [r for r in report["results"] if not r["type_ok"]]
    assert errors == []
    lines = ev.format_bench(report, "witness")
    assert not any("Action-type errors" in line for line in lines)
    # And the counter-witness: a real error is indeed reported.
    fold_everywhere = lambda prompts: np.repeat(  # noqa: E731
        np.eye(VOCAB_SIZE)[TOKEN_TO_ID["f"]][None, :], len(prompts), axis=0
    )
    report = ev.run_bench(fold_everywhere, situations)
    assert report["type_correct"] == 0
    assert any("Action-type errors" in line for line in ev.format_bench(report, "witness"))


def test_the_ascii_scatter_is_deterministic_and_has_no_trailing_blank():
    lines = ev.ascii_scatter([0.1, 0.5, 0.9], [0.2, 0.6, 0.8], "x", "y")
    assert lines == ev.ascii_scatter([0.1, 0.5, 0.9], [0.2, 0.6, 0.8], "x", "y")
    for line in lines:
        assert line == line.rstrip()
