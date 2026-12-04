"""Tests of the postflop probe (`pokerlm/postflop.py`) — half of the deliverable.

Same discipline as `tests/test_eval.py`: each instrument is put to the test on
**fabricated** witness cases, whose answer is known in advance, before it is
made to say anything about the real model.

Four dummy `prob_fn`s go through **exactly** the same path as the model
(prompt construction by `board_prompts`, aggregation by
`interaction_2x2` / `suit_grid`):

1. aggressive iff a hero **rank** is on the board (pairing) — must
   produce a RANK interaction ≈ the planted value, and FLUSH ≈ 0: the
   FLUSH design holds the ranks constant without ever making them coincide
   (`SUIT_HERO_RANKS` / `SUIT_BOARD_RANKS` have no rank in common), so nothing
   in the prompts it generates can trigger this condition;
2. aggressive iff the **hero's suited colour** is on the board — the opposite:
   FLUSH interaction ≈ the planted value, RANK ≈ 0 (the RANK design fixes the
   ranks and averages over all the suits with no correlation with the
   diagonal/off-diagonal side);
3. constant, indifferent to everything — both ≈ 0;
4. the **inverted-sign** counter-witness (aggressive iff the hero does **not**
   pair) — the RANK interaction must come out **negative**: a sign
   inversion must be visible, not merely "small".

The first and second cases are the essential ones: a probe that returned 0
everywhere would pass a test that only checks "it is small".
"""

from __future__ import annotations

import numpy as np
import pytest

from pokerlm import postflop as pf
from pokerlm.lang.tokenizer import BOS_ID, UNK_ID, get_default_tokenizer
from pokerlm.lang.vocab import TOKEN_TO_ID, VOCAB_SIZE

REPO_ROOT = pf.REPO_ROOT
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "postflop_orientation_sample.jsonl"

# Demonstration cells, shared by several tests: a RANK design (A9 /
# A42 against K9 / K42, rainbow) and a FLUSH design (K9 / 742, monotone).
_RANK_ARGS = (("A", "9"), ("A", "4", "2"), ("K", "9"), ("K", "4", "2"))


def _rank_interaction(prob_fn, context=pf.LIMP_CONTEXT, max_prompts=300):
    res = pf.interaction_2x2(
        prob_fn, *_RANK_ARGS, pf.keep_rainbow_board, context, max_prompts=max_prompts
    )
    return res


def _flush_interaction(prob_fn, context=pf.LIMP_CONTEXT, monotone=True, max_prompts=300):
    return pf.suit_grid(prob_fn, context, monotone, max_prompts=max_prompts)


# ── The fabricated prob_fns ─────────────────────────────────────────────────


def _parse_prompt(prompt: str):
    """Ranks/suits of the hero and the board, read directly from the prompt —
    `POSTFLOP_PREFIX` has exactly 6 words (`[NLH] [CASH] [200BB] [HU]
    [HERO] BB`), so the hero's two cards are always at positions 6 and
    7, whatever the length of the preflop context; the last 3
    board cards are always the last 3 words."""
    toks = prompt.split()
    hero_ranks = (toks[6][0], toks[7][0])
    hero_suits = (toks[6][1], toks[7][1])
    board_ranks = tuple(t[0] for t in toks[-3:])
    board_suits = tuple(t[1] for t in toks[-3:])
    return hero_ranks, board_ranks, hero_suits, board_suits


def _prob_fn_from_condition(condition, value=0.4, baseline=0.1, agg_token="r_3x"):
    """Builds a dummy `prob_fn`: puts `baseline + value` on an aggressive
    token when `condition(hero_ranks, board_ranks, hero_suits,
    board_suits)` is true, `baseline` otherwise, and the complement on `f`. It
    goes through the same prompt-construction path as the real model."""
    agg_id = TOKEN_TO_ID[agg_token]
    fold_id = TOKEN_TO_ID["f"]

    def prob_fn(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        for i, prompt in enumerate(prompts):
            hero_ranks, board_ranks, hero_suits, board_suits = _parse_prompt(prompt)
            p = baseline + value if condition(hero_ranks, board_ranks, hero_suits, board_suits) else baseline
            out[i, agg_id] = p
            out[i, fold_id] = 1.0 - p
        return out

    return prob_fn


def _rank_pairing(hero_ranks, board_ranks, hero_suits, board_suits) -> bool:
    """A hero rank is on the board — the pairing measured by the RANK design."""
    return bool(set(hero_ranks) & set(board_ranks))


def _color_pairing(hero_ranks, board_ranks, hero_suits, board_suits) -> bool:
    """The hero is suited (their two cards share a suit) **and**
    that suit is present on the board — the pairing measured by the
    FLUSH design."""
    return hero_suits[0] == hero_suits[1] and hero_suits[0] in board_suits


def _rank_pairing_inverse(hero_ranks, board_ranks, hero_suits, board_suits) -> bool:
    return not _rank_pairing(hero_ranks, board_ranks, hero_suits, board_suits)


def _constant_prob_fn(baseline=0.15, agg_token="r_3x"):
    agg_id = TOKEN_TO_ID[agg_token]
    fold_id = TOKEN_TO_ID["f"]

    def prob_fn(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        out[:, agg_id] = baseline
        out[:, fold_id] = 1.0 - baseline
        return out

    return prob_fn


VALUE = 0.4


def test_witness_rank_pairing_gives_the_planted_rank_interaction():
    """The condition depends only on the ranks, fixed within a cell:
    the RANK interaction must land **exactly** on the planted value
    (no sampling noise possible), and the FLUSH interaction must be
    zero — the K9/742 ranks of the FLUSH design have, by construction,
    no rank in common, so the condition never fires."""
    prob_fn = _prob_fn_from_condition(_rank_pairing, value=VALUE)
    rank = _rank_interaction(prob_fn)
    flush = _flush_interaction(prob_fn)
    assert rank["interaction"] == pytest.approx(VALUE, abs=1e-9)
    assert flush["interaction"] == pytest.approx(0.0, abs=1e-9)


def test_witness_flush_pairing_gives_the_planted_flush_interaction():
    """The opposite condition: the hero's suited colour is present on the board.
    On a **monotone** board, the diagonal (S1 == S2) always has this
    colour present and the off-diagonal never does — FLUSH interaction
    exactly planted. The RANK interaction, for its part, must stay close to 0:
    no correlation between the colour and the diagonal/off-diagonal side
    of the RANK design."""
    prob_fn = _prob_fn_from_condition(_color_pairing, value=VALUE)
    rank = _rank_interaction(prob_fn)
    flush = _flush_interaction(prob_fn, monotone=True)
    assert flush["interaction"] == pytest.approx(VALUE, abs=1e-9)
    assert abs(rank["interaction"]) < 0.02


def test_witness_constant_produces_no_interaction():
    prob_fn = _constant_prob_fn()
    rank = _rank_interaction(prob_fn)
    flush = _flush_interaction(prob_fn)
    assert rank["interaction"] == pytest.approx(0.0, abs=1e-9)
    assert flush["interaction"] == pytest.approx(0.0, abs=1e-9)


def test_witness_an_inverted_sign_is_seen():
    """The counter-witness that matters: a probe that returned the same magnitude
    for an inverted behaviour (aggressive iff the hero **does not pair**)
    would be unusable — the interaction must come out negative, not merely
    small."""
    prob_fn = _prob_fn_from_condition(_rank_pairing_inverse, value=VALUE)
    rank = _rank_interaction(prob_fn)
    assert rank["interaction"] == pytest.approx(-VALUE, abs=1e-9)


# ── `board_prompts`: determinism, shape, encoding ───────────────────────────


def test_board_prompts_is_deterministic():
    a = pf.board_prompts(("K", "9"), ("7", "4", "2"), pf.keep_rainbow_board, pf.LIMP_CONTEXT)
    b = pf.board_prompts(("K", "9"), ("7", "4", "2"), pf.keep_rainbow_board, pf.LIMP_CONTEXT)
    assert a == b
    assert len(a) > 0


def test_board_prompts_respects_the_cap_and_stays_deterministic_under_the_cap():
    full = pf.board_prompts(
        ("K", "9"), ("7", "4", "2"), pf.keep_rainbow_board, pf.LIMP_CONTEXT, max_prompts=0
    )
    capped = pf.board_prompts(
        ("K", "9"), ("7", "4", "2"), pf.keep_rainbow_board, pf.LIMP_CONTEXT, max_prompts=50
    )
    replayed = pf.board_prompts(
        ("K", "9"), ("7", "4", "2"), pf.keep_rainbow_board, pf.LIMP_CONTEXT, max_prompts=50
    )
    assert len(full) > 50
    assert len(capped) == 50
    assert capped == replayed
    # Subsample of a sorted list, without duplicates.
    assert capped == sorted(set(capped))
    assert set(capped) <= set(full)


def test_board_prompts_two_hero_orders_and_six_board_orders():
    """The corpus writes the cards in dealing order, not sorted:
    both hero orders and all six board orders must appear,
    otherwise the mean would measure a writing artefact."""
    prompts = pf.board_prompts(
        ("K", "9"), ("7", "4", "2"), pf.keep_rainbow_board, pf.LIMP_CONTEXT, max_prompts=0
    )
    assert any(p.endswith("9c Kc [PREFLOP] c c [FLOP] 2c 4d 7h") for p in prompts)
    assert any(p.endswith("Kc 9c [PREFLOP] c c [FLOP] 2c 4d 7h") for p in prompts)
    board_orders = {tuple(p.split()[-3:]) for p in prompts}
    ranks_seen = {tuple(c[0] for c in order) for order in board_orders}
    assert {("7", "4", "2"), ("4", "7", "2"), ("7", "2", "4"), ("2", "7", "4"), ("4", "2", "7"), ("2", "4", "7")} <= ranks_seen


def test_every_produced_prompt_has_bos_first_and_zero_unk():
    tokenizer = get_default_tokenizer()
    prompts = pf.board_prompts(
        ("K", "9"), ("K", "4", "2"), pf.keep_rainbow_board, pf.RAISE_CONTEXT, max_prompts=40
    )
    assert prompts
    for prompt in prompts:
        ids = pf.encode_prompt(prompt)
        assert ids[0] == BOS_ID
        assert UNK_ID not in ids
        assert tokenizer.encode(prompt).tokens.count("[UNK]") == 0


# ── The orientation guard, on the committed fixture ─────────────────────────


def test_check_bb_acts_first_on_the_fixture():
    """Committed fixture (pattern already in place, see `tests/fixtures/`): a
    test that depended on `data/val.jsonl` (gitignored) would go silent
    the day the corpus is absent. 3 winning BB hands (100%),
    3 losing SB hands (0%); 3 non-qualifying control hands (no
    bet-fold pattern on the flop, or no flop at all) correctly discarded."""
    (bb_won, bb_total), (sb_won, sb_total) = pf.check_bb_acts_first(FIXTURE)
    assert (bb_won, bb_total) == (3, 3)
    assert (sb_won, sb_total) == (0, 3)


def test_check_bb_acts_first_detects_a_fabricated_result():
    """Counter-example: if we fabricate a result where the SB would win the hand
    "someone bets, the other folds", the SB counter must reflect it — the
    function must not silently ignore a malformed line."""
    import tempfile
    from pathlib import Path

    original = FIXTURE.read_text(encoding="utf-8")
    inverted = original.replace(
        '"[NLH] [CASH] [200BB] [HU] [HERO] SB Qc 7d [PREFLOP] c c [FLOP] 5c 9c Kd b 3 x f [SHOWDOWN] [LOSE]"',
        '"[NLH] [CASH] [200BB] [HU] [HERO] SB Qc 7d [PREFLOP] c c [FLOP] 5c 9c Kd b 3 x f [SHOWDOWN] [WIN]"',
    )
    assert inverted != original, "the replacement found nothing — the fixture has changed"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inverted.jsonl"
        path.write_text(inverted, encoding="utf-8")
        (bb_won, bb_total), (sb_won, sb_total) = pf.check_bb_acts_first(path)
    assert (sb_won, sb_total) == (1, 3)


# ── Formatting: no crash, minimal consistent content ────────────────────────


def test_format_rank_interactions_and_suit_grid_do_not_crash():
    prob_fn = _prob_fn_from_condition(_rank_pairing, value=VALUE)
    results = pf.rank_interactions(prob_fn, pf.LIMP_CONTEXT, ranks=("A", "K", "Q"), max_prompts=100)
    assert len(results) == 3  # C(3,2)
    lines = pf.format_rank_interactions(results, "test")
    assert any("Summary" in l for l in lines)

    grid = pf.suit_grid(prob_fn, pf.LIMP_CONTEXT, True, max_prompts=100)
    lines = pf.format_suit_grid(grid, "test")
    assert any("interaction" in l for l in lines)


# ── The STRAIGHT designs: the experimental design is validated, not believed ─
#
# These tests are the safeguard against the most costly defect of this probe: a
# cell where the hero would pair a board rank would pass the pairing effect
# (+0.0845) off as a straight effect. Nobody would see it in an output
# figure — only a mechanical check sees it.


@pytest.mark.parametrize("name", sorted(pf.STRAIGHT_PLAN_SETS))
def test_all_the_straight_designs_are_mechanically_valid(name):
    plans, diagonal = pf.STRAIGHT_PLAN_SETS[name]
    assert len(plans) == 10
    for plan in plans:
        check = pf.validate_straight_plan(plan, diagonal)
        assert check["ok"], (name, plan, check["problems"])


def test_a_design_contaminated_by_a_rank_pairing_is_detected():
    """The counter-example that proves the validator bites: we replace the hero's
    "dangler" by a rank **present on the board**. The straight structure
    is intact, the equity would even be stronger — and yet the design
    is ruined, because the diagonal now carries a pair. A validator
    that only saw the straight would let exactly that design through."""
    hero_a, board_a, hero_b, board_b = pf.STRAIGHT_DRAW_PLANS[0]
    assert pf.validate_straight_plan((hero_a, board_a, hero_b, board_b))["ok"]
    contaminated = ((board_a[0], hero_a[1]), board_a, hero_b, board_b)
    check = pf.validate_straight_plan(contaminated)
    assert not check["ok"]
    assert any("rank shared" in p for p in check["problems"])


def test_a_design_with_unbalanced_dominance_is_detected():
    """The other contamination, far less visible: "my cards are
    above the board" is a **relation**, so it does not cancel
    in the 2×2. The design below has an irreproachable straight structure —
    diagonal with an open-ended draw, dead off-diagonal — but its dominances
    do not match: it would measure *overcards* while believing it measured
    straights."""
    plan = (("2", "3"), ("4", "5", "7"), ("2", "9"), ("7", "8", "T"))
    check = pf.validate_straight_plan(plan, "draw")
    # The straight structure is perfect: that is precisely the trap.
    assert len(check["diag1"]["outs"]) == 2 and not check["diag1"]["made"]
    assert len(check["diag2"]["outs"]) == 2 and not check["diag2"]["made"]
    assert check["off1"]["outs"] == () and not check["off1"]["made"]
    assert check["off2"]["outs"] == () and not check["off2"]["made"]
    assert not check["dominance_balanced"]
    assert not check["ok"]
    assert any("dominance" in p for p in check["problems"])


def test_the_turn_card_of_the_rank_design_is_inert():
    """`RANK_TURN_CARD` must add **no** straight structure in the
    25 cells of the RANK design on the turn — otherwise the design would measure a mix
    of pairing and straight, and the flop/turn comparison would mean
    nothing."""
    from pokerlm.equity import straight_structure

    for x in pf.RANK_RANKS:
        for y in pf.RANK_RANKS:
            hero = (x, pf.RANK_HERO_KICKER)
            board = (y,) + pf.RANK_BOARD_KICKERS + (pf.RANK_TURN_CARD,)
            assert straight_structure(hero, board) == (False, ()), (x, y)
            assert pf.RANK_TURN_CARD not in board[:-1]


# ── The STRAIGHT witness cases: does the instrument bite on straights? ───────


def _straight_sensitive(hero_ranks, board_ranks, hero_suits, board_suits) -> bool:
    """Aggressive iff the hero has a straight structure — straight made **or**
    the slightest out. Indifferent to everything else."""
    from pokerlm.equity import straight_structure

    made, outs = straight_structure(hero_ranks, board_ranks)
    return bool(made or outs)


def _parse_prompt_any_street(prompt: str):
    """Like `_parse_prompt`, but also reads **turn** prompts, where the
    board has 4 cards spread on either side of the action line."""
    toks = prompt.split()
    hero_ranks = (toks[6][0], toks[7][0])
    hero_suits = (toks[6][1], toks[7][1])
    flop_at = toks.index("[FLOP]")
    board = toks[flop_at + 1 : flop_at + 4]
    if "[TURN]" in toks:
        board = board + [toks[toks.index("[TURN]") + 1]]
    return (
        hero_ranks,
        tuple(c[0] for c in board),
        hero_suits,
        tuple(c[1] for c in board),
    )


def _prob_fn_any_street(condition, value=0.4, baseline=0.1, agg_token="r_3x"):
    agg_id = TOKEN_TO_ID[agg_token]
    fold_id = TOKEN_TO_ID["f"]

    def prob_fn(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        for i, prompt in enumerate(prompts):
            p = baseline + value if condition(*_parse_prompt_any_street(prompt)) else baseline
            out[i, agg_id] = p
            out[i, fold_id] = 1.0 - p
        return out

    return prob_fn


@pytest.mark.parametrize("name", sorted(pf.STRAIGHT_PLAN_SETS))
def test_witness_sensitive_to_straights_returns_the_planted_interaction(name):
    """The witness case that matters: a distribution that reacts **only to
    straights** must output exactly the planted value on the STRAIGHT designs.
    By construction the diagonal has a straight structure in 100% of its
    prompts and the off-diagonal in 0% — the interaction is therefore exactly
    `VALUE`, with no sampling noise possible."""
    plans, _ = pf.STRAIGHT_PLAN_SETS[name]
    prob_fn = _prob_fn_any_street(_straight_sensitive, value=VALUE)
    results = pf.straight_interactions(prob_fn, plans, pf.LIMP_CONTEXT, max_prompts=120)
    for res in results:
        assert res["interaction"] == pytest.approx(VALUE, abs=1e-9), res["label"]


def test_witness_sensitive_to_straights_does_not_move_on_the_rank_design():
    """The counterpart: the RANK design puts **no** straight in play, so the
    same distribution returns 0 there. Without this test, a probe that confused the
    two structures would go unnoticed."""
    prob_fn = _prob_fn_any_street(_straight_sensitive, value=VALUE)
    res = pf.rank_interactions(
        prob_fn, pf.LIMP_CONTEXT, keep=pf.keep_rainbow_offsuit, max_prompts=120
    )
    for r in res:
        assert r["interaction"] == pytest.approx(0.0, abs=1e-9), (r["x"], r["y"])


@pytest.mark.parametrize("name", sorted(pf.STRAIGHT_PLAN_SETS))
def test_witness_rank_pairing_does_not_move_on_the_straight_designs(name):
    """The symmetric one, and it is what protects the probe's conclusion: a
    distribution that reacts only to **rank pairing** — the +0.0845 effect
    measured on the reference designs — must return **exactly 0** on the
    STRAIGHT designs. It is the mechanical proof that no cell pairs."""
    plans, _ = pf.STRAIGHT_PLAN_SETS[name]
    prob_fn = _prob_fn_any_street(_rank_pairing, value=VALUE)
    results = pf.straight_interactions(prob_fn, plans, pf.LIMP_CONTEXT, max_prompts=120)
    for res in results:
        assert res["interaction"] == pytest.approx(0.0, abs=1e-9), res["label"]


def test_witness_straight_with_an_inverted_sign_is_seen():
    """As on the flop: an inversion must be **visible**, not merely
    small. Aggressive iff the hero has **no** straight structure."""
    prob_fn = _prob_fn_any_street(
        lambda *a: not _straight_sensitive(*a), value=VALUE
    )
    results = pf.straight_interactions(
        prob_fn, pf.STRAIGHT_DRAW_PLANS, pf.LIMP_CONTEXT, max_prompts=120
    )
    for res in results:
        assert res["interaction"] == pytest.approx(-VALUE, abs=1e-9), res["label"]


# ── The turn prompts ────────────────────────────────────────────────────────


def test_board_prompts_on_the_turn_have_the_right_shape():
    """`… [FLOP] b1 b2 b3 x x [TURN] b4`: the flop action line is indeed
    there (it is the most frequent in the corpus, 30.07% of flops), the 4th card
    arrives **after** it, and only the flop permutes — the turn is not
    interchangeable with the flop, it was dealt later."""
    prompts = pf.board_prompts(
        ("K", "9"),
        ("K", "4", "2", "6"),
        pf.keep_rainbow_offsuit,
        pf.LIMP_CONTEXT,
        max_prompts=0,
    )
    assert prompts
    for prompt in prompts:
        toks = prompt.split()
        assert toks[-2] == "[TURN]"
        assert toks[-1][0] == "6"
        assert toks[-4:-2] == ["x", "x"]  # the flop action line
        # The turn never permutes into the flop.
        flop = toks[toks.index("[FLOP]") + 1 : toks.index("[FLOP]") + 4]
        assert sorted(c[0] for c in flop) == sorted(["K", "4", "2"])
    # All six flop orders appear.
    orders = {
        tuple(
            c[0]
            for c in p.split()[p.split().index("[FLOP]") + 1 : p.split().index("[FLOP]") + 4]
        )
        for p in prompts
    }
    assert len(orders) == 6


def test_turn_prompts_encode_with_bos_and_zero_unk():
    tokenizer = get_default_tokenizer()
    for name, (plans, _) in pf.STRAIGHT_PLAN_SETS.items():
        hero_a, board_a, _, _ = plans[0]
        prompts = pf.board_prompts(
            hero_a, board_a, pf.keep_rainbow_offsuit, pf.RAISE_CONTEXT, max_prompts=25
        )
        assert prompts, name
        for prompt in prompts:
            ids = pf.encode_prompt(prompt)
            assert ids[0] == BOS_ID
            assert UNK_ID not in ids
            assert TOKEN_TO_ID["[EOS]"] not in ids
            assert tokenizer.encode(prompt).tokens.count("[UNK]") == 0


def test_keep_rainbow_offsuit_forbids_any_flush():
    """Under this `keep`, no suit appears more than twice among the
    5 (flop) or 6 (turn) cards: no made flush, no draw, not even a
    backdoor draw. The STRAIGHT designs are therefore measurements of
    **ranks alone** — which is what makes them readable alongside the measurement on the suits."""
    from collections import Counter

    for board_ranks in (("7", "8", "9"), ("7", "8", "9", "A")):
        prompts = pf.board_prompts(
            ("2", "T"), board_ranks, pf.keep_rainbow_offsuit, pf.LIMP_CONTEXT, max_prompts=200
        )
        assert prompts
        for prompt in prompts:
            _, _, hero_suits, board_suits = _parse_prompt_any_street(prompt)
            counts = Counter(hero_suits) + Counter(board_suits)
            assert max(counts.values()) <= 2, prompt
            assert len(set(board_suits)) == len(board_suits), prompt


# ── The orientation guard on the turn ───────────────────────────────────────

TURN_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "postflop_turn_orientation_sample.jsonl"


def test_check_bb_acts_first_turn_on_the_fixture():
    """Nothing guarantees a priori that the flop speaking order carries over
    to the turn: we check it, we do not assume it. Committed fixture (the
    `data/` corpus is gitignored — a test that depended on it would go
    silent). 3 winning BB hands, 3 losing SB hands, 3 control hands
    discarded (turn without bet-fold, no turn at all, bet-fold on the flop)."""
    (bb_won, bb_total), (sb_won, sb_total) = pf.check_bb_acts_first_turn(TURN_FIXTURE)
    assert (bb_won, bb_total) == (3, 3)
    assert (sb_won, sb_total) == (0, 3)


def test_check_bb_acts_first_turn_detects_a_fabricated_result():
    import tempfile
    from pathlib import Path

    original = TURN_FIXTURE.read_text(encoding="utf-8")
    inverted = original.replace(
        "[TURN] 2s b 3 x f [SHOWDOWN] [LOSE]", "[TURN] 2s b 3 x f [SHOWDOWN] [WIN]"
    )
    assert inverted != original, "the replacement found nothing — the fixture has changed"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inverted.jsonl"
        path.write_text(inverted, encoding="utf-8")
        _, (sb_won, sb_total) = pf.check_bb_acts_first_turn(path)
    assert (sb_won, sb_total) == (1, 3)


# ── Validation by equity ────────────────────────────────────────────────────


def test_the_equity_cells_are_those_the_probe_shows_the_model():
    """The equity must cover **exactly** the hands seen by the model,
    otherwise it validates a different design from the one being measured: same ranks,
    same `keep`, same enumeration."""
    hero, board = ("2", "T"), ("7", "8", "9")
    realizations = pf._cell_realizations(hero, board, pf.keep_rainbow_offsuit, 0)
    prompts = pf.board_prompts(
        hero, board, pf.keep_rainbow_offsuit, pf.LIMP_CONTEXT, max_prompts=0
    )
    from pokerlm.equity import card_name

    from_equity = {
        frozenset(card_name(c) for c in h + b) for h, b in realizations
    }
    from_prompts = {frozenset(p.split()[6:8] + p.split()[-3:]) for p in prompts}
    assert from_equity == from_prompts


def test_plan_equities_declares_the_diagonal_of_a_valid_design_strong():
    """On a design of the family, every diagonal cell beats every
    off-diagonal cell — it is the condition that makes the interaction interpretable."""
    res = pf.plan_equities(
        pf.STRAIGHT_MADE_PLANS[0], n_samples=4_000, max_realizations=6
    )
    assert res["ok"]
    assert res["gap"] > 0.4
    e = res["equities"]
    assert min(e["diag1"], e["diag2"]) > max(e["off1"], e["off2"])


def test_plan_equities_rejects_a_design_whose_diagonal_is_not_the_strongest():
    """The counter-example: the "low connectors × high connectors" design
    passes all the straight-structure checks, but a bare open-ended
    draw (~0.44 equity) does not beat two big overcards (~0.45).
    Its diagonal is not the strong cell: it would measure something other than
    what we think, and equity is the only thing that says so."""
    plan = (("4", "5"), ("2", "6", "7"), ("Q", "K"), ("2", "T", "J"))
    res = pf.plan_equities(plan, n_samples=8_000, max_realizations=8)
    assert not res["ok"]
    assert res["gap"] > 0  # the mean gap, for its part, is indeed positive: the trap
    e = res["equities"]
    assert e["off2"] > e["diag1"]
