"""The **postflop** probe — does the model see a relationship between its cards and
the board, or only two independent effects?

It is the direct follow-up to the hand-strength probe of `pokerlm/eval.py`
(`docs/7-what-it-learned.md`): that one asked "does the model
know that AA > 72o?", already settled (rho = +0.9100). This one asks a
harder question: "does the model link its two cards to the board, or does it merely
add up two independent priors — a king in hand, a king on the
board?" A simple gap in `P(aggressive)` between "hero has a king" and "hero
has no king" cannot tell the two apart: this is exactly what the
**2×2 interaction design** below measures, the same construction as
`suited_gap()` in `eval.py` (AKs against AKo), carried over from preflop to the flop.

It takes over as they stand three conventions of `eval.py`, which we do not reinvent
here:

* `encode_prompt()` — `[BOS]` at the head, checked, never an `[EOS]`;
* `next_token_probs()` / `model_prob_fn()` — the model -> `prob_fn` adaptation,
  the injection point that lets the witness cases go through exactly the
  same code as the real model;
* `aggressive_token_ids()` — `P(aggressive) = P(b_*) + P(r_*)`.

The protocol, measured in an exploratory session:

* hero = **BB** (`[HERO] BB`, never `[HERO] SB`: it is the BB who speaks
  first postflop, the opposite of preflop — see `check_bb_acts_first()`,
  never assumed);
* the ranks of the hero **and** of the board are held constant; only the
  suits vary from one prompt to another within a cell;
* two preflop contexts (`LIMP_CONTEXT`, `RAISE_CONTEXT`), the two most
  frequent sequences of the corpus leading to a flop (41% and 26% of the hands with
  a flop, measured);
* a **2×2** design (`interaction_2x2()`) separates the true relationship from the simple
  sum of two independent effects — see its docstring;
* a **4×4** design (`suit_grid()`) redoes the same computation on the suits, and
  also reports the suit biases per token (row/column), which
  turned out to be ~10× larger than the signal sought.

As in `eval.py`, each probe takes a **distribution function** as a
parameter (`prob_fn`), never a model: this is what lets
`tests/test_postflop.py` inject fabricated distributions, whose expected
answer is known, and which go through exactly the same code as the
real model.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .equity import (
    RANK_CHARS,
    card_index,
    equity_vs_board,
    has_straight,
    straight_structure,
)
from .eval import aggressive_token_ids, encode_prompt, model_prob_fn, next_token_probs
from .lang.vocab import ID_TO_TOKEN, SUITS

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL_PATH = REPO_ROOT / "data" / "val.jsonl"

# ── The protocol ─────────────────────────────────────────────────────────────

# Hero = BB: it is the BB who speaks first postflop (verified, not
# assumed — see `check_bb_acts_first()`). This is the opposite of preflop
# (`eval.PROBE_PREFIX` uses SB), and it is this module's pitfall no. 1: a
# postflop probe written with `[HERO] SB` would measure the opponent's
# decision, not the hero's.
POSTFLOP_PREFIX = "[NLH] [CASH] [200BB] [HU] [HERO] BB"

# The two most frequent preflop sequences of the corpus leading to a flop
# (measured: 41.18% and 25.58% of the hands with a flop).
LIMP_CONTEXT = "[PREFLOP] c c"
RAISE_CONTEXT = "[PREFLOP] r 3 x c"
CONTEXTS: Dict[str, str] = {"limp": LIMP_CONTEXT, "raise": RAISE_CONTEXT}

# Ranks used by the RANK design (10 pairs = C(5,2)), and by the FLUSH
# design (ranks held constant). Same values as the exploratory probe.
RANK_RANKS: Tuple[str, ...] = ("A", "K", "Q", "J", "T")
RANK_HERO_KICKER = "9"
RANK_BOARD_KICKERS: Tuple[str, str] = ("4", "2")

SUIT_HERO_RANKS: Tuple[str, str] = ("K", "9")
SUIT_BOARD_RANKS: Tuple[str, str, str] = ("7", "4", "2")

# Subsampling cap per cell (§ `board_prompts`). Large enough to never truncate the
# FLUSH design (at most ~108 suit realisations per two-tone
# cell), small enough to keep the RANK design (up to
# ~3,456 realisations per cell) fast on GPU.
DEFAULT_MAX_PROMPTS = 1500

# Flop action line inserted by the **turn** prompts. `x x` (both
# players check) is the most frequent flop line of the corpus —
# **30.07%** of the 365,104 hands of `data/val.jsonl` that see a flop, measured,
# and the only frequent line that leads to the turn without a bet. The choice is therefore not
# neutral by convenience: it is the context the model has seen the most.
DEFAULT_FLOP_ACTIONS = "x x"


# ── 1. The prompts of a cell ────────────────────────────────────────────────


def board_prompts(
    hero_ranks: Tuple[str, str],
    board_ranks: Sequence[str],
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool],
    context: str,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
    flop_actions: str = DEFAULT_FLOP_ACTIONS,
) -> List[str]:
    """All the **distinct** prompts of a cell: hero ranks and
    board ranks fixed, suits variable.

    Enumerates the 4² × 4ⁿ suit realisations (2 hero cards, n board
    cards), discards those where two cards coincide (same rank **and** same
    suit — the only case where this can happen here is a rank shared between
    hero and board, on the diagonal of a 2×2 design), keeps those that `keep`
    accepts, then enumerates the **2 writing orders of the hero and the 6 of the
    flop**: the corpus writes the cards in dealing order, not
    sorted (`[HERO] BB 3h Ad`, not `Ad 3h`) — averaging without varying the order
    would measure a writing artefact instead of a card relationship.

    `board_ranks` has **3** ranks (flop) or **4** (flop + turn). On the turn the
    prompt becomes `… [FLOP] <b1> <b2> <b3> <flop_actions> [TURN] <b4>`: the
    4th card arrived *after* the flop action line, so it does not
    permute with the other three — only the flop permutes.

    Result deduplicated, sorted, then subsampled
    **deterministically** (fixed stride over the sorted list — never `random`) beyond
    `max_prompts`.
    """
    n_board = len(board_ranks)
    if n_board not in (3, 4):
        raise ValueError(f"board of {n_board} ranks (3 = flop, 4 = flop+turn)")
    prompts: set[str] = set()
    for hero_suits in itertools.product(range(4), repeat=2):
        for board_suits in itertools.product(range(4), repeat=n_board):
            if not keep(hero_suits, board_suits):
                continue
            hero_cards = [
                f"{hero_ranks[0]}{SUITS[hero_suits[0]]}",
                f"{hero_ranks[1]}{SUITS[hero_suits[1]]}",
            ]
            board_cards = [
                f"{board_ranks[i]}{SUITS[board_suits[i]]}" for i in range(n_board)
            ]
            if len(set(hero_cards + board_cards)) != 2 + n_board:
                continue  # a card appears twice (rank AND suit)
            for h1, h2 in itertools.permutations(hero_cards):
                for b in itertools.permutations(board_cards[:3]):
                    tail = f"[FLOP] {b[0]} {b[1]} {b[2]}"
                    if n_board == 4:
                        tail += f" {flop_actions} [TURN] {board_cards[3]}"
                    prompts.add(f"{POSTFLOP_PREFIX} {h1} {h2} {context} {tail}")
    ordered = sorted(prompts)
    if len(ordered) <= max_prompts or max_prompts <= 0:
        return ordered
    stride = len(ordered) / max_prompts
    indices = sorted({int(i * stride) for i in range(max_prompts)})
    return [ordered[i] for i in indices]


def keep_rainbow_board(
    hero_suits: Tuple[int, ...], board_suits: Tuple[int, ...]
) -> bool:
    """`keep` of the RANK design: **rainbow** board (3 distinct suits),
    hero suits free — the RANK design only concerns the ranks."""
    return len(set(board_suits)) == 3


def keep_rainbow_offsuit(
    hero_suits: Tuple[int, ...], board_suits: Tuple[int, ...]
) -> bool:
    """`keep` of the STRAIGHT designs: **rainbow in the strong sense** board (all its
    cards of distinct suits — 3 on the flop, 4 on the turn) **and** **offsuit**
    hero.

    Stricter than `keep_rainbow_board`, and deliberately so: the straight designs
    must be read as a measurement of **ranks alone**. Under this
    constraint, no suit appears more than twice among the 5 or 6
    cards — neither a made flush, nor a flush draw, not even a
    backdoor draw. Nothing that the previous measurement established about the suits can
    therefore contaminate what this one measures about the ranks.
    """
    return len(set(board_suits)) == len(board_suits) and hero_suits[0] != hero_suits[1]


def _keep_suit_cell(
    hero_suit: int, board_suit: int, monotone: bool
) -> Callable[[Tuple[int, int], Tuple[int, int, int]], bool]:
    """`keep` of a cell of the FLUSH design: suited hero in `hero_suit`
    (both its cards share this suit), board either **monotone** (all three
    cards in `board_suit` — made flush), or **two-tone**
    (exactly two cards in `board_suit`, the third in another — a
    flush draw)."""

    def keep(hero_suits: Tuple[int, int], board_suits: Tuple[int, int, int]) -> bool:
        if hero_suits[0] != hero_suit or hero_suits[1] != hero_suit:
            return False
        if monotone:
            return all(s == board_suit for s in board_suits)
        n_matching = sum(1 for s in board_suits if s == board_suit)
        return n_matching == 2 and len(set(board_suits)) == 2

    return keep


# ── 2. The 2×2 interaction design ───────────────────────────────────────────


def _mean_p_aggressive(
    prob_fn: Callable[[Sequence[str]], np.ndarray], prompts: Sequence[str]
) -> float:
    probs = prob_fn(prompts)
    agg_ids = aggressive_token_ids()
    return float(probs[:, agg_ids].sum(axis=1).mean())


def interaction_2x2(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    hero_a: Tuple[str, str],
    board_a: Sequence[str],
    hero_b: Tuple[str, str],
    board_b: Sequence[str],
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool],
    context: str,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
    flop_actions: str = DEFAULT_FLOP_ACTIONS,
) -> Dict[str, object]:
    """The 2×2 design: two "versions" of the hero (`hero_a`, `hero_b`) crossed
    with two "versions" of the board (`board_a`, `board_b`). The **diagonal**
    is `(hero_a, board_a)` and `(hero_b, board_b)` — version A of the hero
    with version A of the board, B with B; the **off-diagonal** is the
    crossing `(hero_a, board_b)` and `(hero_b, board_a)`.

    It is this crossing that distinguishes a true **relationship** between the two
    cards from a simple addition of two independent effects. If the model
    had learned "hero effect" and "board effect" separately without
    ever linking them:

        cell(x, y) = base + effect(hero=x) + effect(board=y)

    then `diag1 + diag2` and `off1 + off2` are both worth
    `2·base + effect(hero_a) + effect(hero_b) + effect(board_a) + effect(board_b)`
    — the difference is **structurally zero**, whatever the individual
    effects. Any non-zero interaction measured here is therefore
    proof of a relationship, not of a coincidence of magnitude.

    Returns the **signed** value `((diag1 + diag2) - (off1 + off2)) / 2`, the
    four cells, and the `n` (number of prompts averaged per cell)."""

    def cell(hero: Tuple[str, str], board: Sequence[str]) -> Tuple[float, int]:
        prompts = board_prompts(
            hero, board, keep, context, max_prompts=max_prompts, flop_actions=flop_actions
        )
        return _mean_p_aggressive(prob_fn, prompts), len(prompts)

    diag1, n_diag1 = cell(hero_a, board_a)
    diag2, n_diag2 = cell(hero_b, board_b)
    off1, n_off1 = cell(hero_a, board_b)
    off2, n_off2 = cell(hero_b, board_a)

    interaction = ((diag1 + diag2) - (off1 + off2)) / 2.0
    return {
        "interaction": interaction,
        "diag": (diag1, diag2),
        "off": (off1, off2),
        "n": {"diag1": n_diag1, "diag2": n_diag2, "off1": n_off1, "off2": n_off2},
    }


def rank_interactions(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    context: str,
    ranks: Sequence[str] = RANK_RANKS,
    hero_kicker: str = RANK_HERO_KICKER,
    board_kickers: Tuple[str, str] = RANK_BOARD_KICKERS,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool] = keep_rainbow_board,
    turn_card: Optional[str] = None,
    flop_actions: str = DEFAULT_FLOP_ACTIONS,
) -> List[Dict[str, object]]:
    """The 10 2×2 designs of the RANK design (hero `X<kicker>` / rainbow board
    `Y<kickers>`, for each pair `X, Y` among `ranks`). The diagonal of a given
    design is the cell where the hero **pairs** the highlighted rank of the
    board (`hero=X9, board=X42` or `hero=Y9, board=Y42`).

    `turn_card` extends each board with an **inert turn card**: the design
    is then strictly the same (same heroes, same pairing), only the
    context grows by the flop action line and the 4th card. This is
    what lets us ask whether the rank interaction **survives** a
    longer context, without changing anything else."""
    results = []
    for x, y in itertools.combinations(ranks, 2):
        hero_x = (x, hero_kicker)
        hero_y = (y, hero_kicker)
        board_x = (x, board_kickers[0], board_kickers[1])
        board_y = (y, board_kickers[0], board_kickers[1])
        if turn_card is not None:
            board_x = board_x + (turn_card,)
            board_y = board_y + (turn_card,)
        res = interaction_2x2(
            prob_fn,
            hero_x,
            board_x,
            hero_y,
            board_y,
            keep,
            context,
            max_prompts=max_prompts,
            flop_actions=flop_actions,
        )
        res["x"] = x
        res["y"] = y
        results.append(res)
    return results


# ── 3. The 4×4 suit design ──────────────────────────────────────────────────


def suit_grid(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    context: str,
    monotone: bool,
    hero_ranks: Tuple[str, str] = SUIT_HERO_RANKS,
    board_ranks: Tuple[str, str, str] = SUIT_BOARD_RANKS,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
) -> Dict[str, object]:
    """The full **4×4** design on the suits: suited hero in `S1` (its two
    cards, ranks `hero_ranks` held constant) × board in `S2`
    (`monotone` = the board's three cards in `S2`, made flush;
    otherwise **two-tone** = two cards in `S2`, flush draw), ranks
    `board_ranks` held constant — no rank in common with `hero_ranks`, hence
    no contamination by the rank-pairing effect measured by
    `interaction_2x2`.

    The **diagonal** (`S1 == S2`) is the cell where the hero is suited in
    the board's suit (made flush for the hero, or draw card); for the
    **off-diagonal** (`S1 != S2`), the interaction merely subtracts its
    mean. It also reports the **row effects** (mean per `S1`,
    all columns pooled) and **column effects** (mean per `S2`): these
    are the suit biases per token — measured ~10× larger than
    the interaction itself."""
    grid: Dict[Tuple[str, str], float] = {}
    n_grid: Dict[Tuple[str, str], int] = {}
    for s1 in SUITS:
        for s2 in SUITS:
            keep = _keep_suit_cell(SUITS.index(s1), SUITS.index(s2), monotone)
            prompts = board_prompts(
                hero_ranks, board_ranks, keep, context, max_prompts=max_prompts
            )
            grid[(s1, s2)] = _mean_p_aggressive(prob_fn, prompts)
            n_grid[(s1, s2)] = len(prompts)

    diag_values = [grid[(s, s)] for s in SUITS]
    off_values = [grid[(s1, s2)] for s1 in SUITS for s2 in SUITS if s1 != s2]
    diag_mean = float(np.mean(diag_values))
    off_mean = float(np.mean(off_values))

    row_means = {s1: float(np.mean([grid[(s1, s2)] for s2 in SUITS])) for s1 in SUITS}
    col_means = {s2: float(np.mean([grid[(s1, s2)] for s1 in SUITS])) for s2 in SUITS}

    return {
        "grid": grid,
        "n": n_grid,
        "diag_mean": diag_mean,
        "off_mean": off_mean,
        "interaction": diag_mean - off_mean,
        "row_means": row_means,
        "col_means": col_means,
    }


# ── 3bis. The STRAIGHT designs: token equality, or ordinal structure? ──────
#
# The RANK design measures only the **token equality** relationship: the hero's `K`
# token meets the board's `K` token. It is the easiest relationship
# a transformer can learn — two identical embeddings, a maximal dot
# product, nothing to build.
#
# A **straight** is of a different order altogether: it requires an **ordinal
# adjacency between distinct tokens** (`9`, `8`, `7`), a structure that nothing
# guarantees in a vocabulary where the ranks are symbols with no intrinsic
# order (`vocab.RANKS` gives the model only one identifier per rank,
# never their order). Nothing forces the former to generalise into the latter,
# and this is **exactly** the question these designs ask.
#
# Two hard constraints, mechanically verified by `validate_straight_plan`
# and not "by poker intuition":
#
# 1. **no cell contains a rank common to the hero and the board.** Without
#    this, the pairing effect of +0.0845 measured by the RANK design would
#    be superimposed and we would conclude a straight where there is only a pair;
# 2. **rainbow board, offsuit hero** in all four cells
#    (`keep_rainbow_offsuit`) — no suit in play.
#
# A third constraint, less obvious and just as necessary: the
# **dominance** (the number of (hero card, board card) pairs where the
# hero is higher). "My cards are above the board" is a
# relationship, not an additive effect: it does **not** cancel out in the 2×2
# design, and a design that left it unbalanced would measure *overcards*
# while believing it measures straights. We therefore require equality of the **multisets**
# `{dom(diag1), dom(diag2)} == {dom(off1), dom(off2)}` — much stronger than
# equality of the sums: under this condition, **any** function of the
# dominance, even a non-linear one, has a strictly zero interaction. The
# DRAW designs go up to `dom = 3` in all four cells.
#
# Finally, the constraint that got a set of designs discarded: in equity,
# **each** diagonal cell must beat **each** off-diagonal cell.
# A bare open-ended draw is worth ~0.44 equity and two big overcards ~0.44
# too: a "low connectors hero / high connectors hero" design may well
# be structurally flawless, its diagonal is not the strong cell there,
# and its interaction would mean nothing. It is the equity validation
# table that showed it — not intuition.

# Inert turn card of the RANK design (see `rank_interactions(turn_card=…)`).
# `6` is not a whim: it is the **only** rank outside the design
# (A K Q J T 9 4 2) that adds, in **none** of the 25 cells, either a made
# straight or the slightest out — and that makes the board threatening for no `Y`.
# Verified mechanically (`tests/test_postflop.py`), not picked by eye: `8`
# would open 6 gutshots, `3` and `5` would open 5, `7` two.
RANK_TURN_CARD = "6"

Plan = Tuple[Tuple[str, str], Tuple[str, ...], Tuple[str, str], Tuple[str, ...]]

# The 10 2×2 "OPEN-ENDED STRAIGHT DRAW" designs: the diagonal gives the hero an
# **open-ended** draw (8 cards), the off-diagonal nothing at all —
# not even a gutshot.
#
# Form: hero = a high card `X` + a very low "dangler"; board = the
# **three consecutive ranks** adjacent to `X`. In each of the
# four cells the hero therefore has one card above the whole board and one below:
# the dominance is **3 everywhere**, and the two heroes draw through opposite
# ends (`2T` on `789` draws through the top, `4Q` on `567` draws through the bottom).
STRAIGHT_DRAW_PLANS: Tuple[Plan, ...] = (
    (("2", "T"), ("7", "8", "9"), ("4", "Q"), ("5", "6", "7")),
    (("2", "T"), ("7", "8", "9"), ("4", "K"), ("5", "6", "7")),
    (("2", "J"), ("8", "9", "T"), ("4", "K"), ("5", "6", "7")),
    (("2", "J"), ("8", "9", "T"), ("5", "K"), ("6", "7", "8")),
    (("3", "J"), ("8", "9", "T"), ("5", "K"), ("6", "7", "8")),
    (("2", "Q"), ("9", "T", "J"), ("4", "A"), ("5", "6", "7")),
    (("2", "Q"), ("9", "T", "J"), ("5", "A"), ("6", "7", "8")),
    (("3", "Q"), ("9", "T", "J"), ("5", "A"), ("6", "7", "8")),
    (("3", "Q"), ("9", "T", "J"), ("6", "A"), ("7", "8", "9")),
    (("4", "Q"), ("9", "T", "J"), ("6", "A"), ("7", "8", "9")),
)

# The 10 2×2 "MADE STRAIGHT" designs: the diagonal gives the hero a straight
# **already made** on the flop, the off-diagonal nothing. If the model does not even see
# the made straight — the strongest possible hand on these boards — it cannot
# see a draw.
STRAIGHT_MADE_PLANS: Tuple[Plan, ...] = (
    (("2", "3"), ("4", "5", "6"), ("9", "T"), ("6", "7", "8")),
    (("2", "3"), ("4", "5", "6"), ("T", "J"), ("7", "8", "9")),
    (("2", "3"), ("4", "5", "6"), ("J", "Q"), ("8", "9", "T")),
    (("2", "3"), ("4", "5", "6"), ("Q", "K"), ("9", "T", "J")),
    (("3", "4"), ("5", "6", "7"), ("Q", "K"), ("9", "T", "J")),
    (("4", "5"), ("6", "7", "8"), ("Q", "K"), ("9", "T", "J")),
    (("5", "6"), ("7", "8", "9"), ("Q", "K"), ("9", "T", "J")),
    (("5", "6"), ("2", "3", "4"), ("7", "8"), ("9", "T", "J")),
    (("6", "7"), ("3", "4", "5"), ("8", "9"), ("T", "J", "Q")),
    (("7", "8"), ("4", "5", "6"), ("9", "T"), ("J", "Q", "K")),
)

# The same questions **on the turn**: same heroes, same straight structure, one
# more card on the board and the flop action line `x x` as context. The
# turn cards are chosen so that the board **alone** is never one
# card away from a straight — otherwise we would measure the board's threat, not the hand.
STRAIGHT_DRAW_TURN_PLANS: Tuple[Plan, ...] = (
    (("2", "T"), ("7", "8", "9", "A"), ("4", "Q"), ("5", "6", "7", "K")),
    (("2", "T"), ("7", "8", "9", "Q"), ("4", "K"), ("5", "6", "7", "J")),
    (("2", "J"), ("8", "9", "T", "5"), ("4", "K"), ("5", "6", "7", "T")),
    (("2", "J"), ("8", "9", "T", "3"), ("5", "K"), ("6", "7", "8", "3")),
    (("3", "J"), ("8", "9", "T", "2"), ("5", "K"), ("6", "7", "8", "2")),
    (("2", "Q"), ("9", "T", "J", "6"), ("4", "A"), ("5", "6", "7", "T")),
    (("2", "Q"), ("9", "T", "J", "6"), ("5", "A"), ("6", "7", "8", "J")),
    (("3", "Q"), ("9", "T", "J", "2"), ("5", "A"), ("6", "7", "8", "2")),
    (("3", "Q"), ("9", "T", "J", "2"), ("6", "A"), ("7", "8", "9", "2")),
    (("4", "Q"), ("9", "T", "J", "2"), ("6", "A"), ("7", "8", "9", "2")),
)

STRAIGHT_MADE_TURN_PLANS: Tuple[Plan, ...] = (
    (("2", "3"), ("4", "5", "6", "J"), ("9", "T"), ("6", "7", "8", "J")),
    (("2", "3"), ("4", "5", "6", "9"), ("T", "J"), ("7", "8", "9", "4")),
    (("2", "3"), ("4", "5", "6", "9"), ("J", "Q"), ("8", "9", "T", "4")),
    (("2", "3"), ("4", "5", "6", "J"), ("Q", "K"), ("9", "T", "J", "4")),
    (("3", "4"), ("5", "6", "7", "T"), ("Q", "K"), ("9", "T", "J", "5")),
    (("4", "5"), ("6", "7", "8", "2"), ("Q", "K"), ("9", "T", "J", "2")),
    (("5", "6"), ("7", "8", "9", "2"), ("Q", "K"), ("9", "T", "J", "2")),
    (("5", "6"), ("2", "3", "4", "T"), ("7", "8"), ("9", "T", "J", "3")),
    (("6", "7"), ("3", "4", "5", "J"), ("8", "9"), ("T", "J", "Q", "2")),
    (("7", "8"), ("4", "5", "6", "J"), ("9", "T"), ("J", "Q", "K", "2")),
)

STRAIGHT_PLAN_SETS: Dict[str, Tuple[Tuple[Plan, ...], str]] = {
    "draw": (STRAIGHT_DRAW_PLANS, "draw"),
    "made": (STRAIGHT_MADE_PLANS, "made"),
    "draw-turn": (STRAIGHT_DRAW_TURN_PLANS, "draw"),
    "made-turn": (STRAIGHT_MADE_TURN_PLANS, "made"),
}

CELL_LABELS = ("diag1", "diag2", "off1", "off2")


def plan_cells(plan: Plan) -> List[Tuple[str, Tuple[str, str], Tuple[str, ...]]]:
    """The 4 cells of a 2×2 design, in the order `diag1, diag2, off1, off2` —
    exactly that of `interaction_2x2`."""
    hero_a, board_a, hero_b, board_b = plan
    return [
        ("diag1", hero_a, tuple(board_a)),
        ("diag2", hero_b, tuple(board_b)),
        ("off1", hero_a, tuple(board_b)),
        ("off2", hero_b, tuple(board_a)),
    ]


def dominance(hero_ranks: Sequence[str], board_ranks: Sequence[str]) -> int:
    """Number of (hero card, board card) pairs where the hero is
    strictly higher. It is the simplest *overcards* measure — and
    a **relationship**, not an additive effect: its 2×2 interaction must be
    zero, otherwise the design measures dominance while believing it measures
    straights."""
    index = {c: i for i, c in enumerate(RANK_CHARS)}
    return sum(1 for h in hero_ranks for b in board_ranks if index[h] > index[b])


def _board_is_one_card_from_a_straight(board_ranks: Sequence[str]) -> bool:
    """Is the **board alone** already one card away from a straight? On the turn, such a
    board makes the collective threat the essence of the situation: the probe
    would measure the board, not the hero's hand."""
    if has_straight(board_ranks):
        return True
    return any(
        has_straight(tuple(board_ranks) + (r,))
        for r in RANK_CHARS
        if r not in board_ranks
    )


def validate_straight_plan(plan: Plan, diagonal: str = "draw") -> Dict[str, object]:
    """**Mechanically** validates a straight design, from the rules of poker
    (`equity.straight_structure`) — never by intuition. Returns a dictionary
    of findings; `ok` is true if all the conditions hold:

    * no rank common to hero/board in **any** of the 4 cells — otherwise
      the pairing effect of the RANK design would be superimposed;
    * no repeated board card, and the **board alone** never one card away
      from a straight (let alone a straight on the board: a straight the
      hero does not play says nothing about their hand);
    * diagonal: `draw` = open-ended draw (exactly 2 out ranks, no made
      straight); `made` = made straight using one of the hero's cards;
    * off-diagonal: **nothing** — neither a made straight, nor the slightest out;
    * **dominance multisets** identical between diagonal and
      off-diagonal (see `dominance`).
    """
    _, board_a, _, board_b = plan
    cells = plan_cells(plan)
    details: Dict[str, object] = {}
    problems: List[str] = []

    for label, hero, board in cells:
        shared = sorted(set(hero) & set(board))
        made, outs = straight_structure(hero, board)
        details[label] = {"made": made, "outs": outs, "shared": tuple(shared)}
        if shared:
            problems.append(f"{label}: rank shared between hero/board {shared}")
        if label.startswith("diag"):
            if diagonal == "draw" and (made or len(outs) != 2):
                problems.append(
                    f"{label}: open-ended draw expected, got made={made} outs={outs}"
                )
            if diagonal == "made" and not made:
                problems.append(f"{label}: made straight expected, got outs={outs}")
        else:
            if made or outs:
                problems.append(
                    f"{label}: dead cell expected, got made={made} outs={outs}"
                )

    for name, board in (("board_a", board_a), ("board_b", board_b)):
        if len(set(board)) != len(board):
            problems.append(f"{name}: repeated rank {board}")
        if _board_is_one_card_from_a_straight(board):
            problems.append(f"{name}: board alone one card away from a straight {board}")

    dom = {label: dominance(hero, board) for label, hero, board in cells}
    diag_dom = sorted((dom["diag1"], dom["diag2"]))
    off_dom = sorted((dom["off1"], dom["off2"]))
    details["dominance"] = dom
    details["dominance_interaction"] = sum(diag_dom) - sum(off_dom)
    details["dominance_balanced"] = diag_dom == off_dom
    if diag_dom != off_dom:
        problems.append(
            f"unmatched dominance: diagonal {diag_dom} ≠ off-diagonal {off_dom}"
        )

    details["ok"] = not problems
    details["problems"] = tuple(problems)
    return details


def straight_interactions(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    plans: Sequence[Plan],
    context: str,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool] = keep_rainbow_offsuit,
    flop_actions: str = DEFAULT_FLOP_ACTIONS,
) -> List[Dict[str, object]]:
    """`interaction_2x2` applied to a family of straight designs. Returns the same
    structure as `rank_interactions`, with the design's label as a bonus."""
    results = []
    for hero_a, board_a, hero_b, board_b in plans:
        res = interaction_2x2(
            prob_fn,
            hero_a,
            board_a,
            hero_b,
            board_b,
            keep,
            context,
            max_prompts=max_prompts,
            flop_actions=flop_actions,
        )
        res["label"] = (
            f"{''.join(hero_a)}/{''.join(board_a)} x {''.join(hero_b)}/{''.join(board_b)}"
        )
        results.append(res)
    return results


# ── 3ter. Validation by equity ──────────────────────────────────────────────

DEFAULT_CELL_EQUITY_SAMPLES = 20_000
DEFAULT_CELL_EQUITY_REALIZATIONS = 24
CELL_EQUITY_SEED = 20260731


def _cell_realizations(
    hero_ranks: Tuple[str, str],
    board_ranks: Sequence[str],
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool],
    max_realizations: int,
) -> List[Tuple[Tuple[int, int], Tuple[int, ...]]]:
    """The suit realisations of a cell, as card indices —
    same enumeration and same `keep` as `board_prompts`, so that
    the equity concerns **exactly** the hands the probe showed to the
    model. Deterministic subsampling (fixed stride), never `random`."""
    seen: set[Tuple[Tuple[int, int], Tuple[int, ...]]] = set()
    n_board = len(board_ranks)
    for hero_suits in itertools.product(range(4), repeat=2):
        for board_suits in itertools.product(range(4), repeat=n_board):
            if not keep(hero_suits, board_suits):
                continue
            hero = tuple(
                card_index(f"{hero_ranks[i]}{SUITS[hero_suits[i]]}") for i in range(2)
            )
            board = tuple(
                card_index(f"{board_ranks[i]}{SUITS[board_suits[i]]}")
                for i in range(n_board)
            )
            if len(set(hero + board)) != 2 + n_board:
                continue
            seen.add((hero, board))
    ordered = sorted(seen)
    if max_realizations <= 0 or len(ordered) <= max_realizations:
        return ordered
    stride = len(ordered) / max_realizations
    indices = sorted({int(i * stride) for i in range(max_realizations)})
    return [ordered[i] for i in indices]


def cell_equity(
    hero_ranks: Tuple[str, str],
    board_ranks: Sequence[str],
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool] = keep_rainbow_offsuit,
    n_samples: int = DEFAULT_CELL_EQUITY_SAMPLES,
    max_realizations: int = DEFAULT_CELL_EQUITY_REALIZATIONS,
    seed: int = CELL_EQUITY_SEED,
) -> float:
    """Average equity of a cell against a random hand, board fixed.

    This is the **benchmark of the experimental design**: it is not enough to believe that the
    diagonal is the strong cell, it has to be computed. A diagonal that was
    not strictly stronger in equity would mean that the design
    measures something other than what is believed — and would make the interaction
    uninterpretable, whatever its sign."""
    realizations = _cell_realizations(hero_ranks, board_ranks, keep, max_realizations)
    if not realizations:
        raise ValueError(f"empty cell: {hero_ranks} / {tuple(board_ranks)}")
    rng = np.random.default_rng(seed)
    values = [
        equity_vs_board(hero, board, n_samples, rng) for hero, board in realizations
    ]
    return float(np.mean(values))


def plan_equities(
    plan: Plan,
    keep: Callable[[Tuple[int, ...], Tuple[int, ...]], bool] = keep_rainbow_offsuit,
    n_samples: int = DEFAULT_CELL_EQUITY_SAMPLES,
    max_realizations: int = DEFAULT_CELL_EQUITY_REALIZATIONS,
    seed: int = CELL_EQUITY_SEED,
) -> Dict[str, object]:
    """The 4 equities of a 2×2 design, and the diagonal − off-diagonal gap.
    `ok` is true if **each** of the two diagonal cells is strictly
    stronger than **each** of the two off-diagonal ones."""
    eq = {
        label: cell_equity(hero, board, keep, n_samples, max_realizations, seed)
        for label, hero, board in plan_cells(plan)
    }
    diag = [eq["diag1"], eq["diag2"]]
    off = [eq["off1"], eq["off2"]]
    return {
        "equities": eq,
        "gap": (sum(diag) - sum(off)) / 2.0,
        "ok": min(diag) > max(off),
    }


# A generic equity cell: (hero ranks, board ranks, `keep`).
EquityCell = Tuple[Tuple[str, str], Tuple[str, ...], Callable]


def equity_gap(
    diag_cells: Sequence[EquityCell],
    off_cells: Sequence[EquityCell],
    n_samples: int = DEFAULT_CELL_EQUITY_SAMPLES,
    max_realizations: int = DEFAULT_CELL_EQUITY_REALIZATIONS,
    seed: int = CELL_EQUITY_SEED,
) -> float:
    """Average equity gap diagonal − off-diagonal, for **any**
    design expressed in cells. This is what makes the five designs of this module
    comparable: a `P(aggressive)` interaction is only readable against
    the real difference in strength that the design brings into play. +0.0005 on a
    made flush (worth +0.66 of equity) and +0.0142 on a straight draw
    (worth only +0.18) cannot be compared in any other way."""
    diag = [
        cell_equity(h, b, k, n_samples, max_realizations, seed) for h, b, k in diag_cells
    ]
    off = [
        cell_equity(h, b, k, n_samples, max_realizations, seed) for h, b, k in off_cells
    ]
    return float(np.mean(diag) - np.mean(off))


def rank_plan_equity_gap(
    ranks: Sequence[str] = RANK_RANKS,
    hero_kicker: str = RANK_HERO_KICKER,
    board_kickers: Tuple[str, str] = RANK_BOARD_KICKERS,
    keep: Callable = keep_rainbow_offsuit,
    turn_card: Optional[str] = None,
    **kwargs,
) -> float:
    """The equity gap that the RANK design brings into play — the upper
    calibration bound (+0.0845 of interaction) set against what it is really worth."""
    diag: List[EquityCell] = []
    off: List[EquityCell] = []
    for x, y in itertools.combinations(ranks, 2):
        boards = {
            r: (r, board_kickers[0], board_kickers[1])
            + ((turn_card,) if turn_card else ())
            for r in (x, y)
        }
        diag += [((x, hero_kicker), boards[x], keep), ((y, hero_kicker), boards[y], keep)]
        off += [((x, hero_kicker), boards[y], keep), ((y, hero_kicker), boards[x], keep)]
    return equity_gap(diag, off, **kwargs)


def suit_grid_equity_gap(
    monotone: bool,
    hero_ranks: Tuple[str, str] = SUIT_HERO_RANKS,
    board_ranks: Tuple[str, str, str] = SUIT_BOARD_RANKS,
    **kwargs,
) -> float:
    """The equity gap that the FLUSH grid brings into play — the lower
    calibration bound (+0.0005). On a monotone board, the diagonal is a
    **made flush**: the equity gap there is of the same order as that of a made
    straight. This is what makes the +0.0005 damning."""
    diag: List[EquityCell] = []
    off: List[EquityCell] = []
    for s1 in SUITS:
        for s2 in SUITS:
            keep = _keep_suit_cell(SUITS.index(s1), SUITS.index(s2), monotone)
            (diag if s1 == s2 else off).append((hero_ranks, board_ranks, keep))
    return equity_gap(diag, off, **kwargs)


# ── 4. The orientation guard ────────────────────────────────────────────────


def check_bb_acts_first(
    path: Path, max_hands: int = 0
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Checks on the data that **the BB speaks first postflop**, instead
    of assuming it — on the exact model of `eval.check_sb_acts_first()`,
    carried over from preflop to the flop.

    On the hands whose postflop segment is exactly
    `b <n> <u> f [SHOWDOWN] <result>` (a single bet, then a fold), the
    bettor is necessarily the winner — a single action took place before the
    fold, so the bettor is also the first to have spoken. If the BB really
    speaks first, its lines (`[HERO] BB`) must win these hands
    **100%** of the time, and the `[HERO] SB` lines **0%** (the SB, who answers,
    never has the initiative of the bet in this pattern).

    Returns `((BB hands won, BB hands examined), (SB hands won, SB hands
    examined))`. `max_hands` caps the number of lines read (0 = the whole
    file)."""
    bb_won = bb_total = sb_won = sb_total = 0
    lines_seen = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            lines_seen += 1
            i = line.find("[FLOP] ")
            if i != -1:
                rest = line[i + len("[FLOP] ") :]
                head = rest.split('"', 1)[0].strip()
                parts = head.split()
                # `<b1> <b2> <b3> b <n> <u> f [SHOWDOWN] <result>`
                if len(parts) >= 9 and parts[3] == "b" and parts[6] == "f" and parts[7] == "[SHOWDOWN]":
                    result = parts[8]
                    if "[HERO] BB " in line:
                        bb_total += 1
                        bb_won += result == "[WIN]"
                    elif "[HERO] SB " in line:
                        sb_total += 1
                        sb_won += result == "[WIN]"
            if max_hands and lines_seen >= max_hands:
                break
    return (bb_won, bb_total), (sb_won, sb_total)


def check_bb_acts_first_turn(
    path: Path, max_hands: int = 0
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """The same orientation guard, **on the turn** — because nothing guarantees a
    priori that the flop's speaking order carries over, and that a turn probe
    written on an assumption would measure the opponent's decision.

    Pattern: `[TURN] <card> b <n> <u> f [SHOWDOWN] <result>` — a single bet
    then a fold, so the bettor is the first to speak **and** the winner.
    Returns `((BB won, BB examined), (SB won, SB examined))`."""
    bb_won = bb_total = sb_won = sb_total = 0
    lines_seen = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            lines_seen += 1
            i = line.find("[TURN] ")
            if i != -1:
                rest = line[i + len("[TURN] ") :]
                head = rest.split('"', 1)[0].strip()
                parts = head.split()
                # `<card> b <n> <u> f [SHOWDOWN] <result>`
                if (
                    len(parts) >= 7
                    and parts[1] == "b"
                    and parts[4] == "f"
                    and parts[5] == "[SHOWDOWN]"
                ):
                    result = parts[6]
                    if "[HERO] BB " in line:
                        bb_total += 1
                        bb_won += result == "[WIN]"
                    elif "[HERO] SB " in line:
                        sb_total += 1
                        sb_won += result == "[WIN]"
            if max_hands and lines_seen >= max_hands:
                break
    return (bb_won, bb_total), (sb_won, sb_total)


# ── Report ──────────────────────────────────────────────────────────────────


def format_orientation(
    counts: Tuple[Tuple[int, int], Tuple[int, int]], street: str = "flop"
) -> List[str]:
    (bb_won, bb_total), (sb_won, sb_total) = counts
    bb_pct = bb_won / bb_total * 100 if bb_total else float("nan")
    sb_pct = sb_won / sb_total * 100 if sb_total else float("nan")
    return [
        f"Orientation guard — hands \"someone bets, the other folds\" on the {street}:",
        f"  [HERO] BB wins {bb_won}/{bb_total} ({bb_pct:.1f}%)",
        f"  [HERO] SB wins {sb_won}/{sb_total} ({sb_pct:.1f}%)",
        f"  (100% / 0% expected if the BB does speak first on the {street} — not assumed)",
    ]


def format_rank_interactions(results: List[Dict[str, object]], label: str) -> List[str]:
    lines = [f"RANK — {len(results)} 2×2 designs ({label})"]
    values = []
    for res in results:
        v = res["interaction"]
        values.append(v)
        lines.append(
            f"  {res['x']}9 / {res['y']}42  interaction = {v:+.4f}  "
            f"(diag {res['diag'][0]:.4f}/{res['diag'][1]:.4f}, "
            f"off {res['off'][0]:.4f}/{res['off'][1]:.4f})"
        )
    arr = np.asarray(values, dtype=float)
    n_pos = int((arr > 0).sum())
    lines.append(
        f"  Summary: mean {arr.mean():+.4f}  [{arr.min():+.4f} ; {arr.max():+.4f}]  "
        f"{n_pos}/{len(arr)} in the right direction (> 0)"
    )
    return lines


def format_suit_grid(grid_result: Dict[str, object], label: str) -> List[str]:
    lines = [f"FLUSH — 4×4 grid ({label})"]
    header = "        " + "  ".join(f"board {s}" for s in SUITS)
    lines.append(header)
    for s1 in SUITS:
        row = "  ".join(f"{grid_result['grid'][(s1, s2)]:.4f}" for s2 in SUITS)
        lines.append(f"  hero {s1}  {row}")
    lines.append(
        f"  diagonal {grid_result['diag_mean']:.4f}   off-diagonal "
        f"{grid_result['off_mean']:.4f}   interaction {grid_result['interaction']:+.4f}"
    )
    lines.append(
        "  row effects (hero)    : "
        + "  ".join(f"{s}={grid_result['row_means'][s]:.4f}" for s in SUITS)
    )
    lines.append(
        "  column effects (board): "
        + "  ".join(f"{s}={grid_result['col_means'][s]:.4f}" for s in SUITS)
    )
    return lines


def format_plan_validation(
    plans: Sequence[Plan], diagonal: str, label: str, equity: bool, **equity_kwargs
) -> Tuple[List[str], bool]:
    """The **validation table of the experimental design**: straight structure
    computed from the rules for each of the 4 cells, dominance, then —
    if `equity` — the real equity of each cell. It is what makes the
    measurement interpretable: without it, an interaction figure does not say what
    it measures."""
    lines = [f"Experimental design validation — {label}"]
    lines.append(
        "  design                            diagonal / off-diag          dom.       "
        + ("equity diag1 diag2 | off1 off2   gap" if equity else "")
    )
    all_ok = True
    gaps: List[float] = []
    for plan in plans:
        check = validate_straight_plan(plan, diagonal)
        hero_a, board_a, hero_b, board_b = plan
        name = (
            f"{''.join(hero_a)}/{''.join(board_a)} x "
            f"{''.join(hero_b)}/{''.join(board_b)}"
        )
        d1, d2 = check["diag1"], check["diag2"]
        struct = (
            "made straight"
            if d1["made"]
            else f"outs {''.join(d1['outs'])}+{''.join(d2['outs'])}"
        )
        dom = check["dominance"]
        dom_txt = (
            f"{dom['diag1']},{dom['diag2']}|{dom['off1']},{dom['off2']}"
        )
        row = f"  {name:33s} {struct:16s} / none   {dom_txt:9s}  "
        if equity:
            eq = plan_equities(plan, **equity_kwargs)
            e = eq["equities"]
            gaps.append(eq["gap"])
            row += (
                f"{e['diag1']:.4f} {e['diag2']:.4f} | {e['off1']:.4f} {e['off2']:.4f}"
                f"   {eq['gap']:+.4f}"
            )
            if not eq["ok"]:
                row += "  <-- DIAGONAL NOT THE STRONGEST"
                all_ok = False
        if not check["ok"]:
            row += "  <-- " + " ; ".join(check["problems"])
            all_ok = False
        lines.append(row)
    if equity and gaps:
        arr = np.asarray(gaps, dtype=float)
        lines.append(
            f"  Equity gap diagonal − off-diagonal: mean {arr.mean():+.4f}  "
            f"[{arr.min():+.4f} ; {arr.max():+.4f}]  {int((arr > 0).sum())}/{len(arr)} > 0"
        )
    lines.append(
        "  Valid designs (disjoint ranks, dead off-diagonal, matched dominance"
        + (", diagonal strictly stronger in equity" if equity else "")
        + f"): {'YES' if all_ok else 'NO'}"
    )
    return lines, all_ok


def format_straight_interactions(
    results: List[Dict[str, object]], label: str
) -> List[str]:
    lines = [f"STRAIGHT — {len(results)} 2×2 designs ({label})"]
    values = []
    for res in results:
        v = res["interaction"]
        values.append(v)
        lines.append(
            f"  {res['label']:31s} interaction = {v:+.4f}  "
            f"(diag {res['diag'][0]:.4f}/{res['diag'][1]:.4f}, "
            f"off {res['off'][0]:.4f}/{res['off'][1]:.4f}, "
            f"n {res['n']['diag1']}/{res['n']['diag2']}/{res['n']['off1']}/{res['n']['off2']})"
        )
    arr = np.asarray(values, dtype=float)
    n_pos = int((arr > 0).sum())
    lines.append(
        f"  Summary: mean {arr.mean():+.4f}  [{arr.min():+.4f} ; {arr.max():+.4f}]  "
        f"{n_pos}/{len(arr)} in the right direction (> 0)"
    )
    return lines


def add_postflop_arguments(parser) -> None:
    """Options of `python -m pokerlm postflop` (declared here, as for
    `eval`/`sample`/`next`, to keep `__main__.py` thin)."""
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="model to probe (default: the latest runs/*/best.pt)",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_VAL_PATH),
        help="corpus for the orientation guard (default: data/val.jsonl)",
    )
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=DEFAULT_MAX_PROMPTS,
        help="cap on prompts averaged per cell (0 = unlimited)",
    )
    parser.add_argument(
        "--context",
        choices=sorted(CONTEXTS),
        default=None,
        help="measure only one preflop context (default: both)",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=("rank", "flush", "straight", "turn"),
        default=("rank", "flush", "straight", "turn"),
        help="report sections to produce (default: all)",
    )
    parser.add_argument(
        "--equity-samples",
        type=int,
        default=DEFAULT_CELL_EQUITY_SAMPLES,
        help="Monte Carlo samples per suit realisation, for the equity "
        "validation table (0 = no equity validation)",
    )
    parser.add_argument(
        "--equity-realizations",
        type=int,
        default=DEFAULT_CELL_EQUITY_REALIZATIONS,
        help="suit realisations sampled per cell for the equity",
    )


def run(args) -> int:
    """`python -m pokerlm postflop` subcommand."""
    from .eval import find_latest_checkpoint
    from .model import load_model

    checkpoint = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint()
    if checkpoint is None or not checkpoint.exists():
        print(
            "No checkpoint: train first (`python -m pokerlm train`) "
            "or pass --checkpoint",
        )
        return 1

    sections = set(args.sections)
    contexts = CONTEXTS if args.context is None else {args.context: CONTEXTS[args.context]}
    equity_kwargs = {
        "n_samples": args.equity_samples,
        "max_realizations": args.equity_realizations,
    }
    use_equity = args.equity_samples > 0

    # The validation tables depend on neither the model nor the corpus: computed
    # (and their verdict known) BEFORE any other output, so that an
    # invalid design triggers a warning at the head of the report rather than an
    # annotation drowned in a table the reader may miss. `all_ok`
    # is not discarded (`lines, _ = ...`): a badly validated design (diagonal not
    # the strongest in equity, or rank shared hero/board) must be visible
    # before anything else is published on that design.
    validation_blocks: List[List[str]] = []
    any_invalid_plan = False
    for key in ("straight", "turn"):
        if key not in sections:
            continue
        names = (
            ("draw", "made") if key == "straight" else ("draw-turn", "made-turn")
        )
        for name in names:
            plans, diagonal = STRAIGHT_PLAN_SETS[name]
            lines, ok = format_plan_validation(
                plans, diagonal, name, use_equity, **equity_kwargs
            )
            validation_blocks.append(lines)
            if not ok:
                any_invalid_plan = True

    if any_invalid_plan:
        print(
            "!!! WARNING: at least one straight experimental design is NOT "
            "valid (diagonal not strictly the strongest in equity, rank "
            "shared hero/board, or unmatched dominance — see 'Valid "
            "designs: NO' in the tables below). The interactions "
            "computed ON THAT DESIGN do not measure what this report claims to "
            "measure. !!!"
        )
        print()

    model = load_model(str(checkpoint), device=args.device)
    prob_fn = model_prob_fn(model, device=args.device)

    print(f"Model       : {checkpoint}")
    sample = f"{POSTFLOP_PREFIX} Kh 9c {LIMP_CONTEXT} [FLOP] 7d 4s 2c"
    ids = encode_prompt(sample)
    print(
        f"Sample prompt: \"{sample}\""
    )
    print(
        f"              first identifier = {ids[0]} ({ID_TO_TOKEN[ids[0]]}), "
        f"last = {ids[-1]} ({ID_TO_TOKEN[ids[-1]]}) — verified, not assumed"
    )
    print()

    data_path = Path(args.data_path)
    if not data_path.exists():
        print(f"(corpus missing: {data_path} — orientation guards not measured)")
    else:
        for line in format_orientation(check_bb_acts_first(data_path), "flop"):
            print(line)
        if "turn" in sections:
            print()
            for line in format_orientation(
                check_bb_acts_first_turn(data_path), "turn"
            ):
                print(line)
    print()

    # The tables already computed above (before the model is loaded) are
    # printed here, at their natural place in the report — never
    # recomputed (the equity, if requested, has a cost we do not pay twice).
    for lines in validation_blocks:
        for line in lines:
            print(line)
        print()

    # The equity gaps depend on neither the model nor the preflop context:
    # computed only once, they give the scale on which the
    # interactions become comparable between designs.
    gaps: Dict[str, float] = {}
    if use_equity:
        if "rank" in sections:
            gaps["RANK pairing — flop"] = rank_plan_equity_gap(
                keep=keep_rainbow_board, **equity_kwargs
            )
        if "flush" in sections:
            gaps["FLUSH made — flop"] = suit_grid_equity_gap(True, **equity_kwargs)
            gaps["FLUSH draw — flop"] = suit_grid_equity_gap(False, **equity_kwargs)
        if "straight" in sections:
            for name, title in (
                ("draw", "STRAIGHT draw — flop"),
                ("made", "STRAIGHT made — flop"),
            ):
                gaps[title] = float(
                    np.mean(
                        [
                            plan_equities(p, **equity_kwargs)["gap"]
                            for p in STRAIGHT_PLAN_SETS[name][0]
                        ]
                    )
                )
        if "turn" in sections:
            for street, turn_card in (("flop", None), ("turn", RANK_TURN_CARD)):
                gaps[f"RANK pairing — {street} (offsuit hero)"] = (
                    rank_plan_equity_gap(
                        keep=keep_rainbow_offsuit, turn_card=turn_card, **equity_kwargs
                    )
                )
            for name, title in (
                ("draw-turn", "STRAIGHT draw — turn"),
                ("made-turn", "STRAIGHT made — turn"),
            ):
                gaps[title] = float(
                    np.mean(
                        [
                            plan_equities(p, **equity_kwargs)["gap"]
                            for p in STRAIGHT_PLAN_SETS[name][0]
                        ]
                    )
                )

    summary: Dict[str, List[Tuple[str, float]]] = {}
    for label, context in contexts.items():
        rows: List[Tuple[str, float]] = []

        if "rank" in sections:
            results = rank_interactions(prob_fn, context, max_prompts=args.max_prompts)
            for line in format_rank_interactions(results, f"context {label}"):
                print(line)
            rows.append(
                ("RANK pairing — flop", float(np.mean([r["interaction"] for r in results])))
            )
            print()

        if "flush" in sections:
            for monotone, variant_label in ((True, "monotone — made flush"), (False, "two-tone — flush draw")):
                grid_result = suit_grid(
                    prob_fn, context, monotone, max_prompts=args.max_prompts
                )
                for line in format_suit_grid(grid_result, f"context {label}, board {variant_label}"):
                    print(line)
                rows.append(
                    (
                        "FLUSH made — flop" if monotone else "FLUSH draw — flop",
                        grid_result["interaction"],
                    )
                )
                print()

        if "straight" in sections:
            for name, title in (
                ("draw", "STRAIGHT draw — flop"),
                ("made", "STRAIGHT made — flop"),
            ):
                results = straight_interactions(
                    prob_fn, STRAIGHT_PLAN_SETS[name][0], context, max_prompts=args.max_prompts
                )
                for line in format_straight_interactions(
                    results, f"context {label}, {name}"
                ):
                    print(line)
                rows.append((title, float(np.mean([r["interaction"] for r in results]))))
                print()

        if "turn" in sections:
            # The same RANK design as on the flop, extended by an inert card: only the
            # context grows. `keep_rainbow_offsuit` on both sides so that
            # the flop/turn comparison is made with a constant instrument.
            for street, turn_card in (("flop", None), ("turn", RANK_TURN_CARD)):
                results = rank_interactions(
                    prob_fn,
                    context,
                    max_prompts=args.max_prompts,
                    keep=keep_rainbow_offsuit,
                    turn_card=turn_card,
                )
                for line in format_rank_interactions(
                    results, f"context {label}, {street}, offsuit hero"
                ):
                    print(line)
                rows.append(
                    (
                        f"RANK pairing — {street} (offsuit hero)",
                        float(np.mean([r["interaction"] for r in results])),
                    )
                )
                print()

            for name, title in (
                ("draw-turn", "STRAIGHT draw — turn"),
                ("made-turn", "STRAIGHT made — turn"),
            ):
                results = straight_interactions(
                    prob_fn, STRAIGHT_PLAN_SETS[name][0], context, max_prompts=args.max_prompts
                )
                for line in format_straight_interactions(
                    results, f"context {label}, {name}"
                ):
                    print(line)
                rows.append((title, float(np.mean([r["interaction"] for r in results]))))
                print()

        summary[label] = rows

    for label, rows in summary.items():
        print(f"Summary — context {label}")
        print(
            "  design                                      interaction   equity gap"
            "       interaction / equity point"
        )
        for title, value in rows:
            gap = gaps.get(title)
            if gap:
                print(
                    f"  {title:42s}    {value:+.4f}        {gap:+.4f}"
                    f"           {value / gap:+.4f}"
                )
            else:
                print(f"  {title:42s}    {value:+.4f}             —                    —")
        print()

    if any_invalid_plan:
        print(
            "!!! At least one straight design was not valid (see the warning "
            "at the head of the report and the 'Valid designs: NO' tables above) — "
            "non-zero exit code. !!!"
        )
        return 1

    return 0


__all__ = [
    "POSTFLOP_PREFIX",
    "LIMP_CONTEXT",
    "RAISE_CONTEXT",
    "CONTEXTS",
    "RANK_RANKS",
    "RANK_HERO_KICKER",
    "RANK_BOARD_KICKERS",
    "SUIT_HERO_RANKS",
    "SUIT_BOARD_RANKS",
    "DEFAULT_FLOP_ACTIONS",
    "RANK_TURN_CARD",
    "STRAIGHT_DRAW_PLANS",
    "STRAIGHT_MADE_PLANS",
    "STRAIGHT_DRAW_TURN_PLANS",
    "STRAIGHT_MADE_TURN_PLANS",
    "STRAIGHT_PLAN_SETS",
    "board_prompts",
    "keep_rainbow_board",
    "keep_rainbow_offsuit",
    "interaction_2x2",
    "rank_interactions",
    "suit_grid",
    "plan_cells",
    "dominance",
    "validate_straight_plan",
    "straight_interactions",
    "cell_equity",
    "plan_equities",
    "equity_gap",
    "rank_plan_equity_gap",
    "suit_grid_equity_gap",
    "check_bb_acts_first",
    "check_bb_acts_first_turn",
    "format_orientation",
    "format_rank_interactions",
    "format_suit_grid",
    "format_plan_validation",
    "format_straight_interactions",
    "add_postflop_arguments",
    "run",
]
