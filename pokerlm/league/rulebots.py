"""Three rule-based opponents for the league — `tight-passive`, `tight-aggressive`, `maniac`.

A rule-based seat plays a fixed, public rule set: no model, no network, no `torch`,
nothing learned. The module is pure (numpy only) and deterministic: the same seed
gives the same hand, whatever happened on the previous deals.

# The rules

*Preflop* — a frozen table of the 169 hands ranked by their equity against a random
hand (`PREFLOP_EQUITY`, produced once by `pokerlm.equity.hand_equities()` at its
defaults and pasted here, never recomputed at import). `preflop_range(t)` is the
longest prefix of the ranking whose cumulated combinations stay within `t * 1326`.
The small blind raises to `OPEN_TO_BB` with `preflop_range(sb_raise)`, otherwise calls
with `preflop_range(open)`, otherwise folds; the big blind after a limp re-raises with
`preflop_range(reraise)` and otherwise checks; facing a raise, a profile re-raises
with `preflop_range(reraise)`, calls with `preflop_range(continue)`, folds the rest.

*Postflop* — the equity against a uniformly drawn hand, by Monte Carlo
(`mc_samples` draws, the very draws of `pokerlm.equity.equity_vs_board`), compared with
the pot odds `to_call / (pot + to_call)`: raise for value above `value_raise`, call above
the pot odds plus `call_margin`, otherwise bluff-raise with probability `bluff`, otherwise
fold; without a bet, bet for value above `value`, otherwise bluff-bet with probability
`bluff`, otherwise check. A seat never folds when there is nothing to call.

*Sizes* — a target (a multiple of the amount to call or a fraction of the pot) is
snapped to the closest legal bucket by absolute distance, ties going to the smaller
amount; a target at or above the street cap is an all-in; no legal bucket under the cap
means that the raise is impossible and the next rule applies. A seat raises at most
`MAX_BOT_RAISES` times per street.

# What a seat may know

`view_of` reads, through the acting seat's own entry points only, the seat's CPN view
(position and hole cards), the board, the street, the legal tokens and four public
quantities of the snapshot (`pot_bb`, `to_call_bb`, `call_target_bb`, `street_cap_bb`).
The opponent's cards, the stacks and the street bets are never read.

# Two evaluators, one answer

The evaluator is chosen at construction: the C library when `pokerlm.eval7_c` is
available, the numpy one otherwise. Both draw exactly like `equity_vs_board` and
compare hands by order only (the C classes are inverted: 1 is the best hand), so they
give the same equity and the same decisions. A journal is replayed on the machine that
played it: the order inside `numpy.argpartition` is not guaranteed across CPUs and
numpy builds.

# Randomness

`reset_for_deal(seed)` derives two independent streams from
`SeedSequence([seed, index of the profile])`: one for the Monte Carlo draws, one for the
bluff draws (drawn only when the bluff test is reached).
"""

from __future__ import annotations

import functools
import hashlib
import json
import random
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from pokerlm import eval7_c
from pokerlm.equity import canonical_hand_of, canonical_hands, card_index, equity_vs_board, hand_combos
from pokerlm.table.engine import AppliedAction, Engine
from pokerlm.table.sizing import token_to_amount_bb

#: Closed vocabulary of the profiles; the position in this tuple seeds the streams.
PROFILES: Tuple[str, ...] = ("tight-passive", "tight-aggressive", "maniac")

#: Closed vocabulary of `RuleBotDecision.reason`.
REASONS: Tuple[str, ...] = (
    "preflop-raise", "preflop-call", "preflop-check", "preflop-fold",
    "value-bet", "value-raise", "pot-odds-call", "pot-odds-fold", "bluff", "check",
)

#: Total of the starting-hand combinations (52 choose 2).
TOTAL_COMBOS = 1326

#: Preflop open (and the target of a small-blind raise), in big blinds.
OPEN_TO_BB = 2.5

#: A seat raises at most this many times on one street (then the next rule applies).
MAX_BOT_RAISES = 3

_EPS = 1e-9

#: The frozen parameters of the three profiles (the `open` / `continue` / `reraise` /
#: `sb_raise` cells are shares of the 1326 combinations; `value`, `value_raise`,
#: `call_margin`, `bluff` are equities / margins / probabilities).
PROFILE_PARAMS: Dict[str, Dict[str, float]] = {
    "tight-passive": {
        "open": 0.20, "continue": 0.12, "reraise": 0.03, "sb_raise": 0.03, "value": 0.75, "value_raise": 0.90,
        "call_margin": 0.05, "bluff": 0.00, "bet_pot_fraction": 0.50, "raise_multiple": 2.5, "mc_samples": 1000,
    },
    "tight-aggressive": {
        "open": 0.30, "continue": 0.15, "reraise": 0.08, "sb_raise": 0.30, "value": 0.62, "value_raise": 0.62,
        "call_margin": 0.00, "bluff": 0.10, "bet_pot_fraction": 0.66, "raise_multiple": 3.0, "mc_samples": 1000,
    },
    "maniac": {
        "open": 0.85, "continue": 0.60, "reraise": 0.35, "sb_raise": 0.85, "value": 0.50, "value_raise": 0.50,
        "call_margin": -0.10, "bluff": 0.35, "bet_pot_fraction": 1.00, "raise_multiple": 3.5, "mc_samples": 1000,
    },
}

#: Equity of each of the 169 starting hands against a random hand: `hand_equities()` at its
#: defaults (25 000 draws, seed 20260730), numpy 2.5.5, full precision. Frozen: the cuts of
#: `preflop_range` depend on it, so it is never recomputed.
PREFLOP_EQUITY: Dict[str, float] = {
    "AA": 0.85116, "AKs": 0.6734, "AQs": 0.66172,
    "AJs": 0.65506, "ATs": 0.6443, "A9s": 0.63018,
    "A8s": 0.6228, "A7s": 0.60724, "A6s": 0.59178,
    "A5s": 0.5987, "A4s": 0.59076, "A3s": 0.58084,
    "A2s": 0.57742, "AKo": 0.65476, "KK": 0.82226,
    "KQs": 0.6354, "KJs": 0.62132, "KTs": 0.62066,
    "K9s": 0.59958, "K8s": 0.58448, "K7s": 0.5768,
    "K6s": 0.5693, "K5s": 0.56264, "K4s": 0.5496,
    "K3s": 0.54518, "K2s": 0.53302, "AQo": 0.64844,
    "KQo": 0.6189, "QQ": 0.79964, "QJs": 0.59718,
    "QTs": 0.59174, "Q9s": 0.57454, "Q8s": 0.56032,
    "Q7s": 0.54484, "Q6s": 0.53346, "Q5s": 0.52876,
    "Q4s": 0.5179, "Q3s": 0.50718, "Q2s": 0.5003,
    "AJo": 0.63718, "KJo": 0.60634, "QJo": 0.57992,
    "JJ": 0.7801, "JTs": 0.57658, "J9s": 0.55126,
    "J8s": 0.53822, "J7s": 0.51994, "J6s": 0.5024,
    "J5s": 0.49916, "J4s": 0.49394, "J3s": 0.4785,
    "J2s": 0.4748, "ATo": 0.62938, "KTo": 0.59772,
    "QTo": 0.57306, "JTo": 0.55172, "TT": 0.75,
    "T9s": 0.53824, "T8s": 0.524, "T7s": 0.50846,
    "T6s": 0.49024, "T5s": 0.47852, "T4s": 0.46598,
    "T3s": 0.45698, "T2s": 0.45144, "A9o": 0.60498,
    "K9o": 0.57758, "Q9o": 0.5568, "J9o": 0.52932,
    "T9o": 0.51182, "99": 0.71756, "98s": 0.50374,
    "97s": 0.49286, "96s": 0.47304, "95s": 0.4544,
    "94s": 0.4396, "93s": 0.43304, "92s": 0.42384,
    "A8o": 0.60186, "K8o": 0.55968, "Q8o": 0.52782,
    "J8o": 0.51574, "T8o": 0.4909, "98o": 0.48342,
    "88": 0.69134, "87s": 0.48388, "86s": 0.4645,
    "85s": 0.44922, "84s": 0.42954, "83s": 0.41128,
    "82s": 0.39778, "A7o": 0.58742, "K7o": 0.54692,
    "Q7o": 0.51752, "J7o": 0.49778, "T7o": 0.47942,
    "97o": 0.4664, "87o": 0.45062, "77": 0.66258,
    "76s": 0.45724, "75s": 0.4371, "74s": 0.41882,
    "73s": 0.40002, "72s": 0.38408, "A6o": 0.57164,
    "K6o": 0.54648, "Q6o": 0.51128, "J6o": 0.4737,
    "T6o": 0.46126, "96o": 0.44356, "86o": 0.43464,
    "76o": 0.4285, "66": 0.63304, "65s": 0.42994,
    "64s": 0.41348, "63s": 0.3942, "62s": 0.3715,
    "A5o": 0.5745, "K5o": 0.5362, "Q5o": 0.50464,
    "J5o": 0.47302, "T5o": 0.44002, "95o": 0.42896,
    "85o": 0.41728, "75o": 0.4027, "65o": 0.40348,
    "55": 0.60232, "54s": 0.41252, "53s": 0.39756,
    "52s": 0.37834, "A4o": 0.57078, "K4o": 0.52258,
    "Q4o": 0.49678, "J4o": 0.46032, "T4o": 0.42984,
    "94o": 0.40288, "84o": 0.39146, "74o": 0.3789,
    "64o": 0.3765, "54o": 0.3797, "44": 0.56776,
    "43s": 0.38822, "42s": 0.36544, "A3o": 0.56444,
    "K3o": 0.51344, "Q3o": 0.48682, "J3o": 0.45138,
    "T3o": 0.42078, "93o": 0.401, "83o": 0.37298,
    "73o": 0.37052, "63o": 0.35794, "53o": 0.36284,
    "43o": 0.34996, "33": 0.5334, "32s": 0.36176,
    "A2o": 0.55148, "K2o": 0.51014, "Q2o": 0.46982,
    "J2o": 0.4436, "T2o": 0.41992, "92o": 0.39026,
    "82o": 0.3711, "72o": 0.34448, "62o": 0.3445,
    "52o": 0.34204, "42o": 0.3328, "32o": 0.32294,
    "22": 0.50334,
}

#: The 169 hands, best first: by decreasing equity, ties by their rank in `canonical_hands()`.
PREFLOP_RANKING: Tuple[str, ...] = tuple(
    hand
    for _rank, hand in sorted(
        ((-PREFLOP_EQUITY[hand], position), hand) for position, hand in enumerate(canonical_hands())
    )
)

_COMBOS: Dict[str, int] = {hand: len(hand_combos(hand)) for hand in PREFLOP_RANKING}


def params_sha256() -> str:
    """SHA-256 of everything that decides what a profile plays: the parameters, the frozen
    preflop table and the two constants. Recorded with every journal and in the pre-registration."""
    payload = json.dumps(
        {
            "params": PROFILE_PARAMS,
            "preflop_equity": PREFLOP_EQUITY,
            "open_to_bb": OPEN_TO_BB,
            "max_bot_raises": MAX_BOT_RAISES,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=None)
def preflop_range(share: float) -> Tuple[str, ...]:
    """The longest prefix of `PREFLOP_RANKING` whose cumulated combinations (pair 6, suited 4,
    offsuit 12) stay at or under `share * 1326`."""
    limit = share * TOTAL_COMBOS
    cumulated = 0
    hands = []
    for hand in PREFLOP_RANKING:
        cumulated += _COMBOS[hand]
        if cumulated > limit:
            break
        hands.append(hand)
    return tuple(hands)


@functools.lru_cache(maxsize=None)
def _range_members(share: float) -> frozenset:
    return frozenset(preflop_range(share))


def _check_profile(profile: object) -> None:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile!r} (expected among {PROFILES})")


# ── What a seat sees ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BotView:
    """Everything a rule-based seat decides on. `bot_raises` is the number of raises the seat
    already made on this street (kept by the agent, 0 when a view is built by `view_of`)."""

    position: str
    hole_cards: Tuple[str, str]
    board_cards: Tuple[str, ...]
    street: str
    legal_tokens: Tuple[str, ...]
    pot_bb: float
    to_call_bb: float
    call_target_bb: float
    street_cap_bb: float
    bot_raises: int = 0


def view_of(engine: Engine, seat: int) -> BotView:
    """The view of `seat`, built from its own entry points only (module docstring)."""
    cpn = engine.cpn_view(seat)
    board = tuple(engine.board)
    street = engine.street
    legal = tuple(engine.legal_actions(seat))
    snapshot = engine.snapshot(seat)
    return BotView(
        position=cpn[5],
        hole_cards=(cpn[6], cpn[7]),
        board_cards=board,
        street=street,
        legal_tokens=legal,
        pot_bb=float(snapshot.pot_bb),
        to_call_bb=float(snapshot.to_call_bb),
        call_target_bb=float(snapshot.call_target_bb),
        street_cap_bb=float(snapshot.street_cap_bb),
    )


# ── The rules (pure) ──────────────────────────────────────────────────────────


def _aggressive_token(view: BotView, target_bb: float) -> Optional[str]:
    """The legal bet/raise token closest to `target_bb` (a street total), or `None` when no
    aggression is possible: the cap of raises is reached, or no bucket fits under the street cap."""
    if view.bot_raises >= MAX_BOT_RAISES:
        return None
    if target_bb >= view.street_cap_bb - _EPS:
        return "a" if "a" in view.legal_tokens else None
    sized = [token for token in view.legal_tokens if token.startswith(("b_", "r_"))]
    if not sized:
        return None
    amounts = {
        token: token_to_amount_bb(
            token, pot_bb=view.pot_bb, to_call_bb=view.to_call_bb, bb_stack=view.street_cap_bb
        )
        for token in sized
    }
    return min(sized, key=lambda token: (round(abs(amounts[token] - target_bb), 9), amounts[token]))


def _passive_token(view: BotView) -> str:
    return "x" if "x" in view.legal_tokens else "c"


def _choose_preflop(view: BotView, params: Dict[str, float]) -> Tuple[str, str]:
    hand = canonical_hand_of(*view.hole_cards)
    facing = view.to_call_bb > _EPS
    raise_to = params["raise_multiple"] * view.call_target_bb
    if view.position == "SB" and abs(view.call_target_bb - 1.0) <= _EPS:
        # The small blind, nobody has raised yet.
        if hand in _range_members(params["sb_raise"]):
            token = _aggressive_token(view, OPEN_TO_BB)
            if token is not None:
                return token, "preflop-raise"
        if hand in _range_members(params["open"]):
            return "c", "preflop-call"
        return "f", "preflop-fold"
    if hand in _range_members(params["reraise"]):
        token = _aggressive_token(view, raise_to)
        if token is not None:
            return token, "preflop-raise"
    if not facing:
        # The big blind after a limp: nothing to call, never a fold.
        return _passive_token(view), "preflop-check"
    if hand in _range_members(params["continue"]):
        return "c", "preflop-call"
    return "f", "preflop-fold"


def _choose_postflop(
    view: BotView, params: Dict[str, float], equity: float, draw: Callable[[], float]
) -> Tuple[str, str]:
    if view.to_call_bb > _EPS:
        pot_odds = view.to_call_bb / (view.pot_bb + view.to_call_bb)
        if equity >= params["value_raise"]:
            token = _aggressive_token(view, params["raise_multiple"] * view.call_target_bb)
            if token is not None:
                return token, "value-raise"
        if equity >= pot_odds + params["call_margin"]:
            return "c", "pot-odds-call"
        if draw() < params["bluff"]:
            token = _aggressive_token(view, params["raise_multiple"] * view.call_target_bb)
            if token is not None:
                return token, "bluff"
        return "f", "pot-odds-fold"
    bet_to = params["bet_pot_fraction"] * view.pot_bb
    if equity >= params["value"]:
        token = _aggressive_token(view, bet_to)
        if token is not None:
            return token, "value-bet"
    if draw() < params["bluff"]:
        token = _aggressive_token(view, bet_to)
        if token is not None:
            return token, "bluff"
    return _passive_token(view), "check"


def _choose(view: BotView, profile: str, equity: float, draw: Callable[[], float]) -> Tuple[str, str]:
    _check_profile(profile)
    params = PROFILE_PARAMS[profile]
    if view.street == "PREFLOP":
        return _choose_preflop(view, params)
    return _choose_postflop(view, params, equity, draw)


def choose_action(view: BotView, profile: str, equity: float, u: float) -> Tuple[str, str]:
    """The pure core: `(token, reason)` for `profile` on `view`, given the equity of the hand and
    a uniform draw `u` in [0, 1) (read only when the bluff test is reached). Preflop the equity
    is ignored (the frozen table decides)."""
    return _choose(view, profile, equity, lambda: u)


# ── The seat ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RuleBotDecision:
    """What `RuleBotAgent.decide` returns: `applied` is what reached the engine."""

    acting_seat: int
    applied: AppliedAction
    reason: str


def _monte_carlo_equity_c(hero: Tuple[int, int], board: list, n_samples: int, rng: np.random.Generator) -> float:
    """`equity_vs_board` with the C evaluator: the same draws, the same tie rule. The C classes are
    inverted (1 is the best hand), so a win is a smaller class."""
    known = list(hero) + board
    deck = np.array([c for c in range(52) if c not in known], dtype=np.int64)
    n_needed = 2 + (5 - len(board))
    draws = rng.random((n_samples, deck.size))
    picked = deck[np.argpartition(draws, n_needed, axis=1)[:, :n_needed]]
    fixed = np.repeat(np.array(board, dtype=np.int64)[None, :], n_samples, axis=0)
    full_board = np.concatenate([fixed, picked[:, 2:]], axis=1)
    hero7 = np.concatenate([np.repeat(np.array(hero, dtype=np.int64)[None, :], n_samples, axis=0), full_board], axis=1)
    villain7 = np.concatenate([picked[:, :2], full_board], axis=1)
    hero_class = eval7_c.eval7_c(hero7)
    villain_class = eval7_c.eval7_c(villain7)
    wins = np.count_nonzero(hero_class < villain_class)
    ties = np.count_nonzero(hero_class == villain_class)
    return (wins + 0.5 * ties) / n_samples


class RuleBotAgent:
    """A seat of the league playing `profile`. Same `decide(engine, seat)` signature as the other
    seats; `reset_for_deal(seed)` must come first (`play_deal` calls it)."""

    def __init__(self, profile: str) -> None:
        _check_profile(profile)
        self.profile = profile
        #: `"c"` when the C library is available at construction, `"numpy"` otherwise.
        self.evaluator = "c" if eval7_c.is_available() else "numpy"
        self._np: Optional[np.random.Generator] = None
        self._py: Optional[random.Random] = None
        self._street: Optional[str] = None
        self._raises = 0

    def reset_for_deal(self, seed: int) -> None:
        ss_np, ss_py = np.random.SeedSequence([seed, PROFILES.index(self.profile)]).spawn(2)
        self._np = np.random.default_rng(ss_np)
        self._py = random.Random(int(ss_py.generate_state(1, dtype=np.uint64)[0]))
        self._street = None
        self._raises = 0

    def _equity(self, view: BotView) -> float:
        if view.street == "PREFLOP":
            return PREFLOP_EQUITY[canonical_hand_of(*view.hole_cards)]
        hero = (card_index(view.hole_cards[0]), card_index(view.hole_cards[1]))
        board = [card_index(card) for card in view.board_cards]
        samples = int(PROFILE_PARAMS[self.profile]["mc_samples"])
        if self.evaluator == "c":
            return _monte_carlo_equity_c(hero, board, samples, self._np)
        return equity_vs_board(hero, board, samples, self._np)

    def decide(self, engine: Engine, seat: int) -> RuleBotDecision:
        if self._np is None or self._py is None:
            raise RuntimeError(
                "RuleBotAgent.decide() called without a prior reset_for_deal(seed) — "
                "pokerlm.league.match.play_deal calls it before every deal"
            )
        view = view_of(engine, seat)
        if view.street != self._street:
            self._street, self._raises = view.street, 0
        view = replace(view, bot_raises=self._raises)
        equity = self._equity(view)
        # The bluff draw is consumed only when the bluff test is reached: a dry run of the rules finds out.
        reached = []
        _choose(view, self.profile, equity, lambda: reached.append(True) or 1.0)
        u = self._py.random() if reached else 1.0
        token, reason = choose_action(view, self.profile, equity, u)
        applied = engine.apply_action(token)
        if applied.kind == "raise" or (applied.kind == "allin" and "c" in view.legal_tokens):
            self._raises += 1
        return RuleBotDecision(acting_seat=seat, applied=applied, reason=reason)


__all__ = [
    "MAX_BOT_RAISES",
    "OPEN_TO_BB",
    "PREFLOP_EQUITY",
    "PREFLOP_RANKING",
    "PROFILES",
    "PROFILE_PARAMS",
    "REASONS",
    "BotView",
    "RuleBotAgent",
    "RuleBotDecision",
    "choose_action",
    "params_sha256",
    "preflop_range",
    "view_of",
]
