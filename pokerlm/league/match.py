"""The duplicate-deal protocol — **free of any network dependency**: this
module knows neither an LLM client, nor an API key, nor a `usage`, nor a cost.
It only knows an `Agent` (any object exposing `decide(engine, seat)`, the
same signature as `pokerlm.ui.agent.ModelAgent.decide`) and a
`pokerlm.table.engine.Engine`.

# The starting block, and why it is not `--duel`

`pokerlm/ui/selfcheck.py::simulate()` already loops exactly like this:

    engine.start_new_hand()
    while engine.to_act is not None:
        seat = engine.to_act
        decision = agents[seat].decide(engine, seat)

`--duel` (`pokerlm/ui/server.py`) is an HTTP server with two human drivers,
with no model loaded — it does not suit an agent-versus-agent league.
`play_deal`/`play_duplicate` take over the loop of `selfcheck.py`, not the
duel.

# Why a deal is reproducible: the deck depends only on (seed, hand number)

`Engine.__init__(seed)` builds **a single** `random.Random(seed)`;
`start_new_hand()` consumes it only through `shuffle(deck)` — never through the
actions played. A **deal** is therefore a FRESH `Engine(seed=seed)`, played on
a SINGLE hand (`hand_number == 1`, button always at seat 0): replaying the
same `seed` with different agents **always** serves the same cards
(proved by `tests/test_league_match.py`, not assumed).

# `play_duplicate` — the league's statistical unit

The SAME deal, played twice, with seats swapped between roles: `agent_a` is at
seat 0 in the first orientation, at seat 1 in the second. The
variance of the cards cancels out within the pair; the pair's score
for `agent_a` is `duplicate_pair_net_bb(first, second)` — the sum of its net
BB over the two orientations.

# What aborts a deal, and what NEVER aborts it

Only two exceptions abort a deal (`status="aborted"`, the deal
is **logged and excluded** from the ranking, never a crash of the run):

- `pokerlm.ui.agent.PrefixTooLongError` — the CPN prefix exceeds the model's
  context (PokerLM);
- `pokerlm.league.agents.LLMUnavailableError` — the provider keeps failing
  after the retries already attempted by the network client.

An out-of-format response or an illegal token from an `LLMAgent` **never**
raises either of these two exceptions: `pokerlm.league.agents.LLMAgent.decide` absorbs them
internally (retry -> documented fallback, see its docstring) and always returns a
legal `applied`. `play_deal` counts these events (`illegal_response_count`,
`retry_count`, `fallback_count`) by reading `getattr(decision, "stats", None)`
— a deliberate duck type: the free controls (`AlwaysFoldAgent`,
`RandomLegalAgent`) and `PokerLMAgent` have no `stats`, and this module does not
impose one on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Protocol, Tuple

from pokerlm.table.engine import Engine

from .agents import LLMUnavailableError

#: Same infinite-loop guard as `pokerlm/ui/selfcheck.py` — a normal
#: heads-up hand never comes close to its order of magnitude.
MAX_ACTIONS_PER_HAND = 500

#: Offset, in `Engine.cpn_view(seat)`, of the hero's two cards — see
#: `Engine.cpn_view()`: `["[NLH]", "[CASH]", "[200BB]", "[HU]", "[HERO]",
#: position] + hole_cards[seat] + ...`. EXACTLY the same convention as
#: `pokerlm/ui/server.py` (`hero_view[6:8]`, `hole_cards=[engine.cpn_view(seat)[6:8]
#: for seat in (0, 1)]`): read the public state rather than add an accessor
#: to `Engine` (the engine is not modified by the league).
_HOLE_CARDS_OFFSET = 6
_HOLE_CARDS_COUNT = 2

# ── Closed vocabulary ───────────────────────────────────────────────────────────

STATUS_OK = "ok"
STATUS_ABORTED = "aborted"
STATUSES: Tuple[str, ...] = (STATUS_OK, STATUS_ABORTED)

#: `agent_a` at seat 0 (`agent_b` at seat 1).
ORIENTATION_DIRECT = "direct"
#: `agent_a` at seat 1 (`agent_b` at seat 0) — roles swapped.
ORIENTATION_MIRROR = "mirror"
ORIENTATIONS: Tuple[str, ...] = (ORIENTATION_DIRECT, ORIENTATION_MIRROR)

def _aborting_exceptions() -> Tuple[type, ...]:
    """The only TWO exceptions that abort a deal — see the module docstring §.
    Any other exception raised by an `Agent.decide` propagates as is: it would
    be a wiring bug, not a network hazard to absorb. `PrefixTooLongError` lives
    in `pokerlm.ui.agent` (which imports `torch`): imported here at the first
    deal, so that the pure modes of the league never load `torch`."""
    from pokerlm.ui.agent import PrefixTooLongError

    return (PrefixTooLongError, LLMUnavailableError)


class Agent(Protocol):
    """Any object exposing `decide(engine, seat)` — same signature as
    `pokerlm.ui.agent.ModelAgent.decide`. The return value only needs a
    `.applied` attribute (`pokerlm.table.engine.AppliedAction`); an optional
    `.stats` (`pokerlm.league.agents.LLMDecisionStats`) is read if it exists."""

    def decide(self, engine: Engine, seat: int) -> Any: ...


@dataclass(frozen=True)
class ActionLogEntry:
    """One line of a deal's history: the seat that acted, the token
    ACTUALLY applied (`AppliedAction.token` — after clamping, never the raw
    response), the street and the pot **before** the action."""

    seat: int
    token: str
    street: str
    pot_bb: float


@dataclass
class DealResult:
    """The result of ONE deal (`play_deal`) — pure, serialisable, with nothing
    depending on the network (module docstring §)."""

    seed: int
    orientation: str
    hole_cards: List[List[str]]  # indexed by seat — see `_HOLE_CARDS_OFFSET`
    board: List[str]
    action_log: List[ActionLogEntry]
    net_bb: List[float]
    winner_seat: Optional[int]
    went_to_showdown: bool
    cpn_lines: List[str]  # indexed by seat — see `Engine.cpn_view`
    illegal_response_count: int = 0
    retry_count: int = 0
    fallback_count: int = 0
    status: str = STATUS_OK
    abort_reason: Optional[str] = None


def play_deal(
    seed: int,
    agents: Mapping[int, Agent],
    *,
    orientation: str = ORIENTATION_DIRECT,
) -> DealResult:
    """Plays ONE hand on a FRESH `Engine(seed=seed)` (module docstring §:
    the deck depends only on `(seed, hand number)`, never on the actions —
    a deal is always `hand_number == 1`).

    If an agent exposes `reset_for_deal(seed)` (see
    `pokerlm.league.agents.PokerLMAgent`), it is called for EACH seat,
    before `start_new_hand()` — this is what gives PokerLM the same sampling
    stream against all the models on a given deal. The
    other agents (controls, `LLMAgent`) do not need this hook and do not
    expose it.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError(f"unknown orientation: {orientation!r} (expected {ORIENTATIONS})")

    for agent in agents.values():
        reset = getattr(agent, "reset_for_deal", None)
        if reset is not None:
            reset(seed)

    engine = Engine(seed=seed)
    engine.start_new_hand()

    action_log: List[ActionLogEntry] = []
    illegal_response_count = 0
    retry_count = 0
    fallback_count = 0
    status = STATUS_OK
    abort_reason: Optional[str] = None

    try:
        steps = 0
        while engine.to_act is not None:
            seat = engine.to_act
            street = engine.street
            pot_bb = engine.snapshot(seat).pot_bb
            decision = agents[seat].decide(engine, seat)
            action_log.append(
                ActionLogEntry(seat=seat, token=decision.applied.token, street=street, pot_bb=pot_bb)
            )
            stats = getattr(decision, "stats", None)
            if stats is not None:
                illegal_response_count += stats.illegal_responses
                retry_count += stats.retries
                fallback_count += stats.fallbacks
            steps += 1
            assert steps < MAX_ACTIONS_PER_HAND, "suspicious betting loop"
    except _aborting_exceptions() as exc:
        status = STATUS_ABORTED
        abort_reason = f"{exc.__class__.__name__}: {exc}"

    # `cpn_view`/`board`/the hero's cards stay readable even on an
    # interrupted hand (`Engine.cpn_view` only requires `_hand is not None`,
    # never `finished`) — the aborted deal can still be logged, only its
    # playing result (net/winner/showdown) cannot.
    hole_cards = [
        list(engine.cpn_view(seat)[_HOLE_CARDS_OFFSET : _HOLE_CARDS_OFFSET + _HOLE_CARDS_COUNT])
        for seat in (0, 1)
    ]
    board = list(engine.board)
    cpn_lines = [" ".join(engine.cpn_view(seat)) for seat in (0, 1)]

    if status == STATUS_OK:
        net_bb = list(engine.net_bb)
        winner_seat = engine.winner_seat
        went_to_showdown = engine.went_to_showdown
    else:
        net_bb = [0.0, 0.0]
        winner_seat = None
        went_to_showdown = False

    return DealResult(
        seed=seed,
        orientation=orientation,
        hole_cards=hole_cards,
        board=board,
        action_log=action_log,
        net_bb=net_bb,
        winner_seat=winner_seat,
        went_to_showdown=went_to_showdown,
        cpn_lines=cpn_lines,
        illegal_response_count=illegal_response_count,
        retry_count=retry_count,
        fallback_count=fallback_count,
        status=status,
        abort_reason=abort_reason,
    )


def play_duplicate(seed: int, agent_a: Agent, agent_b: Agent) -> Tuple[DealResult, DealResult]:
    """The SAME deal (`seed`), played twice, with seats swapped between
    roles — `agent_a` at seat 0 then at seat 1. Returns `(direct, mirror)`: see
    `duplicate_pair_net_bb` for the pair's score."""
    first = play_deal(seed, {0: agent_a, 1: agent_b}, orientation=ORIENTATION_DIRECT)
    second = play_deal(seed, {0: agent_b, 1: agent_a}, orientation=ORIENTATION_MIRROR)
    return first, second


def duplicate_pair_net_bb(first: DealResult, second: DealResult) -> float:
    """Net BB of `agent_a` over the duplicate pair `(first, second)` produced
    by `play_duplicate` — the league's statistical unit (module docstring
    §): `first.net_bb[0]` (agent_a at seat 0) + `second.net_bb[1]`
    (agent_a at seat 1). An `aborted` orientation contributes `0.0` there (see
    `DealResult.net_bb` on abort), never a fabricated value."""
    return first.net_bb[0] + second.net_bb[1]


__all__ = [
    "MAX_ACTIONS_PER_HAND",
    "STATUS_OK",
    "STATUS_ABORTED",
    "STATUSES",
    "ORIENTATION_DIRECT",
    "ORIENTATION_MIRROR",
    "ORIENTATIONS",
    "Agent",
    "ActionLogEntry",
    "DealResult",
    "play_deal",
    "play_duplicate",
    "duplicate_pair_net_bb",
]
