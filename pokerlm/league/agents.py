"""The four playable seats of the league — all expose the same signature
`decide(engine, seat) -> <object carrying .applied>` as
`pokerlm.ui.agent.ModelAgent.decide` (same signature, same returned object).

- `LLMAgent`: the seat driven by a remote LLM, through the common interface
  `pokerlm.llm.client` (`complete(prompt_system, prompt_user, *, max_tokens,
  stop=None) -> Completion`). **Strict** parsing: the response must be
  exactly one legal token after `strip()`. An out-of-format response (including
  an **empty** one — measured during tuning: `deepseek-v4-flash` and
  `qwen/qwen3.7-flash` reason by default and return an empty text at a short
  `max_tokens`) triggers **one** retry with a format reminder, then
  a **documented fallback** (first legal token in the order `x` -> `c` -> `f`).
  Every fallback and every out-of-format response is **counted**, never
  silent — a model unable to answer must be visible in the
  ranking.
- `PokerLMAgent`: wraps `pokerlm.ui.agent.ModelAgent`, `device="cpu"`,
  rebuilt from scratch **on every deal** (`reset_for_deal`) with a seed
  derived from the deal — this is what guarantees that PokerLM faces all the
  models with the same sampling stream on a given deal.
- `AlwaysFoldAgent` / `RandomLegalAgent`: free controls (no network
  call), following the "always fold = 16/52" pattern of `pokerlm/bench/bench_easy.py` —
  they calibrate the ranking from below and against pure chance.

`max_tokens` is a **parameter** of `LLMAgent`, never a hard-coded constant:
two of the eight models return an empty text when `max_tokens` is too
short — it is the calibration on a real measurement that sets this value, not this
module.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from pokerlm.table.engine import AppliedAction, Engine

from .prompt import SYSTEM_PROMPT, render_user_prompt

if TYPE_CHECKING:
    from pokerlm.model import PokerGPT
    from pokerlm.ui.agent import ModelAgent, ModelDecision

# `pokerlm.ui.agent` (hence `torch`) is imported only where PokerLM really plays
# (`PokerLMAgent`): every other path of the league — the pure `--report`,
# `--verify-journals` and `--estimate` modes, the free controls, the network
# agent — must stay importable without `torch`.

#: Expected response: a single CPN token — short by nature. Remains a
#: constructor PARAMETER (never hard-coded here): see the module docstring §.
DEFAULT_MAX_TOKENS = 16

#: Length cap of the raw answer kept in a call record (the bench journals the
#: answer verbatim, never masked, never longer than this).
RAW_TEXT_MAX_CHARS = 200

#: Closed vocabulary of a call record's `outcome`: the answer was a legal token
#: (`ok`), it was not and a retry follows (`off_format`), it was not after the
#: retry and the documented fallback applies (`fallback`), or the provider
#: returned no answer at all (`error`).
CALL_OUTCOMES: Tuple[str, ...] = ("ok", "off_format", "fallback", "error")

#: Priority order of the documented fallback of an `LLMAgent` unable to produce
#: a legal token after its retry — closed vocabulary of this module.
FALLBACK_PRIORITY: Tuple[str, ...] = ("x", "c", "f")
# Frozen verbatim in French: sent to the models on the 2nd attempt, it is part of the measured prompt.
_FORMAT_REMINDER = (
    "Rappel : ta réponse précédente n'était pas un des tokens légaux listés "
    "(ou était vide). Réponds par EXACTEMENT un token de la liste ci-dessus, "
    "rien d'autre — pas de ponctuation, pas d'explication, pas de retour à la ligne."
)


class LLMUnavailableError(RuntimeError):
    """Raised by `LLMAgent.decide` when the `Completion` still carries
    `raw_error` after the retries already attempted BY THE CLIENT
    (429/5xx/timeout, see `pokerlm.llm.client` — three internal attempts).
    This is the ONLY error that `pokerlm.league.match.play_deal` treats as
    a deal abort (together with `pokerlm.ui.agent.PrefixTooLongError`, and nothing
    else). A merely out-of-format response (empty text or not a
    legal token) is NEVER part of it: it always follows the retry ->
    fallback path, never an abort (see the module docstring §)."""


@dataclass
class LLMDecisionStats:
    """Counters of ONE `LLMAgent` decision — aggregated by
    `pokerlm.league.match.play_deal` over the whole deal."""

    illegal_responses: int = 0
    retries: int = 0
    fallbacks: int = 0


@dataclass
class LLMDecision:
    """The result of `LLMAgent.decide` — `applied` is what reached the
    engine (always a legal token, never the raw response)."""

    seat: int
    applied: AppliedAction
    stats: LLMDecisionStats = field(default_factory=LLMDecisionStats)


def _parse_strict(text: Optional[str], legal_tokens: frozenset) -> Optional[str]:
    """`None` if `text` (after `strip()`) is not EXACTLY one of the
    `legal_tokens` — an empty text or `None` counts as out-of-format,
    never as a crash (see the module docstring §)."""
    candidate = (text or "").strip()
    return candidate if candidate in legal_tokens else None


def _fallback_token(legal_tokens) -> str:
    """First legal token in `FALLBACK_PRIORITY`. `legal_tokens` always contains
    at least `'f'` (see `Engine.legal_actions`) — the final safety net should
    therefore never be exercised in practice, but stays explicit rather
    than assuming an iteration order."""
    legal_set = set(legal_tokens)
    for token in FALLBACK_PRIORITY:
        if token in legal_set:
            return token
    return next(iter(legal_tokens))


class LLMAgent:
    """The seat driven by a remote LLM — same `decide(engine,
    seat)` signature as `pokerlm.ui.agent.ModelAgent.decide` (module docstring §)."""

    def __init__(
        self,
        client,
        model: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        on_usage: Optional[Callable[[Dict[str, int]], None]] = None,
        record_calls: bool = False,
    ) -> None:
        """`on_usage`, if given, is called after EVERY network call
        (success or failure — `Completion.usage` is then all zeros) with the
        provider's normalised `usage`. It is the hook that
        `pokerlm.league.run` uses to feed a per-provider `BudgetTracker`
        without making `DealResult` carry the network cost, which
        stays pure (see `pokerlm.league.match`).

        `record_calls=True` (the bench) keeps one record per network call —
        seat, street, usage, latency, returned model, stop reason, block types,
        outcome and the raw answer (verbatim, at most `RAW_TEXT_MAX_CHARS`
        characters) — until `drain_calls()` hands them over. Off by default: a
        legacy league run keeps nothing."""
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._on_usage = on_usage
        self._record_calls = record_calls
        self._calls: List[dict] = []

    @property
    def model(self) -> str:
        return self._model

    def drain_calls(self) -> List[dict]:
        """The call records accumulated since the last drain (oldest first),
        and forget them. Always `[]` without `record_calls=True`."""
        calls, self._calls = self._calls, []
        return calls

    def decide(self, engine: Engine, seat: int) -> LLMDecision:
        legal_tokens = engine.legal_actions(seat)
        if not legal_tokens:
            raise RuntimeError(
                "no legal action — inconsistent engine (to_act without legal_actions)"
            )
        legal_set = frozenset(legal_tokens)
        prompt_user = render_user_prompt(engine, seat)

        stats = LLMDecisionStats()
        first = self._complete(prompt_user, remind=False, seat=seat, street=engine.street)
        token = _parse_strict(first.text, legal_set)
        if token is None:
            stats.illegal_responses += 1
            stats.retries += 1
            self._set_outcome("off_format")
            second = self._complete(prompt_user, remind=True, seat=seat, street=engine.street)
            token = _parse_strict(second.text, legal_set)
            if token is None:
                stats.illegal_responses += 1
                token = _fallback_token(legal_tokens)
                stats.fallbacks += 1
                self._set_outcome("fallback")

        applied = engine.apply_action(token)
        return LLMDecision(seat=seat, applied=applied, stats=stats)

    def _set_outcome(self, outcome: str) -> None:
        if self._record_calls and self._calls:
            self._calls[-1]["outcome"] = outcome

    def _complete(self, prompt_user: str, *, remind: bool, seat: int = 0, street: str = ""):
        system = SYSTEM_PROMPT if not remind else f"{SYSTEM_PROMPT}\n\n{_FORMAT_REMINDER}"
        completion = self._client.complete(system, prompt_user, max_tokens=self._max_tokens)
        if self._record_calls:
            self._calls.append(_call_record(completion, seat=seat, street=street))
        if self._on_usage is not None:
            self._on_usage(completion.usage)
        if completion.raw_error is not None:
            raise LLMUnavailableError(f"{self._model}: {completion.raw_error}")
        return completion


def _call_record(completion, *, seat: int, street: str) -> dict:
    """One journaled network call. `outcome` starts at `ok` (or `error`) and is
    downgraded by `LLMAgent.decide` once the answer has been parsed. A failed
    call keeps only the error CLASS and the HTTP status — never the provider's
    message, which may echo request details."""
    error = completion.raw_error
    record = {
        "seat": seat,
        "street": street,
        "usage": dict(completion.usage),
        "latency_s": completion.latency_s,
        "model": completion.model,
        "stop_reason": getattr(completion, "stop_reason", None),
        "block_types": list(getattr(completion, "block_types", None) or []),
        "outcome": "error" if error is not None else "ok",
        "raw_text": (completion.text or "")[:RAW_TEXT_MAX_CHARS],
    }
    if error is not None:
        record["error_class"] = _error_class(error)
        record["http_status"] = _http_status(error)
    return record


def _error_class(raw_error: str) -> str:
    head = raw_error.split(":", 1)[0].strip()
    return head if head.isidentifier() else "Error"


def _http_status(raw_error: str) -> Optional[int]:
    match = re.search(r"(?:HTTP |[Ee]rror code: )(\d{3})\b", raw_error)
    return int(match.group(1)) if match else None


class PokerLMAgent:
    """Wraps `pokerlm.ui.agent.ModelAgent` — a **fresh** `ModelAgent` **per
    hand**, built by `reset_for_deal(seed)` with a seed derived from
    the deal (module docstring §). `decide()` before any `reset_for_deal`
    is a wiring error, never a silence: `pokerlm.league.match.play_deal`
    calls `reset_for_deal` on any agent that exposes it, before every deal."""

    def __init__(
        self,
        model: "PokerGPT",
        *,
        device: str = "cpu",
        temperature: Optional[float] = None,
    ) -> None:
        """`temperature=None` = `pokerlm.ui.agent.DEFAULT_TEMPERATURE`."""
        self._model = model
        self._device = device
        self._temperature = temperature
        self._agent: Optional[ModelAgent] = None

    def reset_for_deal(self, seed: int) -> None:
        from pokerlm.ui.agent import DEFAULT_TEMPERATURE, ModelAgent

        temperature = DEFAULT_TEMPERATURE if self._temperature is None else self._temperature
        self._agent = ModelAgent(
            self._model, device=self._device, seed=seed, temperature=temperature
        )

    def decide(self, engine: Engine, seat: int) -> ModelDecision:
        if self._agent is None:
            raise RuntimeError(
                "PokerLMAgent.decide() called without a prior reset_for_deal(seed) — "
                "pokerlm.league.match.play_deal must call it before start_new_hand()"
            )
        return self._agent.decide(engine, seat)


@dataclass
class SimpleDecision:
    """Decision of a free control — no `stats`, `pokerlm.league.match`
    reads `getattr(decision, "stats", None)` and cleanly ignores its absence."""

    seat: int
    applied: AppliedAction


class AlwaysFoldAgent:
    """Free control — no network call, always folds.
    "Always fold = 16/52" pattern of `pokerlm/bench/bench_easy.py`:
    calibrates the ranking from below."""

    def decide(self, engine: Engine, seat: int) -> SimpleDecision:
        applied = engine.apply_action("f")
        return SimpleDecision(seat=seat, applied=applied)


class RandomLegalAgent:
    """Free control — no network call, picks uniformly among the
    legal actions at every decision. A single seeded generator for the whole
    lifetime of the instance (the controls do not need the shared sampling
    stream required of `PokerLMAgent`, see the module docstring §)."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def decide(self, engine: Engine, seat: int) -> SimpleDecision:
        legal_tokens = engine.legal_actions(seat)
        if not legal_tokens:
            raise RuntimeError(
                "no legal action — inconsistent engine (to_act without legal_actions)"
            )
        token = self._rng.choice(legal_tokens)
        applied = engine.apply_action(token)
        return SimpleDecision(seat=seat, applied=applied)


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "FALLBACK_PRIORITY",
    "RAW_TEXT_MAX_CHARS",
    "CALL_OUTCOMES",
    "LLMUnavailableError",
    "LLMDecisionStats",
    "LLMDecision",
    "LLMAgent",
    "PokerLMAgent",
    "SimpleDecision",
    "AlwaysFoldAgent",
    "RandomLegalAgent",
]
