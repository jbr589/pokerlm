"""`python -m pokerlm ui --self-check` — the verifiable headless mode.

No server, no browser: plays `--hands` **model-versus-model** hands
(`pokerlm.ui.mirror.make_mirror_agents` — same policy, two seeds,
see its docstring) on a real `pokerlm.table.engine.Engine`, and prints a
deterministic text report:

  - the number of hands played;
  - the `pokerlm.validity.validate_hand` validity of the `2 * hands` CPN views
    (one per seat and per hand) — the same judge as everywhere else in this
    repository, never rewritten here;
  - the final session score, in BB, of both seats;
  - a histogram of action types (`fold`/`check`/`call`/`bet`/`raise`/
    `allin`), all hands and all seats combined;
  - an example hand in CPN (the first one played).

# Why it is ALWAYS 100% valid in the nominal case

`validate_hand` judges the CPN view that `Engine.cpn_view()` reconstructs from
its own action history — actions that `Engine.apply_action()` itself
accepted after checking their legality. The grammar is therefore
guaranteed by construction, regardless of the quality of the model (an
untrained model produces hands that are structurally as valid as a trained
model — only the quality of the decisions changes, never their legality).
An invalid view here therefore signals a REGRESSION in the engine x model
seat wiring, not a model that plays badly — which is precisely what this
safeguard exists to detect (see `tests/test_ui_selfcheck.py`, which injects
a failure rather than taking this reasoning on trust).

# Byte-exact determinism, and why `device="cpu"` by default

Three sources of randomness, all seeded from ONE `--seed`:
`Engine(seed=...)` (deck shuffling), and the two `ModelAgent`s of
`make_mirror_agents` (`seed`, `seed + 1` — sampling). Loading the
model itself (`pokerlm.sample.resolve_model`) is deterministic on CPU.
None of this is seedable on the GPU side in the same way from one machine
to another (CUDA kernels are non-deterministic by default) — which is why
`pokerlm/ui/cli.py::run_ui` switches `--device auto` to `cpu` specifically
for `--self-check`, rather than letting GPU detection decide on an output
that would no longer be byte-reproducible from one machine to another.

# Non-blocking — the only command admissible in a ```console``` block

`--hands 20` must run well below the 180 s of the
`pokerlm/checkdocs.py::COMMAND_TIMEOUT_S` gate: this is the condition for
chapter 9 to paste its output into a
```` ```console ```` block that `check-docs` replays on every `make check`."""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from pokerlm.table.engine import Engine
from pokerlm.table.protocol import ACTION_KINDS
from pokerlm.ui.mirror import make_mirror_agents
from pokerlm.validity import ValidationResult, ValidityReport, validate_hand

if TYPE_CHECKING:
    from pokerlm.model import PokerGPT

#: Fixed display order of the histogram — a `Counter`/`frozenset` has no
#: guaranteed order, and the output must be byte-identical from one run to
#: the next (see the module docstring).
ACTION_KIND_ORDER: Tuple[str, ...] = ("fold", "check", "call", "bet", "raise", "allin")
assert set(ACTION_KIND_ORDER) == ACTION_KINDS, (
    "ACTION_KIND_ORDER must exactly repartition pokerlm.table.protocol.ACTION_KINDS "
    "— resynchronise it after a vocabulary change (same pattern as "
    "pokerlm/validity.py::GAME_TYPE_TAGS/GAME_FORMAT_TAGS)."
)

#: See `pokerlm/ui/agent.py::DEFAULT_TEMPERATURE` — repeated here as a
#: constant rather than imported so that this module stays readable without
#: following the import chain up to `pokerlm.ui.agent`.
DEFAULT_TEMPERATURE = 0.8
DEFAULT_HANDS = 20

#: Maximum number of actions in a hand — same infinite-loop safeguard
#: as `tests/test_ui_agent.py`.
MAX_ACTIONS_PER_HAND = 500


@dataclass
class SelfCheckReport:
    """The aggregated, deterministic result of a self-check session."""

    hands: int
    seed: int
    checkpoint_origin: str
    validity: ValidityReport
    invalid_views: List[Tuple[int, int, ValidationResult]] = field(default_factory=list)
    action_kind_counts: "Counter[str]" = field(default_factory=Counter)
    session_score_bb: List[float] = field(default_factory=lambda: [0.0, 0.0])
    example_hand_number: Optional[int] = None
    example_cpn_lines: Optional[List[str]] = None


def simulate(
    model: "PokerGPT",
    *,
    hands: int,
    seed: int,
    device: str,
    checkpoint_origin: str,
    temperature: float = DEFAULT_TEMPERATURE,
) -> SelfCheckReport:
    """Plays `hands` model-versus-model hands on an `Engine` seeded with `seed`,
    validates the resulting `2 * hands` CPN views, aggregates the report.

    No I/O (neither disk nor network): callable directly in a test without
    going through the CLI or `resolve_model` — which is what
    `tests/test_ui_selfcheck.py` does for the failure-injection test (see
    the module docstring)."""
    if hands < 1:
        raise ValueError(f"hands must be >= 1, got {hands!r}")

    engine = Engine(seed=seed)
    agents = make_mirror_agents(model, device=device, seed=seed, temperature=temperature)

    action_kind_counts: "Counter[str]" = Counter()
    all_results: List[ValidationResult] = []
    invalid_views: List[Tuple[int, int, ValidationResult]] = []
    example_hand_number: Optional[int] = None
    example_cpn_lines: Optional[List[str]] = None

    for hand_idx in range(1, hands + 1):
        engine.start_new_hand()
        steps = 0
        while engine.to_act is not None:
            seat = engine.to_act
            decision = agents[seat].decide(engine, seat)
            action_kind_counts[decision.applied.kind] += 1
            steps += 1
            assert steps < MAX_ACTIONS_PER_HAND, "suspicious betting loop"

        cpn_lines = [" ".join(engine.cpn_view(seat)) for seat in (0, 1)]
        if example_hand_number is None:
            example_hand_number = engine.hand_number
            example_cpn_lines = cpn_lines

        for seat, line in enumerate(cpn_lines):
            tokens = ["[BOS]"] + line.split(" ")
            result = validate_hand(tokens)
            all_results.append(result)
            if not result.valid:
                invalid_views.append((hand_idx, seat, result))

    total = len(all_results)
    valid = sum(1 for r in all_results if r.valid)
    by_category: Counter = Counter(r.category for r in all_results if not r.valid)
    by_reason: Counter = Counter((r.category, r.reason) for r in all_results if not r.valid)
    validity = ValidityReport(total=total, valid=valid, by_category=by_category, by_reason=by_reason)

    return SelfCheckReport(
        hands=hands,
        seed=seed,
        checkpoint_origin=checkpoint_origin,
        validity=validity,
        invalid_views=invalid_views,
        action_kind_counts=action_kind_counts,
        session_score_bb=list(engine.session_score_bb),
        example_hand_number=example_hand_number,
        example_cpn_lines=example_cpn_lines,
    )


def format_report(report: SelfCheckReport) -> str:
    """Deterministic text rendering — same input, byte-identical output
    (no clock, no absolute path, no unguaranteed dict order:
    see `ACTION_KIND_ORDER`)."""
    lines: List[str] = []
    lines.append(f"Model: {report.checkpoint_origin}")
    lines.append(
        f"Headless self-check: {report.hands} hand(s) model versus model, "
        f"seed {report.seed} (seat 0: agent seed {report.seed} — seat 1: "
        f"agent seed {report.seed + 1} — SAME policy, two seeds, never "
        "two different players)"
    )
    lines.append("")

    total = report.validity.total
    valid = report.validity.valid
    lines.append(f"CPN validity: {valid} / {total} views ({report.validity.rate:.2%})")
    if report.invalid_views:
        lines.append("Invalid views:")
        for hand_idx, seat, result in report.invalid_views:
            lines.append(
                f"  hand {hand_idx}, seat {seat}: {result.category}/{result.reason} "
                f"— {result.detail}"
            )
    lines.append("")

    score = report.session_score_bb
    lines.append(
        f"Final session score (BB): seat 0 = {score[0]:g}, seat 1 = {score[1]:g}"
    )
    lines.append("")

    lines.append("Histogram of action types (all seats, all hands):")
    for kind in ACTION_KIND_ORDER:
        count = report.action_kind_counts.get(kind, 0)
        lines.append(f"  {kind:<6} {count}")
    lines.append("")

    lines.append(f"Example hand (no. {report.example_hand_number}) in CPN:")
    if report.example_cpn_lines is not None:
        for seat, line in enumerate(report.example_cpn_lines):
            lines.append(f"  seat {seat}: [BOS] {line}")

    return "\n".join(lines)


def run_self_check(
    model: "PokerGPT",
    *,
    hands: int,
    seed: int,
    device: str,
    checkpoint_origin: str,
    temperature: float = DEFAULT_TEMPERATURE,
    stream=sys.stdout,
) -> int:
    """Simulates, prints the report on `stream`, returns the exit code:
    0 if CPN validity is 100%, 1 otherwise — never an exit 0 that
    would hide a regression (see `tests/test_ui_selfcheck.py`)."""
    report = simulate(
        model,
        hands=hands,
        seed=seed,
        device=device,
        checkpoint_origin=checkpoint_origin,
        temperature=temperature,
    )
    print(format_report(report), file=stream)
    return 0 if report.validity.valid == report.validity.total else 1


__all__ = [
    "ACTION_KIND_ORDER",
    "DEFAULT_HANDS",
    "DEFAULT_TEMPERATURE",
    "SelfCheckReport",
    "format_report",
    "run_self_check",
    "simulate",
]
