"""Two seats, the same loaded model, two distinct seeds.

This is the building block shared between:

- **spectator mode** (`pokerlm/ui/server.py::SpectatorGame`) — paced,
  published over SSE, controlled by a page (play/pause/step/speed);
- the **headless self-check** (`pokerlm/ui/selfcheck.py`) — no pacing,
  no network I/O, a synchronous loop that plays `--hands` hands in a row.

Both exercise EXACTLY the same honest statement, the one the page must
spell out to the spectator: this is never "two different players", it is
**the same policy sampled twice**. `make_mirror_agents` makes that
impossible to miss — both `ModelAgent`s share the same `model` (same Python
object, same weights), and only the seed of their sampling generator
differs.

# Why this module is called `mirror` and not `duel`

"Duel" refers to the mode (`--duel`, see the docstring of
`pokerlm/table/protocol.py`) in which two **distinct** drivers face each
other without ever seeing the hand across the table. Using the same word
for the model playing **against itself** would give two opposite meanings
to one word in one package, a misreading waiting for its reader: the name
settles it before the word is overloaded, not after.

"Mirror" says literally what the function does — a policy and its
reflection, never two players — and it is already the register of the
page's honest banner. The naming is **purely lexical**: no signature, no
value, no seed order depends on it (`seed` at seat 0, `seed + 1` at
seat 1).

# Why derive `seed + 1`, never two separately entered seeds

A single user seed (`--seed`) is enough for the whole session: engine
AND both seats. Deriving the second seat's seed rather than exposing two
separate `--seed` options guarantees `seed_b != seed_a` **by construction**
— a caller cannot, by mistake or out of laziness, start both seats on the
same seed and get two identical decisions at every turn (which would be a
silent bug, not a property of chance)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from pokerlm.ui.agent import DEFAULT_TEMPERATURE, ModelAgent

if TYPE_CHECKING:
    from pokerlm.model import PokerGPT


def make_mirror_agents(
    model: "PokerGPT",
    *,
    device: str,
    seed: int,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Tuple[ModelAgent, ModelAgent]:
    """Seat 0 is seeded with `seed`, seat 1 with `seed + 1` — same weights
    (`model`), same temperature, only the sampling seed differs.
    Returns a tuple indexable by seat: `agents[seat]`."""
    return (
        ModelAgent(model, device=device, seed=seed, temperature=temperature),
        ModelAgent(model, device=device, seed=seed + 1, temperature=temperature),
    )


__all__ = ["make_mirror_agents"]
