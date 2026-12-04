"""Amount ↔ sizing-token translation, in both directions.

# The semantics that govern this whole module: "TO", never "increment"

A `r_3x` token means **raise TO 3 BB in total**, not "+3 BB". This is the
reading of the source, not a convention chosen here:
`pokerlm/data/phh.py::_format_action` emits `f"{letter} {amount_bb:g} x"` with
`amount_bb = amount / big_blind`, where `amount` is the `cbr` field of the PHH —
"complete/bet/**raise to**". The parser corroborates it: `_parse_one_hand` does
`current_bet_level = amount` (assignment), **never** `+= amount`.

This reading is not assumed, it is **measured** against the corpus in
`tests/test_table_sizing.py`: over the first 2,000 lines of
`data/val.jsonl`, the "TO" reading produces **no** raise below the legal
minimum and **no** commitment beyond the 200 BB stack — and the
largest commitment observed lands **exactly** on 200.0 BB, the stack size.
The "increment" reading, by contrast, fabricates hundreds of commitments
above 200 BB, physically impossible in a 200 BB cash game.

Practical consequence for every caller (engine, model seat, page):
- an amount is **always** a street total ("what the seat will have put
  in on this street once the action has gone through"), never a delta;
- `a` (all-in) is a total too: the largest reachable total.

# What this module does not do

It does **not clamp** to the minimum raise: `token_to_amount_bb("r_2x", …)`
facing a bet of 60 does return 2.0. Falling back to the min-raise is the job of the
engine (`pokerlm/table/engine.py`), which then applies `amount_to_token()` to the
amount **actually applied** — this is how the CPN view cannot diverge from
the reality of the table. The only capping done here is the one at the **stack**
(`bb_stack`), because a total above the stack is not a decision
"to be corrected": it does not exist.

# Domain: `x` unit only

100% of the sizings in the ACPC 2009 corpus are in the `x` unit (multiples of BB).
The pot-fraction buckets (`b_0.5p`, `r_1p`, …) exist in the vocabulary
but **never** appear in training. `legal_sizing_tokens()` therefore
offers only `x` buckets: the `_*p` ones remain readable by
`token_to_amount_bb()` (the "brain" panel displays them to show that
the model puts no mass on them), but are never offered or kept.
"""

from __future__ import annotations

from typing import Final

from pokerlm.lang.buckets import ALLIN_LABEL, BB_BUCKETS, POT_BUCKETS, closest_bucket

# ── Closed vocabulary of this module ───────────────────────────────────────

#: The all-in has no dedicated token: `a` is shared between the literal allin and
#: the "allin" bucket of a bet/raise (see `lang/buckets.py`, `lang/vocab.py`).
ALLIN_TOKEN: Final[str] = "a"

#: Sizing unit of the training domain (multiples of the big blind).
BB_UNIT: Final[str] = "x"

#: Token prefix per aggressive action kind.
KIND_PREFIXES: Final[dict[str, str]] = {"bet": "b_", "raise": "r_"}

#: Comparison tolerance on floats (amounts in BB).
EPS: Final[float] = 1e-9

_BB_VALUE_BY_LABEL: Final[dict[str, float]] = {label: value for value, label in BB_BUCKETS}
_POT_VALUE_BY_LABEL: Final[dict[str, float]] = {label: value for value, label in POT_BUCKETS}


def _prefix_for(kind: str) -> str:
    """Token prefix for `kind`, or `ValueError` — closed vocabulary: a
    value outside the table is never silently cast."""
    try:
        return KIND_PREFIXES[kind]
    except KeyError:
        raise ValueError(
            f"unknown aggressive action kind: {kind!r} "
            f"(expected {' or '.join(map(repr, KIND_PREFIXES))})"
        ) from None


def _split_sizing_token(token: str) -> tuple[str, str]:
    """`"r_2.5x"` → `("raise", "2.5x")`. `ValueError` on anything else."""
    for kind, prefix in KIND_PREFIXES.items():
        if token.startswith(prefix):
            return kind, token[len(prefix) :]
    raise ValueError(
        f"sizing token expected ({ALLIN_TOKEN!r}, 'b_*' or 'r_*'), got {token!r} — "
        "the tokens 'f', 'x' and 'c' carry no amount"
    )


# ── Token → amount ────────────────────────────────────────────────────────


def token_to_amount_bb(
    token: str,
    *,
    pot_bb: float,
    to_call_bb: float,
    bb_stack: float,
) -> float:
    """**Target total** amount ("raise TO") of the `token`, in BB.

    Parameters — all in big blinds, all relative to the acting seat:

    - `pot_bb`: the pot **before** the action (including the bets of the
      current street, the acting seat's own excluded from its upcoming call);
    - `to_call_bb`: what the seat must add to call — `0.0` when
      no bet is open (the case of a `b_*`);
    - `bb_stack`: the **maximum** total the seat can put in on this
      street, in other words its stack expressed as a "TO". `a` returns exactly
      this value, and no token can return more.

    The result is **not** folded back to the minimum raise (see the
    module docstring): only the stack cap is applied.
    """
    if bb_stack <= 0.0:
        raise ValueError(f"unusable stack: bb_stack={bb_stack!r} (expected > 0)")
    if pot_bb < 0.0 or to_call_bb < 0.0:
        raise ValueError(f"negative amounts: pot_bb={pot_bb!r}, to_call_bb={to_call_bb!r}")

    if token == ALLIN_TOKEN:
        return float(bb_stack)

    kind, label = _split_sizing_token(token)

    if label in _BB_VALUE_BY_LABEL:
        # "x" unit: the bucket IS the target total, in multiples of BB.
        amount = _BB_VALUE_BY_LABEL[label]
    elif label in _POT_VALUE_BY_LABEL:
        # "p" unit — outside the training domain, readable but never
        # offered (see the module docstring). Explicit convention:
        #  - bet   : no open bet, the target total is the fraction of the pot;
        #  - raise : classic pot-limit formula, "call, then bet the
        #            fraction of the pot thus formed".
        fraction = _POT_VALUE_BY_LABEL[label]
        if kind == "bet":
            amount = fraction * pot_bb
        else:
            amount = to_call_bb + fraction * (pot_bb + 2.0 * to_call_bb)
    else:
        raise ValueError(f"unknown sizing bucket: {label!r} (token {token!r})")

    return float(min(amount, bb_stack))


# ── Amount → token ────────────────────────────────────────────────────────


def amount_to_token(
    kind: str,
    amount_bb: float,
    *,
    pot_bb: float = 0.0,
    bb_stack: float | None = None,
) -> str:
    """Token of the `x` bucket closest to the **target total** `amount_bb`.

    Returns `a` (all-in) as soon as the amount reaches `bb_stack`, or the closest
    bucket would reach it — otherwise the fall-back would not be
    idempotent: an amount of 190 BB with a 195 BB stack would fall back to
    `200x`, whose re-reading would be capped at 195, which would fall back again
    to… the all-in. It is this idempotence that the round-trip tests.

    `bb_stack=None` (default): no known cap — the all-in is then
    returned only by the `ALLIN_RATIO` threshold of `lang/buckets.py`. This is the
    call form that suits when you want the "pure" bucket of an amount.

    `pot_bb` plays no part in the fall-back in the `x` unit: it is present
    for signature symmetry with `token_to_amount_bb()` and so that any
    fall-back in the `p` unit (outside the domain, see the module docstring)
    does not force a signature change on all callers. It is
    validated, never silently ignored.

    **Does not reimplement `closest_bucket`** — the bucket table and its relative
    distance rule remain the property of `pokerlm.lang.buckets`.
    """
    prefix = _prefix_for(kind)
    if amount_bb <= 0.0:
        raise ValueError(
            f"zero or negative aggressive amount: {amount_bb!r} — "
            "a bet of 0 is a check ('x'), not a sizing"
        )
    if pot_bb < 0.0:
        raise ValueError(f"negative pot: pot_bb={pot_bb!r}")

    if bb_stack is not None:
        if bb_stack <= 0.0:
            raise ValueError(f"unusable stack: bb_stack={bb_stack!r} (expected > 0)")
        if amount_bb >= bb_stack - EPS:
            return ALLIN_TOKEN

    label = closest_bucket(amount_bb, BB_UNIT)
    if label == ALLIN_LABEL:
        return ALLIN_TOKEN
    if bb_stack is not None and _BB_VALUE_BY_LABEL[label] >= bb_stack - EPS:
        return ALLIN_TOKEN
    return prefix + label


# ── Sizings actually reachable ─────────────────────────────────────────────


def legal_sizing_tokens(
    kind: str,
    *,
    min_raise_to_bb: float,
    bb_stack: float,
) -> list[str]:
    """`x` buckets reachable for `kind`, from smallest to largest,
    `a` (all-in) last.

    A bucket is kept if its target total fits in
    `[min_raise_to_bb, bb_stack[` — upper bound **excluded**: a bucket that
    reaches the stack is not a sizing distinct from the all-in, it is the all-in, and
    `a` already represents it (two buttons for the same amount would be an
    interface flaw as much as a token duplicate).

    `a` is always present as soon as the seat has chips: an all-in remains
    legal **even below the minimum raise** (short all-in rule). This is
    precisely why a list reduced to `["a"]` is a normal result,
    not a degenerate case.

    The `_*p` buckets are **excluded by construction**: outside the training
    domain (see the module docstring).
    """
    _prefix_for(kind)  # validates `kind` first of all, even if the list is empty
    prefix = KIND_PREFIXES[kind]
    if bb_stack <= 0.0:
        return []

    tokens = [
        prefix + label
        for value, label in BB_BUCKETS
        if value >= min_raise_to_bb - EPS and value < bb_stack - EPS
    ]
    tokens.append(ALLIN_TOKEN)
    return tokens
