"""Bucket table for sizings (bet/raise) — and the snapping function.

Design decision: the *bucketing* of
sizings belongs to the tokenizer, not the parser. The parser stays faithful to the
source and emits the real amounts (`r 37 x`, `b 0.5 p`, …); it is
`tokenizer.encode()` that snaps each amount to the nearest bucket by
going through `closest_bucket()` below. Intended consequence: this table can
be changed without re-parsing the hands — only the vocabulary and the
encoding are affected.

Two sizing units exist in the CPN notation:
  - "p": fraction of the pot (typical postflop bet/raise)
  - "x": multiple of the big blind (typical preflop raise, but the ACPC
    parser also expresses some postflop bets in BB — the snapping does not
    need to know that, it just consumes the literal unit of the source token)

A third case, "allin", is not a numeric value: it is the bucket
chosen when the amount far exceeds the largest tabulated bucket (see
`ALLIN_RATIO`). It does NOT produce a `b_allin` / `r_allin` token: the
vocabulary (`vocab.py`) reuses the already existing action token `a` for
the literal all-in (`Action.action_type == "allin"`, no amount) — a bet or
raise that snaps to "allin" therefore shares the same token, which is
consistent: beyond that threshold, the precise size of the bet/raise no longer has
any distinctive value, only the fact that it is (nearly) all the chips matters.
"""

from __future__ import annotations

# ── Bucket tables ───────────────────────────────────────────────────────────
# Each entry is (numeric_value, label). The label is the canonical
# printed/tokenised form — it is NOT derived by float formatting
# (to avoid "2.0x" instead of "2x", "0.670000...p", etc.).

POT_BUCKETS: list[tuple[float, str]] = [
    (0.33, "0.33p"),
    (0.5, "0.5p"),
    (0.67, "0.67p"),
    (0.75, "0.75p"),
    (1.0, "1p"),
    (1.5, "1.5p"),
    (2.0, "2p"),
]

BB_BUCKETS: list[tuple[float, str]] = [
    (2, "2x"),
    (2.5, "2.5x"),
    (3, "3x"),
    (3.5, "3.5x"),
    (4, "4x"),
    (5, "5x"),
    (7.5, "7.5x"),
    (10, "10x"),
    (15, "15x"),
    (20, "20x"),
    (30, "30x"),
    (40, "40x"),
    (60, "60x"),
    (80, "80x"),
    (120, "120x"),
    (200, "200x"),
]

ALLIN_LABEL = "allin"

# Beyond this ratio relative to the largest tabulated bucket, we snap to
# "allin" rather than clamping indefinitely on the last numeric bucket.
# Documented constant, adjustable if the empirical distribution changes.
#
# WARNING — verified pitfall: this switch is only valid if BB_BUCKETS covers
# the corpus's REAL stack depth. A table stopping at
# 20x (designed for 100 BB) would be wrong here: the ACPC 2009 corpus (CPN) is
# 200 BB heads-up (`starting_stacks = [400, 400]`, `blinds = [1, 2]`),
# so common postflop bets such as `b 37 x` or `b 31 x` would already exceed
# 20x * 1.5 = 30 and be wrongly snapped to "allin": 3.43% of the sizing
# over 200,000 hands, although none of those bets was a literal all-in
# in the source. The table therefore goes up to 200x (see BB_BUCKETS) to
# cover this real depth; ALLIN_RATIO=1.5 now only triggers
# on genuine overshoots (> 300 BB, outside the scope of this corpus).
ALLIN_RATIO = 1.5

_TABLES: dict[str, list[tuple[float, str]]] = {
    "p": POT_BUCKETS,
    "x": BB_BUCKETS,
}


def closest_bucket(amount: float, unit: str) -> str:
    """Snaps `amount` (unit `unit`, "p" or "x") to the nearest bucket.

    Relative distance: abs(amount - bucket) / bucket. On a tie, the
    first bucket of the table (ascending order) wins (deterministic).
    Returns the bucket's label ("0.5p", "2.5x", …) or `ALLIN_LABEL` if
    `amount` exceeds `ALLIN_RATIO` times the largest tabulated bucket.
    """
    table = _TABLES.get(unit)
    if table is None:
        raise ValueError(f"unknown sizing unit: {unit!r} (expected 'p' or 'x')")

    max_value = table[-1][0]
    if amount >= max_value * ALLIN_RATIO:
        return ALLIN_LABEL

    best_label = min(table, key=lambda pair: abs(amount - pair[0]) / pair[0])[1]
    return best_label


def all_bucket_labels() -> list[str]:
    """All the numeric bucket labels (excluding "allin"), for building
    the vocabulary: POT_BUCKETS then BB_BUCKETS, in order."""
    return [label for _, label in POT_BUCKETS] + [label for _, label in BB_BUCKETS]
