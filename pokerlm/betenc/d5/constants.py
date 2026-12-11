"""Every constant of the D5 contract, in one place. The machine twin `data/bet-encoding/d5/preregistration.toml` carries the
same values and decides once the tag `betenc-d5-prereg` exists (any change then goes through an AMENDMENT file)."""

from __future__ import annotations

#: Decision threshold, BB/100 per player (a convention, not a measurement).
TAU = 5.0
#: Floor of the "strong" witness (BB per touched decision), fixed and independent of `TAU`.
W_FORT = 0.605
#: Plan of the survey.
CERTAINTY_GROUPS = 40
EXTREME_GROUPS = 12
PILOT_PAIRS_PER_CELL = 8
WITNESS_PER_DOSE = 12
#: Solver (those of T1, unchanged).
AMOUNT_TOLERANCE_BB = 0.02
ACCURACY_PCT = 0.5
I_MAX = 200
NON_CONVERGED_PCT = 1.0
PRINT_INTERVAL = 10
#: Budget and statistics.
HOURS_CAP = 6.0
N_BOOT = 2000
UNCONVERGED_MAX_SHARE = 0.05
#: Trees that fail (timeout, crash, unreadable dump) and pairs the engine refuses: counted, never replayed, never silently dropped;
#: above these shares of the population mass the verdict is `indeterminate` with a dedicated cause (I5).
FAILED_MAX_SHARE = 0.05
DISCARDED_MAX_SHARE = 0.05
#: Safety margin on the capacity in pairs (I7) and the smallest number of pairs of a census group (I3).
CAPACITY_MARGIN = 0.8
M_G_MIN = 2
NULL_FRACTION_OF_TAU = 0.25
MDE_FRACTION_OF_TAU = 0.5
#: Evaluator validity: exploitability recomputed vs logged.
EXPLOITABILITY_GAP_MAX_PCT = 0.25
EXPLOITABILITY_VALUE_MAX_PCT = 1.0

#: Seeds (block D5 = 20270109-20270119; 20270116-20270119 are reserved to amendments; the tranche 2 owns 20270120-20270129).
D5_BOARD_SEED = 20270109
D5_RIVER_SEED = 20270110
D5_GROUP_SEED = 20270111
D5_BOOT_SEED = 20270112
D5_WITNESS_SEED = 20270113
D5_PAIR_SEED = 20270114
D5_EXTREME_SEED = 20270115

#: SHA-256 of the reserved root classes (`data/bench-hu-v1/roots-manifest.json`, `classes_sha256`): the run refuses to start a tree when the
#: manifest it reads does not carry it (the boards exclude exactly those classes).
ROOTS_CLASSES_SHA256 = "4929af7808859834053f626d0702dc9230a03f161abae8b911a7d4c5d5102ba1"

#: Scope declared by the smoke, BEFORE the tag (declared from `smoke.json`: the river root was accepted).
SCOPE = "turn+river"
SCOPES = ("turn+river", "river-only", "turn-only")

#: The table E1 (the table x2: one level inserted between neighbours of `BB_BUCKETS`, geometric mean rounded to two
#: significant figures, the old grid included).
E1_TABLE = (
    2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.5, 5, 6.1, 7.5, 8.7, 10, 12, 15, 17, 20, 24, 30, 35, 40, 49, 60, 69, 80, 98,
    120, 150, 200,
)
