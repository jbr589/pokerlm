"""Poker vocabulary: atomic tokens, ~150 entries.

Structuring choices:

1. **Atomic sizing.** A vocabulary reduced to the isolated digits `0`-`9`
   (a 129-token variant, not adopted) would systematically send
   an amount such as `2.5` or `37` to `[UNK]`, since the `WhitespaceSplit`
   pre-tokenizer reads it as a whole word. Here, each action×bucket combination is
   an atomic token: `b_0.5p`, `r_2.5x`, … (see `buckets.py` for the table
   and the snapping). No numeric token (`0`-`9`, `.`, `x`, `p`, `%`) is
   needed: the bucketing replaces them.

2. **Disambiguated `[UNK]`.** `[UNK]` has only one meaning, out-of-vocabulary (a
   tokenizer defect). The unknown hand result at the end of a hand
   (`[SHOWDOWN] [UNK]`, legitimate: a corpus of decision points does not provide
   a result) has its own token, `[RESULT_UNKNOWN]`. "Zero `[UNK]`"
   is thus an objective that is both attainable and meaningful (see
   `tests/test_lang.py`).

3. **Consistent table tags.** `[MTT]`/`[SNG]`/`[CASH]` (game format) and
   `[HU]`/`[6MAX]`/`[9MAX]` (table size) form two orthogonal families,
   mutually exclusive within each family, `[HU]`
   included.

4. **No dead tokens.** The long forms ("fold", "check", "call",
   "bet", "raise") and the bare letters `b`/`r` appear in no
   output of the compact notation nor in the corpora — only the short
   forms `f`/`x`/`c`/`a` and the atomic tokens `b_*`/`r_*` are
   produced. The isolated units `BB`/`sb` are absent for the same reason
   (and `BB` would collide as a key with the `BB` position in
   `TOKEN_TO_ID`, the last one added winning): see the uniqueness
   safeguard further down.

Aims for ~150 tokens (`VOCAB_SIZE` printed by `python -m pokerlm tokens`).
"""

from __future__ import annotations

from typing import List

from .buckets import BB_BUCKETS, POT_BUCKETS

# ── Special tokens ──────────────────────────────────────────────────────────

SPECIAL_TOKENS = [
    "[PAD]",    # padding
    "[BOS]",    # beginning of sequence
    "[EOS]",    # end of sequence
    "[UNK]",    # out-of-vocabulary — its ONLY meaning (see docstring)
    "[MASK]",   # masked (for MLM pretraining)
]

# ── Game format / table size (two orthogonal families) ─────────────────────

FORMAT_TAGS = [
    "[NLH]",      # No-Limit Hold'em
    "[PLO]",      # Pot-Limit Omaha
    "[CASH]",     # cash game
    "[MTT]",      # multi-table tournament
    "[SNG]",      # sit & go
]

TABLE_SIZE_TAGS = [
    "[HU]",       # heads-up (2 players)
    "[6MAX]",
    "[9MAX]",
]

# ── Stack depth (buckets, in BB) ───────────────────────────────────────────

STACK_DEPTH_TAGS = ["[20BB]", "[30BB]", "[50BB]", "[100BB]", "[150BB]", "[200BB]"]

# ── Roles ────────────────────────────────────────────────────────────────

ROLE_TAGS = ["[HERO]", "[VILLAIN]", "[DEALER]"]

# ── Hand result ─────────────────────────────────────────────────────────────

RESULT_TAGS = [
    "[WIN]",
    "[LOSE]",
    "[SPLIT]",
    "[RESULT_UNKNOWN]",   # result not provided by the source (legitimate)
]

# ── Streets ─────────────────────────────────────────────────────────────────

STREETS = [
    "[PREFLOP]",
    "[FLOP]",
    "[TURN]",
    "[RIVER]",
    "[SHOWDOWN]",
]

# ── Actions without an amount (atomic, short form — the only one produced) ─

CORE_ACTIONS = [
    "f",        # fold
    "x",        # check
    "c",        # call
    "a",        # allin — literal OR "allin" bucket of a bet/raise (buckets.py)
    "post_sb",
    "post_bb",
]

# ── Positions (6-max, then full-ring 9-max) ─────────────────────────────────

POSITIONS = [
    "BTN", "SB", "BB",
    "CO", "HJ", "LJ",
    "UTG", "UTG1", "UTG2",
    "MP", "MP1", "MP2", "MP3",
    "EP",
]

# ── Ranks / Suits / Cards (52) ──────────────────────────────────────────────

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
SUITS = ["c", "d", "h", "s"]


def build_cards() -> List[str]:
    return [f"{rank}{suit}" for rank in RANKS for suit in SUITS]


CARDS = build_cards()

# ── Hand descriptors ───────────────────────────────────────────────────────

HAND_TYPES = [
    "suited",
    "offsuit",
    "paired",
]

# ── Atomic sizing: action × bucket ─────────────────────────────────────────
# One token per (bet, bucket) and (raise, bucket) combination, over both
# tables (pot-fraction "p" and BB "x"). The "allin" bucket has no dedicated
# token: it shares `a` (see CORE_ACTIONS and buckets.ALLIN_LABEL).

_SIZING_BUCKET_LABELS = [label for _, label in POT_BUCKETS] + [label for _, label in BB_BUCKETS]

SIZING_TOKENS = [f"b_{label}" for label in _SIZING_BUCKET_LABELS] + [
    f"r_{label}" for label in _SIZING_BUCKET_LABELS
]

# ── Aggregation of the full vocabulary ─────────────────────────────────────


def get_full_vocabulary() -> List[str]:
    """Returns the ordered list of tokens in priority order."""
    vocab: List[str] = []
    vocab.extend(SPECIAL_TOKENS)
    vocab.extend(FORMAT_TAGS)
    vocab.extend(TABLE_SIZE_TAGS)
    vocab.extend(STACK_DEPTH_TAGS)
    vocab.extend(ROLE_TAGS)
    vocab.extend(RESULT_TAGS)
    vocab.extend(STREETS)
    vocab.extend(CORE_ACTIONS)
    vocab.extend(POSITIONS)
    vocab.extend(CARDS)
    vocab.extend(HAND_TYPES)
    vocab.extend(SIZING_TOKENS)
    return vocab


VOCABULARY = get_full_vocabulary()
VOCAB_SIZE = len(VOCABULARY)

# Token → ID
TOKEN_TO_ID = {token: idx for idx, token in enumerate(VOCABULARY)}
# ID → Token
ID_TO_TOKEN = {idx: token for idx, token in enumerate(VOCABULARY)}

# Safeguard: no key collision may have silently shortened
# the list (see the `BB` case, shadowed by the `BB` position, §4 above).
assert len(TOKEN_TO_ID) == len(VOCABULARY), (
    f"Token collision in get_full_vocabulary(): "
    f"{len(VOCABULARY)} entries but {len(TOKEN_TO_ID)} unique keys"
)
