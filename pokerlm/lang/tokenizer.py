"""Poker tokenizer — built on `tokenizers` (WordLevel), with a
pre-processing step: `encode()` snaps each sizing
(`b <amount> <unit>` / `r <amount> <unit>`) to its nearest bucket (`buckets.closest_bucket`) and merges it into a
single atomic token (`b_0.5p`, `r_2.5x`, …) — or into the shared `a` token
if the bucket is "allin" — before submitting it to the WordLevel model.

`encode()` also rewrites the legitimate `[SHOWDOWN] [UNK]` case (hand result
not provided by the source) as `[SHOWDOWN] [RESULT_UNKNOWN]`,
so that after this pre-processing, any `[UNK]` remaining in the encoded
output is necessarily a genuine out-of-vocabulary token (see `vocab.py`,
section 2, and `tests/test_lang.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from tokenizers.processors import TemplateProcessing

from .buckets import ALLIN_LABEL, closest_bucket
from .vocab import ID_TO_TOKEN, SPECIAL_TOKENS, TOKEN_TO_ID, VOCAB_SIZE

PAD_TOKEN = "[PAD]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
UNK_TOKEN = "[UNK]"
RESULT_UNKNOWN_TOKEN = "[RESULT_UNKNOWN]"
SHOWDOWN_TOKEN = "[SHOWDOWN]"

PAD_ID = TOKEN_TO_ID[PAD_TOKEN]
BOS_ID = TOKEN_TO_ID[BOS_TOKEN]
EOS_ID = TOKEN_TO_ID[EOS_TOKEN]
UNK_ID = TOKEN_TO_ID[UNK_TOKEN]

_SIZING_ACTIONS = ("b", "r")
_SIZING_UNITS = ("x", "p")


def _is_number(token: str) -> bool:
    """True if `token` is a finite number. Explicitly rejects `nan`/`inf`
    (which `float()` nevertheless accepts): letting them through would
    silently bucket a non-numeric value instead of revealing an upstream
    source defect."""
    try:
        value = float(token)
    except ValueError:
        return False
    return value == value and value not in (float("inf"), float("-inf"))


def preprocess(text: str) -> str:
    """Merges multi-token sizings into atomic tokens and disambiguates the
    result `[UNK]`. Operates on the list of space-separated words
    (the CPN format is already whitespace-delimited) — safer than a regex on
    the raw string.

    `b 2.5 x` / `r 37 x` → `b_2.5x` / (bucket "allin" →) `a`
    `[SHOWDOWN] [UNK]`   → `[SHOWDOWN] [RESULT_UNKNOWN]`
    """
    tokens = text.split()
    out: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]

        # Multi-token sizing: "b"/"r" <amount> "x"/"p"
        if (
            tok in _SIZING_ACTIONS
            and i + 2 < n
            and _is_number(tokens[i + 1])
            and tokens[i + 2] in _SIZING_UNITS
        ):
            amount = float(tokens[i + 1])
            unit = tokens[i + 2]
            bucket = closest_bucket(amount, unit)
            out.append("a" if bucket == ALLIN_LABEL else f"{tok}_{bucket}")
            i += 3
            continue

        # Unknown result (legitimate) right after [SHOWDOWN]
        if tok == UNK_TOKEN and out and out[-1] == SHOWDOWN_TOKEN:
            out.append(RESULT_UNKNOWN_TOKEN)
            i += 1
            continue

        out.append(tok)
        i += 1

    return " ".join(out)


def build_word_level_tokenizer() -> Tokenizer:
    """Word-level tokenizer: each poker concept (including each
    action×bucket combination) is a token. Vocabulary defined in
    `vocab.py`.
    """
    model = models.WordLevel(vocab=TOKEN_TO_ID, unk_token=UNK_TOKEN)

    tokenizer = Tokenizer(model)
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

    tokenizer.post_processor = TemplateProcessing(
        single=f"{BOS_TOKEN} $A {EOS_TOKEN}",
        pair=f"{BOS_TOKEN} $A {EOS_TOKEN} {BOS_TOKEN} $B {EOS_TOKEN}",
        special_tokens=[(BOS_TOKEN, BOS_ID), (EOS_TOKEN, EOS_ID)],
    )

    # Registers the special tokens in the sense of the `tokenizers` library (and not
    # only in the sense of the TemplateProcessing above) so that
    # `decode(skip_special_tokens=True)` really prunes them — without this
    # `[BOS]`/`[EOS]` survive the decode despite the flag (verified).
    tokenizer.add_special_tokens(SPECIAL_TOKENS)

    tokenizer.enable_padding(pad_id=PAD_ID, pad_token=PAD_TOKEN)
    tokenizer.enable_truncation(max_length=512)

    return tokenizer


class PokerTokenizer:
    """Wrapper around the `tokenizers` tokenizer with the sizing
    pre-processing. This is the module's public entry point."""

    def __init__(self) -> None:
        self._tk = build_word_level_tokenizer()

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE

    def encode(self, text: str, add_special_tokens: bool = False):
        """Encodes a CPN string. Returns the `tokenizers` `Encoding` object
        (`.tokens`, `.ids`, …). The sizing is snapped to a bucket before
        tokenisation; `add_special_tokens=False` by default (no
        BOS/EOS) — that is what `tokens` (CLI) and the tests expect."""
        merged = preprocess(text)
        return self._tk.encode(merged, add_special_tokens=add_special_tokens)

    def encode_ids(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self.encode(text, add_special_tokens=add_special_tokens).ids

    def encode_batch(self, texts: List[str], add_special_tokens: bool = False):
        """Encodes several strings in one pass (parallelised Rust backend) —
        same semantics as `encode()`, used by the tests on large
        corpora (`tests/test_lang.py`) to stay fast on 100k+ lines."""
        merged = [preprocess(t) for t in texts]
        return self._tk.encode_batch(merged, add_special_tokens=add_special_tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tk.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(self, ids_batch: List[List[int]], skip_special_tokens: bool = False) -> List[str]:
        return self._tk.decode_batch(ids_batch, skip_special_tokens=skip_special_tokens)

    def unk_count(self, text: str) -> int:
        """Number of `[UNK]` tokens (genuine out-of-vocabulary) in the encoding
        of `text`. `[RESULT_UNKNOWN]` (a legitimately absent result) is
        NEVER counted here, since `preprocess()` already rewrote it before
        the WordLevel model sees the text."""
        return self.encode(text).tokens.count(UNK_TOKEN)


_default_tokenizer: PokerTokenizer | None = None


def get_default_tokenizer() -> PokerTokenizer:
    """Returns (and caches) the shared instance of the poker tokenizer."""
    global _default_tokenizer
    if _default_tokenizer is None:
        _default_tokenizer = PokerTokenizer()
    return _default_tokenizer


def load_tokenizer(path: Union[str, Path]) -> Tokenizer:
    """Loads a saved `tokenizers` tokenizer (raw format, without the
    `PokerTokenizer` pre-processing — for low-level training/inference
    use)."""
    return Tokenizer.from_file(str(path))


__all__ = [
    "PokerTokenizer",
    "get_default_tokenizer",
    "build_word_level_tokenizer",
    "load_tokenizer",
    "preprocess",
    "PAD_TOKEN",
    "BOS_TOKEN",
    "EOS_TOKEN",
    "UNK_TOKEN",
    "RESULT_UNKNOWN_TOKEN",
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "UNK_ID",
]
