"""Flush strand of the token-maxing experiment — a corpus of postflop
situations aimed at PokerLM's known gap (blind to flushes, not to straights;
see `PITFALLS.md` § "Blindness to flushes, but not to straights").

Three modules:

- `schema.py` — the shape of a situation (`Situation`) and its pure validator.
- `label.py` — ground-truth labelling: **never** the LLM, always the
  independent C evaluator (`pokerlm.eval7_c`). Non-negotiable principle of the
  module: the model that proposes never writes its own judge; ground truth
  comes from the independent C evaluator.
- `generate.py` — the generation loop (DeepSeek proposes, the code enforces
  street × target coverage, the C evaluator rules) and the
  `python -m pokerlm flush-corpus` subcommand.
"""

from __future__ import annotations

from .generate import (
    CorpusStats,
    GenerationSummary,
    add_flush_corpus_arguments,
    board_texture,
    compute_stats,
    coverage_batches,
    format_stats,
    generate_corpus,
    parse_json_array,
    run,
)
from .label import (
    CATEGORY_BOUNDARIES,
    TOTAL_CLASSES,
    UNAVAILABLE_MESSAGE,
    LabeledSituation,
    category_from_class,
    color_taxonomy,
    compute_class_7462,
    intent_matches_taxonomy,
    label_situation,
    require_eval7_c_available,
)
from .schema import (
    INTENTS,
    STREET_BOARD_LEN,
    STREETS,
    Situation,
    canonical_key,
    is_valid_situation,
    situation_from_dict,
    validate_situation,
)

__all__ = [
    "Situation",
    "STREETS",
    "INTENTS",
    "STREET_BOARD_LEN",
    "validate_situation",
    "is_valid_situation",
    "situation_from_dict",
    "canonical_key",
    "UNAVAILABLE_MESSAGE",
    "TOTAL_CLASSES",
    "CATEGORY_BOUNDARIES",
    "require_eval7_c_available",
    "category_from_class",
    "color_taxonomy",
    "compute_class_7462",
    "intent_matches_taxonomy",
    "LabeledSituation",
    "label_situation",
    "coverage_batches",
    "parse_json_array",
    "GenerationSummary",
    "generate_corpus",
    "board_texture",
    "CorpusStats",
    "compute_stats",
    "format_stats",
    "add_flush_corpus_arguments",
    "run",
]
