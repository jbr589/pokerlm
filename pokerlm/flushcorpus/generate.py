"""The generation loop of the "flush" corpus — DeepSeek **proposes and
varies** cards; it is the code, never the model, that enforces the street
and the coverage target; it is `pokerlm.flushcorpus.label`, never the
LLM, that settles the truth (see its docstring: "the model that proposes never
writes its own judge").

Contents:

- `coverage_batches()` — the coverage schedule (street × target), **pure**,
  cycling over the 9 cells, shuffled by the seed — it is what drives
  which batch to request, never a choice of the model.
- `generate_corpus()` — the network loop: one DeepSeek call per batch of
  10-20 situations, deduplication by canonical key, budget, resumable
  log.
- `compute_stats()` / `format_stats()` — the `--stats` mode, **entirely
  pure** (no network), which re-reads a corpus already written.
- `add_flush_corpus_arguments()` / `run()` — the
  `python -m pokerlm flush-corpus` subcommand.

Output file convention
----------------------
The output JSONL carries two kinds of lines: the accepted situations
(one dict per situation, see `_situation_row()`), and, once per
invocation of `generate_corpus()`, a **summary** line — `{"_summary":
true, "rejected_duplicates": …, "rejected_invalid": …, …}` — appended at the
end of the run. This is what lets `--stats`, purely by re-reading the
file, report the number of duplicates/invalid rows rejected during
generation, whereas these rejections, by construction, leave no trace
in the situations themselves.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .. import eval7_c
from ..llm.budget import BudgetTracker
from ..llm.client import (
    REASONING_OFF_EXTRA_BODY,
    Completion,
    OpenAICompatClient,
    make_deepseek_client,
)
from ..llm.keys import default_env_path, load_dotenv
from ..llm.pricing import DEEPSEEK_MODEL_ID, get_pricing
from ..llm.runlog import RunLog
from .label import UNAVAILABLE_MESSAGE, label_situation, require_eval7_c_available
from .schema import INTENTS, STREETS, Situation, canonical_key, validate_situation

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "token-maxing" / "flush-corpus.jsonl"
DEFAULT_RUN_DIR = REPO_ROOT / "data" / "token-maxing" / "runs"

# One batch per call: 10 to 20 situations (size chosen for this module) — the
# default production size. `coverage_batches()`/`generate_corpus()`
# accept a smaller `batch_size` (the tests abuse it, to force
# several batches over few situations): it is not a hard bound.
DEFAULT_BATCH_SIZE = 15

# Generous max_tokens: deepseek-v4-flash reasons by default (~90 tokens of
# thinking before the useful content, measured upstream) — with too low a
# max_tokens, the text comes back EMPTY. Measured during tuning: a batch of
# 15 objects with verbose notes filled exactly 3072 output tokens
# and got truncated in the middle of the JSON array (0 situations
# recovered from that batch — handled without raising, see `parse_json_array`, but
# wasted). The prompt therefore asks for short notes (see
# `SYSTEM_PROMPT_TEMPLATE`) AND this budget is raised to 4096 to absorb a
# batch of 20 objects even if verbose.
GENERATION_MAX_TOKENS = 4096

# The targets that the CODE enforces (never chosen by the model): the two
# positive suit taxonomies, and a counter-example explicitly without a
# flush — `backdoor` remains a valid intent of the schema but is not an
# enforced generation target here (it naturally appears as a by-product
# of the `none`/`flush_draw` batches with 3 cards of the same suit).
_TARGET_INTENTS: Tuple[str, ...] = ("flush_made", "flush_draw", "none")

_COVERAGE_CELLS: Tuple[Tuple[str, str], ...] = tuple(itertools.product(STREETS, _TARGET_INTENTS))

# Safety bound on the number of batches attempted — avoids an infinite loop
# if all successive batches fail to produce an accepted situation
# (empty response, invalid JSON, everything rejected as a duplicate...). Generous: well
# beyond what a healthy run should consume.
_MAX_BATCH_ATTEMPTS_PER_SITUATION = 5

# Frozen verbatim in French: the prompt actually sent to DeepSeek and recorded in the run manifests.
SYSTEM_PROMPT_TEMPLATE = (
    "Tu proposes des situations de poker Texas Hold'em postflop pour un corpus "
    "d'entraînement. Pour CHAQUE situation demandée, choisis des cartes concrètes "
    "(main du héros + board) qui correspondent à la street et à la cible imposées. "
    "Réponds STRICTEMENT en JSON : un tableau JSON, rien avant, rien après, rien "
    "d'autre que le tableau (pas de bloc markdown ```). Chaque élément du tableau "
    "est un objet avec exactement ces clés : "
    '"hero" (liste de 2 cartes, format rang+couleur ex. "Ah", "Td" — rangs '
    "2-9,T,J,Q,K,A, couleurs c,d,h,s), "
    '"board" (liste de cartes, même format, le nombre exact attendu pour la street), '
    '"label" (ta propre estimation parmi "flush_made", "flush_draw", "backdoor", '
    '"none" — un avis, pas une vérité, il sera vérifié indépendamment), '
    '"note" (5 mots maximum, jamais une phrase complète — chaque mot compte, '
    "le budget de sortie est partagé entre toutes les situations du lot). "
    "Ne répète jamais une carte entre la main et le board. Varie les rangs et les "
    "couleurs d'une situation à l'autre."
)


def _user_prompt(street: str, target_intent: str, n: int) -> str:
    board_len = {"FLOP": 3, "TURN": 4, "RIVER": 5}[street]
    return (  # frozen French wording: part of the prompt sent to the model
        f"Propose exactement {n} situations. Street imposée : {street} "
        f"(board de {board_len} carte(s)). Cible imposée : {target_intent} — "
        "vise des cartes dont la couleur correspond à cette cible autant que "
        "possible (ce n'est qu'une cible, pas une garantie : la vérité sera "
        "recalculée). Réponds uniquement par le tableau JSON."
    )


def coverage_batches(
    n_situations: int, seed: int, *, batch_size: int = DEFAULT_BATCH_SIZE
) -> List[Tuple[str, str, int]]:
    """The coverage schedule: a list of `(street, target, batch_size)`
    whose sizes sum to `n_situations`. The 9 cells
    (street × target) are cycled through, in an order shuffled
    deterministically by `seed` — **pure**, never a choice of the model."""
    if n_situations <= 0:
        return []
    cells = list(_COVERAGE_CELLS)
    random.Random(seed).shuffle(cells)

    batches: List[Tuple[str, str, int]] = []
    remaining = n_situations
    i = 0
    while remaining > 0:
        street, intent = cells[i % len(cells)]
        n = min(batch_size, remaining)
        batches.append((street, intent, n))
        remaining -= n
        i += 1
    return batches


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL)
    return match.group(1) if match else stripped


def parse_json_array(text: str) -> List[Mapping[str, object]]:
    """Extracts a list of JSON objects from the model's raw response.
    Tolerates a markdown block ```` ```json …``` ```` around it, and, failing
    valid JSON as is, looks for the first `[` and the last `]` (a
    model that slips a sentence before/after the array despite the instruction
    must not make the whole batch fail). Returns `[]` if nothing is usable
    — never an exception: a malformed batch is an empty batch, not a crash."""
    candidate = _strip_code_fence(text)
    for attempt in (candidate, _bracket_slice(candidate)):
        if attempt is None:
            continue
        try:
            data = json.loads(attempt)
        except ValueError:
            continue
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    return []


def _bracket_slice(text: str) -> Optional[str]:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


@dataclass
class GenerationSummary:
    produced: int
    requested: int
    cost_usd: float
    stop_reason: Optional[str]
    rejected_duplicates: int
    rejected_invalid: int
    batches_attempted: int


def _situation_row(situation: Situation, *, llm_label: Optional[str], key: str) -> dict:
    labeled = label_situation(situation)
    llm_matches: Optional[bool] = None
    if llm_label is not None:
        llm_matches = llm_label == labeled.taxonomy
    return {
        "hero": list(situation.hero),
        "board": list(situation.board),
        "street": situation.street,
        "intent": situation.intent,
        "note": situation.note,
        "llm_label": llm_label,
        "class_7462": labeled.class_7462,
        "category": labeled.category,
        "taxonomy": labeled.taxonomy,
        "intent_matches_truth": labeled.intent_matches_truth,
        "llm_label_matches_truth": llm_matches,
        "canonical_key": key,
    }


def generate_corpus(
    *,
    n_situations: int,
    cap_usd: float,
    out_path: Path,
    seed: int,
    run_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    client: Optional[OpenAICompatClient] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> GenerationSummary:
    """Generates up to `n_situations` accepted situations into `out_path`
    (JSONL, append), under the `cap_usd` ceiling. Load `.env` via
    `pokerlm.llm.keys.load_dotenv()` **before** calling this function if
    `client` is not supplied — otherwise building the client raises a clear
    `ValueError` (missing key), never an invented key.

    Raises `RuntimeError` if the C evaluator is unavailable: every accepted
    situation must be labelled with the truth before being
    written, never after the fact."""
    require_eval7_c_available()

    run_dir = Path(run_dir) if run_dir is not None else DEFAULT_RUN_DIR
    run_id = run_id or f"flushcorpus-seed{seed}"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = client or make_deepseek_client(
        DEEPSEEK_MODEL_ID,
        reasoning_off=DEEPSEEK_MODEL_ID in REASONING_OFF_EXTRA_BODY,
        timeout_s=60.0,
    )
    try:
        pricing = get_pricing(client.model)
    except KeyError:
        # A test can inject a client with a fake model id —
        # in that case we fall back on the real DeepSeek price (the only
        # provider of this module) rather than raise.
        pricing = get_pricing(DEEPSEEK_MODEL_ID)
    tracker = BudgetTracker(cap_usd)

    max_attempts = max(1, n_situations) * _MAX_BATCH_ATTEMPTS_PER_SITUATION
    schedule = coverage_batches(max(n_situations * 2, n_situations + batch_size), seed, batch_size=batch_size)

    # Resumption: if `out_path` already carries situations (an interrupted
    # run restarted with the same arguments), we recount them
    # rather than start from zero — without that, re-running the same command
    # would exceed `n_situations` instead of simply filling the shortfall.
    seen_keys: Set[str] = set()
    produced = 0
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as existing_fh:
            for raw_line in existing_fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    existing_row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(existing_row, dict) or existing_row.get("_summary"):
                    continue
                existing_key = existing_row.get("canonical_key")
                if isinstance(existing_key, str):
                    seen_keys.add(existing_key)
                produced += 1

    rejected_duplicates = 0
    rejected_invalid = 0
    attempts = 0
    last_error: Optional[str] = None

    with RunLog(run_dir, run_id) as run_log:
        run_log.write_manifest(
            SYSTEM_PROMPT_TEMPLATE,
            target_situations=n_situations,
            seed=seed,
            batch_size=batch_size,
            model=client.model,
        )
        already_done = run_log.already_done()

        with open(out_path, "a", encoding="utf-8") as out_fh:
            for street, target_intent, batch_n in schedule:
                if produced >= n_situations or tracker.should_stop() or attempts >= max_attempts:
                    break
                attempts += 1
                idempotency_key = f"{run_id}|{attempts}|{street}|{target_intent}"
                if idempotency_key in already_done:
                    continue

                user_prompt = _user_prompt(street, target_intent, batch_n)
                completion: Completion = client.complete(
                    SYSTEM_PROMPT_TEMPLATE, user_prompt, max_tokens=GENERATION_MAX_TOKENS
                )
                cost = tracker.record(completion.usage, pricing)
                last_error = completion.raw_error

                accepted_this_batch = 0
                if completion.raw_error is None and completion.text.strip():
                    for raw_item in parse_json_array(completion.text):
                        if produced >= n_situations:
                            break
                        situation, llm_label = _situation_from_llm_item(raw_item, street, target_intent)
                        if situation is None:
                            rejected_invalid += 1
                            continue
                        key = canonical_key(situation)
                        if key in seen_keys:
                            rejected_duplicates += 1
                            continue
                        seen_keys.add(key)
                        row = _situation_row(situation, llm_label=llm_label, key=key)
                        out_fh.write(json.dumps(row, sort_keys=True) + "\n")
                        out_fh.flush()
                        produced += 1
                        accepted_this_batch += 1

                run_log.record(
                    idempotency_key,
                    model=client.model,
                    prompt=user_prompt,
                    response_text=completion.text,
                    usage=completion.usage,
                    cost_usd=cost,
                    extra={
                        "street": street,
                        "target_intent": target_intent,
                        "accepted": accepted_this_batch,
                        "raw_error": completion.raw_error,
                    },
                )
                run_log.write_status(
                    done=produced,
                    total=n_situations,
                    cost_usd_by_key={run_id: tracker.total_usd},
                    stop_reason=tracker.stop_reason,
                    last_error=last_error,
                )

            summary_row = {
                "_summary": True,
                "run_id": run_id,
                "seed": seed,
                "requested": n_situations,
                "produced": produced,
                "rejected_duplicates": rejected_duplicates,
                "rejected_invalid": rejected_invalid,
                "batches_attempted": attempts,
                "cost_usd": tracker.total_usd,
                "stop_reason": tracker.stop_reason,
            }
            out_fh.write(json.dumps(summary_row, sort_keys=True) + "\n")

    return GenerationSummary(
        produced=produced,
        requested=n_situations,
        cost_usd=tracker.total_usd,
        stop_reason=tracker.stop_reason,
        rejected_duplicates=rejected_duplicates,
        rejected_invalid=rejected_invalid,
        batches_attempted=attempts,
    )


def _situation_from_llm_item(
    raw_item: Mapping[str, object], street: str, target_intent: str
) -> Tuple[Optional[Situation], Optional[str]]:
    """Builds a `Situation` from a JSON object proposed by the LLM.
    `street` and `intent` are **imposed by the caller** (the coverage
    schedule), never read from `raw_item`: this is the heart of the rule
    "the code drives the coverage, not the model". The `label` field that the
    model proposes is extracted separately (`llm_label`) and **never** enters
    `situation.intent` — it is kept only to measure the
    LLM vs truth disagreement."""
    hero_raw = raw_item.get("hero")
    board_raw = raw_item.get("board")
    note_raw = raw_item.get("note", "")
    label_raw = raw_item.get("label")

    if not isinstance(hero_raw, list) or not all(isinstance(c, str) for c in hero_raw):
        return None, None
    if not isinstance(board_raw, list) or not all(isinstance(c, str) for c in board_raw):
        return None, None

    situation = Situation(
        hero=tuple(hero_raw),
        board=tuple(board_raw),
        street=street,
        intent=target_intent,
        note=note_raw if isinstance(note_raw, str) else "",
    )
    if validate_situation(situation):
        return None, None

    llm_label = label_raw if isinstance(label_raw, str) and label_raw in INTENTS else None
    return situation, llm_label


# ── `--stats`: PURE mode, no network ────────────────────────────────────────


def board_texture(board: Sequence[str]) -> str:
    """`monotone` (3+ board cards of the same suit) / `two-tone` (2) /
    `rainbow` (≤ 1 per suit) — suit counting on the board ALONE
    (never the hero's hand, unlike `label.color_taxonomy`): the
    texture is a property of the board, independent of who looks at it."""
    counts = Counter(card[1] for card in board if isinstance(card, str) and len(card) == 2)
    best = max(counts.values(), default=0)
    if best >= 3:
        return "monotone"
    if best == 2:
        return "two-tone"
    return "rainbow"


@dataclass
class CorpusStats:
    total_situations: int
    by_street: Dict[str, int]
    by_taxonomy: Dict[str, int]
    by_street_taxonomy: Dict[str, int]
    by_board_texture: Dict[str, int]
    llm_label_present: int
    llm_label_disagreements: int
    rejected_duplicates_total: int
    rejected_invalid_total: int
    runs_summarized: int


def compute_stats(path: Path) -> CorpusStats:
    """Coverage report of a JSONL corpus already written — **no network
    I/O**, just a file re-read. The `_summary` lines
    (appended once per run by `generate_corpus()`) feed the
    rejection counters; all the other lines are labelled
    situations, aggregated by street/taxonomy/texture. An invalid JSON line
    is ignored with a `RuntimeWarning` (the
    `RunLog.already_done()` pattern), never fatal."""
    path = Path(path)
    by_street: Counter = Counter()
    by_taxonomy: Counter = Counter()
    by_street_taxonomy: Counter = Counter()
    by_texture: Counter = Counter()
    total = 0
    llm_present = 0
    llm_disagree = 0
    rejected_duplicates_total = 0
    rejected_invalid_total = 0
    runs = 0

    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                warnings.warn(
                    f"{path}:{line_no}: invalid JSONL line ignored", RuntimeWarning, stacklevel=2
                )
                continue
            if not isinstance(row, dict):
                continue

            if row.get("_summary"):
                runs += 1
                rejected_duplicates_total += int(row.get("rejected_duplicates", 0) or 0)
                rejected_invalid_total += int(row.get("rejected_invalid", 0) or 0)
                continue

            total += 1
            street = str(row.get("street", "?"))
            taxonomy = str(row.get("taxonomy", "?"))
            by_street[street] += 1
            by_taxonomy[taxonomy] += 1
            by_street_taxonomy[f"{street}/{taxonomy}"] += 1
            by_texture[board_texture(row.get("board") or [])] += 1

            llm_label = row.get("llm_label")
            if llm_label is not None:
                llm_present += 1
                if row.get("llm_label_matches_truth") is False:
                    llm_disagree += 1

    return CorpusStats(
        total_situations=total,
        by_street=dict(by_street),
        by_taxonomy=dict(by_taxonomy),
        by_street_taxonomy=dict(by_street_taxonomy),
        by_board_texture=dict(by_texture),
        llm_label_present=llm_present,
        llm_label_disagreements=llm_disagree,
        rejected_duplicates_total=rejected_duplicates_total,
        rejected_invalid_total=rejected_invalid_total,
        runs_summarized=runs,
    )


def format_stats(stats: CorpusStats) -> str:
    lines = [
        f"situations: {stats.total_situations} (over {stats.runs_summarized} summarised run(s))",
        "",
        "by street:",
    ]
    for street, n in sorted(stats.by_street.items()):
        lines.append(f"  {street:<6} {n}")
    lines.append("")
    lines.append("by taxonomy:")
    for taxonomy, n in sorted(stats.by_taxonomy.items()):
        lines.append(f"  {taxonomy:<12} {n}")
    lines.append("")
    lines.append("by street × taxonomy:")
    for cell, n in sorted(stats.by_street_taxonomy.items()):
        lines.append(f"  {cell:<20} {n}")
    lines.append("")
    lines.append("by board texture:")
    for texture, n in sorted(stats.by_board_texture.items()):
        lines.append(f"  {texture:<10} {n}")
    lines.append("")
    if stats.llm_label_present:
        rate = stats.llm_label_disagreements / stats.llm_label_present
        lines.append(
            f"LLM vs truth disagreement: {stats.llm_label_disagreements}/{stats.llm_label_present} "
            f"({rate:.1%})"
        )
    else:
        lines.append("LLM vs truth disagreement: no situation with a usable 'label'")
    lines.append(f"duplicates rejected (cumulated over the runs): {stats.rejected_duplicates_total}")
    lines.append(f"invalid rejected (cumulated over the runs): {stats.rejected_invalid_total}")
    return "\n".join(lines)


# ── Subcommand `python -m pokerlm flush-corpus` ─────────────────────────────


def add_flush_corpus_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--situations", type=int, default=20, help="number of situations to generate (default: 20)"
    )
    parser.add_argument(
        "--cap-usd", type=float, default=0.20, help="spending cap in dollars (default: $0.20)"
    )
    parser.add_argument(
        "--out", type=str, default=str(DEFAULT_OUT_PATH), help="output JSONL file (append)"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the coverage schedule (default: 0)")
    parser.add_argument(
        "--env-path", type=str, default=str(default_env_path()), help="path of the local .env"
    )
    parser.add_argument(
        "--run-dir", type=str, default=str(DEFAULT_RUN_DIR), help="directory of the run log"
    )
    parser.add_argument(
        "--run-id", type=str, default=None, help="run identifier (default derived from --seed)"
    )
    parser.add_argument(
        "--stats",
        type=str,
        default=None,
        metavar="FILE",
        help="PURE mode (no network): prints the coverage report of FILE and exits",
    )


def run(args: argparse.Namespace) -> int:
    if args.stats is not None:
        stats = compute_stats(Path(args.stats))
        print(format_stats(stats))
        return 0

    if not eval7_c.is_available():
        print(f"pokerlm flush-corpus: {UNAVAILABLE_MESSAGE}", file=sys.stderr)
        return 1

    load_dotenv(Path(args.env_path))

    run_id = args.run_id or f"flushcorpus-seed{args.seed}"
    try:
        summary = generate_corpus(
            n_situations=args.situations,
            cap_usd=args.cap_usd,
            out_path=Path(args.out),
            seed=args.seed,
            run_dir=Path(args.run_dir),
            run_id=run_id,
        )
    except ValueError as exc:
        print(f"pokerlm flush-corpus: {exc}", file=sys.stderr)
        return 1

    print(f"{summary.produced}/{summary.requested} situations written to {args.out}")
    print(f"cumulated cost: {summary.cost_usd:.4f} USD (cap {args.cap_usd:.4f} USD)")
    if summary.stop_reason:
        print(f"stop: {summary.stop_reason}")
    print(
        f"batches attempted: {summary.batches_attempted} — duplicates rejected: "
        f"{summary.rejected_duplicates} — invalid rejected: {summary.rejected_invalid}"
    )
    return 0 if summary.produced >= summary.requested or summary.stop_reason else 1


__all__ = [
    "SYSTEM_PROMPT_TEMPLATE",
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
