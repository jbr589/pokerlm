"""Generation and inspection of the next-token distribution.

Two subcommands:

    python -m pokerlm sample [--temp T] [--n N] [--seed S] ...
        Generates `N` complete hands, token by token, from [BOS] alone.

    python -m pokerlm next "<CPN prefix>" [--seed S] ...
        Prints the probability distribution of the token following a hand
        prefix (softmax of the logits, sorted, top K).

⚠️ Verified trap (measured cost: val loss 1.2506 -> 3.1801 nats if forgotten):
the model was trained with `add_special_tokens=True`
(`pokerlm.train.tokenize_texts`), hence with [BOS] at the head of every
sequence. Generation therefore ALWAYS starts the context with `[BOS_ID]` —
never an empty sequence — and `next` manually prepends `[BOS]` to its prefix
rather than using `tokenizer.encode(..., add_special_tokens=True)`
(which would also append a terminal [EOS], unwanted for a partial prefix:
see `encode_prefix_ids()` below).

Every command here is non-deterministic by nature (sampling) — both
subcommands therefore accept `--seed` and use it for every random
draw (documentation convention, `docs/6-generation.md`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .lang.tokenizer import BOS_ID, EOS_ID, PAD_ID, get_default_tokenizer
from .lang.vocab import CARDS, ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE
from .model import PokerGPT, build_model, load_model
from .validity import ValidityReport, format_report, validate_ids

# Ids of the 52 card tokens, and boolean vector (True at the index of a card) —
# built once, reused by the mask of constrained decoding
# (`--constrained`, see `generate_batch`).
_CARD_IDS = torch.tensor(sorted(TOKEN_TO_ID[c] for c in CARDS), dtype=torch.long)
_IS_CARD_ID = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
_IS_CARD_ID[_CARD_IDS] = True

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_MAX_NEW_TOKENS = 128


# ── Model resolution ─────────────────────────────────────────────────────────


def find_latest_checkpoint(runs_dir: Path = DEFAULT_RUNS_DIR) -> Optional[Path]:
    """The most recent `best.pt` under `runs_dir/<timestamp>/best.pt` — the
    lexicographic sort of the timestamp name (`YYYYMMDD-HHMMSS`) matches
    chronological order, no need to read the file dates."""
    candidates = sorted(runs_dir.glob("*/best.pt"))
    return candidates[-1] if candidates else None


def _display_path(path: Path) -> str:
    """Path relative to the repository root when possible — the commands of
    `docs/6-generation.md` are run from the root, and an absolute path
    (specific to the machine that generated the documentation) would break their
    byte-for-byte reproducibility from one machine to the next."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def resolve_model(checkpoint: Optional[str], seed: int, device: str) -> Tuple[PokerGPT, str]:
    """Loads an explicit checkpoint, or the most recent one under `runs/`, or —
    failing that — seeded random weights (same conventions as
    `pokerlm/__main__.py::_cmd_inspect`)."""
    path = Path(checkpoint) if checkpoint is not None else find_latest_checkpoint()
    if path is None:
        model = build_model(seed=seed).to(device)
        model.eval()
        return model, f"RANDOM weights, UNTRAINED model (seed {seed}) — no checkpoint under {DEFAULT_RUNS_DIR}/"
    model = load_model(str(path), device=device)
    return model, f"checkpoint {_display_path(path)}"


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


# ── Encoding a prefix (never a terminal [EOS]) ──────────────────────────────


def encode_prefix_ids(prefix: str) -> List[int]:
    """`[BOS_ID]` + the prefix encoded WITHOUT special tokens. A prefix is
    not a complete hand: appending an [EOS] to it (which is what
    `tokenizer.encode(prefix, add_special_tokens=True)` would do, since its
    `TemplateProcessing` unconditionally wraps in [BOS] AND [EOS])
    would break the question asked by `next` — "what comes after?" makes no
    sense after the end of a sequence."""
    tokenizer = get_default_tokenizer()
    body = tokenizer.encode_ids(prefix, add_special_tokens=False) if prefix.strip() else []
    return [BOS_ID] + body


# ── Autoregressive generation (batched) ─────────────────────────────────────


@torch.no_grad()
def generate_batch(
    model: PokerGPT,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    greedy: bool,
    device: str,
    generator: torch.Generator,
    prefix_ids: Optional[Sequence[int]] = None,
    constrained: bool = False,
) -> List[List[int]]:
    """Generates `batch_size` sequences in parallel from `prefix_ids`
    (by default `[BOS_ID]` alone — a complete hand, chosen end to end
    by the model). Each sequence continues until `[EOS]` or
    `max_new_tokens` — sequences that are already closed get `[PAD]`
    injected (removed afterwards by `validity.py`, which treats a sequence without
    `[EOS]` as a distinct grammar failure).

    `constrained=True`: constrained decoding (§9, docs/6-generation.md). Before
    each draw, the logit of every card **already dealt earlier in
    THIS sequence** (the hero's hand as well as the board cards, whatever the
    street) is set to `-inf` — it then has a probability of exactly zero
    of being drawn again, `argmax` and `multinomial` included. Nothing else
    changes: same model, same temperature, same seed. It is not the
    model that learns not to repeat a card, it is the mask that structurally
    forbids it — see the warning in chapter 6: a
    validity rate of ~100% obtained this way proves nothing about what the
    model has learned, only about what the decoder guarantees."""
    model.eval()
    context_len = model.config.context_len
    start = list(prefix_ids) if prefix_ids is not None else [BOS_ID]
    ids = torch.tensor([start] * batch_size, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    dealt = None
    is_card_id = None
    if constrained:
        is_card_id = _IS_CARD_ID.to(device)
        dealt = torch.zeros(batch_size, VOCAB_SIZE, dtype=torch.bool, device=device)
        for tok_id in start:
            if bool(is_card_id[tok_id]):
                dealt[:, tok_id] = True

    for _ in range(max_new_tokens):
        if ids.shape[1] >= context_len or bool(finished.all()):
            break
        logits, _ = model(ids)
        next_logits = logits[:, -1, :]
        if dealt is not None:
            next_logits = next_logits.masked_fill(dealt, float("-inf"))
        if greedy:
            next_ids = next_logits.argmax(dim=-1)
        else:
            next_logits = next_logits / max(temperature, 1e-6)
            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                kth_value = torch.topk(next_logits, k, dim=-1).values[:, -1:]
                next_logits = next_logits.masked_fill(next_logits < kth_value, float("-inf"))
            probs = F.softmax(next_logits, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        next_ids = torch.where(finished, torch.full_like(next_ids, PAD_ID), next_ids)
        ids = torch.cat([ids, next_ids.unsqueeze(1)], dim=1)
        finished = finished | (next_ids == EOS_ID)
        if dealt is not None:
            # Marks as "already dealt" ONLY the rows whose drawn token
            # is actually a card — marking anything else (an action,
            # a street tag) would wrongly forbid regenerating it later.
            is_card_next = is_card_id[next_ids]
            rows = torch.arange(batch_size, device=device)[is_card_next]
            cols = next_ids[is_card_next]
            dealt[rows, cols] = True

    return [row.tolist() for row in ids]


def ids_to_tokens(ids: Sequence[int]) -> List[str]:
    return [ID_TO_TOKEN[i] for i in ids]


def truncate_at_eos(ids: Sequence[int]) -> List[int]:
    """Cuts a generated sequence just after its first `[EOS]` (included).

    `generate_batch` generates a RECTANGULAR batch: once a sequence
    is finished, it keeps receiving `[PAD]` until the whole batch
    has reached `max_new_tokens` — an implementation detail of the generation
    harness, not part of what the model produced. Without this
    truncation, `validate_hand` would see this padding `[PAD]` as
    "content after [EOS]" and wrongly reject almost all
    hands (measured: 998/1000 before this fix). With no `[EOS]` at all
    (sequence cut off by the context), the sequence is returned as
    is — `validate_hand` then correctly treats it as a
    `eos_absent` grammar failure."""
    out: List[int] = []
    for tok_id in ids:
        out.append(tok_id)
        if tok_id == EOS_ID:
            break
    return out


def format_hand(ids: Sequence[int]) -> str:
    """Readable rendering of a generated hand: the tokens between [BOS] and [EOS]
    (excluded), joined by spaces — the CPN form as displayed
    everywhere else in the project (`tokens`, `inspect`)."""
    tokens = ids_to_tokens(truncate_at_eos(ids))
    if tokens and tokens[0] == "[BOS]":
        tokens = tokens[1:]
    if tokens and tokens[-1] == "[EOS]":
        tokens = tokens[:-1]
    return " ".join(tokens)


# ── `sample` subcommand ──────────────────────────────────────────────────────


def run_sample(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    model, origin = resolve_model(args.checkpoint, args.seed, device)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    print(f"Model: {origin}")
    mode = "greedy (argmax)" if args.greedy else f"temperature {args.temp:g}" + (
        f", top_k {args.top_k}" if args.top_k > 0 else ""
    )
    if args.constrained:
        mode += ", CONSTRAINED decoding (cards already dealt masked to -inf)"
    print(f"Generation: {args.n} hand(s), {mode}, seed {args.seed}")
    print()

    batch_size = min(args.n, args.batch_size)
    hands: List[List[int]] = []
    remaining = args.n
    while remaining > 0:
        this_batch = min(batch_size, remaining)
        hands.extend(
            generate_batch(
                model,
                this_batch,
                args.max_new_tokens,
                args.temp,
                args.top_k,
                args.greedy,
                device,
                generator,
                constrained=args.constrained,
            )
        )
        remaining -= this_batch

    if args.validate:
        report, results = _validate_hands(hands)
        regime_title = "constrained" if args.constrained else "free"
        print(
            format_report(
                report,
                title=f"{report.total} hands generated (T={args.temp:g}, seed={args.seed}, {regime_title} decoding)",
            )
        )
        if args.show:
            print()
            print(f"Examples (the first {args.show}):")
            for i in range(min(args.show, len(hands))):
                verdict = "OK" if results[i].valid else f"INVALID [{results[i].category}/{results[i].reason}]"
                print(f"  {i + 1:>3}. [{verdict}] {format_hand(hands[i])}")
    else:
        for i, hand_ids in enumerate(hands, start=1):
            print(f"{i:>3}. {format_hand(hand_ids)}")

    return 0


def _validate_hands(hands: Sequence[Sequence[int]]):
    from .validity import validate_many

    return validate_many(ids_to_tokens(truncate_at_eos(h)) for h in hands)


# ── `next` subcommand ────────────────────────────────────────────────────────


def _render_distribution(probs: torch.Tensor, k: int, bar_width: int = 30) -> List[str]:
    """Bars sorted by decreasing probability, ABSOLUTE scale (not
    relative to the maximum): `bar_width` characters = 100% — two
    distributions remain visually comparable with each other, which is what
    `docs/6-generation.md` shows by comparing several temperatures."""
    top = torch.topk(probs, k=min(k, probs.numel()))
    lines = []
    for rank, (p, idx) in enumerate(zip(top.values.tolist(), top.indices.tolist()), start=1):
        bar = "#" * round(p * bar_width)
        token = ID_TO_TOKEN[idx]
        lines.append(f"{rank:>2}. {token:<10} {p * 100:6.2f}%  {bar}")
    return lines


def next_token_distribution(model: PokerGPT, prefix_ids: Sequence[int], device: str) -> torch.Tensor:
    """Probability distribution (softmax, WITHOUT temperature) of the token
    following `prefix_ids` — one forward pass, nothing else.

    Extracted from `run_next()` to be reusable by
    `pokerlm.ui.agent.ModelAgent` (the model-driven seat): this is
    exactly the **raw** distribution that the page calls "the brain",
    before any legality mask. `run_next()` now calls it too —
    the output printed by `python -m pokerlm next` has not changed by a
    single byte (`docs/6-generation.md`, compared by `check-docs`)."""
    model.eval()
    ids = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(ids)
    return F.softmax(logits[0, -1], dim=-1)


def run_next(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    model, origin = resolve_model(args.checkpoint, args.seed, device)
    model.eval()

    prefix_ids = encode_prefix_ids(args.cpn)
    if len(prefix_ids) > model.config.context_len:
        print(
            f"prefix of {len(prefix_ids)} tokens > model context ({model.config.context_len})",
            file=sys.stderr,
        )
        return 1

    print(f"Model: {origin}")
    print(f"Prefix: {len(prefix_ids)} token(s), [BOS] included, never an [EOS] (see the module docstring)")
    print(f"  {' '.join(ID_TO_TOKEN[i] for i in prefix_ids)}")
    print()

    probs = next_token_distribution(model, prefix_ids, device)

    print(f"Distribution of the next token (top {args.topk}):")
    for line in _render_distribution(probs, args.topk):
        print(line)

    return 0


# ── CLI ───────────────────────────────────────────────────────────────────


def add_sample_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temp", type=float, default=0.8, help="sampling temperature (default: 0.8)")
    parser.add_argument("--n", type=int, default=1, help="number of hands to generate (default: 1)")
    parser.add_argument("--top-k", type=int, default=0, help="0 = disabled (default); otherwise keeps only the k most probable logits")
    parser.add_argument("--greedy", action="store_true", help="deterministic argmax — ignores --temp and --top-k")
    parser.add_argument(
        "--constrained", action="store_true",
        help="constrained decoding: masks to -inf every card already dealt in the current hand "
        "(hero's hand + board) — see docs/6-generation.md §9, this is NOT proof that the "
        "model has learned the constraint, only that the mask enforces it",
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default: 0) — REQUIRED for any replayable output")
    parser.add_argument("--checkpoint", type=str, default=None, help="default: the most recent under runs/*/best.pt")
    parser.add_argument("--device", type=str, default="auto", help="auto (default), cpu, or cuda")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=512, help="size of the batches generated in parallel")
    parser.add_argument("--validate", action="store_true", help="mechanically validates the generated hands (pokerlm/validity.py) and prints the report instead of the detail of each hand")
    parser.add_argument("--show", type=int, default=5, help="with --validate, number of examples shown (default: 5)")


def add_next_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("cpn", help="hand prefix in CPN notation (in quotes)")
    parser.add_argument("--topk", type=int, default=8, help="number of tokens shown (default: 8)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the fallback random model if no checkpoint is found (default: 0)")
    parser.add_argument("--checkpoint", type=str, default=None, help="default: the most recent under runs/*/best.pt")
    parser.add_argument("--device", type=str, default="auto", help="auto (default), cpu, or cuda")


def build_sample_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pokerlm sample")
    add_sample_arguments(parser)
    return parser


def build_next_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pokerlm next")
    add_next_arguments(parser)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerlm.sample")
    sub = parser.add_subparsers(dest="command", required=True)
    add_sample_arguments(sub.add_parser("sample"))
    add_next_arguments(sub.add_parser("next"))
    args = parser.parse_args(argv)
    if args.command == "sample":
        return run_sample(args)
    return run_next(args)


if __name__ == "__main__":
    raise SystemExit(main())
