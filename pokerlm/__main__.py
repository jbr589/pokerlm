"""Entry point for `python -m pokerlm` — an argparse dispatcher by subcommand.

`tokens` (the tokenizer), `build-data` (ACPC corpus), `inspect` (the model),
`train` (training), `sample` / `next` (generation), `eval` (what the model
has learned), `atlas` (the standalone HTML atlas), `check-docs` (the gate that
replays every ```console``` block of `docs/*.md` and compares its output byte
for byte — cf. `pokerlm/checkdocs.py`), `postflop` (postflop probe — what the
model sees of the board, cf. `pokerlm/postflop.py`), `showdowns` (correctness
of the `[WIN]`/`[LOSE]`/`[SPLIT]` declared by the corpus, against two
independent evaluators — cf. `pokerlm/validity.py`), `ui` (local web
interface: play against PokerLM or watch it play, SSE + stdlib POST, dev-only
— cf. `pokerlm/ui/server.py`, `pokerlm/ui/cli.py`), `llm-preflight` (checks
the 3 LLM keys, reads the queryable balances/credits, pings the 8 league
models — cf. `pokerlm/llm/preflight.py`), `league` (PokerLM against a remote
LLM, headless, on duplicate deals — cf. `pokerlm/league/run.py`),
`flush-corpus` (a corpus of postflop situations aimed at PokerLM's flush
blind spot, DeepSeek proposes, the independent C evaluator decides — cf.
`pokerlm/flushcorpus/generate.py`), `aux-data` (converts `data/train.jsonl`
into `data/anti-flush-blindness/train-aux.jsonl`, an auxiliary flush-taxonomy
signal — cf. `pokerlm/flushcorpus/auxsignal.py`, `DECISION-conversion.md`
§ 7.2), `aux-eval` (a diagnostic instrument **outside the criterion** — cf.
`pokerlm/flushcorpus/auxeval.py`, `DECISION-conversion.md` § 7.5) and
`export-weights` (writes a checkpoint's weights only — cf.
`pokerlm/export.py`) are all implemented.
"""

from __future__ import annotations

import argparse
import sys

from .lang.tokenizer import UNK_TOKEN, get_default_tokenizer
from .lang.vocab import ID_TO_TOKEN, VOCAB_SIZE

SUBCOMMANDS = (
    "build-data",
    "tokens",
    "inspect",
    "train",
    "sample",
    "next",
    "eval",
    "postflop",
    "showdowns",
    "atlas",
    "check-docs",
    "ui",
    "llm-preflight",
    "league",
    "flush-corpus",
    "aux-data",
    "aux-eval",
    "export-weights",
    "paired-report",
)


def _not_implemented(name: str) -> int:
    print(
        f"pokerlm: subcommand not implemented: {name!r} "
        "(not yet ported)",
        file=sys.stderr,
    )
    return 1


def _cmd_tokens(cpn: str) -> int:
    """Encodes `cpn` and prints a token / id table, then flags the
    `[UNK]` tokens (genuinely out of vocabulary — `[RESULT_UNKNOWN]` is never
    one of them, see `pokerlm/lang/vocab.py`)."""
    tokenizer = get_default_tokenizer()
    encoded = tokenizer.encode(cpn)
    tokens = encoded.tokens
    ids = encoded.ids

    print(f"Vocabulary: {VOCAB_SIZE} tokens")
    print()

    if not tokens:
        print("(no tokens — empty string)")
        return 0

    idx_width = max(len(str(len(tokens) - 1)), 1)
    tok_width = max(len(tok) for tok in tokens)
    header = f"{'#':>{idx_width}}  {'token':<{tok_width}}  id"
    print(header)
    print("-" * len(header))
    for i, (tok, tid) in enumerate(zip(tokens, ids)):
        marker = "  <-- [UNK]" if tok == UNK_TOKEN else ""
        print(f"{i:>{idx_width}}  {tok:<{tok_width}}  {tid}{marker}")

    unk_positions = [i for i, tok in enumerate(tokens) if tok == UNK_TOKEN]
    print()
    if unk_positions:
        print(f"[UNK]: {len(unk_positions)} occurrence(s) — position(s) {unk_positions}")
    else:
        print("[UNK]: 0 occurrences")

    return 0


# ── inspect ─────────────────────────────────────────────────────────────────

# ASCII ramp of the attention map: 10 levels, from weakest to strongest. No
# character is a space, by design — a row of the map therefore never ends in
# a blank, and the outputs pasted into `docs/` stay comparable byte for byte
# (`check-docs`).
_RAMP = ".,:-=+*#%@"


def _grouped(n: int) -> str:
    """Integer with comma-separated thousands: 2737536 → '2,737,536'."""
    return f"{n:,}"


def _ascii_attention(weights, tokens: list[str], layer: int, head: int) -> list[str]:
    """Renders a `(T, T)` attention map as ASCII.

    A **row** = a token that looks; a **column** = a token that is looked at.
    Row `t` stops at column `t`: beyond it, attention is forbidden by the
    causal mask (the model cannot read the future). The triangle is not a
    display choice, it is the very shape of the mask.
    """
    n_tokens = len(tokens)
    tok_width = max(len(t) for t in tokens)
    label_width = len(str(n_tokens - 1)) + 1 + tok_width
    prefix = " " * (label_width + 1)

    lines = [f"Attention map — layer {layer}, head {head}"]
    lines.append(
        f"Scale: '{_RAMP[0]}' = 0-10%, then "
        + " ".join(f"'{c}'" for c in _RAMP[1:-1])
        + f", '{_RAMP[-1]}' = 90-100%"
    )
    lines.append("")

    if n_tokens > 10:
        tens = "".join(str(j // 10) if j >= 10 else " " for j in range(n_tokens))
        lines.append((prefix + tens).rstrip())
    lines.append(prefix + "".join(str(j % 10) for j in range(n_tokens)))

    for i, tok in enumerate(tokens):
        label = f"{i:>{len(str(n_tokens - 1))}} {tok:<{tok_width}}"
        row = "".join(
            _RAMP[min(9, int(float(weights[i][j]) * 10))] for j in range(i + 1)
        )
        lines.append(f"{label} {row}")

    return lines


def _cmd_inspect(
    cpn: str,
    layer: int,
    head: int,
    neighbors: str | None,
    topk: int,
    seed: int,
    checkpoint: str | None,
    show_map: bool = True,
    stats: bool = False,
    norms: bool = False,
    causal_check: int | None = None,
) -> int:
    """Opens up the model on a hand: the attention map of a layer/head, and
    the neighbourhood of a token in the embedding space."""
    import torch

    from .model import build_model, embedding_structure, load_model

    if checkpoint is not None:
        model = load_model(checkpoint)
        origin = f"checkpoint {checkpoint}"
    else:
        # Random but **seeded** weights: the output is replayable.
        model = build_model(seed=seed)
        origin = f"RANDOM weights, model NOT trained (seed {seed})"
    model.eval()

    config = model.config
    print(f"Model: {origin}")
    print(
        f"Config: {config.n_layers} layers × {config.n_heads} heads, "
        f"dim {config.dim}, context {config.context_len}, vocab {config.vocab_size}"
    )
    print(f"Parameters: {_grouped(model.num_params())}")
    print()

    encoded = get_default_tokenizer().encode(cpn)
    tokens = encoded.tokens
    if not tokens:
        print("(no tokens — empty string)", file=sys.stderr)
        return 1
    if len(tokens) > config.context_len:
        print(
            f"sequence of {len(tokens)} tokens > model context "
            f"({config.context_len})",
            file=sys.stderr,
        )
        return 1

    print(f"Sequence: {len(tokens)} tokens ({UNK_TOKEN}: {tokens.count(UNK_TOKEN)})")

    if show_map:
        print()
        ids = torch.tensor([encoded.ids], dtype=torch.long)
        with torch.no_grad():
            weights = model.attention_map(ids, layer=layer, head=head)

        for line in _ascii_attention(weights.tolist(), tokens, layer, head):
            print(line)
        print()
        row_sums = weights.sum(dim=-1)
        print(
            f"Sum of each row: min {row_sums.min():.4f}, max {row_sums.max():.4f} "
            "(a softmax produces a probability distribution)"
        )

    if norms:
        print()
        ids = torch.tensor([encoded.ids], dtype=torch.long)
        with torch.no_grad():
            _, _, internals = model(ids, return_internals=True)
        print("Residual stream — mean L2 norm of a token vector")
        print(f"  embedding output     : {internals.embeddings.norm(dim=-1).mean():7.3f}")
        for i, output in enumerate(internals.block_outputs):
            print(f"  after block {i + 1:<2}       : {output.norm(dim=-1).mean():7.3f}")

    if causal_check is not None:
        print()
        n = len(tokens)
        if not 0 <= causal_check < n:
            print(f"position {causal_check} outside the sequence (0..{n - 1})", file=sys.stderr)
            return 1
        ids = torch.tensor([encoded.ids], dtype=torch.long)
        # Deterministic substitute: the next token in the vocabulary.
        replacement_id = (int(ids[0, causal_check]) + 1) % config.vocab_size
        modified = ids.clone()
        modified[0, causal_check] = replacement_id
        with torch.no_grad():
            before, _ = model(ids)
            after, _ = model(modified)
        gap = (before - after).abs().amax(dim=-1)[0]
        print(
            f"Causal mask — we replace token {causal_check} "
            f"({tokens[causal_check]} -> {ID_TO_TOKEN[replacement_id]}) and compare the logits again"
        )
        if causal_check == 0:
            print("  (no position before the modification)")
        else:
            print(
                f"  positions 0..{causal_check - 1} (before the modification): "
                f"maximum difference {float(gap[:causal_check].max()):.2e}"
            )
        print(
            f"  positions {causal_check}..{n - 1} (from the modification onwards): "
            f"maximum difference {float(gap[causal_check:].max()):.2e}"
        )

    if stats:
        print()
        print("Structure of the embedding space — mean cosine similarity")
        for label, mean, n in embedding_structure(model):
            print(f"  {label}: {mean:+.4f}   ({n} pairs)")

    if neighbors is not None:
        print()
        try:
            neighbours = model.nearest_neighbors(neighbors, k=topk)
        except KeyError as exc:
            print(str(exc).strip("\"'"), file=sys.stderr)
            return 1
        print(f"Neighbours of '{neighbors}' in the embedding space (cosine, top {topk})")
        for rank, (tok, sim) in enumerate(neighbours, start=1):
            print(f"  {rank:>2}. {sim:+.4f}  {tok}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pokerlm",
        description="Poker language model — command-line tooling.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{%s}" % ",".join(SUBCOMMANDS))

    for name in SUBCOMMANDS:
        if name == "tokens":
            tokens_parser = subparsers.add_parser(
                name, help="encodes a CPN string and prints the token/id breakdown"
            )
            tokens_parser.add_argument(
                "cpn", help="string in CPN notation to encode (in quotes)"
            )
            continue

        if name == "build-data":
            from .data.build import DEFAULT_OUT_DIR, DEFAULT_SEED, DEFAULT_SOURCE_DIR

            build_data_parser = subparsers.add_parser(
                name, help="parses data/acpc/2009 -> data/{train,val,test}.jsonl"
            )
            build_data_parser.add_argument(
                "--source-dir", type=str, default=str(DEFAULT_SOURCE_DIR)
            )
            build_data_parser.add_argument(
                "--out-dir", type=str, default=str(DEFAULT_OUT_DIR)
            )
            build_data_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
            build_data_parser.add_argument(
                "--legacy-split",
                action="store_true",
                help="split by file (original behaviour) instead of by match number",
            )
            continue

        if name == "train":
            from .train import DEFAULT_RUNS_DIR, DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_TOKENS

            train_parser = subparsers.add_parser(
                name, help="trains the model on train.jsonl, selects best.pt on val.jsonl"
            )
            train_parser.add_argument(
                "--fast", action="store_true",
                help="quick smoke test: bounded subset + 50 steps",
            )
            train_parser.add_argument("--train-path", type=str, default=str(DEFAULT_TRAIN_PATH))
            train_parser.add_argument("--val-path", type=str, default=str(DEFAULT_VAL_PATH))
            train_parser.add_argument("--out-dir", type=str, default=str(DEFAULT_RUNS_DIR))
            train_parser.add_argument("--device", type=str, default="auto")
            train_parser.add_argument("--seed", type=int, default=0)
            train_parser.add_argument("--batch-size", type=int, default=32)
            train_parser.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
            train_parser.add_argument("--steps", type=int, default=0)
            train_parser.add_argument("--max-train-lines", type=int, default=0)
            train_parser.add_argument("--max-val-lines", type=int, default=0)
            train_parser.add_argument("--eval-interval", type=int, default=None)
            train_parser.add_argument("--resume", type=str, default=None)
            continue

        if name == "sample":
            from .sample import add_sample_arguments

            sample_parser = subparsers.add_parser(
                name, help="generates complete hands (temperature, top_k, greedy)"
            )
            add_sample_arguments(sample_parser)
            continue

        if name == "next":
            from .sample import add_next_arguments

            next_parser = subparsers.add_parser(
                name, help="next-token distribution for a CPN prefix"
            )
            add_next_arguments(next_parser)
            continue

        if name == "inspect":
            inspect_parser = subparsers.add_parser(
                name,
                help="opens up the model on a hand: attention + embeddings",
            )
            inspect_parser.add_argument(
                "cpn", help="string in CPN notation to inspect (in quotes)"
            )
            inspect_parser.add_argument(
                "--layer", type=int, default=0, help="layer to display (default: 0)"
            )
            inspect_parser.add_argument(
                "--head", type=int, default=0, help="attention head (default: 0)"
            )
            inspect_parser.add_argument(
                "--neighbors",
                metavar="TOKEN",
                default=None,
                help="shows the nearest neighbours of TOKEN in the embedding space",
            )
            inspect_parser.add_argument(
                "--topk", type=int, default=8, help="number of neighbours (default: 8)"
            )
            inspect_parser.add_argument(
                "--seed",
                type=int,
                default=0,
                help="seed for initialising the random weights (default: 0) — "
                "makes the output reproducible as long as the model is not trained",
            )
            inspect_parser.add_argument(
                "--checkpoint",
                default=None,
                help="loads a trained model instead of drawing one at random",
            )
            inspect_parser.add_argument(
                "--no-map",
                action="store_true",
                help="does not display the attention map (embedding inspection only)",
            )
            inspect_parser.add_argument(
                "--stats",
                action="store_true",
                help="measures the structure of the embedding space (mean cosines)",
            )
            inspect_parser.add_argument(
                "--norms",
                action="store_true",
                help="norm of the residual stream, layer by layer",
            )
            inspect_parser.add_argument(
                "--causal-check",
                type=int,
                metavar="POSITION",
                default=None,
                help="modifies the token at POSITION and measures what moves before / after",
            )
            continue

        if name == "eval":
            from .eval import add_eval_arguments

            eval_parser = subparsers.add_parser(
                name,
                help="measures what the model has learned: a bench of 52 situations "
                "+ a hand-strength probe over the 169 preflop hands",
            )
            add_eval_arguments(eval_parser)
            continue

        if name == "postflop":
            from .postflop import add_postflop_arguments

            postflop_parser = subparsers.add_parser(
                name,
                help="postflop probe: what the model sees of the board (rank "
                "vs flush, interacting 2×2 designs, orientation guard)",
            )
            add_postflop_arguments(postflop_parser)
            continue

        if name == "showdowns":
            from .validity import add_showdowns_arguments

            showdowns_parser = subparsers.add_parser(
                name,
                help="checks the correctness of the corpus's [WIN]/[LOSE]/[SPLIT] "
                "against two independent evaluators (pokerlm/validity.py)",
            )
            add_showdowns_arguments(showdowns_parser)
            continue

        if name == "atlas":
            from .atlas import add_atlas_arguments

            atlas_parser = subparsers.add_parser(
                name,
                help="generates docs/atlas.html — a standalone page (attention, embeddings, "
                "hand-strength probe), no network request",
            )
            add_atlas_arguments(atlas_parser)
            continue

        if name == "check-docs":
            from .checkdocs import add_check_docs_arguments

            check_docs_parser = subparsers.add_parser(
                name,
                help="replays every ```console``` block of docs/*.md and compares its "
                "output byte for byte (the `make check` gate)",
            )
            add_check_docs_arguments(check_docs_parser)
            continue

        if name == "ui":
            from .ui.cli import add_ui_arguments

            ui_parser = subparsers.add_parser(
                name,
                help="local web interface: play against PokerLM or watch it "
                "play (SSE + POST, stdlib, dev-only, 127.0.0.1)",
            )
            add_ui_arguments(ui_parser)
            continue

        if name == "llm-preflight":
            from .llm.preflight import add_llm_preflight_arguments

            llm_preflight_parser = subparsers.add_parser(
                name,
                help="checks the 3 LLM keys: queryable balances/credits, "
                "ping of the 8 league models",
            )
            add_llm_preflight_arguments(llm_preflight_parser)
            continue

        if name == "league":
            from .league.run import add_league_arguments

            league_parser = subparsers.add_parser(
                name,
                help="PokerLM vs remote LLMs league: duplicate deals, "
                "headless, capped per provider, resumable",
            )
            add_league_arguments(league_parser)
            continue

        if name == "flush-corpus":
            from .flushcorpus.generate import add_flush_corpus_arguments

            flush_corpus_parser = subparsers.add_parser(
                name,
                help="corpus of postflop situations aimed at PokerLM's flush blind "
                "spot: DeepSeek proposes, the independent C "
                "evaluator decides — cf. pokerlm/flushcorpus/",
            )
            add_flush_corpus_arguments(flush_corpus_parser)
            continue

        if name == "aux-data":
            from .flushcorpus.auxsignal import add_aux_data_arguments

            aux_data_parser = subparsers.add_parser(
                name,
                help="anti-flush-blindness: converts data/train.jsonl "
                "into data/anti-flush-blindness/train-aux.jsonl (an auxiliary "
                "flush-taxonomy signal) — cf. DECISION-conversion.md § 7.2",
            )
            add_aux_data_arguments(aux_data_parser)
            continue

        if name == "aux-eval":
            from .flushcorpus.auxeval import add_aux_eval_arguments

            aux_eval_parser = subparsers.add_parser(
                name,
                help="anti-flush-blindness, a diagnostic instrument OUTSIDE THE CRITERION: "
                "accuracy of the auxiliary head on the flush corpus — cf. "
                "DECISION-conversion.md § 7.5",
            )
            add_aux_eval_arguments(aux_eval_parser)
            continue

        if name == "export-weights":
            from .export import add_export_weights_arguments

            export_weights_parser = subparsers.add_parser(
                name,
                help="writes a checkpoint's weights only (no optimiser state) "
                "— the file that `docs/` and inference read back",
            )
            add_export_weights_arguments(export_weights_parser)
            continue

        if name == "paired-report":
            from .paired import add_paired_report_arguments

            paired_report_parser = subparsers.add_parser(
                name,
                help="paired difference between two runs of journals against the rule-based "
                "adversaries (new minus reference, on the common seeds) — cf. pokerlm/paired.py",
            )
            add_paired_report_arguments(paired_report_parser)
            continue

        # No arguments declared here: each subcommand will receive its own
        # options when it is implemented. In the meantime, `parse_known_args`
        # (see `main`) lets flags such as `--fast` through without argparse
        # rejecting them itself — the lack of an implementation remains the
        # only cause of failure at this stage.
        subparsers.add_parser(name, help=f"(not implemented) {name}")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, _extra = parser.parse_known_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "tokens":
        return _cmd_tokens(args.cpn)

    if args.command == "inspect":
        return _cmd_inspect(
            args.cpn,
            layer=args.layer,
            head=args.head,
            neighbors=args.neighbors,
            topk=args.topk,
            seed=args.seed,
            checkpoint=args.checkpoint,
            show_map=not args.no_map,
            stats=args.stats,
            norms=args.norms,
            causal_check=args.causal_check,
        )

    if args.command == "build-data":
        from pathlib import Path

        from .data.build import build, _print_summary

        summary = build(
            source_dir=Path(args.source_dir),
            out_dir=Path(args.out_dir),
            seed=args.seed,
            legacy_split=args.legacy_split,
        )
        _print_summary(summary)
        return 0

    if args.command == "train":
        from .train import run as _train_run

        return _train_run(args)

    if args.command == "sample":
        from .sample import run_sample

        return run_sample(args)

    if args.command == "next":
        from .sample import run_next

        return run_next(args)

    if args.command == "eval":
        from .eval import run as _eval_run

        return _eval_run(args)

    if args.command == "postflop":
        from .postflop import run as _postflop_run

        return _postflop_run(args)

    if args.command == "showdowns":
        from .validity import run_showdowns

        return run_showdowns(args)

    if args.command == "atlas":
        from .atlas import run as _atlas_run

        return _atlas_run(args)

    if args.command == "check-docs":
        from .checkdocs import run as _check_docs_run

        return _check_docs_run(args)

    if args.command == "ui":
        from .ui.cli import run_ui

        return run_ui(args)

    if args.command == "llm-preflight":
        from .llm.preflight import run as _llm_preflight_run

        return _llm_preflight_run(args)

    if args.command == "league":
        from .league.run import run as _league_run

        return _league_run(args)

    if args.command == "flush-corpus":
        from .flushcorpus.generate import run as _flush_corpus_run

        return _flush_corpus_run(args)

    if args.command == "aux-data":
        from .flushcorpus.auxsignal import run_aux_data

        return run_aux_data(args)

    if args.command == "aux-eval":
        from .flushcorpus.auxeval import run as _aux_eval_run

        return _aux_eval_run(args)

    if args.command == "export-weights":
        from .export import run as _export_weights_run

        return _export_weights_run(args)

    if args.command == "paired-report":
        from .paired import run as _paired_report_run

        return _paired_report_run(args)

    return _not_implemented(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
