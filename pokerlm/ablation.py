"""Taking the transformer block apart, piece by piece, and watching what breaks.

A chapter that claims "residual connections are indispensable" without
showing it asks to be taken on trust. This module runs the experiment:
it trains the **same** model, on the **same** data, with the **same**
seed, removing one piece each time — residuals, LayerNorm, MLP — and
prints the loss curves side by side.

    python -m pokerlm.ablation --steps 200 --seed 0

This is a demonstration, not the project's training: 200 steps on a few
thousand hands, enough to see a trend, not enough to produce a useful
model (that is the job of `pokerlm/train.py`).

**Reproducibility.** These outputs are pasted into `docs/4-the-block.md` and
are replayed by the `check-docs` gate, which compares them byte for
byte. Three precautions, in this order of importance:

1. everything random is seeded — the weight initialisation and the
   batch sampling (`--seed`);
2. the **device is explicit** in the documentation blocks
   (`--device cuda`): the floating-point arithmetic of a GPU and that of a CPU
   do not give the same last bits, so the same command on two different
   machines would not produce the same curve;
3. losses are printed to **2 decimals**: this is the margin that absorbs
   last-bit differences. Measured on 2026-07-30 on the RTX 3060 of
   the development machine: three consecutive runs of the chapter 4
   command produced an **identical** output, and two checkpoints with the
   same MD5 fingerprint — the backpropagation of this configuration turned
   out to be deterministic from one run to the next, despite the `atomicAdd`s of the
   embedding layer.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from .lang.tokenizer import PAD_ID, get_default_tokenizer
from .model import ModelConfig, PokerGPT

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data" / "train.jsonl"

# Target ignored by `F.cross_entropy` (default value of `ignore_index`):
# the padding of a batch must teach the model nothing.
IGNORE_INDEX = -100

VARIANTS: Dict[str, Dict[str, bool]] = {
    "full": {},
    "no residuals": {"use_residual": False},
    "no LayerNorm": {"use_layernorm": False},
    "no MLP": {"use_mlp": False},
}

# Plot character per variant (in the order of `VARIANTS`).
PLOT_CHARS = "#o+x"


def slugify(name: str) -> str:
    """'no residuals' → 'no-residuals': a file name without accents or
    spaces, quotable as is in a documentation command."""
    ascii_only = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return ascii_only.replace(" ", "-")


# ── Data ────────────────────────────────────────────────────────────────────


def load_hands(path: Path, limit: int) -> List[List[int]]:
    """Reads the first `limit` hands of `path` and encodes them.

    Reads the first lines, without shuffling: the corpus is already shuffled
    by the construction of the split, and a deterministic read is what
    makes the demonstration replayable.
    """
    tokenizer = get_default_tokenizer()
    texts: List[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            texts.append(json.loads(line)["text"])
            if len(texts) >= limit:
                break
    # `add_special_tokens=True` wraps each hand in [BOS] … [EOS]: the
    # model also learns where a hand starts and where it ends.
    return [tokenizer.encode(t, add_special_tokens=True).ids for t in texts]


def make_batch(
    hands: Sequence[Sequence[int]], rng: random.Random, batch_size: int, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples `batch_size` hands and turns them into an (inputs, targets) pair.

    The target of a token is simply **the next token**: this is the whole
    training objective of a language model. The hands in a batch
    differ in length; they are padded with `[PAD]` in the input and with
    `IGNORE_INDEX` in the target, so that the padding does not weigh on the loss.
    """
    chosen = [hands[rng.randrange(len(hands))] for _ in range(batch_size)]
    width = max(len(h) for h in chosen) - 1  # -1: input/target shift

    inputs = torch.full((batch_size, width), PAD_ID, dtype=torch.long)
    targets = torch.full((batch_size, width), IGNORE_INDEX, dtype=torch.long)
    for row, hand in enumerate(chosen):
        n = len(hand) - 1
        inputs[row, :n] = torch.tensor(hand[:-1], dtype=torch.long)
        targets[row, :n] = torch.tensor(hand[1:], dtype=torch.long)

    return inputs.to(device), targets.to(device)


# ── Short training ──────────────────────────────────────────────────────────


def train_variant(
    hands: Sequence[Sequence[int]],
    steps: int,
    seed: int,
    device: str = "cpu",
    batch_size: int = 32,
    lr: float = 1e-3,
    **config_kwargs,
) -> Tuple[PokerGPT, List[float]]:
    """Trains a model for `steps` steps and returns (model, loss per step).

    Everything random is seeded: the weight initialisation
    (`torch.manual_seed`) and the batch sampling (`random.Random`). Two
    variants launched with the same seed therefore see exactly the same
    hands, in the same order — the only difference between their curves is
    the architecture.
    """
    torch.manual_seed(seed)
    model = PokerGPT(ModelConfig(**config_kwargs)).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
    rng = random.Random(seed)

    history: List[float] = []
    for _ in range(steps):
        inputs, targets = make_batch(hands, rng, batch_size, device)
        _, loss = model(inputs, targets=targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach()))

    model.eval()
    return model, history


def smooth(history: Sequence[float], step: int, window: int = 10) -> float:
    """Smoothed loss: mean of the last `window` steps. The loss of a single
    batch is noisy; without smoothing, the curve mostly tells the sampling."""
    start = max(0, step - window + 1)
    chunk = history[start : step + 1]
    return sum(chunk) / len(chunk)


# ── Rendering ───────────────────────────────────────────────────────────────


def render_table(
    curves: Dict[str, List[float]], steps: int, every: int
) -> List[str]:
    names = list(curves)
    widths = [max(len(n), 7) for n in names]
    header = " step" + "".join(f"  {n:>{w}}" for n, w in zip(names, widths))
    lines = [header, "-" * len(header)]
    marks = list(range(0, steps, every)) + [steps - 1]
    for s in marks:
        row = f"{s + 1:>5}"
        for name, w in zip(names, widths):
            row += f"  {smooth(curves[name], s):>{w}.2f}"
        lines.append(row)
    return lines


def render_plot(
    curves: Dict[str, List[float]], steps: int, width: int = 56, height: int = 16
) -> List[str]:
    """Plots the smoothed curves on an ASCII grid. When two curves
    cross, the last one drawn wins the cell."""
    sampled = {
        name: [
            smooth(hist, min(steps - 1, round(col * (steps - 1) / (width - 1))))
            for col in range(width)
        ]
        for name, hist in curves.items()
    }
    lo = min(min(v) for v in sampled.values())
    hi = max(max(v) for v in sampled.values())
    span = max(hi - lo, 1e-9)

    grid = [[" "] * width for _ in range(height)]
    for char, values in zip(PLOT_CHARS, sampled.values()):
        for col, value in enumerate(values):
            row = int(round((hi - value) / span * (height - 1)))
            grid[row][col] = char

    lines = []
    for row in range(height):
        if row == 0:
            label = f"{hi:>5.2f}"
        elif row == height - 1:
            label = f"{lo:>5.2f}"
        else:
            label = " " * 5
        lines.append((label + " |" + "".join(grid[row])).rstrip())
    lines.append(" " * 5 + " +" + "-" * width)
    lines.append(" " * 7 + f"step 1{' ' * (width - 12)}step {steps}")
    lines.append(
        "legend: "
        + ", ".join(f"{c} {n}" for c, n in zip(PLOT_CHARS, curves))
    )
    return lines


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pokerlm.ablation",
        description="Trains the model with and without each of its pieces, "
        "and compares the loss curves.",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hands", type=int, default=4096, help="hands read from the corpus")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (default: cuda if available), cpu, or cuda — "
        "to be set explicitly in a documentation block",
    )
    parser.add_argument("--every", type=int, default=25, help="steps between two table rows")
    parser.add_argument(
        "--variants",
        default=None,
        help="subset of variants, separated by commas",
    )
    parser.add_argument(
        "--save", type=Path, default=None, help="directory to write the checkpoints to"
    )
    parser.add_argument("--quiet", action="store_true", help="prints only the final table")
    args = parser.parse_args(argv)

    if not args.data.exists():
        print(
            f"corpus not found: {args.data} — run `make data` first",
            file=sys.stderr,
        )
        return 1

    wanted = list(VARIANTS) if args.variants is None else args.variants.split(",")
    unknown = [v for v in wanted if v not in VARIANTS]
    if unknown:
        print(f"unknown variant(s): {unknown} (known: {list(VARIANTS)})", file=sys.stderr)
        return 1

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    hands = load_hands(args.data, args.hands)
    n_tokens = sum(len(h) for h in hands)
    print(f"Corpus : {len(hands)} hands, {n_tokens} tokens ({args.data.name})")
    print(
        f"Setup  : {args.steps} steps, batch {args.batch_size}, lr {args.lr:g}, "
        f"seed {args.seed}, device {device}"
    )
    print()

    curves: Dict[str, List[float]] = {}
    for name in wanted:
        model, history = train_variant(
            hands,
            steps=args.steps,
            seed=args.seed,
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            **VARIANTS[name],
        )
        curves[name] = history
        if not args.quiet:
            # Duration deliberately absent from the output: it varies from one
            # machine to the next and would make the block non-reproducible.
            print(
                f"{name:<15} {model.num_params():>9} parameters  "
                f"final loss {smooth(history, args.steps - 1):.2f}",
                flush=True,
            )
        if args.save is not None:
            args.save.mkdir(parents=True, exist_ok=True)
            slug = slugify(name)
            torch.save(
                {"config": asdict(model.config), "model": model.state_dict()},
                args.save / f"{slug}.pt",
            )

    if not args.quiet:
        print()
    for line in render_table(curves, args.steps, args.every):
        print(line)

    if args.quiet:
        # `--quiet`: the table alone, for documentation blocks that only
        # cite this command to produce a checkpoint.
        return 0

    print()
    print("Loss smoothed over 10 steps — lower = better")
    for line in render_plot(curves, args.steps):
        print(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
