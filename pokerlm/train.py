"""Honest training of PokerGPT.

A training script can have **two silent flaws** — no error, just a number
that lies:

1. an evaluation loop that draws its batches with `next(loader)` from the
   **same infinite training generator** reports a "val_loss" that is in fact a
   training loss, and `best.pt` is then selected on it. `val.jsonl` exists on
   disk, yet the script never opens it.
2. **under-training by a factor of ~13**: 5,800 steps × 32 sequences ×
   ~22 tokens ≈ 4 M tokens seen, whereas a model of 2,737,536 parameters
   needs ~54.75 M (rule of thumb ~20 tokens/parameter, cf. Chinchilla).
   A hard-coded number of steps (e.g. `max_steps=6000`) is disconnected from
   the real length of the corpus sequences.

This module avoids both: two strictly distinct data iterators (§ Loading),
and a number of steps **computed** from the real average length of the
tokenised sequences, for an explicit target of tokens seen
(`TARGET_TOKENS`).

The loop reuses the convention already established by `pokerlm/ablation.py` —
input/target shift and padding masking through `IGNORE_INDEX = -100`
(`make_batch`) — rather than inventing another: this is also what guarantees
that the two modules agree on what "seeing a token" means.

Usage:
    python -m pokerlm train                 # full training (~60 M tokens seen)
    python -m pokerlm train --fast          # smoke test (bounded subset, 50 steps)
    python -m pokerlm train --steps 20000   # explicit override of the number of steps
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .ablation import IGNORE_INDEX, make_batch
from .flushcorpus.auxsignal import AUX_CLASS_TO_ID, AUX_CLASSES, AUX_STREETS, analyze_cpn
from .lang.tokenizer import PAD_ID, get_default_tokenizer
from .lang.vocab import VOCAB_SIZE
from .model import ModelConfig, PokerGPT, build_model, load_checkpoint_payload, load_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"
DEFAULT_VAL_PATH = REPO_ROOT / "data" / "val.jsonl"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"

# ~20 tokens/parameter (nanoGPT/Chinchilla-like rule of thumb) for the
# 2,737,536 parameters of the default model (`ModelConfig()`) ≈ 54.75 M
# tokens; the chosen target deliberately aims a little above, at 60 M,
# rather than sticking to the minimum.
TARGET_TOKENS = 60_000_000

# Auxiliary flush-taxonomy signal (anti-flush-blindness study,
# `data/anti-flush-blindness/DECISION-conversion.md` § 7.4): weight fixed **once**,
# never touched afterwards (same discipline as the pre-registered
# criterion) — no post-hoc tuning.
AUX_LOSS_WEIGHT = 1.0

Hand = List[int]
AuxPositions = List[Tuple[int, int]]  # [(position in `hand`, class_id)]


@dataclass
class TrainConfig:
    """Optimisation hyperparameters. The model itself keeps the default
    `ModelConfig` configuration (2,737,536 parameters, cf.
    `tests/test_model.py::test_parameter_count`) — the full training does not
    redefine `dim`, `n_layers` or `n_heads`."""

    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 500
    eval_interval: int = 200
    eval_batches: int = 20
    log_interval: int = 50
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0


# ── Loading + anti-leak guarantees ──────────────────────────────────────────


def load_split(path: Path, max_lines: int = 0) -> Tuple[List[str], Set[str]]:
    """Reads a JSONL split, returns (texts, set of `src`).

    `max_lines` bounds the read (0 = the whole file) — this is what `--fast`
    uses so as not to re-read the 5.76 M lines of `train.jsonl` on every
    smoke test."""
    texts: List[str] = []
    srcs: Set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            row = json.loads(line)
            texts.append(row["text"])
            srcs.add(row["src"])
            if max_lines and i + 1 >= max_lines:
                break
    return texts, srcs


def check_no_leak(
    train_texts: Sequence[str],
    train_srcs: Set[str],
    val_texts: Sequence[str],
    val_srcs: Set[str],
) -> None:
    """Re-checks at the start of training what
    `pokerlm/data/build.py::build()` already guarantees when the corpus is
    built (cf. `docs/0-the-data.md` §6): a silent regression here would
    invalidate the whole verdict of the project — a low val_loss caused by a
    leak, mistaken for learning.

    Two distinct guarantees, raised by two distinct `assert`s:

    - **structural**: no source file shared between train and val (the split
      is grouped by match number, never made by hand — hands from the same
      match are correlated; `--legacy-split` restores the former by-file
      split, see `data/acpc-overlap/`);
    - **textual**: no val line whose exact text already appears in train (the
      bot-vs-bot corpus produces a real rate of textual collisions, 47.1%
      measured on the full corpus; `build.py` already removes those lines from
      val/test against train, this check verifies that it holds)."""
    src_overlap = train_srcs & val_srcs
    assert not src_overlap, (
        f"structural leak: {len(src_overlap)} source file(s) shared "
        f"between train and val: {sorted(src_overlap)[:5]}"
    )
    text_overlap = set(train_texts) & set(val_texts)
    assert not text_overlap, (
        f"textual leak: {len(text_overlap)} val line(s) overlap "
        f"train (e.g. {next(iter(text_overlap))!r})"
    )


def load_aux_field(path: Path, max_lines: int = 0) -> List[Optional[Mapping[str, str]]]:
    """Re-reads `path` and keeps only the optional `aux` field of each line,
    in the **same order** and under the **same bound** `max_lines` as
    `load_split()` on this file — the returned list can therefore be indexed
    directly like `train_hands` (`tokenize_texts()` preserves the order of
    the texts).

    `None` for a line that does not carry the `aux` key at all —
    `data/train.jsonl` (control). The dict (possibly empty `{}`) for a line
    that carries it — `data/anti-flush-blindness/train-aux.jsonl` (treated).
    **Automatic activation**: it is the presence of the key (whether or not
    its dict is empty, a legitimate case for a hand without a board) that
    decides, never a CLI flag — see `run()`."""
    aux_fields: List[Optional[Mapping[str, str]]] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            row = json.loads(line)
            aux_fields.append(row["aux"] if "aux" in row else None)
            if max_lines and i + 1 >= max_lines:
                break
    return aux_fields


def build_aux_targets(
    texts: Sequence[str], aux_fields: Sequence[Optional[Mapping[str, str]]]
) -> List[AuxPositions]:
    """For each hand, the list `[(position, class_id)]` of the auxiliary
    signal — one entry per street present in its `aux` field.

    The **position** is recomputed from `text` by
    `pokerlm.flushcorpus.auxsignal.analyze_cpn()` (never read from a stored
    value): it is the same function, on the same text, as the one that was
    used to build and validate `train-aux.jsonl`
    (`pokerlm/flushcorpus/auxsignal.py`), hence the same token/position
    alignment guarantee (invariant I3 of `DECISION-conversion.md`). A hand
    without `aux` (`None` or `{}`), or whose text can no longer be analysed
    (should not happen on an already validated corpus, but never assumed),
    returns an **empty** list — never an exception that would interrupt
    loading."""
    out: List[AuxPositions] = []
    for text, aux in zip(texts, aux_fields):
        if not aux:
            out.append([])
            continue
        analysis, _errors = analyze_cpn(text)
        if analysis is None:
            out.append([])
            continue
        pairs: AuxPositions = []
        for street in AUX_STREETS:
            if street in aux and street in analysis.positions:
                klass = aux[street]
                if klass in AUX_CLASS_TO_ID:
                    pairs.append((analysis.positions[street], AUX_CLASS_TO_ID[klass]))
        out.append(pairs)
    return out


def tokenize_texts(texts: Sequence[str], chunk_size: int = 4000) -> List[Hand]:
    """Tokenises in chunks (`encode_batch`, parallelised Rust backend) —
    measured ~6x faster than one `encode()` per line on this corpus (9 µs/line
    against 18 µs/line, on a sample of 100,000 lines). `encode_batch` pads each
    chunk to the length of its longest sequence; this padding is removed here
    via `attention_mask` (1 = real token, 0 = chunk `[PAD]`), to keep only the
    real tokens of each hand. It is `make_batch` (`pokerlm/ablation.py`) that
    reconstructs the padding, per training mini-batch, when it is needed."""
    tokenizer = get_default_tokenizer()
    hands: List[Hand] = []
    for start in range(0, len(texts), chunk_size):
        chunk = texts[start : start + chunk_size]
        encoded = tokenizer.encode_batch(chunk, add_special_tokens=True)
        for enc in encoded:
            n = sum(enc.attention_mask)
            hands.append(enc.ids[:n])
    return hands


# ── Sizing ───────────────────────────────────────────────────────────────────


def estimate_steps(
    train_hands: Sequence[Hand], batch_size: int, target_tokens: int
) -> Tuple[int, float]:
    """Number of steps to see ~`target_tokens` target tokens, computed from
    the **real** average length of the loaded train sequences — never a
    hard-coded constant (this is exactly the second flaw that this module
    avoids: hard-coding `max_steps=6000` without ever recomputing from the
    data)."""
    if not train_hands:
        raise ValueError("no hand loaded: cannot size the training run")
    avg_predicted = sum(len(h) - 1 for h in train_hands) / len(train_hands)
    tokens_per_step = batch_size * avg_predicted
    steps = max(1, math.ceil(target_tokens / tokens_per_step))
    return steps, avg_predicted


# ── Unigram baseline ─────────────────────────────────────────────────────────


def unigram_baseline(
    train_hands: Sequence[Hand], val_hands: Sequence[Hand], vocab_size: int = VOCAB_SIZE
) -> float:
    """Cross-entropy (nats, base *e* — the same unit as `F.cross_entropy` and
    as `math.log(VOCAB_SIZE)` in `tests/test_model.py`) of a model that always
    predicts the marginal frequency of the train **target** tokens, evaluated
    on the real val targets.

    This is the threshold the model must beat to prove that it learned the
    **structure** of the game and not just the token frequencies. Laplace
    smoothing (+1 per vocabulary token): a token never seen as a target on the
    train side must not produce a zero probability — and therefore a
    `log(0)` — if val encounters it."""
    flat_train: List[int] = []
    for hand in train_hands:
        flat_train.extend(hand[1:])  # hand[0] = [BOS], never a target
    counts = torch.ones(vocab_size, dtype=torch.float64)
    if flat_train:
        counts += torch.bincount(
            torch.tensor(flat_train, dtype=torch.long), minlength=vocab_size
        ).double()
    log_probs = torch.log(counts / counts.sum())

    flat_val: List[int] = []
    for hand in val_hands:
        flat_val.extend(hand[1:])
    if not flat_val:
        raise ValueError("no val target: cannot compute the baseline")
    val_targets = torch.tensor(flat_val, dtype=torch.long)
    return float(-log_probs[val_targets].mean())


# ── Learning rate ────────────────────────────────────────────────────────────


def get_lr(step: int, config: TrainConfig, max_steps: int) -> float:
    """Linear warmup then cosine decay; the `max_steps` bound is computed by
    `estimate_steps`, never hard-coded."""
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if step > max_steps:
        return config.min_lr
    progress = (step - config.warmup_steps) / max(1, max_steps - config.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + (config.learning_rate - config.min_lr) * cosine


# ── Batches with auxiliary signal ───────────────────────────────────────────


def make_batch_aux(
    hands: Sequence[Hand],
    aux_positions: Sequence[AuxPositions],
    rng: random.Random,
    batch_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Variant of `pokerlm.ablation.make_batch()` (a **new** function —
    `pokerlm/ablation.py` is not modified) that additionally fills
    `aux_targets[B, W]`: `IGNORE_INDEX` (-100) everywhere, except
    `aux_targets[row, pos] = class` for each `(pos, class)` of the hand drawn
    for that row, when `pos` falls within `inputs = hand[:-1]` of that
    specific row (`pos < n`, `n = len(hand) - 1` — the shifted input/target
    layout makes every position `pos <= len(hand) - 2` usable, guaranteed by
    `validate_aux_row` on the source corpus).

    Same draws as `make_batch()` (same calls to `rng.randrange`, in the same
    order): reproducing one after the other with the same seed draws the same
    hands in the same order, provided that one calls one OR the other at each
    step — never both (they would consume the randomness differently)."""
    chosen_idx = [rng.randrange(len(hands)) for _ in range(batch_size)]
    chosen = [hands[i] for i in chosen_idx]
    width = max(len(h) for h in chosen) - 1

    inputs = torch.full((batch_size, width), PAD_ID, dtype=torch.long)
    targets = torch.full((batch_size, width), IGNORE_INDEX, dtype=torch.long)
    aux_targets = torch.full((batch_size, width), IGNORE_INDEX, dtype=torch.long)
    for row, (idx, hand) in enumerate(zip(chosen_idx, chosen)):
        n = len(hand) - 1
        inputs[row, :n] = torch.tensor(hand[:-1], dtype=torch.long)
        targets[row, :n] = torch.tensor(hand[1:], dtype=torch.long)
        for pos, klass in aux_positions[idx]:
            if pos < n:
                aux_targets[row, pos] = klass

    return inputs.to(device), targets.to(device), aux_targets.to(device)


# ── Evaluation ───────────────────────────────────────────────────────────────


def sampled_evaluate(
    model: PokerGPT,
    val_hands: Sequence[Hand],
    rng: random.Random,
    batch_size: int,
    device: str,
    n_batches: int,
) -> float:
    """Periodic val loss: `n_batches` draws with replacement over `val_hands`
    (same convention as `make_batch`) — enough to drive the selection of
    `best.pt` without paying for a full pass over the whole `val.jsonl` at
    every `eval_interval`."""
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(n_batches):
            inputs, targets = make_batch(val_hands, rng, batch_size, device)
            _, loss = model(inputs, targets=targets)
            losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses)


def full_evaluate(model: PokerGPT, hands: Sequence[Hand], batch_size: int, device: str) -> float:
    """Deterministic and **complete** pass over `hands`, with no random
    draw — average weighted by the real number of target tokens (not an
    average of averages over batches of different sizes, which would bias the
    result slightly). It is this number, and not that of `sampled_evaluate`,
    that must be quoted as the "final val loss" in `docs/5-training.md`."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(hands), batch_size):
            chunk = hands[start : start + batch_size]
            width = max(len(h) for h in chunk) - 1
            inputs = torch.full((len(chunk), width), PAD_ID, dtype=torch.long)
            targets = torch.full((len(chunk), width), IGNORE_INDEX, dtype=torch.long)
            for row, hand in enumerate(chunk):
                n = len(hand) - 1
                inputs[row, :n] = torch.tensor(hand[:-1], dtype=torch.long)
                targets[row, :n] = torch.tensor(hand[1:], dtype=torch.long)
            inputs, targets = inputs.to(device), targets.to(device)
            logits, _ = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            total_nll += float(loss)
            total_tokens += int((targets != IGNORE_INDEX).sum().item())
    if total_tokens == 0:
        raise ValueError("no real token evaluated")
    return total_nll / total_tokens


# ── Checkpoint ───────────────────────────────────────────────────────────────


def save_checkpoint(
    path: Path, model: PokerGPT, optimizer: torch.optim.Optimizer, step: int, best_val_loss: float
) -> None:
    """Format `{"config": ..., "model": ...}` — the one that `load_model`
    re-reads (`pokerlm/model.py`) and that `pokerlm/ablation.py` already
    writes. The additional fields (`step`, `optimizer`, `best_val_loss`) are
    added without removing the two original keys: `python -m pokerlm inspect
    --checkpoint` keeps working unchanged."""
    torch.save(
        {
            "config": asdict(model.config),
            "model": model.state_dict(),
            "step": step,
            "optimizer": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
        },
        path,
    )


# ── Training loop ────────────────────────────────────────────────────────────


def train(
    train_hands: Sequence[Hand],
    val_hands: Sequence[Hand],
    train_config: TrainConfig,
    max_steps: int,
    out_dir: Path,
    resume_from: Optional[Path] = None,
    aux_positions: Optional[Sequence[AuxPositions]] = None,
    aux_weight: float = AUX_LOSS_WEIGHT,
) -> dict:
    """Main loop. Logs `runs/<timestamp>/metrics.csv` (train loss at every
    step, val loss at the evaluation steps), keeps `best.pt` (best **real**
    val loss, never a training loss) and `last.pt`. Returns a summary used by
    `run()` and then by `docs/5-training.md`.

    `aux_positions` (aligned with `train_hands`, one entry per hand — see
    `build_aux_targets()`) activates the auxiliary flush-taxonomy signal
    (anti-flush-blindness study): `None` (default) leaves the training
    **strictly identical** to the existing one — same model
    (`aux_classes=0`), same `make_batch()`, no `aux_loss` column
    computed. When supplied (even with hands without positions, empty
    lists), builds a model with an auxiliary head and switches to
    `make_batch_aux()` / `forward(..., aux_targets=..., aux_weight=...)`.
    """
    device = train_config.device
    torch.manual_seed(train_config.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    aux_active = aux_positions is not None

    payload = None
    if resume_from is not None:
        payload = load_checkpoint_payload(resume_from, device)
        config = payload["config"]
        model_config = ModelConfig(**config) if isinstance(config, dict) else config
        if aux_active and model_config.aux_classes == 0:
            raise ValueError(
                "aux_positions supplied but the resumed checkpoint "
                f"({resume_from}) has no auxiliary head "
                f"(aux_classes={model_config.aux_classes}) — never an auxiliary "
                "signal silently ignored during a resume."
            )
        model = PokerGPT(model_config)
        model.load_state_dict(payload["model"])
        start_step = int(payload.get("step", 0))
        best_val_loss = float(payload.get("best_val_loss", float("inf")))
    else:
        aux_classes = len(AUX_CLASSES) if aux_active else 0
        model = build_model(seed=train_config.seed, aux_classes=aux_classes)
        start_step = 0
        best_val_loss = float("inf")

    model = model.to(device)
    n_params = model.num_params()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        betas=(train_config.beta1, train_config.beta2),
        weight_decay=train_config.weight_decay,
    )
    if payload is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])

    train_rng = random.Random(train_config.seed)
    eval_rng = random.Random(train_config.seed + 1)

    last_step = start_step + max_steps
    tokens_seen = 0
    t0 = time.time()
    last_step_ms = 0.0
    warned_slow_device = False

    metrics_path = out_dir / "metrics.csv"
    aux_loss_final: Optional[float] = None
    with metrics_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "step", "elapsed_s", "lr", "step_ms", "tokens_seen",
                "train_loss", "val_loss", "aux_loss",
            ]
        )

        model.train()
        for step in range(start_step + 1, last_step + 1):
            step_t0 = time.time()
            lr = get_lr(step, train_config, last_step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            aux_loss_str = ""
            if aux_active:
                inputs, targets, aux_targets = make_batch_aux(
                    train_hands, aux_positions, train_rng, train_config.batch_size, device
                )
                _, loss = model(inputs, targets=targets, aux_targets=aux_targets, aux_weight=aux_weight)
                if model.last_aux_loss is not None:
                    aux_loss_final = float(model.last_aux_loss)
                    aux_loss_str = f"{aux_loss_final:.4f}"
            else:
                inputs, targets = make_batch(train_hands, train_rng, train_config.batch_size, device)
                _, loss = model(inputs, targets=targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if train_config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            optimizer.step()

            train_loss_value = float(loss.detach())
            tokens_seen += int((targets != IGNORE_INDEX).sum().item())
            last_step_ms = (time.time() - step_t0) * 1000

            # Device safeguard: we measured ~11 ms/step on an
            # RTX 3060 and ~400 ms/step (two orders of magnitude) when the
            # training falls back to CPU despite a resolved `device="cuda"`
            # on the config side (e.g. tensors left on the CPU by mistake).
            if (
                not warned_slow_device
                and step - start_step >= 20
                and device == "cuda"
                and last_step_ms > 150
            ):
                print(
                    f"  WARNING: device={device!r} but {last_step_ms:.0f} ms/step — "
                    "order of magnitude of a CPU training, check that the tensors "
                    "are really on the GPU.",
                    file=sys.stderr,
                )
                warned_slow_device = True

            val_loss_str = ""
            if step % train_config.eval_interval == 0 or step == last_step:
                val_loss = sampled_evaluate(
                    model,
                    val_hands,
                    eval_rng,
                    train_config.batch_size,
                    device,
                    train_config.eval_batches,
                )
                val_loss_str = f"{val_loss:.4f}"
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(out_dir / "best.pt", model, optimizer, step, best_val_loss)

            writer.writerow(
                [
                    step,
                    f"{time.time() - t0:.2f}",
                    f"{lr:.6g}",
                    f"{last_step_ms:.1f}",
                    tokens_seen,
                    f"{train_loss_value:.4f}",
                    val_loss_str,
                    aux_loss_str,
                ]
            )

            if step % train_config.log_interval == 0 or step == start_step + 1:
                fh.flush()
                elapsed = time.time() - t0
                extra = f" | val {val_loss_str}" if val_loss_str else ""
                print(
                    f"  step {step:7d}/{last_step} | loss {train_loss_value:.4f} | lr {lr:.6f} | "
                    f"{last_step_ms:6.1f} ms/step | {tokens_seen:>14,} tokens | "
                    f"{elapsed:8.1f}s{extra}"
                )

    save_checkpoint(out_dir / "last.pt", model, optimizer, last_step, best_val_loss)

    return {
        "n_params": n_params,
        "steps": max_steps,
        "start_step": start_step,
        "tokens_seen": tokens_seen,
        "elapsed_s": time.time() - t0,
        "device": device,
        "best_val_loss_sampled": best_val_loss,
        "out_dir": str(out_dir),
        "aux_active": aux_active,
        "aux_positions_total": (
            sum(len(p) for p in aux_positions) if aux_active else 0
        ),
        "aux_loss_final": aux_loss_final,
    }


# ── CLI ───────────────────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pokerlm train")
    parser.add_argument(
        "--fast", action="store_true", help="quick smoke test: bounded subset + 50 steps"
    )
    parser.add_argument("--train-path", type=str, default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument("--val-path", type=str, default=str(DEFAULT_VAL_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument(
        "--device", type=str, default="auto", help="auto (default), cpu, or cuda"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=TARGET_TOKENS,
        help="number of target tokens aimed at (default: 60 M)",
    )
    parser.add_argument(
        "--steps", type=int, default=0, help="0 = computed from --target-tokens (default)"
    )
    parser.add_argument("--max-train-lines", type=int, default=0, help="0 = all of train.jsonl")
    parser.add_argument("--max-val-lines", type=int, default=0, help="0 = all of val.jsonl")
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=None,
        help="default: 200 (10 with --fast)",
    )
    parser.add_argument("--resume", type=str, default=None, help="resume from a checkpoint")
    return parser


def run(args: argparse.Namespace) -> int:
    """Entry point shared by `python -m pokerlm.train` and by the `train`
    subcommand of `python -m pokerlm` (`pokerlm/__main__.py`) — both just
    build an `argparse.Namespace` with the same attribute names as
    `build_arg_parser()` above."""
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    max_train_lines = args.max_train_lines
    max_val_lines = args.max_val_lines
    steps_override = args.steps
    eval_interval = args.eval_interval
    if args.fast:
        max_train_lines = max_train_lines or 4000
        max_val_lines = max_val_lines or 1000
        steps_override = steps_override or 50
        if eval_interval is None:
            eval_interval = 10
    if eval_interval is None:
        eval_interval = 200

    train_path = Path(args.train_path)
    val_path = Path(args.val_path)
    out_dir = Path(args.out_dir)
    resume = Path(args.resume) if getattr(args, "resume", None) else None

    print(f"Resolved device: {device}")
    if device != "cuda":
        print(
            "WARNING: no GPU — a full training (~60 M tokens) would take "
            "hours instead of ~15 minutes on an RTX 3060 (~11 ms/step measured).",
            file=sys.stderr,
        )

    print(f"\nLoading {train_path} ...")
    t0 = time.time()
    train_texts, train_srcs = load_split(train_path, max_train_lines)
    print(f"  {len(train_texts):,} lines ({time.time() - t0:.1f}s)")

    print(f"Loading {val_path} ...")
    t0 = time.time()
    val_texts, val_srcs = load_split(val_path, max_val_lines)
    print(f"  {len(val_texts):,} lines ({time.time() - t0:.1f}s)")

    print("\nTrain/val anti-leak check (structural + textual) ...")
    check_no_leak(train_texts, train_srcs, val_texts, val_srcs)
    print("  OK: no leak.")

    print("\nTokenisation ...")
    t0 = time.time()
    train_hands = tokenize_texts(train_texts)
    val_hands = tokenize_texts(val_texts)
    print(
        f"  train: {len(train_hands):,} hands, val: {len(val_hands):,} hands "
        f"({time.time() - t0:.1f}s)"
    )

    # Auxiliary signal (anti-flush-blindness study) — automatic
    # activation by presence of the `aux` key in the loaded train, never a CLI
    # flag: `--train-path data/anti-flush-blindness/train-aux.jsonl`
    # (treated) activates it, `--train-path data/train.jsonl` (control) does
    # not, and the rest of the command is strictly identical in both cases
    # (`DECISION-conversion.md` § 7.4).
    print("\nDetecting the auxiliary signal (`aux`) ...")
    t0 = time.time()
    train_aux_fields = load_aux_field(train_path, max_train_lines)
    aux_positions: Optional[List[AuxPositions]] = None
    if any(af is not None for af in train_aux_fields):
        aux_positions = build_aux_targets(train_texts, train_aux_fields)
        n_positions = sum(len(p) for p in aux_positions)
        print(
            f"  auxiliary signal ACTIVE: {n_positions:,} labelled positions "
            f"over {len(aux_positions):,} loaded hands ({time.time() - t0:.1f}s), "
            f"aux_weight={AUX_LOSS_WEIGHT}"
        )
    else:
        print(f"  no `aux` field detected — training unchanged ({time.time() - t0:.1f}s)")
    del train_texts, val_texts, train_aux_fields

    train_config = TrainConfig(
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        eval_interval=eval_interval,
    )

    max_steps, avg_predicted = estimate_steps(train_hands, train_config.batch_size, args.target_tokens)
    if steps_override:
        max_steps = steps_override
    expected_tokens = max_steps * train_config.batch_size * avg_predicted
    print(
        f"\nSizing: {avg_predicted:.2f} target tokens/hand on average (measured, not "
        f"hard-coded) -> {max_steps:,} steps for ~{expected_tokens:,.0f} expected tokens "
        f"(target {args.target_tokens:,})"
    )

    print("\nUnigram baseline (marginal frequency of the train targets, evaluated on val) ...")
    t0 = time.time()
    baseline = unigram_baseline(train_hands, val_hands, VOCAB_SIZE)
    print(f"  {baseline:.4f} nats ({time.time() - t0:.1f}s)")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / timestamp
    print(f"\nRun directory: {run_dir}")

    print(
        f"\n{'=' * 60}\nTRAINING — {max_steps:,} steps, batch {train_config.batch_size}, "
        f"device {device}\n{'=' * 60}\n"
    )
    summary = train(
        train_hands, val_hands, train_config, max_steps, run_dir,
        resume_from=resume, aux_positions=aux_positions,
    )

    print("\nFinal evaluation (complete, deterministic pass over all the loaded val.jsonl) ...")
    best_path = run_dir / "best.pt"
    best_model = load_model(str(best_path), device=device)
    final_val_loss = full_evaluate(best_model, val_hands, train_config.batch_size, device)

    beats_baseline = final_val_loss < baseline
    summary.update(
        {
            "avg_tokens_per_hand": avg_predicted,
            "baseline_unigram_nats": baseline,
            "final_val_loss": final_val_loss,
            "beats_baseline": beats_baseline,
        }
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print("TRAINING FINISHED")
    print(f"Parameters          : {summary['n_params']:,}")
    print(f"Steps               : {summary['steps']:,}")
    print(f"Tokens seen         : {summary['tokens_seen']:,}")
    print(f"Total time          : {summary['elapsed_s']:.0f}s")
    print(f"Device              : {summary['device']}")
    print(f"Val loss (final)    : {final_val_loss:.4f}")
    print(f"Unigram baseline    : {baseline:.4f}")
    if summary.get("aux_active"):
        aux_loss_final = summary.get("aux_loss_final")
        aux_loss_str = f"{aux_loss_final:.4f}" if aux_loss_final is not None else "n/a"
        print(
            f"Auxiliary signal    : ACTIVE ({summary['aux_positions_total']:,} positions, "
            f"final aux_loss {aux_loss_str})"
        )
    print(f"Verdict             : {'BEATS' if beats_baseline else 'DOES NOT BEAT'} the unigram baseline")
    print(f"Checkpoints         : {run_dir}/")
    print(f"{'=' * 60}")

    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
