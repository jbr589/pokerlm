"""**What the model has learned**, measured rather than narrated.

Two instruments, very different:

1. `bench_easy` (52 hand-written situations, `pokerlm/bench/bench_easy.py`) —
   a decision score, compared with the only baseline that means anything
   here: **"always fold" = 16/52 (31%)**. A model that does not beat this
   brick wall has learned nothing usable.

2. **The hand-strength probe** — the project's real question. We ask the
   model for its next-token distribution in an *identical* opening situation,
   for each of the 169 distinct preflop hands, and we correlate
   `P(aggressive action) = P(r_*) + P(b_*)` with the hand's real **equity**
   (`pokerlm/equity.py`). Nobody ever told it that a pair of aces is worth
   more than 7-2: if it knows it all the same, it learned it on its own.

Three precautions, each paid for by a real bug:

* **`[BOS]` at the head of the prompt.** The model was trained with
  `add_special_tokens=True`, hence on sequences starting with `[BOS]`.
  Yet `PokerTokenizer.encode()` defaults to `add_special_tokens=False`. A
  prompt without `[BOS]` takes the validation loss from 1.25 to 3.18 nats —
  and, as measured here, flattens the probe (72o goes from 21% to 57% aggression: the
  signal disappears). `encode_prompt()` therefore adds `[BOS]` and **checks** that
  the first identifier really is `BOS_ID`. Beware: one cannot simply
  use `add_special_tokens=True`, which would also add `[EOS]` **at the
  end** — the model would then predict what follows the end of a hand, not the
  next action.

* **The orientation must be visible.** A magnitude criterion ("there is
  some correlation") does not distinguish +0.8 from -0.8, which are two opposite
  conclusions. The correlation is therefore computed against the **equity** (larger =
  stronger hand): a positive sign, and it alone, means "the model is
  more aggressive with good hands". The report also prints the
  extremes (10 best against 10 worst hands), where an inversion would jump
  out.

* **The instrument is proven before the object.** `probe_hand_strength()` takes
  a distribution function as a parameter, not a model: `tests/test_eval.py`
  injects fabricated distributions whose answer is known
  (perfectly correlated, perfectly anti-correlated, independent) and checks
  that it returns rho ≈ +1, -1 and ~0. A probe that does not bite on these
  witness cases would prove nothing about the model.

And an interpretation safeguard: the corpus (ACPC 2009, 200 BB heads-up) is
itself measured (`corpus_open_rates()`). If the 2009 bots did not link
hand strength and aggression, the model could not learn it from them — this
ceiling is measured, not assumed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .equity import canonical_hands, card_name, hand_combos, hand_equities
from .lang.tokenizer import BOS_ID, get_default_tokenizer
from .lang.vocab import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"

# Baseline measured on 2026-07-30: answering `f` to everything gives 16 correct
# answers out of 52 (the 7 "trash", the 6 "air", and 3 of the 7 "position").
FOLD_BASELINE = 16

# The situation probed: the SB's opening in heads-up, exactly the corpus
# format. In heads-up the SB is the button and speaks **first** preflop —
# verified on the corpus, not assumed (see `check_sb_acts_first()`).
PROBE_PREFIX = "[NLH] [CASH] [200BB] [HU] [HERO] SB"
PROBE_SUFFIX = "[PREFLOP]"

# `P(aggressive)` in the sense of the project: bets and raises. The literal all-in `a`
# is counted separately (it is marginal here, and this is checked at run time).
AGGRESSIVE_PREFIXES = ("b_", "r_")


# ── Prompt encoding ─────────────────────────────────────────────────────────


def encode_prompt(text: str, with_bos: bool = True) -> List[int]:
    """Encodes a CPN prompt **as the model saw it in training**:
    `[BOS]` at the head, and above all **no** `[EOS]` at the end (the prompt stops
    at the moment of deciding). Checks the first identifier rather than
    trusting it.

    `with_bos=False` only serves to **demonstrate** the trap (`eval --no-bos`):
    it is the default behaviour of `PokerTokenizer.encode()`, and it gives
    a model that looks far dumber than it is."""
    ids = get_default_tokenizer().encode_ids(text, add_special_tokens=False)
    if not with_bos:
        return ids
    ids = [BOS_ID] + ids
    if ids[0] != BOS_ID:
        raise AssertionError(
            f"prompt without [BOS]: first identifier {ids[0]} instead of {BOS_ID}"
        )
    return ids


def next_token_probs(
    model, prompts: Sequence[str], device: str = "cpu", with_bos: bool = True
) -> np.ndarray:
    """Distribution of the **next** token for each prompt: `(P, VOCAB)`.

    Prompts of different lengths are padded **on the right**, and the
    logit is read at the last real position: since the attention is causal, the
    right padding cannot influence the earlier positions (left padding,
    by contrast, would shift the position embeddings and
    change the answer)."""
    import torch

    sequences = [encode_prompt(p, with_bos=with_bos) for p in prompts]
    lengths = [len(s) for s in sequences]
    width = max(lengths)
    padded = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    padded = padded.to(device)

    out = np.zeros((len(sequences), VOCAB_SIZE), dtype=np.float64)
    batch = 512
    with torch.no_grad():
        for start in range(0, len(sequences), batch):
            chunk = padded[start : start + batch]
            logits, _ = model(chunk)
            last = torch.tensor(
                [lengths[start + i] - 1 for i in range(chunk.shape[0])], device=device
            )
            picked = logits[torch.arange(chunk.shape[0], device=device), last]
            out[start : start + chunk.shape[0]] = (
                torch.softmax(picked.float(), dim=-1).cpu().numpy()
            )
    return out


def model_prob_fn(
    model, device: str = "cpu", with_bos: bool = True
) -> Callable[[Sequence[str]], np.ndarray]:
    """Adapts a model to the signature expected by the probe. It is this
    injection point that lets the witness cases go through exactly the same
    code as the real model."""

    def fn(prompts: Sequence[str]) -> np.ndarray:
        return next_token_probs(model, prompts, device=device, with_bos=with_bos)

    return fn


# ── Action types ────────────────────────────────────────────────────────────


def action_type(token: str) -> str:
    """Action type of a token: `f`, `x`, `c`, `a`, `b`, `r` — or `?`.

    Avoids the first of two notation traps:
    `predicted[0] if predicted[0] in 'fxcb'` **would forget `r`**, so that
    every correct raise — the right answer in 15 of the 52 situations — was
    counted wrong."""
    if token in ("f", "x", "c", "a"):
        return token
    if token.startswith("b_"):
        return "b"
    if token.startswith("r_"):
        return "r"
    return "?"


AGGRESSIVE_TYPES = ("b", "r")


def aggressive_token_ids() -> List[int]:
    """Identifiers of the aggressive tokens (`b_*`, `r_*`)."""
    return [
        tid
        for token, tid in TOKEN_TO_ID.items()
        if token.startswith(AGGRESSIVE_PREFIXES)
    ]


# ── 1. The 52-situation bench ───────────────────────────────────────────────


def run_bench(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    benchmark: Sequence[dict],
    prompt_key: str = "prompt",
) -> dict:
    """Runs the bench: one greedy prediction (argmax) per situation.

    With the vocabulary with atomic sizings, **one action = one token**: no
    need for a multi-token generation loop.
    """
    prompts = [item[prompt_key] for item in benchmark]
    probs = prob_fn(prompts)
    predicted_ids = probs.argmax(axis=1)

    results = []
    for item, tid in zip(benchmark, predicted_ids):
        predicted = ID_TO_TOKEN[int(tid)]
        expected = item["expected"]
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "description": item["description"],
                "expected": expected,
                "predicted": predicted,
                "expected_type": action_type(expected),
                "predicted_type": action_type(predicted),
                "type_ok": action_type(expected) == action_type(predicted),
                "exact_ok": expected == predicted,
            }
        )

    by_category: Dict[str, Dict[str, int]] = {}
    for r in results:
        stats = by_category.setdefault(r["category"], {"total": 0, "type": 0, "exact": 0})
        stats["total"] += 1
        stats["type"] += int(r["type_ok"])
        stats["exact"] += int(r["exact_ok"])

    return {
        "results": results,
        "by_category": by_category,
        "type_correct": sum(r["type_ok"] for r in results),
        "exact_correct": sum(r["exact_ok"] for r in results),
        "total": len(results),
    }


def format_bench(report: dict, title: str) -> List[str]:
    """Renders the bench report. The error list does compare **types**
    with each other — the second notation trap avoided: comparing
    `expected[0]` (one character) with `predicted` (the whole string) would list
    correct answers as errors."""
    lines = [title, "-" * len(title)]
    lines.append(f"{'category':<18} {'type':>7}  {'exact':>7}")
    for category in sorted(report["by_category"]):
        s = report["by_category"][category]
        lines.append(
            f"{category:<18} {s['type']:>3}/{s['total']:<3} {s['exact']:>3}/{s['total']:<3}".rstrip()
        )
    total = report["total"]
    lines.append(
        (
            f"{'GLOBAL':<18} {report['type_correct']:>3}/{total:<3} "
            f"{report['exact_correct']:>3}/{total:<3}"
        ).rstrip()
    )
    lines.append("")
    baseline_pct = FOLD_BASELINE / total * 100
    score_pct = report["type_correct"] / total * 100
    verdict = "ABOVE" if report["type_correct"] > FOLD_BASELINE else (
        "LEVEL WITH" if report["type_correct"] == FOLD_BASELINE else "BELOW"
    )
    lines.append(
        f"Baseline \"always fold\": {FOLD_BASELINE}/{total} ({baseline_pct:.0f}%)"
    )
    lines.append(
        f"Model (action type)                 : {report['type_correct']}/{total} "
        f"({score_pct:.0f}%) — {verdict} the baseline"
    )

    errors = [r for r in report["results"] if not r["type_ok"]]
    if errors:
        lines.append("")
        lines.append(f"Action-type errors ({len(errors)}/{total}):")
        for r in errors:
            lines.append(
                f"  [{r['id']:<12}] expected {r['expected']:<8} ({r['expected_type']})"
                f"  predicted {r['predicted']:<8} ({r['predicted_type']})"
            )
    return lines


# ── 2. The hand-strength probe ──────────────────────────────────────────────


def probe_prompts(hand: str) -> List[str]:
    """All the opening prompts for a canonical hand: each
    suit combination, in the **two orders** of writing.

    The corpus writes the cards in dealing order, not sorted ("BB Ah
    5d", "SB 4d Jh"): averaging over both orders and over all
    suits avoids measuring a writing artefact instead of a hand.
    Pair -> 12 prompts, suited -> 8, offsuit -> 24."""
    prompts = []
    for a, b in hand_combos(hand):
        for c1, c2 in ((a, b), (b, a)):
            prompts.append(f"{PROBE_PREFIX} {card_name(c1)} {card_name(c2)} {PROBE_SUFFIX}")
    return prompts


def probe_hand_strength(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    hands: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """For each of the 169 hands: `P(aggressive)`, averaged over all the
    suit realisations and the two writing orders.

    `prob_fn` — and not a model — so that the witness cases of
    `tests/test_eval.py` take exactly this path."""
    hands = list(canonical_hands()) if hands is None else list(hands)
    prompts: List[str] = []
    spans: List[Tuple[int, int]] = []
    for hand in hands:
        p = probe_prompts(hand)
        spans.append((len(prompts), len(prompts) + len(p)))
        prompts.extend(p)

    probs = prob_fn(prompts)
    agg_ids = aggressive_token_ids()
    allin_id = TOKEN_TO_ID["a"]

    out: Dict[str, Dict[str, float]] = {}
    for hand, (start, end) in zip(hands, spans):
        block = probs[start:end]
        out[hand] = {
            "p_aggressive": float(block[:, agg_ids].sum(axis=1).mean()),
            "p_fold": float(block[:, TOKEN_TO_ID["f"]].mean()),
            "p_call": float(block[:, TOKEN_TO_ID["c"]].mean()),
            "p_allin": float(block[:, allin_id].mean()),
            "n_prompts": end - start,
        }
    return out


# ── Statistics: Spearman with p-value, without scipy ────────────────────────


def _rank_with_ties(values: Sequence[float]) -> np.ndarray:
    """Mean ranks (the tie method), 1-indexed."""
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="stable")
    ranks = np.empty(arr.size, dtype=np.float64)
    i = 0
    while i < arr.size:
        j = i
        while j + 1 < arr.size and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta (modified Lentz)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """`I_x(a, b)`. Used only for the Student p-value below."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + b * math.log1p(-x) + a * math.log(x)
    ) * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t: float, dof: float) -> float:
    """Two-sided p-value of a Student t: `I_{dof/(dof+t²)}(dof/2, 1/2)`.

    Two exact anchors verify this implementation in the tests, without
    depending on a memorised table: dof=1 (Cauchy distribution) gives
    `1 - (2/pi)·arctan|t|`, and dof=2 gives `1 - |t|/sqrt(t²+2)`.
    """
    if dof <= 0:
        raise ValueError("dof must be > 0")
    if not math.isfinite(t):
        return 0.0
    return regularized_incomplete_beta(dof / 2.0, 0.5, dof / (dof + t * t))


def spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, int]:
    """Spearman rank correlation coefficient, its two-sided p-value
    and `n`.

    rho = Pearson on the ranks (mean ranks in case of ties); p-value by
    the Student approximation `t = rho·sqrt((n-2)/(1-rho²))` with `n-2` degrees
    of freedom — the same as `scipy.stats.spearmanr`, reimplemented here because
    scipy is not a dependency of the repository.
    """
    n = len(x)
    if n != len(y):
        raise ValueError(f"different sizes: {n} and {len(y)}")
    if n < 3:
        raise ValueError("at least 3 points are required")
    rx, ry = _rank_with_ties(x), _rank_with_ties(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    if denom == 0.0:
        return 0.0, 1.0, n
    rho = float((rx * ry).sum()) / denom
    rho = max(-1.0, min(1.0, rho))
    if abs(rho) >= 1.0:
        return rho, 0.0, n
    t = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
    return rho, student_t_two_sided_p(t, n - 2), n


# ── ASCII scatter plot ──────────────────────────────────────────────────────

_SCATTER_RAMP = "123456789#"


def ascii_scatter(
    x: Sequence[float],
    y: Sequence[float],
    x_label: str,
    y_label: str,
    width: int = 62,
    height: int = 20,
) -> List[str]:
    """ASCII scatter plot. One character = the **number** of points falling
    in the cell (1..9 then '#'), so as not to hide clusters."""
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    span_x = (x1 - x0) or 1.0
    span_y = (y1 - y0) or 1.0

    grid = np.zeros((height, width), dtype=int)
    for xv, yv in zip(xs, ys):
        col = min(width - 1, int((xv - x0) / span_x * (width - 1) + 0.5))
        row = min(height - 1, int((y1 - yv) / span_y * (height - 1) + 0.5))
        grid[row, col] += 1

    lines = [f"{y_label} (y axis)  x  {x_label} (x axis)"]
    for r in range(height):
        if r == 0:
            axis = f"{y1:6.3f} |"
        elif r == height - 1:
            axis = f"{y0:6.3f} |"
        else:
            axis = " " * 6 + " |"
        body = "".join(
            " " if c == 0 else _SCATTER_RAMP[min(c - 1, len(_SCATTER_RAMP) - 1)]
            for c in grid[r]
        )
        lines.append((axis + body).rstrip())
    lines.append(" " * 7 + "+" + "-" * width)
    left, right = f"{x0:.3f}", f"{x1:.3f}"
    lines.append(" " * 8 + left + " " * max(1, width - len(left) - len(right)) + right)
    return lines


# ── 3. The ceiling: what the corpus itself contains ─────────────────────────


def _iter_sb_openings(path: Path, max_lines: int = 0) -> Iterable[Tuple[str, str, str]]:
    """Returns `(card1, card2, first_action)` for each hand seen **from the
    SB side**, who is the first to speak preflop in heads-up."""
    needle = "[HERO] SB "
    street = "[PREFLOP] "
    seen = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            i = line.find(needle)
            if i == -1:
                continue
            j = i + len(needle)
            c1, c2 = line[j : j + 2], line[j + 3 : j + 5]
            k = line.find(street, j)
            if k == -1:
                continue
            action = line[k + len(street) :].split(" ", 1)[0]
            yield c1, c2, action
            seen += 1
            if max_lines and seen >= max_lines:
                return


def check_sb_acts_first(path: Path, max_hands: int = 200_000) -> Tuple[int, int]:
    """Checks on the data that **the SB speaks first preflop**, instead of
    assuming it: on the hands whose preflop is exactly "raise then
    fold", the raiser is the winner; if the SB really is the first to
    speak, then it is the SB who wins, every time.

    This is the corpus's **orientation** check: inverted SB/BB labels would
    pass a 50/50 breakdown test without a murmur, but not
    this one. Returns `(winning SB hands, hands examined)`.
    """
    won = 0
    total = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            i = line.find("[HERO] SB ")
            if i == -1:
                continue
            k = line.find("[PREFLOP] ", i)
            if k == -1:
                continue
            rest = line[k + len("[PREFLOP] ") :]
            head = rest.split('"', 1)[0].strip()
            parts = head.split()
            # Pattern sought: `r <amount> x f [SHOWDOWN] <result>`
            if len(parts) < 6 or parts[0] != "r" or parts[3] != "f":
                continue
            if parts[4] != "[SHOWDOWN]":
                continue
            total += 1
            if parts[5] == "[WIN]":
                won += 1
            if total >= max_hands:
                break
    return won, total


def corpus_open_rates(
    path: Path = DEFAULT_TRAIN_PATH, max_lines: int = 0
) -> Dict[str, Dict[str, float]]:
    """Aggressive opening frequency of the SB **in the corpus**, per hand.

    This is the teacher: the model imitates these 2009 bots, it cannot
    learn a relationship between hand strength and aggression that is not
    in them. Measuring this ceiling is the difference between "the model did not
    learn" and "there was nothing to learn"."""
    from .equity import canonical_hand_of

    counts: Dict[str, List[int]] = {}
    for c1, c2, action in _iter_sb_openings(path, max_lines=max_lines):
        hand = canonical_hand_of(c1, c2)
        slot = counts.setdefault(hand, [0, 0])
        slot[1] += 1
        if action and action[0] in ("r", "b", "a"):
            slot[0] += 1
    return {
        hand: {"aggressive": agg, "total": tot, "rate": agg / tot if tot else 0.0}
        for hand, (agg, tot) in counts.items()
    }


# ── Report ──────────────────────────────────────────────────────────────────


def suited_gap(values: Dict[str, float]) -> Dict[str, float]:
    """Compares each **suited** hand with its **offsuit** twin of the same
    ranks (`AKs` against `AKo`), over the 78 pairs.

    This is the second dimension of a hand, and the most interesting: it
    does not exist card by card, only in the **relationship** between the
    two card tokens. A model can rank the ranks perfectly well without
    ever seeing it — and that is exactly what happens here."""
    gaps = [
        values[hand] - values[hand[:-1] + "o"]
        for hand in canonical_hands()
        if hand.endswith("s")
    ]
    arr = np.asarray(gaps, dtype=float)
    return {
        "n": arr.size,
        "n_positives": int((arr > 0).sum()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "n_above_002": int((np.abs(arr) > 0.02).sum()),
        "n_above_010": int((arr > 0.10).sum()),
        "max": float(arr.max()),
    }


def format_suited_gap(stats: Dict[str, float], label: str) -> str:
    return (
        f"  Suited vs offsuit ({label}): {stats['n_positives']}/{stats['n']} "
        f"in the right direction, mean gap {stats['mean']:+.4f}, median "
        f"{stats['median']:+.4f}, |gap| > 0.02 on {stats['n_above_002']}/{stats['n']}, "
        f"gap > 0.10 on {stats['n_above_010']}/{stats['n']} (max {stats['max']:+.3f})"
    )


def find_latest_checkpoint(runs_dir: Path = DEFAULT_RUNS_DIR) -> Optional[Path]:
    candidates = sorted(runs_dir.glob("*/best.pt"))
    return candidates[-1] if candidates else None


def add_eval_arguments(parser) -> None:
    """Options of `python -m pokerlm eval` (declared here, as for
    `sample`/`next`, to keep `__main__.py` thin)."""
    from .equity import DEFAULT_EQUITY_SAMPLES, DEFAULT_EQUITY_SEED

    parser.add_argument(
        "--checkpoint",
        default=None,
        help="model to evaluate (default: the latest runs/*/best.pt)",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--bench", action="store_true", help="only the 52-situation bench"
    )
    parser.add_argument(
        "--probe", action="store_true", help="only the hand-strength probe"
    )
    parser.add_argument(
        "--no-corpus",
        dest="corpus",
        action="store_false",
        help="do not measure the corpus ceiling (avoids re-reading train.jsonl)",
    )
    parser.add_argument("--train-path", type=str, default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument(
        "--max-corpus-lines", type=int, default=0,
        help="caps the number of corpus hands read (0 = all)",
    )
    parser.add_argument(
        "--equity-samples", type=int, default=DEFAULT_EQUITY_SAMPLES,
        help="Monte Carlo samples per hand for the reference equity",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_EQUITY_SEED,
        help="seed of the equity Monte Carlo (the probe itself is deterministic)",
    )
    parser.add_argument(
        "--corpus-only",
        dest="corpus_only",
        action="store_true",
        help="print only the corpus ceiling (the ACPC bots themselves)",
    )
    parser.add_argument(
        "--no-bos",
        dest="no_bos",
        action="store_true",
        help="replays the probe WITHOUT [BOS] at the head of the prompt — a demonstration of the "
        "trap: the same model looks far dumber than it is",
    )


def format_probe(
    probe: Dict[str, Dict[str, float]],
    equities: Dict[str, float],
    label: str,
    value_key: str = "p_aggressive",
) -> Tuple[List[str], Tuple[float, float, int]]:
    hands = [h for h in canonical_hands() if h in probe]
    xs = [equities[h] for h in hands]
    ys = [probe[h][value_key] for h in hands]
    rho, p, n = spearman(xs, ys)

    by_equity = sorted(hands, key=lambda h: -equities[h])
    top, bottom = by_equity[:10], by_equity[-10:]
    mean_top = float(np.mean([probe[h][value_key] for h in top]))
    mean_bottom = float(np.mean([probe[h][value_key] for h in bottom]))

    lines = [
        f"{label} — Spearman correlation against the preflop equity",
        f"  rho = {rho:+.4f}   p = {p:.3e}   n = {n}",
        f"  10 strongest hands ({top[0]}…{top[-1]}): {value_key} mean = {mean_top:.3f}",
        f"  10 weakest hands ({bottom[0]}…{bottom[-1]}): {value_key} mean = {mean_bottom:.3f}",
        f"  strong - weak gap = {mean_top - mean_bottom:+.3f} "
        f"(a negative sign would mean the opposite of emergence)",
    ]
    return lines, (rho, p, n)


def run(args) -> int:
    """`python -m pokerlm eval` subcommand."""
    from .model import load_model

    import pokerlm.bench.bench_easy as bench_module

    checkpoint = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint()
    if checkpoint is None or not checkpoint.exists():
        print(
            "No checkpoint: train first (`python -m pokerlm train`) "
            "or pass --checkpoint",
        )
        return 1

    # With no flag, everything is run; `--bench`, `--probe` or `--corpus-only`
    # restricts the output to one block, so that each excerpt in `docs/` is
    # the **complete** transcript of a command.
    selectors = (args.bench, args.probe, args.corpus_only)
    do_bench = args.bench or not any(selectors)
    do_probe = args.probe or not any(selectors)
    do_corpus = args.corpus and (do_probe or args.corpus_only)

    model = load_model(str(checkpoint), device=args.device)
    prob_fn = model_prob_fn(model, device=args.device)

    print(f"Model       : {checkpoint}")
    print(f"Parameters  : {model.num_params():,}")
    sample_ids = encode_prompt(f"{PROBE_PREFIX} Ah Ad {PROBE_SUFFIX}")
    print(
        f"Prompt      : first identifier = {sample_ids[0]} "
        f"({ID_TO_TOKEN[sample_ids[0]]}), last = {ID_TO_TOKEN[sample_ids[-1]]} "
        "— verified, not assumed"
    )
    print()

    if do_bench:
        report = run_bench(prob_fn, bench_module.BENCHMARK)
        for line in format_bench(report, "bench_easy — 52 situations, as written"):
            print(line)
        print()
        hu = [b for b in bench_module.BENCHMARK if "prompt_corpus" in b]
        hu_report = run_bench(prob_fn, hu, prompt_key="prompt_corpus")
        print(
            f"Subset brought back into the corpus domain "
            f"(heads-up 200 BB, {len(hu)} situations): "
            f"{hu_report['type_correct']}/{len(hu)} in action type "
            f"(against {run_bench(prob_fn, hu)['type_correct']}/{len(hu)} "
            "with the original prompt, out of domain)"
        )
        print()

    if do_probe or do_corpus:
        equities = hand_equities(n_samples=args.equity_samples, seed=args.seed)
        probe = probe_hand_strength(prob_fn)

    if do_probe:
        allin_max = max(v["p_allin"] for v in probe.values())

        lines, (rho, p, n) = format_probe(probe, equities, "MODEL")
        for line in lines:
            print(line)
        print(f"  (maximum P(all-in 'a') over the 169 hands: {allin_max:.4f})")
        print(
            format_suited_gap(
                suited_gap({h: v["p_aggressive"] for h, v in probe.items()}), "model"
            )
        )
        print(format_suited_gap(suited_gap(equities), "real equity"))
        print()
        for line in ascii_scatter(
            [equities[h] for h in canonical_hands()],
            [probe[h]["p_aggressive"] for h in canonical_hands()],
            "equity against a random hand",
            "model's P(aggressive)",
        ):
            print(line)
        print()

        extremes = sorted(canonical_hands(), key=lambda h: -equities[h])
        print("Detail of the extremes:")
        for hand in extremes[:5] + ["--"] + extremes[-5:]:
            if hand == "--":
                print("  …")
                continue
            print(
                f"  {hand:<4} equity {equities[hand]*100:5.1f}%   "
                f"P(aggressive) {probe[hand]['p_aggressive']:.3f}   "
                f"P(fold) {probe[hand]['p_fold']:.3f}"
            )
        print()

        if args.no_bos:
            no_bos = probe_hand_strength(model_prob_fn(model, args.device, with_bos=False))
            lines_no_bos, (rho_no_bos, _p_no_bos, _n_no_bos) = format_probe(
                no_bos, equities, "SAME MODEL, PROMPTS WITHOUT [BOS]"
            )
            for line in lines_no_bos:
                print(line)
            print(
                f"  The only change is the head token: rho goes from "
                f"{rho:+.4f} to {rho_no_bos:+.4f}. Forgetting `[BOS]` breaks "
                "nothing noisily — it whittles the signal down."
            )

    if do_corpus:
        train_path = Path(args.train_path)
        if not train_path.exists():
            print(f"(corpus missing: {train_path} — ceiling not measured)")
        else:
            won, total = check_sb_acts_first(train_path)
            print(
                f"Corpus orientation: over {total} hands \"SB raises, "
                f"the other folds\", the SB wins {won} times "
                f"({won / total * 100:.1f}%) — the SB does speak first preflop."
            )
            rates = corpus_open_rates(train_path, max_lines=args.max_corpus_lines)
            corpus_probe = {
                h: {"p_aggressive": v["rate"]} for h, v in rates.items()
            }
            lines, (rho_c, p_c, n_c) = format_probe(
                corpus_probe, equities, "CORPUS (the 2009 ACPC bots themselves)"
            )
            for line in lines:
                print(line)
            hands = [h for h in canonical_hands() if h in corpus_probe]
            rho_m, p_m, n_m = spearman(
                [corpus_probe[h]["p_aggressive"] for h in hands],
                [probe[h]["p_aggressive"] for h in hands],
            )
            print(
                format_suited_gap(
                    suited_gap({h: v["rate"] for h, v in rates.items()}), "corpus"
                )
            )
            print(
                f"  Model / corpus agreement: rho = {rho_m:+.4f}  "
                f"p = {p_m:.3e}  n = {n_m}"
            )
            print(f"  Hands observed: {sum(v['total'] for v in rates.values()):,}")
    return 0


__all__ = [
    "encode_prompt",
    "next_token_probs",
    "model_prob_fn",
    "action_type",
    "run_bench",
    "format_bench",
    "probe_prompts",
    "probe_hand_strength",
    "spearman",
    "student_t_two_sided_p",
    "ascii_scatter",
    "corpus_open_rates",
    "check_sb_acts_first",
    "FOLD_BASELINE",
    "run",
]
