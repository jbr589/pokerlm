"""The standalone HTML atlas.

`python -m pokerlm atlas` reads the trained model and writes **one** HTML page
(`docs/atlas.html`, by default) that shows what the ten chapters can only
describe:

    (a) the token stream of a hand, from CPN text to ids;
    (b) an interactive attention map (layer × head), on three precomputed
        hands;
    (c) the embedding neighbourhood — a 2D projection of the ~150 tokens;
    (d) the next-token distribution on a few situations;
    (e) the scatter plot of the hand-strength probe (`pokerlm.eval`).

**All the data is computed here and embedded as JSON in the file** (a single
`<script type="application/json">`): the page makes no network request, loads
no CDN, and depends on no server. It opens over `file://` and works offline,
for good — checked by `tests/test_atlas.py` (no `http(s)://` URL outside a
comment, no external `src=` / `href=`).

This module does I/O (writing the output file) in `run()` only: all the
`build_*` functions and `render_html()` are pure — they take data that has
already been computed and return `dict`/`str`, without touching the disk.
This is the same separation as `pokerlm/eval.py` (`run()` does the I/O and the
printing, the rest is reusable and testable).

Two precautions carried over from the rest of the project, because each has a
measured cost elsewhere in this repository:

* complete hands (attention, token stream) are encoded with
  `add_special_tokens=True` — `[BOS]` **and** `[EOS]` — because that is
  exactly what the model saw in training (`pokerlm/train.py`). This is
  **different** from `pokerlm inspect`, which adds no special token by
  default: the page says so explicitly, so as not to suggest that the two
  commands tokenise the same way;
* the opening prompts (next-token distribution, probe) use
  `pokerlm.eval.encode_prompt()` — `[BOS]` first, **never** an `[EOS]` — the
  trap documented in `pokerlm/eval.py` (loss 1.2506 → 3.1801 nats if
  forgotten).

Section (c) answers the question raised by `docs/2-embeddings.md` ("do the
cards cluster by rank or by suit?") with the numbers of the **final** model —
measured here, not assumed, via `embedding_structure()` (`pokerlm/model.py`) —
and a caption whose text is chosen by a threshold on those numbers
(`_embedding_verdict()`) rather than hard-coded: if a future model reversed
the conclusion, the caption would change with it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .equity import canonical_hands, hand_equities
from .eval import (
    DEFAULT_TRAIN_PATH,
    PROBE_PREFIX,
    PROBE_SUFFIX,
    corpus_open_rates,
    encode_prompt,
    find_latest_checkpoint,
    model_prob_fn,
    probe_hand_strength,
    spearman,
    suited_gap,
)
from .lang.tokenizer import get_default_tokenizer
from .lang.vocab import (
    CARDS,
    CORE_ACTIONS,
    FORMAT_TAGS,
    HAND_TYPES,
    POSITIONS,
    RESULT_TAGS,
    ROLE_TAGS,
    SPECIAL_TOKENS,
    STACK_DEPTH_TAGS,
    STREETS,
    TABLE_SIZE_TAGS,
    TOKEN_TO_ID,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "docs" / "atlas.html"

GENERATED_HEADER = (
    "File generated from pokerlm/atlas.py — do not edit by hand."
)

# ── Precomputed hands ────────────────────────────────────────────────────────
# Three real hands from the corpus (data/train.jsonl, one per situation) —
# chosen to be short (readable attention) and contrasting: a premium opening
# that goes to action, an immediate fold, a hand played to the river with a
# full board.

TOKEN_FLOW_HAND = "[NLH] [CASH] [200BB] [HU] [HERO] SB Ac As [PREFLOP] r 3 x f [SHOWDOWN] [WIN]"

ATTENTION_HANDS: List[Tuple[str, str, str]] = [
    (
        "aa_raise",
        "AA raises, the opponent folds",
        "[NLH] [CASH] [200BB] [HU] [HERO] SB Ac As [PREFLOP] r 3 x f [SHOWDOWN] [WIN]",
    ),
    (
        "trash_fold",
        "72o, immediate fold",
        "[NLH] [CASH] [200BB] [HU] [HERO] SB 7c 2d [PREFLOP] f [SHOWDOWN] [LOSE]",
    ),
    (
        "postflop_rich",
        "Hand played to the river",
        "[NLH] [CASH] [200BB] [HU] [HERO] BB 9d 8c [PREFLOP] r 3 x c [FLOP] Ks 4h 4s "
        "x x [TURN] Qc x x [RIVER] Kd x b 6 x f [SHOWDOWN] [LOSE]",
    ),
]

# ── Situations for the next-token distribution ─────────────────────────────
# The AKs/AKo pair is the heart of the demonstration: same ranks, different
# suits — if the model saw the suit, the two distributions would differ.
# Section 6 of docs/7-what-it-learned.md says they do not; here we show it,
# with figures, on a concrete situation.

NEXT_TOKEN_SITUATIONS: List[Tuple[str, str, str]] = [
    (
        "aa_open",
        "AA opens (SB)",
        f"{PROBE_PREFIX} Ac As {PROBE_SUFFIX}",
    ),
    (
        "trash_open",
        "72o opens (SB)",
        f"{PROBE_PREFIX} 7c 2d {PROBE_SUFFIX}",
    ),
    (
        "aks_open",
        "AKs opens — suited",
        f"{PROBE_PREFIX} Ac Kc {PROBE_SUFFIX}",
    ),
    (
        "ako_open",
        "AKo opens — offsuit",
        f"{PROBE_PREFIX} Ac Kd {PROBE_SUFFIX}",
    ),
    (
        "river_facing_bet",
        "River, facing a bet",
        "[NLH] [CASH] [200BB] [HU] [HERO] BB 9d 8c [PREFLOP] r 3 x c [FLOP] Ks 4h 4s "
        "x x [TURN] Qc x x [RIVER] Kd x b 6",
    ),
]

NEXT_TOKEN_TOPK = 8

# ── Classification of a token (for display, never for the model) ─────


def token_kind(token: str) -> str:
    """Fine-grained family of a token, for tooltips and legends."""
    if token in SPECIAL_TOKENS:
        return "special"
    if token in FORMAT_TAGS:
        return "game format"
    if token in TABLE_SIZE_TAGS:
        return "table size"
    if token in STACK_DEPTH_TAGS:
        return "stack depth"
    if token in ROLE_TAGS:
        return "role"
    if token in RESULT_TAGS:
        return "result"
    if token in STREETS:
        return "street"
    if token in CORE_ACTIONS:
        return "action"
    if token in POSITIONS:
        return "position"
    if token in CARDS:
        return "card"
    if token in HAND_TYPES:
        return "hand descriptor (never emitted)"
    if token.startswith("b_") or token.startswith("r_"):
        return "sizing (bet/raise)"
    return "?"


def token_group(token: str) -> str:
    """Coarse grouping into 4 families, for the colour of the chips in the
    token stream (section a) — `token_kind()` remains the fine-grained truth,
    shown on hover."""
    kind = token_kind(token)
    if kind == "card":
        return "card"
    if kind == "position":
        return "position"
    if kind in ("action", "sizing (bet/raise)"):
        return "action"
    return "structure"


# ── (a) Token stream ─────────────────────────────────────────────────────────


def build_token_flow() -> Dict:
    tokenizer = get_default_tokenizer()
    encoded = tokenizer.encode(TOKEN_FLOW_HAND, add_special_tokens=True)
    tokens = encoded.tokens
    ids = encoded.ids
    return {
        "cpn": TOKEN_FLOW_HAND,
        "tokens": tokens,
        "ids": ids,
        "groups": [token_group(t) for t in tokens],
        "kinds": [token_kind(t) for t in tokens],
    }


# ── (b) Attention maps ───────────────────────────────────────────────────────


def build_attention_data(model) -> Dict:
    import torch

    tokenizer = get_default_tokenizer()
    config = model.config
    hands_out = []
    for hand_id, label, cpn in ATTENTION_HANDS:
        encoded = tokenizer.encode(cpn, add_special_tokens=True)
        tokens = encoded.tokens
        ids = torch.tensor([encoded.ids], dtype=torch.long)
        with torch.no_grad():
            _, _, internals = model(ids, return_internals=True)
        # internals.attention: n_layers tensors (1, n_heads, T, T)
        layers = []
        for layer_weights in internals.attention:
            heads = []
            for head_idx in range(config.n_heads):
                w = layer_weights[0, head_idx]  # (T, T)
                heads.append([[round(float(v), 4) for v in row] for row in w])
            layers.append(heads)
        hands_out.append(
            {
                "id": hand_id,
                "label": label,
                "cpn": cpn,
                "tokens": tokens,
                "kinds": [token_kind(t) for t in tokens],
                "attention": layers,  # [layer][head][i][j]
            }
        )
    return {
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "hands": hands_out,
    }


# ── (c) Embedding neighbourhood ──────────────────────────────────────────────


def _pca2(matrix: np.ndarray) -> np.ndarray:
    """2D projection by SVD (the two components of greatest variance).
    Deterministic: same weights in, same projection out — no seed to
    document."""
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def _embedding_verdict(same_rank: float, same_suit: float, any_pair: float) -> str:
    """Chooses the conclusion from the three means, by threshold — never
    hard-coded: if the model changed, this verdict would follow.

    `rank_signal`/`suit_signal` measure the gap of each family from "any two
    cards" — the reference level with no structure (see
    `embedding_structure()`, `pokerlm/model.py`)."""
    rank_signal = same_rank - any_pair
    suit_signal = same_suit - any_pair
    strong, weak = 0.08, 0.03
    rank_yes = rank_signal > strong
    suit_yes = suit_signal > strong
    rank_no = rank_signal <= weak
    suit_no = suit_signal <= weak
    if rank_yes and suit_no:
        return "rank_only"
    if suit_yes and rank_no:
        return "suit_only"
    if rank_yes and suit_yes:
        return "both"
    return "neither"


_VERDICT_TEXT = {
    "rank_only": (
        "The cards cluster by RANK, not by suit — what chapter 2 left open is "
        "settled here, on the final model: mean cosine {same_rank:.3f} between "
        "cards of the same rank, {same_suit:.3f} between cards of the same suit, "
        "{any_pair:.3f} between any two cards. Suit does not move the mean away "
        "from “any two cards”; rank does, by a wide margin. In the “cards only” "
        "view, each small bunch of 4 points is a rank; the four suits (♣ ♦ ♥ ♠) "
        "are mixed together there with no discernible order."
    ),
    "suit_only": (
        "Contrary to expectation, the cards cluster by SUIT, not by rank: mean "
        "cosine {same_suit:.3f} between cards of the same suit against "
        "{same_rank:.3f} between cards of the same rank ({any_pair:.3f} for any "
        "two cards)."
    ),
    "both": (
        "The cards cluster by both rank ({same_rank:.3f}) and suit "
        "({same_suit:.3f}), both well above the “any two cards” mean "
        "({any_pair:.3f})."
    ),
    "neither": (
        "Neither rank ({same_rank:.3f}) nor suit ({same_suit:.3f}) stands out "
        "from the “any two cards” mean ({any_pair:.3f}): at this projection "
        "scale, the embedding space shows **neither** structure — one must not "
        "read an organisation into it where there is none."
    ),
}


def build_embedding_projection(model) -> Dict:
    from .model import embedding_structure

    emb = model.token_embedding.weight.detach().numpy()
    vocab_size = model.config.vocab_size

    # `embedding_structure()` returns a fixed order: rank, suit, any, card /
    # non-card (see `pokerlm/model.py`) — we unpack it positionally rather
    # than by label (which carries an example suffix and ASCII alignment
    # spacing, e.g. "cards of the same rank    (Ad/As)", not meant to be a
    # key).
    (_, same_rank, _n1), (_, same_suit, _n2), (_, any_pair, _n3), (_, cross, _n4) = embedding_structure(model)
    verdict = _embedding_verdict(same_rank, same_suit, any_pair)
    caption = _VERDICT_TEXT[verdict].format(
        same_rank=same_rank, same_suit=same_suit, any_pair=any_pair
    )

    # Global view: the GAME vocabulary (recalls chapter 2: do the cards still
    # form a block distinct from the rest, on the final model?) — the 5
    # control tokens (`[PAD]`/`[BOS]`/`[EOS]`/`[UNK]`/`[MASK]`) are excluded
    # from this projection: `[EOS]`, as measured, is an extreme outlier (its
    # geometry encodes "end of sequence", a role unrelated to the question
    # asked here) which, left in the fit, crushes the scale and makes the ~150
    # other tokens indistinguishable from one another. They stay in `points`
    # (with `overview_x`/`overview_y` set to `null`) so that this choice is
    # visible in the data, not just in this comment.
    special_ids = {TOKEN_TO_ID[t] for t in SPECIAL_TOKENS}
    content_ids = [i for i in range(vocab_size) if i not in special_ids]
    overview_content = _pca2(emb[content_ids])
    overview = {cid: overview_content[i] for i, cid in enumerate(content_ids)}

    # Zoom view: the 52 cards alone — the dominant projection of the whole
    # vocabulary (card vs non-card) would otherwise hide the finer structure
    # we are trying to see (rank, suit).
    card_ids = [TOKEN_TO_ID[c] for c in CARDS]
    card_proj = _pca2(emb[card_ids])

    from .lang.vocab import ID_TO_TOKEN

    points = []
    card_index = {cid: i for i, cid in enumerate(card_ids)}
    for tid in range(vocab_size):
        token = ID_TO_TOKEN[tid]
        entry = {
            "token": token,
            "kind": token_kind(token),
            "overview_x": (round(float(overview[tid][0]), 4) if tid in overview else None),
            "overview_y": (round(float(overview[tid][1]), 4) if tid in overview else None),
            "is_card": tid in card_index,
        }
        if entry["is_card"]:
            i = card_index[tid]
            entry["rank"] = token[0]
            entry["suit"] = token[1]
            entry["zoom_x"] = round(float(card_proj[i, 0]), 4)
            entry["zoom_y"] = round(float(card_proj[i, 1]), 4)
        points.append(entry)

    return {
        "points": points,
        "stats": {
            "same_rank": same_rank,
            "same_suit": same_suit,
            "any_pair": any_pair,
            "cross": cross,
        },
        "verdict": verdict,
        "caption": caption,
    }


# ── (d) Next-token distribution ─────────────────────────────────────────────


def build_next_token_distributions(model, device: str = "cpu") -> List[Dict]:
    import torch
    import torch.nn.functional as F

    from .lang.vocab import ID_TO_TOKEN

    out = []
    for situation_id, label, prompt in NEXT_TOKEN_SITUATIONS:
        ids = encode_prompt(prompt)
        tensor = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _ = model(tensor)
        probs = F.softmax(logits[0, -1], dim=-1)
        top = torch.topk(probs, min(NEXT_TOKEN_TOPK, probs.numel()))
        out.append(
            {
                "id": situation_id,
                "label": label,
                "prompt": prompt,
                "top": [
                    {"token": ID_TO_TOKEN[int(idx)], "p": round(float(p), 4)}
                    for p, idx in zip(top.values.tolist(), top.indices.tolist())
                ],
            }
        )
    return out


# ── (e) Scatter plot of the probe ────────────────────────────────────────────


def _hand_kind(hand: str) -> str:
    if hand.endswith("s"):
        return "suited"
    if hand.endswith("o"):
        return "offsuit"
    return "paired"


def build_probe_scatter(
    model,
    device: str = "cpu",
    train_path: Path = DEFAULT_TRAIN_PATH,
    equity_samples: int = 25_000,
    seed: int = 20260730,
) -> Dict:
    prob_fn = model_prob_fn(model, device=device)
    equities = hand_equities(n_samples=equity_samples, seed=seed)
    probe = probe_hand_strength(prob_fn)

    hands = canonical_hands()
    xs = [equities[h] for h in hands]
    ys_model = [probe[h]["p_aggressive"] for h in hands]
    rho_model, p_model, n_model = spearman(xs, ys_model)
    gap_model = suited_gap({h: probe[h]["p_aggressive"] for h in hands})
    gap_equity = suited_gap(equities)

    corpus_available = train_path.exists()
    ys_corpus: Optional[List[float]] = None
    rho_corpus = p_corpus = n_corpus = None
    gap_corpus = None
    if corpus_available:
        rates = corpus_open_rates(train_path)
        ys_corpus = [rates[h]["rate"] if h in rates else None for h in hands]
        known = [(x, y) for x, y in zip(xs, ys_corpus) if y is not None]
        if len(known) >= 3:
            rho_corpus, p_corpus, n_corpus = spearman(
                [x for x, _ in known], [y for _, y in known]
            )
        gap_corpus = suited_gap({h: rates[h]["rate"] for h in hands if h in rates})

    points = []
    for i, hand in enumerate(hands):
        points.append(
            {
                "hand": hand,
                "kind": _hand_kind(hand),
                "equity": round(xs[i], 4),
                "p_model": round(ys_model[i], 4),
                "p_corpus": (round(ys_corpus[i], 4) if ys_corpus and ys_corpus[i] is not None else None),
            }
        )

    return {
        "points": points,
        "model": {"rho": rho_model, "p": p_model, "n": n_model, "gap": gap_model},
        "corpus": (
            {"rho": rho_corpus, "p": p_corpus, "n": n_corpus, "gap": gap_corpus}
            if corpus_available
            else None
        ),
        "equity_gap": gap_equity,
        "corpus_available": corpus_available,
    }


# ── Assembly + HTML rendering ────────────────────────────────────────────────


def _grouped(n: int) -> str:
    return f"{n:,}"


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_atlas_data(model, checkpoint_label: str, device: str = "cpu", **probe_kwargs) -> Dict:
    """Assembles the five data blocks. Pure with respect to the output disk
    (it only reads the checkpoint that is already loaded and, for section e,
    `data/train.jsonl` if present) — `run()` alone is responsible for writing
    `docs/atlas.html`."""
    return {
        "meta": {
            "checkpoint": checkpoint_label,
            "params": model.num_params(),
            "n_layers": model.config.n_layers,
            "n_heads": model.config.n_heads,
            "dim": model.config.dim,
            "vocab_size": model.config.vocab_size,
            "context_len": model.config.context_len,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        },
        "token_flow": build_token_flow(),
        "attention": build_attention_data(model),
        "embedding": build_embedding_projection(model),
        "next_token": build_next_token_distributions(model, device=device),
        "probe": build_probe_scatter(model, device=device, **probe_kwargs),
    }


def render_html(data: Dict) -> str:
    payload_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    meta = data["meta"]
    html = _HTML_TEMPLATE
    html = html.replace("%%GENERATED_HEADER%%", GENERATED_HEADER)
    html = html.replace("%%GENERATED_AT%%", meta["generated_at"])
    html = html.replace("%%CHECKPOINT%%", meta["checkpoint"])
    html = html.replace("%%PARAMS%%", _grouped(meta["params"]))
    html = html.replace(
        "%%MODEL_SUMMARY%%",
        f"{meta['n_layers']} layers × {meta['n_heads']} heads, dim {meta['dim']}, "
        f"context {meta['context_len']}, vocab {meta['vocab_size']}",
    )
    html = html.replace("%%ATLAS_DATA_JSON%%", payload_json)
    return html


# ── CLI ───────────────────────────────────────────────────────────────────


def add_atlas_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint", default=None, help="model to inspect (default: the latest runs/*/best.pt)"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--out", type=str, default=str(DEFAULT_OUT), help="output path (default: docs/atlas.html)"
    )
    parser.add_argument("--train-path", type=str, default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument(
        "--equity-samples", type=int, default=25_000,
        help="Monte Carlo samples per hand for the reference equity (section e)",
    )
    parser.add_argument("--seed", type=int, default=20260730)


def run(args: argparse.Namespace) -> int:
    from .model import load_model

    checkpoint = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint()
    if checkpoint is None or not checkpoint.exists():
        print(
            "No checkpoint: train first (`python -m pokerlm train`) "
            "or pass --checkpoint",
            file=sys.stderr,
        )
        return 1

    model = load_model(str(checkpoint), device=args.device)
    model.eval()
    checkpoint_label = _display_path(checkpoint)

    print(f"Model:      {checkpoint_label}")
    print(f"Parameters: {_grouped(model.num_params())}")
    print("Generating the atlas — five sections (attention, embeddings, probe…)")

    data = build_atlas_data(
        model,
        checkpoint_label,
        device=args.device,
        train_path=Path(args.train_path),
        equity_samples=args.equity_samples,
        seed=args.seed,
    )
    html = render_html(data)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    size = out_path.stat().st_size
    print(f"Written:    {_display_path(out_path)} ({size / 1024:.0f} KB)")
    if size > 5 * 1024 * 1024:
        print("WARNING: the page exceeds 5 MB.", file=sys.stderr)
    return 0


# ── HTML template ─────────────────────────────────────────────────────────
# The CSS and the JS are raw strings (no interpolation by `str.format`/f-string
# inside — too many braces); only the `%%...%%` markers above are substituted
# by `render_html()`.

_HTML_TEMPLATE = r"""<!-- %%GENERATED_HEADER%% -->
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Atlas — pokerlm</title>
<style>
:root {
  color-scheme: light;
  --surface-1: #fcfcfb;
  --surface-2: #f9f9f7;
  --text-primary: #0b0b0b;
  --text-secondary: #52514e;
  --text-muted: #898781;
  --gridline: #e1e0d9;
  --baseline: #c3c2b7;
  --border: rgba(11,11,11,0.10);
  --series-1: #2a78d6;   /* blue   */
  --series-2: #eb6834;   /* orange */
  --series-3: #1baf7a;   /* aqua   */
  --series-4: #4a3aa7;   /* violet */
  --card-fill: #fff;
  --chip-structure: #2a78d6;
  --chip-position: #eb6834;
  --chip-card: #1baf7a;
  --chip-action: #4a3aa7;
  --mask-fill: #ececea;
  --good: #006300;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface-1: #1a1a19;
    --surface-2: #0d0d0d;
    --text-primary: #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted: #898781;
    --gridline: #2c2c2a;
    --baseline: #383835;
    --border: rgba(255,255,255,0.10);
    --series-1: #3987e5;
    --series-2: #d95926;
    --series-3: #199e70;
    --series-4: #9085e9;
    --card-fill: #222220;
    --chip-structure: #3987e5;
    --chip-position: #d95926;
    --chip-card: #199e70;
    --chip-action: #9085e9;
    --mask-fill: #242422;
    --good: #0ca30c;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-1: #1a1a19;
  --surface-2: #0d0d0d;
  --text-primary: #ffffff;
  --text-secondary: #c3c2b7;
  --text-muted: #898781;
  --gridline: #2c2c2a;
  --baseline: #383835;
  --border: rgba(255,255,255,0.10);
  --series-1: #3987e5;
  --series-2: #d95926;
  --series-3: #199e70;
  --series-4: #9085e9;
  --card-fill: #222220;
  --chip-structure: #3987e5;
  --chip-position: #d95926;
  --chip-card: #199e70;
  --chip-action: #9085e9;
  --mask-fill: #242422;
  --good: #0ca30c;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: var(--surface-2);
  color: var(--text-primary);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  overflow-x: hidden;
}
body { line-height: 1.5; }
a { color: var(--series-1); }
header.page {
  position: sticky; top: 0; z-index: 20;
  background: var(--surface-1);
  border-bottom: 1px solid var(--border);
  padding: 0.75rem 1rem;
}
header.page h1 { margin: 0; font-size: 1.15rem; }
header.page .sub {
  color: var(--text-secondary); font-size: 0.85rem; margin-top: 0.15rem;
}
nav.toc {
  display: flex; flex-wrap: wrap; gap: 0.4rem 1rem;
  margin-top: 0.6rem; font-size: 0.85rem;
}
nav.toc a { text-decoration: none; color: var(--text-secondary); }
nav.toc a:hover { color: var(--series-1); }
main { max-width: 980px; margin: 0 auto; padding: 1rem; }
section.card {
  background: var(--card-fill);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.1rem 1.2rem;
  margin-bottom: 1.4rem;
}
section.card h2 {
  margin-top: 0; font-size: 1.05rem;
  display: flex; align-items: baseline; gap: 0.5rem;
}
section.card h2 .letter {
  font-size: 0.8rem; color: var(--surface-1);
  background: var(--text-muted);
  border-radius: 5px; padding: 0.05rem 0.4rem;
}
p.intro { color: var(--text-secondary); font-size: 0.92rem; }
p.caption {
  color: var(--text-secondary); font-size: 0.85rem;
  border-top: 1px dashed var(--gridline); padding-top: 0.6rem; margin-top: 0.8rem;
}
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.scroll-x { overflow-x: auto; padding-bottom: 0.3rem; }
.controls { display: flex; flex-wrap: wrap; gap: 0.6rem 1.2rem; margin: 0.6rem 0 0.9rem; font-size: 0.85rem; }
.controls label { display: flex; align-items: center; gap: 0.35rem; color: var(--text-secondary); }
select {
  font: inherit; padding: 0.2rem 0.4rem; border-radius: 6px;
  border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary);
}
.legend { display: flex; flex-wrap: wrap; gap: 0.5rem 1rem; font-size: 0.8rem; color: var(--text-secondary); align-items: center; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 0.3rem; vertical-align: -1px; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 0.3rem; vertical-align: -1px; }

/* (a) token flow */
.flow-strip { display: flex; gap: 4px; padding: 0.4rem 0.1rem; }
.chip {
  flex: 0 0 auto; text-align: center; font-size: 0.72rem;
  border-radius: 6px; padding: 0.3rem 0.4rem; min-width: 2.4rem;
  border-bottom: 3px solid var(--chip-c);
  background: var(--surface-2);
  cursor: default;
}
.chip .tok { font-weight: 600; white-space: nowrap; }
.chip .id { color: var(--text-muted); font-size: 0.68rem; }

/* (b) attention heatmap */
.heat-wrap { display: inline-block; }
.heat-row { display: flex; }
.heat-cell {
  width: 20px; height: 20px; flex: 0 0 auto;
  border: 1px solid var(--surface-1);
}
.heat-label-col { display: flex; flex-direction: column; }
.heat-label-row-item, .heat-label-col-item {
  font-size: 0.62rem; color: var(--text-muted); font-family: ui-monospace, monospace;
}
.heat-label-row-item { height: 20px; line-height: 20px; padding-right: 4px; text-align: right; white-space: nowrap; }
.heat-label-col-item {
  width: 20px; writing-mode: vertical-rl; transform: rotate(180deg);
  text-align: left; overflow: visible; white-space: nowrap;
}
.heat-grid-outer { display: flex; }

/* (c) embedding */
.embed-plot { width: 100%; height: auto; }
.embed-point { cursor: default; }
.viewbtns { display: flex; gap: 0.4rem; }
.viewbtns button, .tabbtn {
  font: inherit; font-size: 0.8rem; padding: 0.25rem 0.7rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text-secondary);
  cursor: pointer;
}
.viewbtns button[aria-pressed="true"], .tabbtn[aria-pressed="true"] {
  background: var(--series-1); color: white; border-color: var(--series-1);
}

/* (d) next-token bars */
.dist-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1rem; }
.dist-card { border: 1px solid var(--border); border-radius: 8px; padding: 0.6rem 0.7rem; }
.dist-card h3 { margin: 0 0 0.5rem; font-size: 0.85rem; }
.dist-prompt { font-size: 0.68rem; color: var(--text-muted); margin-bottom: 0.5rem; word-break: break-word; }
.bar-row { display: flex; align-items: center; gap: 0.4rem; font-size: 0.75rem; margin: 0.18rem 0; }
.bar-tok { flex: 0 0 4.4rem; text-align: right; font-family: ui-monospace, monospace; color: var(--text-secondary); }
.bar-track { flex: 1 1 auto; background: var(--surface-2); border-radius: 3px; height: 12px; position: relative; }
.bar-fill { background: var(--series-1); height: 100%; border-radius: 3px 0 0 3px; }
.bar-val { flex: 0 0 3rem; color: var(--text-muted); font-size: 0.7rem; }

/* (e) scatter */
.scatter-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
@media (max-width: 720px) { .scatter-grid { grid-template-columns: 1fr; } }
.stat-line { font-size: 0.85rem; margin: 0.15rem 0; }
.stat-line b { font-variant-numeric: tabular-nums; }
.gap-bars { display: flex; gap: 1.2rem; align-items: flex-end; height: 90px; margin-top: 0.5rem; }
.gap-bar-col { display: flex; flex-direction: column; align-items: center; gap: 0.3rem; font-size: 0.72rem; color: var(--text-secondary); width: 5.5rem; }
.gap-bar-track { width: 100%; height: 60px; display: flex; align-items: flex-end; background: var(--surface-2); border-radius: 4px; }
.gap-bar-fill { width: 100%; border-radius: 3px 3px 0 0; }

footer.page { text-align: center; color: var(--text-muted); font-size: 0.78rem; padding: 1.5rem 1rem 3rem; }
</style>
</head>
<body>
<header class="page">
  <h1>Atlas — pokerlm</h1>
  <div class="sub">
    Model: <span class="mono">%%CHECKPOINT%%</span> ·
    %%PARAMS%% parameters · %%MODEL_SUMMARY%% ·
    generated on %%GENERATED_AT%%
  </div>
  <nav class="toc">
    <a href="#sec-a">(a) Token stream</a>
    <a href="#sec-b">(b) Attention</a>
    <a href="#sec-c">(c) Embedding neighbourhood</a>
    <a href="#sec-d">(d) Next token</a>
    <a href="#sec-e">(e) Hand-strength probe</a>
  </nav>
</header>

<main>

<section class="card" id="sec-a">
  <h2><span class="letter">a</span> From CPN text to ids</h2>
  <p class="intro">
    A real hand from the corpus, as the model saw it in training —
    encoded with <code>[BOS]</code>/<code>[EOS]</code> (<code>add_special_tokens=True</code>),
    unlike <code>pokerlm inspect</code>, which does not add them by default.
    Each token becomes an integer; that is the only thing the model receives as input.
  </p>
  <p class="mono" id="flow-cpn" style="font-size:0.82rem; color: var(--text-secondary);"></p>
  <div class="scroll-x"><div class="flow-strip" id="flow-strip"></div></div>
  <div class="legend">
    <span><span class="swatch" style="background:var(--chip-structure)"></span>structure (format / street / result…)</span>
    <span><span class="swatch" style="background:var(--chip-position)"></span>position</span>
    <span><span class="swatch" style="background:var(--chip-card)"></span>card</span>
    <span><span class="swatch" style="background:var(--chip-action)"></span>action / sizing</span>
  </div>
</section>

<section class="card" id="sec-b">
  <h2><span class="letter">b</span> Attention map</h2>
  <p class="intro">
    A row = a token that looks; a column = a token that is looked at. The causal
    mask forbids everything above the diagonal (greyed-out cell, no data) —
    the model can never read the future. Each row of coloured cells sums to 1.
  </p>
  <div class="controls">
    <label>Hand <select id="att-hand"></select></label>
    <label>Layer <select id="att-layer"></select></label>
    <label>Head <select id="att-head"></select></label>
  </div>
  <div class="scroll-x"><div id="att-container"></div></div>
  <div class="legend" id="att-legend"></div>
</section>

<section class="card" id="sec-c">
  <h2><span class="letter">c</span> Embedding neighbourhood</h2>
  <p class="intro">
    2D projection (the two axes of greatest variance) of <span id="embed-count"></span>.
    The colour encodes the <b>rank</b> (2 → Ace, gradient); the symbol encodes the
    <b>suit</b> (♣ ♦ ♥ ♠). Tokens that are not cards appear as grey dots.
    The “full vocabulary” view excludes the 5 control tokens
    (<code>[PAD]</code>/<code>[BOS]</code>/<code>[EOS]</code>/<code>[UNK]</code>/<code>[MASK]</code>):
    <code>[EOS]</code>, as measured, is such an extreme outlier that it crushes
    the scale and makes everything else indistinguishable — excluding it is more
    honest than letting a structure that is only a scale artefact pass for real.
  </p>
  <div class="controls">
    <div class="viewbtns" id="embed-view-btns">
      <button data-view="zoom" aria-pressed="true">Cards only (zoom)</button>
      <button data-view="overview" aria-pressed="false">Full vocabulary</button>
    </div>
  </div>
  <svg class="embed-plot" id="embed-svg" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet"></svg>
  <div class="legend" id="embed-legend"></div>
  <p class="caption" id="embed-caption"></p>
</section>

<section class="card" id="sec-d">
  <h2><span class="letter">d</span> Next-token distribution</h2>
  <p class="intro">
    Five situations, softmax of the model's logits over the whole vocabulary
    (152 tokens), with the <b>%%TOPK%%</b> most probable shown. Compare
    “AKs opens” and “AKo opens”: same ranks, different suits — if the
    model saw the suit, these two sets of bars would not overlap.
  </p>
  <div class="dist-grid" id="dist-grid"></div>
</section>

<section class="card" id="sec-e">
  <h2><span class="letter">e</span> The hand-strength probe</h2>
  <p class="intro">
    169 distinct preflop hands. X axis: equity against a random hand
    (<code>pokerlm/equity.py</code>). Y axis: <code>P(aggressive)</code> —
    the model's on the left, the corpus's on the right (the 2009 ACPC bots
    themselves). The colour distinguishes pairs, suited and offsuit hands:
    if the model saw the suits of the cards, the suited points would
    split away from the offsuit ones as they clearly do on the right.
  </p>
  <div class="legend">
    <span><span class="dot" style="background:var(--series-1)"></span>pair</span>
    <span><span class="dot" style="background:var(--series-2)"></span>suited</span>
    <span><span class="dot" style="background:var(--series-3)"></span>offsuit</span>
  </div>
  <div class="scatter-grid">
    <div>
      <p style="font-size:0.85rem;text-align:center;margin:0.4rem 0;color:var(--text-secondary)">Model</p>
      <svg viewBox="0 0 320 300" id="scatter-model" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
    <div>
      <p style="font-size:0.85rem;text-align:center;margin:0.4rem 0;color:var(--text-secondary)" id="scatter-corpus-title">Corpus</p>
      <svg viewBox="0 0 320 300" id="scatter-corpus" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
  </div>
  <div id="scatter-stats"></div>
  <p style="font-size:0.85rem; margin-top:1rem;">
    Aggression gap, suited hand minus offsuit hand of the same ranks (78 pairs,
    e.g. AKs − AKo):
  </p>
  <div class="gap-bars" id="gap-bars"></div>
  <p class="caption" id="scatter-caption"></p>
</section>

</main>

<footer class="page">
  Generated by <span class="mono">python -m pokerlm atlas</span> — standalone page,
  no network request. See <span class="mono">docs/0-the-data.md</span> through
  <span class="mono">docs/7-what-it-learned.md</span> for the full story.
</footer>

<script type="application/json" id="atlas-data">%%ATLAS_DATA_JSON%%</script>
<script>
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("atlas-data").textContent);

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) {
      for (var k in attrs) {
        if (k === "text") { node.textContent = attrs[k]; }
        else { node.setAttribute(k, attrs[k]); }
      }
    }
    (children || []).forEach(function (c) { if (c) node.appendChild(c); });
    return node;
  }

  // The dynamic SVG content is built as HTML (a string + `innerHTML` on the
  // root `<svg>` already present in the document), never via
  // `document.createElementNS`: browsers parse HTML injected into an SVG node
  // in the right XML namespace, without ever having to spell out the SVG
  // namespace URI in the script — so this page contains no string that looks
  // like a network URL (checked by `tests/test_atlas.py`).
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function lerp(a, b, t) { return a + (b - a) * t; }

  function hexToRgb(hex) {
    var n = parseInt(hex.replace("#", ""), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rgbToHex(rgb) {
    return "#" + rgb.map(function (v) {
      return Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0");
    }).join("");
  }

  function lerpColor(hexA, hexB, t) {
    var a = hexToRgb(hexA), b = hexToRgb(hexB);
    return rgbToHex([lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]);
  }

  var isDark = function () {
    var forced = document.documentElement.getAttribute("data-theme");
    if (forced === "dark") return true;
    if (forced === "light") return false;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  };

  // Single-hue blue ordinal ramp, 13 steps (ranks 2..A) — anchored to stay
  // legible on each background (see palette.md: light starts at step 250,
  // dark does not go below step 600).
  function rankColor(rankIndex, total) {
    var t = total > 1 ? rankIndex / (total - 1) : 0;
    return isDark() ? lerpColor("#b7d3f6", "#184f95", t) : lerpColor("#86b6ef", "#0d366b", t);
  }

  function sequentialBlue(value) {
    // value in [0,1] -> one hue, light = weak, dark = strong.
    return isDark() ? lerpColor("#1a1a19", "#3987e5", value) : lerpColor("#fcfcfb", "#0d366b", value);
  }

  var RANKS = ["2","3","4","5","6","7","8","9","T","J","Q","K","A"];
  var SUIT_GLYPH = { c: "♣", d: "♦", h: "♥", s: "♠" };

  // ── (a) Token stream ──────────────────────────────────────────────────
  (function renderTokenFlow() {
    var tf = DATA.token_flow;
    document.getElementById("flow-cpn").textContent = tf.cpn;
    var strip = document.getElementById("flow-strip");
    tf.tokens.forEach(function (tok, i) {
      var chip = el("div", { class: "chip", title: tf.kinds[i] + " — id " + tf.ids[i] });
      chip.style.setProperty("--chip-c", "var(--chip-" + tf.groups[i] + ")");
      chip.appendChild(el("div", { class: "tok", text: tok }));
      chip.appendChild(el("div", { class: "id", text: String(tf.ids[i]) }));
      strip.appendChild(chip);
    });
  })();

  // ── (b) Attention ────────────────────────────────────────────────────
  (function renderAttention() {
    var att = DATA.attention;
    var handSel = document.getElementById("att-hand");
    var layerSel = document.getElementById("att-layer");
    var headSel = document.getElementById("att-head");
    var container = document.getElementById("att-container");
    var legend = document.getElementById("att-legend");

    att.hands.forEach(function (h, i) {
      handSel.appendChild(el("option", { value: String(i), text: h.label }));
    });
    for (var l = 0; l < att.n_layers; l++) {
      layerSel.appendChild(el("option", { value: String(l), text: "layer " + l }));
    }
    for (var hh = 0; hh < att.n_heads; hh++) {
      headSel.appendChild(el("option", { value: String(hh), text: "head " + hh }));
    }

    function draw() {
      container.innerHTML = "";
      var hand = att.hands[parseInt(handSel.value, 10)];
      var layer = parseInt(layerSel.value, 10);
      var head = parseInt(headSel.value, 10);
      var weights = hand.attention[layer][head];
      var n = hand.tokens.length;

      var outer = el("div", { class: "heat-grid-outer" });
      var rowLabels = el("div", { class: "heat-label-col" });
      rowLabels.appendChild(el("div", { class: "heat-label-row-item", text: "" }));
      hand.tokens.forEach(function (t) {
        rowLabels.appendChild(el("div", { class: "heat-label-row-item", text: t }));
      });
      outer.appendChild(rowLabels);

      var gridWrap = el("div", {});
      var colHeader = el("div", { class: "heat-row" });
      hand.tokens.forEach(function (t) {
        colHeader.appendChild(el("div", { class: "heat-label-col-item", text: t }));
      });
      gridWrap.appendChild(colHeader);

      for (var i = 0; i < n; i++) {
        var row = el("div", { class: "heat-row" });
        for (var j = 0; j < n; j++) {
          var cell;
          if (j > i) {
            cell = el("div", { class: "heat-cell", title: "masked (future)" });
            cell.style.background = "var(--mask-fill)";
          } else {
            var v = weights[i][j];
            cell = el("div", {
              class: "heat-cell",
              title: hand.tokens[i] + " -> " + hand.tokens[j] + ": " + (v * 100).toFixed(1) + "%"
            });
            cell.style.background = sequentialBlue(v);
          }
          row.appendChild(cell);
        }
        gridWrap.appendChild(row);
      }
      outer.appendChild(gridWrap);
      container.appendChild(outer);
    }

    handSel.addEventListener("change", draw);
    layerSel.addEventListener("change", draw);
    headSel.addEventListener("change", draw);
    legend.appendChild(el("span", { text: "Scale: light = low attention, dark = high attention." }));
    draw();
  })();

  // ── (c) Embedding ────────────────────────────────────────────────────
  (function renderEmbedding() {
    var embed = DATA.embedding;
    var countEl = document.getElementById("embed-count");
    document.getElementById("embed-caption").textContent = embed.caption;
    var svg = document.getElementById("embed-svg");
    var legend = document.getElementById("embed-legend");
    var view = "zoom";

    function rankIndex(r) { return RANKS.indexOf(r); }

    function bounds(points, xk, yk) {
      var xs = points.map(function (p) { return p[xk]; });
      var ys = points.map(function (p) { return p[yk]; });
      return { x0: Math.min.apply(null, xs), x1: Math.max.apply(null, xs), y0: Math.min.apply(null, ys), y1: Math.max.apply(null, ys) };
    }

    function draw() {
      var W = 640, H = 480, PAD = 30;
      var pts, xk, yk, cardsOnly;
      if (view === "zoom") {
        pts = embed.points.filter(function (p) { return p.is_card; });
        xk = "zoom_x"; yk = "zoom_y"; cardsOnly = true;
      } else {
        // The control tokens ([PAD]/[BOS]/[EOS]/[UNK]/[MASK]) have no
        // coordinates here — excluded from the computation on the Python side,
        // see pokerlm/atlas.py::build_embedding_projection.
        pts = embed.points.filter(function (p) { return p.overview_x !== null && p.overview_x !== undefined; });
        xk = "overview_x"; yk = "overview_y"; cardsOnly = false;
      }
      var b = bounds(pts, xk, yk);
      var spanX = (b.x1 - b.x0) || 1, spanY = (b.y1 - b.y0) || 1;

      countEl.textContent = pts.length + (cardsOnly ? " cards" : " tokens of the game vocabulary (excluding control tokens)");

      function sx(v) { return PAD + (v - b.x0) / spanX * (W - 2 * PAD); }
      function sy(v) { return H - PAD - (v - b.y0) / spanY * (H - 2 * PAD); }

      var parts = [];
      pts.forEach(function (p) {
        var x = sx(p[xk]), y = sy(p[yk]);
        var tip = esc(p.token + " — " + p.kind);
        if (p.is_card) {
          var color = rankColor(rankIndex(p.rank), RANKS.length);
          parts.push(
            '<text x="' + x + '" y="' + y + '" text-anchor="middle" dominant-baseline="central" ' +
            'font-size="' + (cardsOnly ? 13 : 9) + '" fill="' + color + '" font-weight="700">' +
            esc(SUIT_GLYPH[p.suit]) + "<title>" + tip + "</title></text>"
          );
        } else {
          parts.push(
            '<circle cx="' + x + '" cy="' + y + '" r="2.6" fill="var(--text-muted)" opacity="0.55">' +
            "<title>" + tip + "</title></circle>"
          );
        }
      });
      svg.innerHTML = parts.join("");
    }

    document.querySelectorAll("#embed-view-btns button").forEach(function (btn) {
      btn.addEventListener("click", function () {
        view = btn.getAttribute("data-view");
        document.querySelectorAll("#embed-view-btns button").forEach(function (b) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        draw();
      });
    });

    // legend: rank gradient + suit glyphs
    var grad = el("span", {});
    grad.appendChild(document.createTextNode("rank: "));
    RANKS.forEach(function (r, i) {
      var sw = el("span", { class: "swatch" });
      sw.style.background = rankColor(i, RANKS.length);
      grad.appendChild(sw);
    });
    legend.appendChild(grad);
    legend.appendChild(el("span", { text: "2 → Ace" }));
    legend.appendChild(el("span", { text: "suit: ♣ ♦ ♥ ♠ (glyph, not the text colour)" }));
    legend.appendChild(el("span", { text: "grey = non-card tokens" }));

    draw();
    window.addEventListener("resize", draw);
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
    }
  })();

  // ── (d) Next-token distribution ──────────────────────────────────────
  (function renderNextToken() {
    var grid = document.getElementById("dist-grid");
    DATA.next_token.forEach(function (sit) {
      var card = el("div", { class: "dist-card" });
      card.appendChild(el("h3", { text: sit.label }));
      card.appendChild(el("div", { class: "dist-prompt mono", text: sit.prompt }));
      sit.top.forEach(function (row) {
        var barRow = el("div", { class: "bar-row" });
        barRow.appendChild(el("div", { class: "bar-tok mono", text: row.token }));
        var track = el("div", { class: "bar-track" });
        var fill = el("div", { class: "bar-fill" });
        fill.style.width = Math.max(1, row.p * 100) + "%";
        track.appendChild(fill);
        barRow.appendChild(track);
        barRow.appendChild(el("div", { class: "bar-val", text: (row.p * 100).toFixed(1) + "%" }));
        card.appendChild(barRow);
      });
      grid.appendChild(card);
    });
  })();

  // ── (e) Probe ─────────────────────────────────────────────────────────
  (function renderProbe() {
    var probe = DATA.probe;
    var KIND_COLOR = { paired: "var(--series-1)", suited: "var(--series-2)", offsuit: "var(--series-3)" };

    function drawScatter(svg, key) {
      var W = 320, H = 300, PAD = 34;
      var pts = probe.points.filter(function (p) { return p[key] !== null && p[key] !== undefined; });
      function sx(v) { return PAD + v * (W - 2 * PAD); }
      function sy(v) { return H - PAD - v * (H - 2 * PAD); }

      var parts = [];
      // axes
      parts.push('<line x1="' + sx(0) + '" y1="' + sy(0) + '" x2="' + sx(1) + '" y2="' + sy(0) + '" stroke="var(--baseline)" stroke-width="1"/>');
      parts.push('<line x1="' + sx(0) + '" y1="' + sy(0) + '" x2="' + sx(0) + '" y2="' + sy(1) + '" stroke="var(--baseline)" stroke-width="1"/>');
      [0, 0.5, 1].forEach(function (v) {
        parts.push('<text x="' + sx(v) + '" y="' + (H - PAD + 14) + '" font-size="9" fill="var(--text-muted)" text-anchor="middle">' + v.toFixed(1) + "</text>");
        parts.push('<text x="' + (PAD - 6) + '" y="' + (sy(v) + 3) + '" font-size="9" fill="var(--text-muted)" text-anchor="end">' + v.toFixed(1) + "</text>");
      });

      pts.forEach(function (p) {
        var tip = esc(p.hand + " — equity " + (p.equity * 100).toFixed(1) + "%, P(aggressive) " + (p[key] * 100).toFixed(1) + "%");
        parts.push(
          '<circle cx="' + sx(p.equity) + '" cy="' + sy(p[key]) + '" r="3.2" fill="' + KIND_COLOR[p.kind] +
          '" stroke="var(--card-fill)" stroke-width="1" opacity="0.85"><title>' + tip + "</title></circle>"
        );
      });
      svg.innerHTML = parts.join("");
    }

    drawScatter(document.getElementById("scatter-model"), "p_model");
    if (probe.corpus_available) {
      drawScatter(document.getElementById("scatter-corpus"), "p_corpus");
    } else {
      document.getElementById("scatter-corpus-title").textContent = "Corpus (unavailable — data/train.jsonl missing)";
    }

    var statsDiv = document.getElementById("scatter-stats");
    function fmtP(p) { return p < 1e-3 ? p.toExponential(2) : p.toFixed(4); }
    statsDiv.appendChild(el("div", {
      class: "stat-line",
      text: "Model ↔ equity: rho = " + probe.model.rho.toFixed(4) + "  (p = " + fmtP(probe.model.p) + ", n = " + probe.model.n + ")"
    }));
    if (probe.corpus) {
      statsDiv.appendChild(el("div", {
        class: "stat-line",
        text: "Corpus ↔ equity: rho = " + probe.corpus.rho.toFixed(4) + "  (p = " + fmtP(probe.corpus.p) + ", n = " + probe.corpus.n + ")"
      }));
    }

    // gap bars
    var bars = document.getElementById("gap-bars");
    var series = [
      { label: "Model", value: probe.model.gap.mean, color: "var(--series-1)" }
    ];
    if (probe.corpus) series.push({ label: "Corpus (2009 bots)", value: probe.corpus.gap.mean, color: "var(--series-2)" });
    series.push({ label: "Actual equity", value: probe.equity_gap.mean, color: "var(--series-3)" });
    var maxAbs = Math.max.apply(null, series.map(function (s) { return Math.abs(s.value); }).concat([0.01]));
    series.forEach(function (s) {
      var col = el("div", { class: "gap-bar-col" });
      var track = el("div", { class: "gap-bar-track" });
      var fill = el("div", { class: "gap-bar-fill" });
      var h = Math.max(2, Math.abs(s.value) / maxAbs * 58);
      fill.style.height = h + "px";
      fill.style.background = s.color;
      track.appendChild(fill);
      col.appendChild(track);
      col.appendChild(el("div", { text: s.label }));
      col.appendChild(el("div", { text: (s.value >= 0 ? "+" : "") + s.value.toFixed(4) }));
      bars.appendChild(col);
    });

    var capParts = [
      "The model gives a mean gap of " + (probe.model.gap.mean >= 0 ? "+" : "") + probe.model.gap.mean.toFixed(4) +
      " between a suited and an offsuit hand of the same ranks (max " + probe.model.gap.max.toFixed(4) + " over 78 pairs)"
    ];
    if (probe.corpus) {
      capParts.push("the corpus, for its part, plays its suited hands " + probe.corpus.gap.mean.toFixed(4) + " more aggressively on average");
    }
    capParts.push("actual equity separates the two by " + probe.equity_gap.mean.toFixed(4));
    document.getElementById("scatter-caption").textContent =
      capParts.join("; ") + ". The model's two clouds (suited/offsuit) overlap almost exactly: this is the limit measured in chapter 7.";

    window.addEventListener("resize", function () {
      drawScatter(document.getElementById("scatter-model"), "p_model");
      if (probe.corpus_available) drawScatter(document.getElementById("scatter-corpus"), "p_corpus");
    });
  })();
})();
</script>
</body>
</html>
"""

_HTML_TEMPLATE = _HTML_TEMPLATE.replace("%%TOPK%%", str(NEXT_TOKEN_TOPK))


__all__ = [
    "build_atlas_data",
    "build_token_flow",
    "build_attention_data",
    "build_embedding_projection",
    "build_next_token_distributions",
    "build_probe_scatter",
    "render_html",
    "run",
    "add_atlas_arguments",
    "GENERATED_HEADER",
    "DEFAULT_OUT",
]
