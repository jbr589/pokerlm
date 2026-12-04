"""The model — a decoder transformer written to be **read**, and above all
**inspected**.

Architecture (a classic nanoGPT):

    tokens ──► embedding (token + position)
           ──► [ transformer block ] × n_layers
           ──► final LayerNorm
           ──► projection to the vocabulary (weights shared with the embedding)

and in each block, in *pre-norm*:

    x ──► LayerNorm ──► causal attention ──► (+ x) ──► LayerNorm ──► MLP ──► (+ x)

What changes here is the **instrumentation**. A production model only
returns logits; this one can, on demand, open the hood:

    logits, loss                = model(tokens)                        # fast
    logits, loss, internals     = model(tokens, return_internals=True)  # observable

`internals` contains the embedding output, the output of **each** block, and
the **attention weights** of each layer, of shape `(B, H, T, T)` — a
"who looks at whom" table, per head.

**The cost of the instrumentation is zero when it is not requested.** This is not
a courtesy of the comments, it is structural: without the flag, the
attention path goes through `F.scaled_dot_product_attention`, a fused
routine that **never** materialises the `(B, H, T, T)` matrix in memory
(on a context of 256 tokens and 6 heads, this matrix alone weighs
more than the activations it helps to produce). With the flag, the attention is
recomputed "by hand", in three readable lines, so that it can be
kept. `tests/test_model.py` checks that the two paths give the **same**
result to within 1e-5: the instrumentation observes the model, it does not
change it.

Three pedagogical switches complete the configuration —
`use_residual`, `use_layernorm`, `use_mlp` — which make it possible to **remove** a
piece of the architecture and measure what breaks (see `pokerlm/ablation.py`
and `docs/4-the-block.md`). They are `True` by default: the nominal model is
the complete architecture.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lang.vocab import CARDS, ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE

# ── Configuration ───────────────────────────────────────────────────────────


@dataclass
class ModelConfig:
    """Model hyperparameters.

    `vocab_size` is taken from `pokerlm.lang.vocab` — never hard-coded:
    the vocabulary size is a property of the language, the model
    adapts to it.
    """

    vocab_size: int = VOCAB_SIZE   # 152 tokens (pokerlm/lang/vocab.py)
    context_len: int = 256         # max length of a sequence, in tokens
    dim: int = 192                 # dimension of a token vector (d_model)
    n_layers: int = 6              # number of transformer blocks
    n_heads: int = 6               # number of attention heads per block
    dropout: float = 0.1           # dropout (regularisation), inactive in eval
    bias: bool = False             # bias in the linear layers

    # Ablation switches — see `pokerlm/ablation.py`.
    use_residual: bool = True      # residual connections (x + f(x))
    use_layernorm: bool = True     # normalisation before each sub-layer
    use_mlp: bool = True           # the MLP of each block

    # Optional auxiliary head (anti-flush-blindness study,
    # `data/anti-flush-blindness/DECISION-conversion.md` § 7.4). `0` (default):
    # no head created, **no additional parameter** — the default
    # model (`ModelConfig()`) keeps exactly 2,737,536 parameters, and a
    # checkpoint saved without this field (its serialised config does not carry it)
    # loads through this default, with no missing or unexpected key in
    # `load_state_dict`.
    aux_classes: int = 0

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads}): "
                "each head works on dim // n_heads components."
            )

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


@dataclass
class Internals:
    """What the model did, and not only what it answered.

    - `embeddings`: `(B, T, dim)` — the output of the embedding layer
      (token + position), that is, the input of the first block;
    - `block_outputs`: `n_layers` tensors `(B, T, dim)` — the output of
      each block, in order;
    - `attention`: `n_layers` tensors `(B, H, T, T)` — the attention weights
      **before dropout**, row `t` = "what does the token at position `t`
      pay attention to". Each row sums to 1.
    """

    embeddings: torch.Tensor
    block_outputs: List[torch.Tensor] = field(default_factory=list)
    attention: List[torch.Tensor] = field(default_factory=list)


# ── Causal multi-head attention ─────────────────────────────────────────────


class CausalSelfAttention(nn.Module):
    """Causal self-attention: the token at position `t` only sees positions
    `0..t`.

    The computation, in one sentence: each token emits a **query** (Q, "what
    I am looking for"), a **key** (K, "what I offer") and a **value**
    (V, "what I pass on if I am chosen"). The score between two tokens
    is the dot product of the query of one and the key of the other; a
    softmax turns it into a probability distribution; the output is the mean
    of the values weighted by this distribution.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.dropout_p = config.dropout

        # A single projection produces Q, K and V: three concatenated matrices.
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=config.bias)
        self.proj = nn.Linear(config.dim, config.dim, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: `True` = forbidden position (strictly above
        # the diagonal). Non-persistent buffer — it is a geometric
        # constant, it has no business in a checkpoint.
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(config.context_len, config.context_len, dtype=torch.bool),
                diagonal=1,
            ).view(1, 1, config.context_len, config.context_len),
            persistent=False,
        )

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) → (B, H, T, head_dim): each head works in parallel
        # on its own slice of the dimension.
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        weights: Optional[torch.Tensor] = None

        if return_weights:
            # Observable path — attention written as it is explained.
            scores = (q @ k.transpose(-2, -1)) * self.scale     # (B, H, T, T)
            scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], float("-inf"))
            weights = F.softmax(scores, dim=-1)                 # each row sums to 1
            y = self.attn_dropout(weights) @ v                  # (B, H, T, head_dim)
        else:
            # Fast path — mathematically identical (checked by
            # `tests/test_model.py::test_manual_attention_matches_sdpa`),
            # but the (B, H, T, T) matrix is never allocated.
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )

        # Glue the heads back together: (B, H, T, head_dim) → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y, weights


# ── MLP ─────────────────────────────────────────────────────────────────────


class MLP(nn.Module):
    """Two linear layers with a GELU in the middle, at 4× the dimension.

    Attention mixes information **between** tokens; the MLP works
    on **each** token in isolation. This is where the model keeps most
    of its parameters (2 × 4 × dim² per block, against 4 × dim² for attention).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden_dim = 4 * config.dim
        self.fc1 = nn.Linear(config.dim, hidden_dim, bias=config.bias)
        self.fc2 = nn.Linear(hidden_dim, config.dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


# ── Bloc transformer ────────────────────────────────────────────────────────


class TransformerBlock(nn.Module):
    """Attention then MLP, each preceded by a LayerNorm and followed by a
    residual addition (*pre-norm*).

    The three switches of `ModelConfig` act here: without residual,
    `x = f(x)` replaces `x = x + f(x)`; without LayerNorm, `nn.Identity` replaces
    the normalisation; without MLP, the block is reduced to its attention.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.use_residual = config.use_residual

        self.ln1 = nn.LayerNorm(config.dim) if config.use_layernorm else nn.Identity()
        self.attn = CausalSelfAttention(config)

        if config.use_mlp:
            self.ln2 = nn.LayerNorm(config.dim) if config.use_layernorm else nn.Identity()
            self.mlp = MLP(config)
        else:
            self.ln2 = None
            self.mlp = None

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, weights = self.attn(self.ln1(x), return_weights=return_weights)
        x = x + attn_out if self.use_residual else attn_out

        if self.mlp is not None:
            mlp_out = self.mlp(self.ln2(x))
            x = x + mlp_out if self.use_residual else mlp_out

        return x, weights


# ── The model ───────────────────────────────────────────────────────────────


class PokerGPT(nn.Module):
    """Decoder transformer: from the tokens `0..t`, predicts the token `t+1`."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.position_embedding = nn.Embedding(config.context_len, config.dim)
        self.drop = nn.Dropout(config.dropout)

        # `nn.ModuleList` and not `nn.Sequential`: the blocks return a
        # pair (output, attention weights), so we call them one by one.
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))

        self.ln_final = nn.LayerNorm(config.dim) if config.use_layernorm else nn.Identity()
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=config.bias)

        # Auxiliary head (see above): an optional, separate linear module,
        # never consulted by `next_token_probs` nor by the probe
        # (`pokerlm/postflop.py`) — it only comes into play if `forward()`
        # explicitly receives `aux_targets`. `None` by default: the `.apply()`
        # below then does not see it, no additional init.
        self.aux_head = (
            nn.Linear(config.dim, config.aux_classes, bias=config.bias)
            if config.aux_classes > 0
            else None
        )

        self.apply(self._init_weights)
        # Reduced init on the projections that write into the residual stream:
        # `n_layers` contributions add up there, so we divide their standard deviation
        # by sqrt(2 * n_layers) so that the sum stays at a constant scale
        # (GPT-2, taken up by nanoGPT).
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

        # Unweighted auxiliary loss of the last `forward()` with
        # `aux_targets` — see the docstring of `forward()`. `None` as long as
        # no such call has taken place.
        self.last_aux_loss: Optional[torch.Tensor] = None

        # Weight tying: the embedding matrix **is** the output matrix.
        # A single `vocab_size × dim` table is used to read the tokens at
        # input and to score them at output — 29,184 parameters saved, and
        # above all a single geometry of the token space to learn.
        self.lm_head.weight = self.token_embedding.weight

    # -- initialisation ------------------------------------------------------

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # -- forward pass --------------------------------------------------------

    def forward(
        self,
        tokens: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        aux_targets: Optional[torch.Tensor] = None,
        aux_weight: float = 0.0,
        return_internals: bool = False,
    ):
        """
        Args:
            tokens: `(B, T)` — indices de tokens.
            targets: `(B, T)` — expected tokens (shifted by 1 by the caller);
                `None` at inference.
            aux_targets: `(B, T)` optional — flush taxonomy class
                (`pokerlm.flushcorpus.auxsignal.AUX_CLASS_TO_ID`) at the
                end-of-street position, `-100` (`ignore_index`, the same
                convention as `IGNORE_INDEX` in `pokerlm/ablation.py`)
                everywhere else. Backward-compatible: `None` (default) changes
                nothing in the existing computation. Providing `aux_targets` on a
                model without a head (`aux_classes=0`) is an explicit error,
                never a signal silently lost.
            aux_weight: weight of the auxiliary loss in the total loss
                (`AUX_LOSS_WEIGHT = 1.0` fixed by `pokerlm/train.py`,
                never adjusted after the fact).
            return_internals: if true, additionally returns an `Internals`.

        Returns:
            `(logits, loss)` — or `(logits, loss, internals)` if requested.
            `loss` is `None` when `targets` is `None`; otherwise it is the
            LM loss alone when `aux_targets` is `None`, or
            `loss_lm + aux_weight * aux_loss` otherwise. The **unweighted**
            auxiliary loss (useful to log it separately, e.g. the
            `aux_loss` column of `metrics.csv`) is stashed in
            `self.last_aux_loss` (detached tensor, or `None` if `aux_targets`
            was not provided in this call) — an instance attribute rather
            than a conditional third return value, so that
            `(logits, loss) = model(...)` keeps working unchanged
            everywhere `aux_targets` is not used.
        """
        B, T = tokens.shape
        if T > self.config.context_len:
            raise ValueError(
                f"sequence of {T} tokens > model context ({self.config.context_len})"
            )

        pos = torch.arange(T, dtype=torch.long, device=tokens.device)
        x = self.drop(self.token_embedding(tokens) + self.position_embedding(pos))

        internals = Internals(embeddings=x) if return_internals else None

        for block in self.blocks:
            x, weights = block(x, return_weights=return_internals)
            if internals is not None:
                internals.block_outputs.append(x)
                internals.attention.append(weights)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )

        self.last_aux_loss = None
        if aux_targets is not None:
            if self.aux_head is None:
                raise ValueError(
                    "aux_targets provided but this model has no auxiliary head "
                    f"(config.aux_classes={self.config.aux_classes}) — no auxiliary "
                    "loss is computed silently."
                )
            aux_logits = self.aux_head(x)  # (B, T, aux_classes) — same x as lm_head.
            aux_loss = F.cross_entropy(
                aux_logits.reshape(-1, aux_logits.size(-1)),
                aux_targets.reshape(-1),
                ignore_index=-100,
            )
            self.last_aux_loss = aux_loss.detach()
            if loss is not None:
                loss = loss + aux_weight * aux_loss

        if return_internals:
            return logits, loss, internals
        return logits, loss

    # -- inspection ----------------------------------------------------------

    def num_params(self, non_embedding: bool = False) -> int:
        """Number of parameters. Tied weights (embedding / output head)
        are counted **only once** — `parameters()` deduplicates shared
        tensors."""
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.position_embedding.weight.numel()
            total -= self.token_embedding.weight.numel()
        return total

    @torch.no_grad()
    def aux_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Logits `(B, T, aux_classes)` of the auxiliary head, for
        **pure inference** (`python -m pokerlm aux-eval`) — a path
        **separate** from `forward()`, which recomputes the trunk (embedding, blocks,
        `ln_final`) without ever touching `targets`/`aux_targets`/the loss.

        It is deliberately a distinct method rather than a call to
        `forward(tokens, aux_targets=<dummy>)`: passing an `aux_targets`
        entirely at `-100` would make `F.cross_entropy` compute on a batch
        without any valid position, which returns `nan` (measured) — and above all
        `forward()` must *never* consult `aux_head` outside of a
        call that provides a real `aux_targets`: this is what guarantees that
        `next_token_probs` and all the existing probes (`postflop.py`,
        `sample.py`) remain, byte for byte, what they were before this
        field existed."""
        if self.aux_head is None:
            raise ValueError(
                f"aux_classes={self.config.aux_classes}: this model has no auxiliary "
                "head, aux_logits() cannot return anything."
            )
        B, T = tokens.shape
        pos = torch.arange(T, dtype=torch.long, device=tokens.device)
        x = self.drop(self.token_embedding(tokens) + self.position_embedding(pos))
        for block in self.blocks:
            x, _ = block(x, return_weights=False)
        x = self.ln_final(x)
        return self.aux_head(x)

    @torch.no_grad()
    def nearest_neighbors(self, token: str, k: int = 8) -> List[Tuple[str, float]]:
        """The `k` nearest neighbours of a token in its embedding
        space, in the sense of **cosine similarity** (the angle between the
        two vectors, insensitive to their norm). The token itself is excluded.

        Two tables coexist in the model and `--neighbors` can query
        both: `Ad` searches the table of **tokens**, `pos:12` the one of
        **positions** ("does position 12 resemble
        position 11?").
        """
        if token.startswith("pos:"):
            try:
                index = int(token[4:])
            except ValueError:
                raise KeyError(f"unreadable position: {token!r} (expected: pos:<integer>)")
            if not 0 <= index < self.config.context_len:
                raise KeyError(
                    f"position outside the context: {index} (0..{self.config.context_len - 1})"
                )
            table = self.position_embedding.weight.detach()
            label = lambda i: f"pos:{i}"  # noqa: E731
        else:
            if token not in TOKEN_TO_ID:
                raise KeyError(
                    f"token not in the vocabulary: {token!r} "
                    f"({VOCAB_SIZE} tokens, see pokerlm/lang/vocab.py)"
                )
            index = TOKEN_TO_ID[token]
            table = self.token_embedding.weight.detach()
            label = ID_TO_TOKEN.__getitem__

        normed = F.normalize(table, dim=-1)
        sims = normed @ normed[index]
        sims[index] = float("-inf")                         # do not cite itself
        top = torch.topk(sims, k=min(k, sims.numel() - 1))
        return [(label(int(i)), float(s)) for s, i in zip(top.values, top.indices)]

    @torch.no_grad()
    def attention_map(self, tokens: torch.Tensor, layer: int, head: int) -> torch.Tensor:
        """`(T, T)` attention map of one layer and one head, for a single
        sequence `(1, T)`."""
        n_layers, n_heads = self.config.n_layers, self.config.n_heads
        if not 0 <= layer < n_layers:
            raise ValueError(f"layer {layer} out of bounds (0..{n_layers - 1})")
        if not 0 <= head < n_heads:
            raise ValueError(f"head {head} out of bounds (0..{n_heads - 1})")
        _, _, internals = self(tokens, return_internals=True)
        return internals.attention[layer][0, head]


# ── Structure of the embedding space ────────────────────────────────────────


@torch.no_grad()
def embedding_structure(model: PokerGPT) -> List[Tuple[str, float, int]]:
    """Measures whether the embedding space has *organised* itself, instead of judging it
    on a handful of neighbours.

    Four families of pairs, and for each the mean cosine similarity:
    cards of the same rank (`Ad`/`As`), cards of the same suit (`Ad`/`Kd`), any two
    cards, and a card against a token that is not one. At
    initialisation, in dimension 192, two randomly drawn vectors are
    almost orthogonal: the four means should be close to 0 and
    above all **indistinguishable from one another**. Any gap that appears afterwards
    is learned structure.
    """
    emb = F.normalize(model.token_embedding.weight.detach(), dim=-1)
    card_ids = [TOKEN_TO_ID[c] for c in CARDS]
    card_set = set(card_ids)
    other_ids = [i for i in range(model.config.vocab_size) if i not in card_set]

    same_rank, same_suit, any_pair = [], [], []
    for a in range(len(CARDS)):
        for b in range(a + 1, len(CARDS)):
            sim = float(emb[card_ids[a]] @ emb[card_ids[b]])
            any_pair.append(sim)
            if CARDS[a][0] == CARDS[b][0]:
                same_rank.append(sim)
            if CARDS[a][1] == CARDS[b][1]:
                same_suit.append(sim)

    cross = (emb[card_ids] @ emb[other_ids].T).flatten().tolist()

    def mean(values: List[float]) -> float:
        return sum(values) / len(values)

    return [
        ("cards of the same rank (Ad/As)", mean(same_rank), len(same_rank)),
        ("cards of the same suit (Ad/Kd)", mean(same_suit), len(same_suit)),
        ("any two cards                 ", mean(any_pair), len(any_pair)),
        ("card / non-card token         ", mean(cross), len(cross)),
    ]


# ── Factory ────────────────────────────────────────────────────────────────


def build_model(seed: Optional[int] = None, **config_kwargs) -> PokerGPT:
    """Builds a `PokerGPT`. With `seed`, the random initialisation is
    **reproducible** — essential for the outputs pasted into
    `docs/` to be replayable byte for byte (`python -m pokerlm check-docs`)."""
    if seed is not None:
        torch.manual_seed(seed)
    return PokerGPT(ModelConfig(**config_kwargs))


def load_checkpoint_payload(path, device: str = "cpu") -> dict:
    """Reads a checkpoint with `torch.load(..., weights_only=True)`.

    All the checkpoints written by this repository (`pokerlm/ablation.py`,
    `pokerlm/train.py`, `pokerlm/export.py`) only contain dicts,
    numbers and tensors — including the optimiser state of a complete
    training checkpoint. Restricted loading is therefore enough, and there is
    **no fallback** to a `weights_only=False`: a file that would require
    deserialising arbitrary code (pickle) is rejected with an explicit
    error rather than loaded.
    """
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            f"{path}: checkpoint cannot be loaded with `weights_only=True` (it contains "
            "something other than tensors and dicts); rejected rather than "
            f"deserialised without restriction ({exc})"
        ) from exc


def load_model(path, device: str = "cpu") -> PokerGPT:
    """Reloads a model from a checkpoint `{"config": ..., "model": ...}`
    written by `pokerlm/ablation.py` (and by
    `pokerlm/train.py`), via `load_checkpoint_payload` (`weights_only=True`)."""
    payload = load_checkpoint_payload(path, device)
    config = payload["config"]
    if isinstance(config, dict):
        config = ModelConfig(**config)
    model = PokerGPT(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model


__all__ = [
    "ModelConfig",
    "Internals",
    "CausalSelfAttention",
    "MLP",
    "TransformerBlock",
    "PokerGPT",
    "build_model",
    "load_model",
    "load_checkpoint_payload",
    "embedding_structure",
]
