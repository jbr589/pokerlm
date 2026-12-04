"""Model tests — what chapters 2, 3 and 4 claim.

Four properties are checked here, in this order:

(a) the "by hand" attention path (the one that makes the weights
    observable) is **numerically equivalent** to the fast path
    `F.scaled_dot_product_attention(..., is_causal=True)` — instrumenting the
    model does not change it;
(b) the attention weights have shape `(B, H, T, T)` and each row sums
    to 1: it is a probability distribution, not an arbitrary score;
(c) the causal mask is effective — changing the token at position `t` does not
    change any output at a position `< t`;
(d) the number of parameters is the one the configuration predicts.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from pokerlm.__main__ import main as cli_main
from pokerlm.lang.vocab import VOCAB_SIZE
from pokerlm.model import CausalSelfAttention, ModelConfig, PokerGPT, build_model

# Reduced configuration for the tests: same code, smaller tensors.
SMALL = dict(context_len=32, dim=48, n_layers=2, n_heads=4)

EXAMPLE_HAND = (
    "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 2.5 x c "
    "[FLOP] Ah 7c 2d x b 0.5 p c [SHOWDOWN] [WIN]"
)


def small_model(seed: int = 0) -> PokerGPT:
    return build_model(seed=seed, **SMALL).eval()


# ── (a) manual attention ≡ scaled_dot_product_attention ───────────────────────


def test_manual_attention_matches_sdpa():
    """The hand-written softmax gives the same result as PyTorch's fused
    routine. Without this equality, the attention map displayed by
    `pokerlm inspect` would describe a different model from the one being
    trained.
    """
    torch.manual_seed(0)
    config = ModelConfig(**SMALL)
    attn = CausalSelfAttention(config).eval()

    x = torch.randn(2, 17, config.dim)
    B, T, C = x.shape

    # Reference: SDPA applied to exactly the same Q, K, V.
    with torch.no_grad():
        q, k, v = attn.qkv(x).split(C, dim=-1)
        q = q.view(B, T, config.n_heads, config.head_dim).transpose(1, 2)
        k = k.view(B, T, config.n_heads, config.head_dim).transpose(1, 2)
        v = v.view(B, T, config.n_heads, config.head_dim).transpose(1, 2)
        reference = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)

        # Observable path: explicit weights, then the product with V.
        _, weights = attn(x, return_weights=True)
        manual = weights @ v

    assert torch.allclose(manual, reference, atol=1e-5)

    # And end to end: the layer output is the same on both sides.
    with torch.no_grad():
        y_fast, fast_weights = attn(x, return_weights=False)
        y_observable, _ = attn(x, return_weights=True)
    assert fast_weights is None, "the fast path must not materialise anything"
    assert torch.allclose(y_fast, y_observable, atol=1e-5)


def test_fast_path_uses_sdpa_and_allocates_nothing():
    """Structural proof of "no extra allocation when the flag is false":
    without `return_internals`, every layer goes through the fused routine
    (no (B, H, T, T) matrix); with it, no layer does."""
    model = small_model()
    tokens = torch.randint(0, VOCAB_SIZE, (2, 9))

    calls = {"n": 0}
    real_sdpa = F.scaled_dot_product_attention

    def counter(*args, **kwargs):
        calls["n"] += 1
        return real_sdpa(*args, **kwargs)

    F.scaled_dot_product_attention = counter
    try:
        output = model(tokens)
        assert len(output) == 2, "without instrumentation, forward returns (logits, loss)"
        assert calls["n"] == model.config.n_layers

        calls["n"] = 0
        logits, loss, internals = model(tokens, return_internals=True)
        assert calls["n"] == 0, "the observable path must not call SDPA"
    finally:
        F.scaled_dot_product_attention = real_sdpa

    assert loss is None
    assert internals.embeddings.shape == (2, 9, model.config.dim)
    assert len(internals.block_outputs) == model.config.n_layers
    assert logits.shape == (2, 9, VOCAB_SIZE)


# ── (b) weight shape and rows summing to 1 ──────────────────────────────────


def test_attention_weights_shape_and_sum_to_one():
    model = small_model()
    B, T = 3, 11
    tokens = torch.randint(0, VOCAB_SIZE, (B, T))

    with torch.no_grad():
        _, _, internals = model(tokens, return_internals=True)

    assert len(internals.attention) == model.config.n_layers
    for weights in internals.attention:
        assert weights.shape == (B, model.config.n_heads, T, T)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
        # Corollary of the mask: the "future" half is exactly zero.
        assert torch.all(weights.triu(diagonal=1) == 0)


# ── (c) the causal mask is effective ────────────────────────────────────────


def test_causal_mask_is_effective():
    """We change the token at position 7 and check that nothing moved
    before it — this is what keeps training honest: the prediction of token
    `t+1` cannot rely on what comes after `t`."""
    model = small_model()
    T, position = 12, 7
    tokens = torch.randint(0, VOCAB_SIZE, (1, T))

    modified = tokens.clone()
    modified[0, position] = (int(tokens[0, position]) + 5) % VOCAB_SIZE
    assert modified[0, position] != tokens[0, position]

    with torch.no_grad():
        before, _ = model(tokens)
        after, _ = model(modified)

    assert torch.allclose(before[:, :position], after[:, :position], atol=1e-5)
    # The counter-test: from the modified position onwards, the output does
    # change. Without it, a model that purely ignored its input would pass.
    assert not torch.allclose(before[:, position:], after[:, position:], atol=1e-5)


# ── (d) number of parameters ────────────────────────────────────────────────


def expected_parameters(c: ModelConfig) -> int:
    """The count, piece by piece, as described in the chapters."""
    per_block = (
        2 * c.dim                 # LayerNorm 1 (gain + bias)
        + 3 * c.dim * c.dim       # Q, K, V projection
        + c.dim * c.dim           # attention output projection
        + 2 * c.dim               # LayerNorm 2
        + 4 * c.dim * c.dim       # MLP, 4× up-projection
        + 4 * c.dim * c.dim       # MLP, down-projection
    )
    return (
        c.vocab_size * c.dim      # token embedding — shared with the output head
        + c.context_len * c.dim   # position embedding
        + c.n_layers * per_block
        + 2 * c.dim               # final LayerNorm
    )


def test_parameter_count():
    model = build_model(seed=0)  # the project's default configuration
    config = model.config

    assert config.vocab_size == VOCAB_SIZE
    assert (config.n_layers, config.n_heads, config.dim) == (6, 6, 192)
    assert model.num_params() == expected_parameters(config)
    assert model.num_params() == 2_737_536

    # Weight tying is why the embedding table is counted only once:
    # it is the same tensor on both sides of the network.
    assert model.lm_head.weight is model.token_embedding.weight

    small = small_model()
    assert small.num_params() == expected_parameters(small.config)


def test_ablations_remove_exactly_one_piece():
    without_mlp = build_model(seed=0, use_mlp=False, **SMALL)
    without_ln = build_model(seed=0, use_layernorm=False, **SMALL)
    full = small_model()

    assert without_mlp.num_params() < full.num_params()
    assert without_ln.num_params() == full.num_params() - 2 * (
        2 * full.config.n_layers + 1
    ) * full.config.dim
    # Without residuals, the geometry does not change — only the wiring does.
    assert build_model(seed=0, use_residual=False, **SMALL).num_params() == full.num_params()


# ── Embedding space and the `inspect` subcommand ────────────────────────────


def test_embedding_neighbours():
    model = small_model()
    neighbours = model.nearest_neighbors("Ad", k=5)

    assert len(neighbours) == 5
    assert all(token != "Ad" for token, _ in neighbours), "a token is not its own neighbour"
    similarities = [sim for _, sim in neighbours]
    assert similarities == sorted(similarities, reverse=True)
    assert all(-1.0 - 1e-6 <= s <= 1.0 + 1e-6 for s in similarities)

    with pytest.raises(KeyError):
        model.nearest_neighbors("Az")


def test_inspect_produces_map_and_neighbours(capsys):
    code = cli_main(
        ["inspect", EXAMPLE_HAND, "--layer", "1", "--head", "2", "--neighbors", "Ad", "--seed", "0"]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "Attention map — layer 1, head 2" in output
    assert "Neighbours of 'Ad' in the embedding space" in output
    # The map is triangular: the row of the token at index i has i+1 cells.
    lines = [l for l in output.splitlines() if l.startswith(" 0 [NLH]")]
    assert lines and lines[0].rstrip().endswith("@")


def test_initial_loss_close_to_uniform():
    """At the start, the model knows nothing: its loss should be about
    ln(vocab_size) — the mean surprise of a uniform draw over 152 tokens.
    This is the reference point cited in chapter 4."""
    model = small_model()
    tokens = torch.randint(0, VOCAB_SIZE, (8, 16))
    with torch.no_grad():
        _, loss = model(tokens[:, :-1], targets=tokens[:, 1:])
    assert abs(float(loss) - math.log(VOCAB_SIZE)) < 0.25
