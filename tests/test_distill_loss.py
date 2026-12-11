"""Judge K1 (part 1) of the solver-distillation experiment (tranche 2): the three terms of the loss.

Written BEFORE the implementation: RED until `pokerlm.distill.loss` exists (each test imports it inside its
body). Rule of the pre-registration (`[loss]`):

    L = mean over items KL(P || Q) + gamma x mean over replay NLL + beta x mean over replay postflop positions
        KL(pi_ref || pi_theta),                         gamma = 1

* the item term is the KL of the solver target `P` to `Q`, the softmax of the model at the last prompt
  position MASKED to the legal tokens and renormalised, T = 1 (direction `KL(P || Q)`, never `KL(Q || P)`);
* the replay NLL is the next-token cross-entropy over EVERY token of the replayed hands (hands of at most
  256 tokens, no cut to 64), averaged over tokens;
* the anchor is `KL(pi_ref || pi_theta)` with the FULL softmax (no legal mask) at T = 1, averaged over the
  POSTFLOP positions only (input positions from the token `[FLOP]` included onward); a hand with no `[FLOP]`
  contributes nothing; `pi_ref` is a frozen copy that receives no gradient.

Interfaces chosen by this judge (the contract of phase 2, `loss` module; torch only, no disk):

* `item_kl(logits_last, legal, target) -> Tensor (B,)`: `logits_last` `(B, V)` floats, `legal` `(B, V)` bool,
  `target` `(B, V)` floats summing to 1 over the legal tokens and 0 elsewhere;
* `replay_terms(student, ref, seqs) -> dict` with `nll` (scalar tensor, token mean), `anchor` (scalar tensor,
  position mean; `0.0` when no postflop position exists), `n_tokens`, `n_anchor` (ints). `seqs` is a list of
  token-id lists (complete hands); right padding is internal. The caller sets the modes of the models; `ref`
  is called without gradient;
* `combine(item_term, replay_nll, anchor, *, gamma=1.0, beta) -> Tensor`: the formula above.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional


def _loss():
    from pokerlm.distill import loss

    return loss


def _flop() -> int:
    from pokerlm.lang.vocab import TOKEN_TO_ID

    return TOKEN_TO_ID["[FLOP]"]


def _models(seed: int = 0, dropout: float = 0.0):
    """`(reference, student)`: tiny models; the student is the reference with every fc2 perturbed."""
    from pokerlm.model import build_model

    ref = build_model(seed=seed, dim=16, n_layers=3, n_heads=2, context_len=128, dropout=dropout)
    with torch.no_grad():
        ref.token_embedding.weight.mul_(40.0)  # tied head: logits of a useful size, so the KL is not ~ symmetric
    student = copy.deepcopy(ref)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for block in student.blocks:
            block.mlp.fc2.weight.add_(3.0 * torch.randn(block.mlp.fc2.weight.shape, generator=gen))
    return ref.eval(), student.eval()


def _hand(n: int, flop_at, seed: int):
    toks = [int(t) for t in np.random.default_rng(seed).integers(30, 100, size=n)]
    if flop_at is not None:
        toks[flop_at] = _flop()
    return toks


def _logp(model, tokens):
    x = torch.tensor([tokens[:-1]], dtype=torch.long)
    with torch.no_grad():
        return torch.log_softmax(model(x)[0].double(), dim=-1)[0]


# ---------------------------------------------------------------------------------------------- item term


def test_item_kl_on_hand_computed_values():
    """Mutation: `KL(Q || P)` (reversed), the legal mask dropped (the two huge illegal logits would take the
    mass), no renormalisation, a log base other than e. By hand: logits (ln 3, 0) over two legal tokens give
    Q = (0.75, 0.25); P = (0.5, 0.5): KL(P||Q) = 0.5 ln(0.5/0.75) + 0.5 ln(0.5/0.25) = 0.143841 (the reverse
    direction is 0.130812); P = (1, 0): ln 2 for equal logits; identical P and Q: 0."""
    big = 50.0
    logits = torch.tensor([[math.log(3.0), 0.0, big, big],
                           [0.0, 0.0, big, big],
                           [0.0, 0.0, big, big]], dtype=torch.float64)
    legal = torch.tensor([[True, True, False, False]] * 3)
    target = torch.tensor([[0.5, 0.5, 0.0, 0.0],
                           [1.0, 0.0, 0.0, 0.0],
                           [0.5, 0.5, 0.0, 0.0]], dtype=torch.float64)
    got = _loss().item_kl(logits, legal, target)
    assert tuple(got.shape) == (3,)
    assert got.tolist() == pytest.approx([0.143841, math.log(2.0), 0.0], abs=1e-6)


def test_item_kl_gives_no_gradient_to_an_illegal_logit_and_one_to_a_legal_logit():
    """Mutation: the mask applied after the softmax instead of before (the gradient would leak to illegal
    positions), or a detached loss."""
    logits = torch.tensor([[0.3, -0.2, 4.0, 4.0]], dtype=torch.float32, requires_grad=True)
    legal = torch.tensor([[True, True, False, False]])
    target = torch.tensor([[0.9, 0.1, 0.0, 0.0]])
    _loss().item_kl(logits, legal, target).sum().backward()
    assert logits.grad[0, 2].item() == 0.0 and logits.grad[0, 3].item() == 0.0
    assert abs(logits.grad[0, 0].item()) > 1e-4


# ---------------------------------------------------------------------------------------------- replay terms


def test_the_replay_nll_is_the_token_mean_over_every_token_of_the_full_hands():
    """Mutation: a cut of the hands at 64 tokens (the 100-token hand would lose 35 targets), a mean of per-hand
    means instead of per token (the two differ: 99 and 19 targets), the padding counted as targets, the
    student's own NLL replaced by the reference's. Oracle: plain torch cross-entropy on each hand, summed and
    divided by the 118 targets (99 + 19)."""
    ref, student = _models()
    hands = [_hand(100, 70, 1), _hand(20, None, 2)]
    out = _loss().replay_terms(student, ref, hands)
    total = 0.0
    for h in hands:
        logp = _logp(student, h)
        total += float(-logp[torch.arange(len(h) - 1), torch.tensor(h[1:])].sum())
    assert out["n_tokens"] == 118
    assert float(out["nll"]) == pytest.approx(total / 118, rel=1e-4)
    per_hand = [float(-(_logp(student, h)[torch.arange(len(h) - 1), torch.tensor(h[1:])]).mean()) for h in hands]
    assert abs(float(out["nll"]) - float(np.mean(per_hand))) > 1e-3  # the mean of means is a different number


def test_the_replay_nll_is_the_nll_of_the_model_given_not_of_the_reference():
    """Mutation: the replay term computed on `ref` (it would be identical for every student and carry no
    gradient). Student and reference differ, so do their NLL."""
    ref, student = _models()
    hands = [_hand(60, 30, 5)]
    out_student = _loss().replay_terms(student, ref, hands)
    out_ref = _loss().replay_terms(ref, ref, hands)
    assert abs(float(out_student["nll"]) - float(out_ref["nll"])) > 1e-4


def test_the_anchor_is_the_mean_kl_ref_to_student_over_the_postflop_positions_only():
    """Mutation: all positions (the 70 preflop ones dilute it), the direction `KL(student || ref)`, a mean over
    hands instead of over positions, positions after the flop only, the legal mask or a temperature. Oracle:
    plain torch, full softmax, on positions 70..98 of the 100-token hand (29 positions); the second hand has
    no `[FLOP]` and contributes nothing."""
    ref, student = _models()
    hands = [_hand(100, 70, 1), _hand(20, None, 2)]
    out = _loss().replay_terms(student, ref, hands)
    lp_ref, lp_st = _logp(ref, hands[0]), _logp(student, hands[0])
    kl = (lp_ref.exp() * (lp_ref - lp_st)).sum(-1)
    assert out["n_anchor"] == 29
    assert float(out["anchor"]) == pytest.approx(float(kl[70:99].mean()), rel=1e-4)
    reverse = (lp_st.exp() * (lp_st - lp_ref)).sum(-1)
    assert abs(float(out["anchor"]) - float(reverse[70:99].mean())) > 0.02 * float(out["anchor"])
    assert abs(float(out["anchor"]) - float(kl.mean())) > 0.005 * float(out["anchor"])


def test_the_anchor_is_zero_at_theta_equal_reference_and_positive_otherwise():
    """Mutation: an anchor that does not vanish at theta = reference (a constant offset, a sum instead of a KL),
    or that stays 0 for a different student."""
    ref, student = _models()
    hands = [_hand(100, 70, 1), _hand(60, 40, 3)]
    same = _loss().replay_terms(copy.deepcopy(ref), ref, hands)
    assert abs(float(same["anchor"])) < 1e-9
    assert float(_loss().replay_terms(student, ref, hands)["anchor"]) > 1e-4


def test_a_batch_with_no_postflop_position_has_a_finite_zero_anchor():
    """Mutation: a division of 0 by 0 (NaN would poison the step), or the preflop positions used as a fallback."""
    ref, student = _models()
    out = _loss().replay_terms(student, ref, [_hand(50, None, 4), _hand(30, None, 6)])
    assert out["n_anchor"] == 0
    assert float(out["anchor"]) == 0.0 and math.isfinite(float(out["anchor"]))
    assert float(out["nll"]) > 0.0


def test_the_reference_receives_no_gradient_and_only_the_trainable_tensor_of_the_student_does():
    """Mutation: `pi_ref` called with gradient (its parameters would collect one), the anchor computed on a
    detached student, a tensor outside the trained one receiving a gradient."""
    ref, student = _models()
    for p in student.parameters():
        p.requires_grad_(False)
    fc2 = student.blocks[1].mlp.fc2.weight
    fc2.requires_grad_(True)
    out = _loss().replay_terms(student, ref, [_hand(100, 70, 1), _hand(60, 40, 3)])
    (out["nll"] + out["anchor"]).backward()
    assert fc2.grad is not None and float(fc2.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in ref.parameters())
    assert all(p.grad is None for n, p in student.named_parameters() if n != "blocks.1.mlp.fc2.weight")


def test_the_anchor_alone_pulls_a_perturbed_student_back_towards_the_reference():
    """Mutation: a sign error in the gradient path (the anchor would push the student AWAY from the reference).
    One small gradient step on the anchor lowers it."""
    ref, student = _models()
    fc2 = student.blocks[1].mlp.fc2.weight
    for p in student.parameters():
        p.requires_grad_(False)
    fc2.requires_grad_(True)
    hands = [_hand(100, 70, 1)]
    before = _loss().replay_terms(student, ref, hands)
    before["anchor"].backward()
    with torch.no_grad():
        fc2 -= 1e-2 * fc2.grad
    after = _loss().replay_terms(student, ref, hands)
    assert float(after["anchor"]) < float(before["anchor"])


# ---------------------------------------------------------------------------------------------- combination


@pytest.mark.parametrize(
    "gamma, beta, expected",
    [(1.0, 0.5, 0.2 + 1.5 + 0.5 * 0.4), (1.0, 2.0, 0.2 + 1.5 + 2.0 * 0.4), (0.0, 0.5, 0.2 + 0.2), (0.0, 0.0, 0.2),
     (1.0, 0.0, 1.7)],
)
def test_combine_is_items_plus_gamma_replay_plus_beta_anchor(gamma, beta, expected):
    """Mutation: gamma or beta swapped, a missing term, `beta` applied to the replay term, a normalisation by
    gamma + beta. Terms 0.2 (items), 1.5 (replay NLL), 0.4 (anchor); the (0, 0) case is the control D0, which
    keeps only the item term."""
    got = _loss().combine(torch.tensor(0.2), torch.tensor(1.5), torch.tensor(0.4), gamma=gamma, beta=beta)
    assert float(got) == pytest.approx(expected, abs=1e-6)


def test_combine_defaults_to_gamma_one():
    """Mutation: a default `gamma` other than the pre-registered 1.0."""
    got = _loss().combine(torch.tensor(0.2), torch.tensor(1.5), torch.tensor(0.4), beta=0.5)
    assert float(got) == pytest.approx(1.9, abs=1e-6)
