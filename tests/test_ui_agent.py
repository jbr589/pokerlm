"""Tests for `pokerlm.ui.agent.ModelAgent` — the model-driven seat.

Five families:

  (1) `[BOS]` always present at the head of the encoded prefix (the
      project's pitfall no. 1);
  (2) the `_*p` buckets (outside the training domain) are never chosen,
      over 1,000 decisions;
  (3) no illegal action is ever chosen, over 1,000 decisions;
  (4) the token written into the CPN view is always the one for the amount
      actually applied after clamping — never the raw sampled token;
  (5) determinism: same seeds (engine + model) => same decisions.

A tiny, UNTRAINED model (`build_model(seed=..., context_len=64, dim=32,
n_layers=2, n_heads=2)`) is enough for all these tests: they cover the
WIRING (encoding, mask, delegation to the engine), not the quality of the
decisions — fast and independent of `runs/*.pt`."""

from __future__ import annotations

import random
from typing import List

import pytest

torch = pytest.importorskip("torch")

from pokerlm.lang.buckets import POT_BUCKETS
from pokerlm.lang.tokenizer import BOS_ID
from pokerlm.model import build_model
from pokerlm.table.engine import Engine
from pokerlm.table.sizing import amount_to_token
from pokerlm.ui.agent import ModelAgent, PrefixTooLongError

_POT_TOKENS = frozenset(
    f"{prefix}{label}" for prefix in ("b_", "r_") for _, label in POT_BUCKETS
)


def _tiny_model(seed: int = 0, **overrides):
    config_kwargs = dict(context_len=64, dim=32, n_layers=2, n_heads=2)
    config_kwargs.update(overrides)
    model = build_model(seed=seed, **config_kwargs)
    model.eval()
    return model


def _play_until_over(engine: Engine, agent: ModelAgent, rng: random.Random, *, model_seat: int):
    """Plays a hand to the end: `model_seat` is decided by `agent`, the other
    seat by a random policy over the legal actions. Returns the list of the
    model seat's `ModelDecision`s, in order."""
    decisions = []
    engine.start_new_hand()
    steps = 0
    while engine.to_act is not None:
        seat = engine.to_act
        if seat == model_seat:
            decisions.append(agent.decide(engine, seat))
        else:
            legal = engine.legal_actions(seat)
            engine.apply_action(rng.choice(legal))
        steps += 1
        assert steps < 500, "suspicious betting loop"
    return decisions


# ══════════════════════════════════════════════════════════════════════════
# (1) [BOS] always present — the project's pitfall no. 1
# ══════════════════════════════════════════════════════════════════════════


def test_bos_always_present_in_the_encoded_prefix(monkeypatch):
    """Spies on `encode_prefix_ids` as called BY `ModelAgent.decide()` — not
    the function itself in isolation (already covered elsewhere), but the
    real path taken by the model seat."""
    import pokerlm.ui.agent as agent_module

    seen_ids: List[List[int]] = []
    real_encode = agent_module.encode_prefix_ids

    def _spy(prefix: str):
        ids = real_encode(prefix)
        seen_ids.append(ids)
        return ids

    monkeypatch.setattr(agent_module, "encode_prefix_ids", _spy)

    model = _tiny_model(seed=0)
    agent = ModelAgent(model, device="cpu", seed=0, temperature=0.8)
    engine = Engine(seed=0)
    engine.start_new_hand()
    seat = engine.to_act
    agent.decide(engine, seat)

    assert seen_ids, "encode_prefix_ids was never called"
    for ids in seen_ids:
        assert ids[0] == BOS_ID, f"[BOS] missing at the head of the encoded prefix: {ids[:3]!r}"


def test_bos_assertion_raises_if_encode_prefix_ids_no_longer_prefixes_bos(monkeypatch):
    """Proof that the assertion bites: if `encode_prefix_ids` (as imported in
    `pokerlm.ui.agent`) ever stops prefixing `[BOS]`, `decide()` must raise
    rather than let a corrupted prompt through."""
    import pokerlm.ui.agent as agent_module

    monkeypatch.setattr(agent_module, "encode_prefix_ids", lambda prefix: [999, 1, 2, 3])

    model = _tiny_model(seed=0)
    agent = ModelAgent(model, device="cpu", seed=0, temperature=0.8)
    engine = Engine(seed=0)
    engine.start_new_hand()
    seat = engine.to_act
    with pytest.raises(AssertionError):
        agent.decide(engine, seat)


# ══════════════════════════════════════════════════════════════════════════
# (2) and (3): never an out-of-domain bucket, never an illegal action
# ══════════════════════════════════════════════════════════════════════════


def test_never_an_out_of_domain_bucket_nor_an_illegal_action_over_1000_decisions():
    model = _tiny_model(seed=1)
    agent = ModelAgent(model, device="cpu", seed=1, temperature=1.5)  # high temperature: wide sampling
    engine = Engine(seed=1)
    policy_rng = random.Random(1)

    total_decisions = 0
    hand_idx = 0
    while total_decisions < 1_000:
        hand_idx += 1
        model_seat = hand_idx % 2  # alternates the model seat, covers SB and BB
        decisions = _play_until_over(engine, agent, policy_rng, model_seat=model_seat)
        for decision in decisions:
            total_decisions += 1
            token = decision.applied.token
            assert token not in _POT_TOKENS, (
                f"out-of-domain bucket chosen by the model seat: {token!r}"
            )

    assert total_decisions >= 1_000


def test_never_an_illegal_action_over_1000_decisions():
    """Captures the legal actions JUST BEFORE each decision (before
    `apply_action` mutates the state) and checks that the token requested
    from the engine was one of them — over 1,000 decisions of the model
    seat."""
    model = _tiny_model(seed=2)
    agent = ModelAgent(model, device="cpu", seed=2, temperature=1.2)
    engine = Engine(seed=2)
    policy_rng = random.Random(2)

    total_decisions = 0
    hand_idx = 0
    while total_decisions < 1_000:
        hand_idx += 1
        model_seat = hand_idx % 2
        engine.start_new_hand()
        steps = 0
        while engine.to_act is not None:
            seat = engine.to_act
            if seat == model_seat:
                legal_before = set(engine.legal_actions(seat))
                decision = agent.decide(engine, seat)
                total_decisions += 1
                assert decision.applied.requested_token in legal_before, (
                    f"the model seat requested {decision.applied.requested_token!r}, "
                    f"absent from the legal actions {sorted(legal_before)!r}"
                )
            else:
                legal = engine.legal_actions(seat)
                engine.apply_action(policy_rng.choice(legal))
            steps += 1
            assert steps < 500, "suspicious betting loop"

    assert total_decisions >= 1_000


# ══════════════════════════════════════════════════════════════════════════
# (4) The recorded token is always the one for the applied amount
# ══════════════════════════════════════════════════════════════════════════


def test_written_token_is_always_the_applied_amount_after_clamp():
    """Takes up the invariant already proved on the engine side
    (`test_table_engine.py`) but end to end via the model seat:
    `applied.token` must always be `amount_to_token(applied.kind,
    applied.amount_bb, bb_stack=...)` for bet/raise decisions, whatever the
    sampled token."""
    model = _tiny_model(seed=3)
    agent = ModelAgent(model, device="cpu", seed=3, temperature=1.2)
    engine = Engine(seed=3)
    policy_rng = random.Random(3)

    checked_aggressive = 0
    hand_idx = 0
    while checked_aggressive < 200:
        hand_idx += 1
        model_seat = hand_idx % 2
        decisions = _play_until_over(engine, agent, policy_rng, model_seat=model_seat)
        for decision in decisions:
            applied = decision.applied
            if applied.kind in ("bet", "raise"):
                expected = amount_to_token(applied.kind, applied.amount_bb, bb_stack=applied.bb_stack)
                assert applied.token == expected, (
                    f"written token {applied.token!r} != amount_to_token(...) {expected!r}"
                )
                checked_aggressive += 1

    assert checked_aggressive >= 200


# ══════════════════════════════════════════════════════════════════════════
# (5) Determinism: same seeds => same decisions
# ══════════════════════════════════════════════════════════════════════════


def _run_fixed_script(model, *, engine_seed: int, model_seed: int, hands: int) -> List[str]:
    """Replays `hands` hands with the model seat always at seat 0, the other
    seat driven by a deterministic policy that is NOT dependent on
    `model_seed` (`random.Random(engine_seed)`, never `model_seed`) —
    otherwise a difference in behaviour would come from the policy, not from
    the model."""
    engine = Engine(seed=engine_seed)
    agent = ModelAgent(model, device="cpu", seed=model_seed, temperature=0.8)
    other_rng = random.Random(engine_seed)
    tokens: List[str] = []

    for _ in range(hands):
        engine.start_new_hand()
        steps = 0
        while engine.to_act is not None:
            seat = engine.to_act
            if seat == 0:
                decision = agent.decide(engine, seat)
                tokens.append(decision.applied.token)
            else:
                legal = engine.legal_actions(seat)
                token = other_rng.choice(legal)
                engine.apply_action(token)
                tokens.append(token)
            steps += 1
            assert steps < 500
        tokens.append(f"[EOS-HAND {engine.cpn_view(0)[-2]}]")

    return tokens


def test_determinism_same_seed_same_decisions():
    model = _tiny_model(seed=42)
    run1 = _run_fixed_script(model, engine_seed=7, model_seed=11, hands=5)
    run2 = _run_fixed_script(model, engine_seed=7, model_seed=11, hands=5)
    assert run1 == run2
    assert len(run1) > 0


def test_different_seeds_generally_produce_different_decisions():
    """Guard against a hollow test for the determinism test above: if
    changing the model's seed never changed anything, it would not be proven
    determinism, it would be a dead generator."""
    model = _tiny_model(seed=42)
    run_a = _run_fixed_script(model, engine_seed=7, model_seed=11, hands=5)
    run_b = _run_fixed_script(model, engine_seed=7, model_seed=999, hands=5)
    assert run_a != run_b


# ══════════════════════════════════════════════════════════════════════════
# Prefix too long: explicit failure, never a silent truncation
# ══════════════════════════════════════════════════════════════════════════


def test_too_long_prefix_raises_instead_of_truncating():
    model = _tiny_model(seed=0, context_len=5)  # far shorter than any real prefix
    agent = ModelAgent(model, device="cpu", seed=0, temperature=0.8)
    engine = Engine(seed=0)
    engine.start_new_hand()
    seat = engine.to_act
    with pytest.raises(PrefixTooLongError):
        agent.decide(engine, seat)
