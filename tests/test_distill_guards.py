"""Judges K4 and K7 of the solver-distillation experiment (tranche 2): the guards and the calibration.

Written BEFORE the implementation: RED until `pokerlm.distill.guards` exists (each test imports it inside
its body). Rules of the pre-registration (`[guards]`, `[calibration]`, `[power]`), expected values written by
hand or computed here with plain torch / numpy, never with the code under test.

* G9 = mean KL(reference || arm) over the POSTFLOP positions of the hands of `val-hands`: input positions from
  the token `[FLOP]` included onward, full softmax, T = 1; the unit (cluster) is the hand. The same position
  rule is the one of the anchor term of the training loss.
* G2-corpus = the same KL over the first 64 positions of a hand.
* floors: G0 0.05, G0b 0.05, G1 0.02, G2 0.05, and `floor_G9 = min(0.05, 0.25 x KL_ref(V))`;
  `margin_g = max(floor_g, 2 x SE_ref_g)`.
* halves of `val-hands`: G1, G2-corpus and G9 are measured on the SELECTION half at the grid and on the VETO
  half at the verdict; G0, G0b and G2-O use their whole sets at both (a written limit).
* calibration (reference alone, on V, before any training): `CV_V`, `MDE = (1.645 + 0.842) x (1 - r_min) x
  CV_V x sqrt(2) / sqrt(n_T)`, `n_T = 134`, `r_min = 0.30`; MDE > r_min / 2 = 0.15 is `indeterminate`: STOP,
  and `calibration.toml` is never written.

Interfaces chosen by this judge (the contract of phase 2, `guards` module):

* `postflop_positions(tokens) -> list[int]`: the input positions (0-based, in `tokens[:-1]`) of a hand, from the
  first `[FLOP]` token included to the last input position; `[]` when there is no `[FLOP]` or it is the last
  token;
* `g9_floor(kl_ref_v) -> float`, `margins(se_ref, kl_ref_v) -> {"G0", "G0b", "G1", "G2", "G9"}` (`se_ref` maps
  the five guards to the standard error of the reference);
* `half_for(guard, stage) -> "selection" | "veto" | None` for the parts `G0`, `G0b`, `G1`, `G2-O`,
  `G2-corpus`, `G9` and the stages `grid`, `verdict` (`None` = the whole set, no half); an unknown guard or
  stage is a `ValueError`;
* `g9_hand(model, ref, tokens) -> (total_kl, n_positions)` and `g2_corpus_hand(model, ref, tokens) ->
  (total_kl, n_positions)`: the KL(reference || model) summed over the positions of the rule, and their count
  (both models are put in `eval()` mode by the caller);
* `calibrate(per_cluster_kl, kl_ref_v, se_ref, provenance, n_t=134) -> dict` with `kl_ref_v`, `cv_v`, `mde`,
  `indeterminate`, `g9_floor`, `margins`, `provenance`; `render_calibration(cal) -> str` is the TOML text of
  `data/distill/calibration.toml` and raises `Indeterminate` (a `RuntimeError`) when `cal["indeterminate"]`.
  Sections of the TOML: `[provenance]` (`preregistration_sha256`, `reference_checkpoint_sha256`,
  `manifest_sha256`), `[power]` (`kl_ref_v`, `cv_v`, `mde`, `r_min`, `n_t`), `[margins]` (the five guards),
  `[g9]` (`floor`).
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
GUARDS = ("G0", "G0b", "G1", "G2", "G9")


def _g():
    from pokerlm.distill import guards

    return guards


def _ids():
    from pokerlm.lang.vocab import TOKEN_TO_ID

    return TOKEN_TO_ID


def _models(seed: int = 0):
    """`(reference, arm)`: tiny eval models, the arm = the reference with every fc2 perturbed."""
    from pokerlm.model import build_model

    ref = build_model(seed=seed, dim=16, n_layers=2, n_heads=2, context_len=128, dropout=0.0)
    arm = copy.deepcopy(ref)
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for block in arm.blocks:
            block.mlp.fc2.weight.add_(0.5 * torch.randn(block.mlp.fc2.weight.shape, generator=gen))
    return ref.eval(), arm.eval()


def _hand(n: int, flop_at, seed: int = 3):
    """`n` token ids in [30, 100) (no PAD, BOS, EOS, no structure token such as `[FLOP]`) with `[FLOP]` at index `flop_at` (or none)."""
    rng = np.random.default_rng(seed)
    toks = [int(t) for t in rng.integers(30, 100, size=n)]
    if flop_at is not None:
        toks[flop_at] = _ids()["[FLOP]"]
    return toks


def _kl_sum(ref, arm, tokens, positions) -> float:
    """Independent oracle: sum over `positions` of KL(ref || arm), full softmax, in float64."""
    x = torch.tensor([tokens[:-1]], dtype=torch.long)
    with torch.no_grad():
        lp_ref = torch.log_softmax(ref(x)[0].double(), dim=-1)[0]
        lp_arm = torch.log_softmax(arm(x)[0].double(), dim=-1)[0]
    kl = (lp_ref.exp() * (lp_ref - lp_arm)).sum(-1)
    return float(sum(kl[p] for p in positions))


# ---------------------------------------------------------------------------------------------- K4 positions


def test_postflop_positions_on_a_hand_written_sequence():
    """Mutation: positions strictly AFTER `[FLOP]` (3 would be missing), every position (the preflop ones come
    back), positions of the TARGETS instead of the inputs (shifted by one), or the last position dropped. By
    hand: 7 tokens, `[FLOP]` at index 3, inputs are tokens[0..5], so the positions are 3, 4, 5."""
    flop = _ids()["[FLOP]"]
    assert _g().postflop_positions([1, 20, 30, flop, 40, 50, 60]) == [3, 4, 5]
    assert _g().postflop_positions([1, flop, 40]) == [1]
    assert _g().postflop_positions(_hand(12, 5)) == [5, 6, 7, 8, 9, 10]


def test_postflop_positions_is_empty_without_a_flop_or_with_a_flop_as_the_last_token():
    """Mutation: a hand that never reaches the flop contributes positions (it would pollute G9 and the anchor
    with preflop states), or a `[FLOP]` in last place (no input position left) yields an out-of-range index."""
    flop = _ids()["[FLOP]"]
    assert _g().postflop_positions([1, 20, 30, 40, 50]) == []
    assert _g().postflop_positions([1, 20, 30, flop]) == []
    assert _g().postflop_positions([]) == []


def test_postflop_positions_starts_at_the_first_flop_token():
    """Mutation: the LAST `[FLOP]` instead of the first (a hand holds one, a corrupted one two)."""
    flop = _ids()["[FLOP]"]
    assert _g().postflop_positions([1, flop, 5, 6, flop, 7, 8]) == [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------------------------- K4 floors


@pytest.mark.parametrize("kl_ref_v, expected", [(0.10, 0.025), (0.12, 0.03), (0.20, 0.05), (0.30, 0.05), (0.60, 0.05)])
def test_g9_floor_is_the_smaller_of_the_cap_and_a_quarter_of_the_reference_kl(kl_ref_v, expected):
    """Mutation: the cap dropped (0.30 would give 0.075, laxer than the G2 of the 0.1.2), `max` instead of `min`,
    the fraction 0.5 or 0.2, or the fraction applied to something else than KL_ref(V). By hand: 0.25 x 0.10 =
    0.025; 0.25 x 0.12 = 0.03; 0.25 x 0.20 = 0.05 = the cap."""
    assert _g().g9_floor(kl_ref_v) == pytest.approx(expected, abs=1e-12)


def test_margins_are_the_larger_of_the_floor_and_twice_the_reference_standard_error():
    """Mutation: `k = 1` or `k = 3`, `min` instead of `max`, a floor read for the wrong guard, the G9 floor taken
    as a constant 0.05. By hand with KL_ref(V) = 0.10: G0 max(0.05, 0.0234) = 0.05; G0b max(0.05, 0.0206) =
    0.05; G1 max(0.02, 0.0408) = 0.0408; G2 max(0.05, 0) = 0.05; G9 max(0.025, 0) = 0.025."""
    se = {"G0": 0.0117, "G0b": 0.0103, "G1": 0.0204, "G2": 0.0, "G9": 0.0}
    got = _g().margins(se, 0.10)
    assert set(got) == set(GUARDS)
    assert got == pytest.approx({"G0": 0.05, "G0b": 0.05, "G1": 0.0408, "G2": 0.05, "G9": 0.025}, abs=1e-12)
    wide = dict(se, G9=0.02, G0=0.04)  # 2 x 0.02 = 0.04 > floor 0.025; 2 x 0.04 = 0.08 > 0.05
    got = _g().margins(wide, 0.10)
    assert got["G9"] == pytest.approx(0.04, abs=1e-12)
    assert got["G0"] == pytest.approx(0.08, abs=1e-12)
    assert _g().margins(se, 0.60)["G9"] == pytest.approx(0.05, abs=1e-12)


def test_margins_do_not_modify_their_input():
    """Mutation: the standard-error mapping edited in place."""
    se = {"G0": 0.0117, "G0b": 0.0103, "G1": 0.0204, "G2": 0.0, "G9": 0.0}
    before = copy.deepcopy(se)
    _g().margins(se, 0.10)
    assert se == before


# ---------------------------------------------------------------------------------------------- K4 halves


@pytest.mark.parametrize("guard", ["G1", "G2-corpus", "G9"])
def test_the_hand_guards_use_the_selection_half_at_the_grid_and_the_veto_half_at_the_verdict(guard):
    """Mutation: the veto half read at the grid (the grid would be tuned on the half that later judges), or the
    selection half at the verdict, or the same half at both."""
    assert _g().half_for(guard, "grid") == "selection"
    assert _g().half_for(guard, "verdict") == "veto"


@pytest.mark.parametrize("guard", ["G0", "G0b", "G2-O"])
def test_the_item_guards_use_their_whole_set_at_both_stages(guard):
    """Mutation: a half applied to G0, G0b or G2-O (the written limit: these sets are not halved)."""
    assert _g().half_for(guard, "grid") is None
    assert _g().half_for(guard, "verdict") is None


def test_half_for_refuses_an_unknown_guard_or_stage():
    """Mutation: an unknown name silently mapped to a half (a typo would then read the wrong hands)."""
    with pytest.raises(ValueError):
        _g().half_for("G3", "grid")
    with pytest.raises(ValueError):
        _g().half_for("G9", "final")


def test_the_two_half_files_are_the_halves_of_val_hands_given_by_the_split_function():
    """The files written in phase 2 (`data/distill/splits/`) are exactly what the function of tranche 1
    returns: 1000 hands each, disjoint, covering the 2000 hands of `val-hands.txt`, in the ranked order.
    Mutation: halves cut by file order, by another seed, a hand dropped or in both files."""
    from pokerlm.distill import splits

    listing = (ROOT / "data" / "weight-edit" / "splits" / "val-hands.txt").read_text(encoding="utf-8").split()
    selection, veto = splits.val_hands_halves(listing)
    out = ROOT / "data" / "distill" / "splits"
    got_sel = (out / "val-hands-select.txt").read_text(encoding="utf-8").split()
    got_veto = (out / "val-hands-veto.txt").read_text(encoding="utf-8").split()
    assert (len(got_sel), len(got_veto)) == (1000, 1000)
    assert got_sel == selection and got_veto == veto
    assert not set(got_sel) & set(got_veto)
    assert sorted(got_sel + got_veto) == sorted(listing)


# ---------------------------------------------------------------------------------------------- K4 measures


def test_g9_hand_sums_the_kl_over_the_postflop_positions_only():
    """Mutation: all positions (the total would also contain the 70 preflop ones), positions after the flop
    only, the KL in the wrong direction (arm || reference differs), a temperature or a legal mask, an off-by-one
    on the position count. Oracle: plain torch, float64. 100 tokens with `[FLOP]` at 70 -> inputs 0..98, the
    postflop positions are 70..98, 29 of them."""
    ref, arm = _models()
    tokens = _hand(100, 70)
    total, n = _g().g9_hand(arm, ref, tokens)
    assert n == 29
    expected = _kl_sum(ref, arm, tokens, range(70, 99))
    assert total == pytest.approx(expected, rel=1e-4)
    everything = _kl_sum(ref, arm, tokens, range(0, 99))
    assert expected > 0 and abs(total - everything) > 1e-3 * everything


def test_g9_hand_of_a_hand_that_never_reaches_the_flop_is_zero_over_zero_positions():
    """Mutation: a preflop-only hand counted (G9 would no longer be a postflop guard) or a division by zero."""
    ref, arm = _models()
    assert _g().g9_hand(arm, ref, _hand(40, None)) == (0.0, 0)


def test_g9_of_the_reference_against_itself_is_exactly_zero():
    """Mutation: a guard that is not zero at theta = reference (the calibration relies on SE_ref = 0 for G9)."""
    ref, _ = _models()
    total, n = _g().g9_hand(ref, copy.deepcopy(ref), _hand(100, 70))
    assert n == 29 and abs(total) < 1e-9


def test_g2_corpus_hand_counts_the_first_sixty_four_positions():
    """Mutation: a cut at 63 or 65, the whole hand, or the postflop positions (it is the G2 corpus part, not
    G9). A 100-token hand has 99 input positions, only 0..63 count; a 30-token hand has 29, all counted."""
    ref, arm = _models()
    tokens = _hand(100, 70)
    total, n = _g().g2_corpus_hand(arm, ref, tokens)
    assert n == 64
    assert total == pytest.approx(_kl_sum(ref, arm, tokens, range(0, 64)), rel=1e-4)
    short = _hand(30, None)
    total, n = _g().g2_corpus_hand(arm, ref, short)
    assert n == 29
    assert total == pytest.approx(_kl_sum(ref, arm, short, range(0, 29)), rel=1e-4)


# ---------------------------------------------------------------------------------------------- K7 calibration

PROVENANCE = {
    "preregistration_sha256": "aa" * 32,
    "reference_checkpoint_sha256": "bb" * 32,
    "manifest_sha256": "cc" * 32,
}
SE_REF = {"G0": 0.0117, "G0b": 0.0103, "G1": 0.0204, "G2": 0.0, "G9": 0.0}


def test_calibration_numbers_on_a_hand_computed_example():
    """Mutation: `ddof = 0` in the coefficient of variation, a missing `sqrt(2)`, `n_T` other than 134, z
    values 1.96 / 0.84, the margin or G9 floor not carried. By hand: per-cluster reference KL 0.08, 0.10, 0.12,
    0.10 -> mean 0.10, squared deviations 0.0004 + 0 + 0.0004 + 0 = 0.0008, sd (ddof 1) = sqrt(0.0008 / 3) =
    0.016330, so CV_V = 0.163299; MDE = 2.487 x 0.7 x 0.163299 x 1.41421 / sqrt(134) = 0.034731 (<= 0.15: determinate)."""
    cal = _g().calibrate([0.08, 0.10, 0.12, 0.10], 0.10, SE_REF, PROVENANCE)
    assert cal["cv_v"] == pytest.approx(0.1632993, rel=1e-6)
    assert cal["mde"] == pytest.approx(0.0347313, rel=1e-5)
    assert cal["indeterminate"] is False
    assert cal["kl_ref_v"] == pytest.approx(0.10)
    assert cal["g9_floor"] == pytest.approx(0.025)
    assert cal["margins"] == pytest.approx({"G0": 0.05, "G0b": 0.05, "G1": 0.0408, "G2": 0.05, "G9": 0.025})
    assert cal["provenance"] == PROVENANCE


def test_the_mde_scales_with_the_number_of_test_clusters():
    """Mutation: `n_T` hard-coded (the formula must use the parameter): the MDE goes with 1 / sqrt(n_T)."""
    big = _g().calibrate([0.08, 0.10, 0.12, 0.10], 0.10, SE_REF, PROVENANCE, n_t=134)["mde"]
    small = _g().calibrate([0.08, 0.10, 0.12, 0.10], 0.10, SE_REF, PROVENANCE, n_t=33)["mde"]
    assert small / big == pytest.approx(np.sqrt(134 / 33), rel=1e-9)


def test_an_mde_above_half_of_r_min_is_indeterminate_and_no_calibration_text_is_produced():
    """Mutation: the threshold taken as r_min (0.30) instead of r_min / 2 (0.15): this example has an MDE of
    0.2546, above 0.15 and below 0.30. The rendering must raise, so that `calibration.toml` is never written."""
    g = _g()
    cal = g.calibrate([0.01, 0.5, 0.02, 0.9], 0.36, SE_REF, PROVENANCE)
    assert cal["cv_v"] == pytest.approx(1.1969010, rel=1e-6)
    assert cal["mde"] == pytest.approx(0.2545626, rel=1e-5)
    assert cal["indeterminate"] is True
    with pytest.raises(g.Indeterminate):
        g.render_calibration(cal)
    assert issubclass(g.Indeterminate, RuntimeError)


def test_calibration_toml_carries_its_provenance_and_the_numbers():
    """Mutation: a provenance field missing or renamed (the freeze checks the SHA of the pre-registration, of the
    reference and of the manifest of the targets), the margins not written, a text that depends on the call."""
    g = _g()
    cal = g.calibrate([0.08, 0.10, 0.12, 0.10], 0.10, SE_REF, PROVENANCE)
    text = g.render_calibration(cal)
    assert text == g.render_calibration(copy.deepcopy(cal))
    parsed = tomllib.loads(text)
    assert parsed["provenance"] == PROVENANCE
    assert parsed["power"]["kl_ref_v"] == pytest.approx(0.10)
    assert parsed["power"]["cv_v"] == pytest.approx(0.1632993, rel=1e-6)
    assert parsed["power"]["mde"] == pytest.approx(0.0347313, rel=1e-5)
    assert parsed["power"]["r_min"] == pytest.approx(0.30)
    assert parsed["power"]["n_t"] == 134
    assert parsed["margins"] == pytest.approx({"G0": 0.05, "G0b": 0.05, "G1": 0.0408, "G2": 0.05, "G9": 0.025})
    assert parsed["g9"]["floor"] == pytest.approx(0.025)


def test_calibrate_refuses_an_incomplete_provenance_or_one_cluster():
    """Mutation: a calibration with no SHA of the manifest (the freeze could not tie it to its targets), or a
    coefficient of variation computed on a single cluster (ddof = 1 is undefined)."""
    g = _g()
    with pytest.raises((KeyError, ValueError)):
        g.calibrate([0.08, 0.10], 0.10, SE_REF, {"preregistration_sha256": "aa" * 32})
    with pytest.raises(ValueError):
        g.calibrate([0.08], 0.10, SE_REF, PROVENANCE)
