"""Checks of the calibration module (phase 3): margins by hand, the stop conditions, the file.

Amended with the pre-registration (2026-12-07): the hard vetoes are G0, G0b, G1, G2, so the calibration
computes four margins `M_g = max(floor_g, k * SE_g)` (`floor_G0b = 0.05`, the facing-a-raise contrast), one
more row family (`guard` = `G0b`) is read from `guard-rows.csv` and written to the `[margins]` and
`[margin_detail.G0b]` tables of `calibration.toml`, and a G0b margin that cannot be held stops the calibration.

Interface used below: `calibrate.calibrate(reference_dir, cfg, prereg_path, data_dir) -> {"text", "stop",
"facts"}` where `reference_dir` holds `guard-rows.csv` and `scores-S|V|T.csv`; `facts["margins"][guard]` is the
output of `margin_for`.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "weight-edit"
CFG = tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))


def test_margin_is_the_floor_when_the_noise_is_small():
    from pokerlm.weightedit import calibrate

    # four identical clusters: standard error 0, so the margin is the floor (0.05 for G0)
    rows = [{"cluster": f"k{i}", "value": 0.9, "weight": 1.0} for i in range(4)]
    m = calibrate.margin_for("G0", rows, CFG)
    assert m["se_ref"] == pytest.approx(0.0, abs=1e-12) and m["margin"] == 0.05 and m["binding"] == "floor"
    assert m["reference_value"] == pytest.approx(0.9) and m["tenable"] is True


def test_margin_follows_k_times_the_standard_error_when_it_is_larger():
    from pokerlm.weightedit import calibrate

    rows = [{"cluster": f"k{i}", "value": float(i % 2), "weight": 1.0} for i in range(40)]
    m = calibrate.margin_for("G0", rows, CFG)
    # clusters alternate 0 and 1: the mean has a standard error near 0.079, twice it beats 0.05
    assert m["margin"] == pytest.approx(2.0 * m["se_ref"]) and m["margin"] > 0.05
    assert m["binding"] == "k_se"
    assert m["tenable"] is True  # 0.16 is below the reference value 0.5


def test_a_margin_above_the_reference_value_is_not_tenable():
    from pokerlm.weightedit import calibrate

    rows = [{"cluster": f"k{i}", "value": 0.02, "weight": 1.0} for i in range(4)]
    assert calibrate.margin_for("G0", rows, CFG)["tenable"] is False  # floor 0.05 > value 0.02


def test_g0b_margin_is_its_own_floor_and_follows_the_same_formula():
    from pokerlm.weightedit import calibrate

    assert CFG["guards"]["floor_G0b"] == 0.05 and CFG["guards"]["k"] == 2.0
    quiet = calibrate.margin_for("G0b", [{"cluster": f"k{i}", "value": 0.98, "weight": 1.0} for i in range(4)], CFG)
    assert quiet["se_ref"] == pytest.approx(0.0, abs=1e-12) and quiet["margin"] == 0.05 and quiet["binding"] == "floor"
    assert quiet["tenable"] is True  # 0.05 < 0.98
    noisy = calibrate.margin_for("G0b", [{"cluster": f"k{i}", "value": float(i % 2), "weight": 1.0} for i in range(40)], CFG)
    assert noisy["margin"] == pytest.approx(2.0 * noisy["se_ref"]) and noisy["margin"] > 0.05 and noisy["binding"] == "k_se"
    low = calibrate.margin_for("G0b", [{"cluster": f"k{i}", "value": 0.03, "weight": 1.0} for i in range(4)], CFG)
    assert low["tenable"] is False  # a floor of 0.05 on a reference value of 0.03 cannot be violated


def _fabricated_reference(tmp_path, g0b_value):
    """A reference directory with invented rows: 4 identical clusters per guard (so every standard error is 0
    and every margin is its floor) and flat family scores around 0.08 (so the recomputed MDE is far below delta / 2)."""
    from pokerlm.weightedit import scores

    ref = tmp_path / "reference"
    ref.mkdir()
    rows = [{"guard": g, "part": "", "cluster": f"k{i}", "value": v, "weight": 1.0}
            for g, v in (("G0", 0.9), ("G0b", g0b_value), ("G1", 0.5)) for i in range(4)]
    scores.write_csv(ref / "guard-rows.csv", rows, ["guard", "part", "cluster", "value", "weight"])
    fields = ["id", "cluster", "family", "oracle", "score_t08", "score_t1"]
    for name in "SVT":
        items = [{"id": f"{name}{i}", "cluster": f"k{i // 2}", "family": CFG["default"]["family"], "oracle": "fold",
                  "score_t08": 0.08 + 0.01 * (i % 3), "score_t1": 0.08} for i in range(30)]
        scores.write_csv(ref / f"scores-{name}.csv", items, fields)
    return ref


def test_calibration_computes_the_four_margins_including_g0b(tmp_path):
    from pokerlm.weightedit import calibrate

    ref = _fabricated_reference(tmp_path, g0b_value=0.98)
    res = calibrate.calibrate(ref, CFG, DATA / "preregistration.toml", DATA)
    assert set(res["facts"]["margins"]) >= {"G0", "G0b", "G1", "G2"}, "G0b is a hard veto: its margin is calibrated"
    m = res["facts"]["margins"]["G0b"]
    assert m["margin"] == 0.05 and m["binding"] == "floor" and m["reference_value"] == pytest.approx(0.98)
    assert res["stop"] == [] and res["text"]
    cal = tomllib.loads(res["text"])
    assert set(cal["margins"]) == {"G0", "G0b", "G1", "G2"}
    assert cal["margins"]["G0b"] == 0.05
    assert cal["margin_detail"]["G0b"]["floor"] == 0.05 and cal["margin_detail"]["G0b"]["clusters"] == 4


def test_calibration_stops_when_the_g0b_margin_cannot_be_held(tmp_path):
    from pokerlm.weightedit import calibrate

    ref = _fabricated_reference(tmp_path, g0b_value=0.03)  # below its floor of 0.05
    res = calibrate.calibrate(ref, CFG, DATA / "preregistration.toml", DATA)
    assert res["text"] is None
    assert any("G0b" in reason for reason in res["stop"]), res["stop"]


def test_g2_margin_is_its_floor_because_the_reference_has_no_divergence_with_itself():
    from pokerlm.weightedit import calibrate

    m = calibrate.margin_for("G2", [], CFG)
    assert m["margin"] == CFG["guards"]["floor_G2"] and m["se_ref"] == 0.0 and m["tenable"] is True


def test_toml_text_round_trips():
    from pokerlm.weightedit import calibrate

    text = calibrate.toml_text({"a": {"x": 1, "y": 0.5, "z": True, "s": "hello"}, "a.b": {"v": 2.0}}, ["# header"])
    assert tomllib.loads(text) == {"a": {"x": 1, "y": 0.5, "z": True, "s": "hello", "b": {"v": 2.0}}}


def test_the_committed_calibration_matches_the_formulas(request):
    path = DATA / "calibration.toml"
    if not path.exists():
        pytest.skip("calibration not committed yet")
    cal = tomllib.loads(path.read_text(encoding="utf-8"))
    g = CFG["guards"]
    assert CFG["guards"]["hard"] == ["G0", "G0b", "G1", "G2"]
    for name in CFG["guards"]["hard"]:
        d = cal["margin_detail"][name]
        assert cal["margins"][name] == max(g[f"floor_{name}"], g["k"] * d["se_ref"])
    assert cal["mde"]["mde_c3"] <= CFG["power"]["delta"] / 2
    assert cal["budget"]["b_run_flops"] == CFG["budget"]["b_run_flops"]
    assert cal["budget"]["b_grid_flops"] == 6 * cal["budget"]["b_run_flops"]
    ratio = cal["budget"]["crosscheck"]["b_run_ratio"]
    assert abs(ratio - 1.0) <= CFG["budget"]["tolerance_6pt"]


def test_journal_path_detector_spares_clean_values():
    from pokerlm.weightedit import measure

    for ok in ("fold/continue", "T3o|SB-open", "r_2.5x", "1/2", "G0", "ab" * 32, "x / 2"):
        assert not measure.looks_like_path(ok), ok
    for bad in ("/opt/m/ref", "~/m", "./m", "a \\b\\c"):
        assert measure.looks_like_path(bad), bad
