"""Judge of Amendment 1 to BC12 (`data/bench-hu-v1/AMENDMENT-1.md`, 2026-12-10): the null witness is pooled by seed.

The cells of the null witness (the four opponents and duel (b)) play the SAME seeds, so their pair differences are
correlated and the tagged rule (`duels.accept_null`, judged by BJ9, unchanged) pools them as if they were independent:
its pooled z grows like `sqrt(k)` for cells that are in fact one observation. Amendment 1 pools the per-seed mean of
the cells through `compute_stat` (`duels.accept_null_paired`); the condition per cell (Bonferroni) is unchanged.

API pinned here:

- `duels.accept_null_paired(cell_pairs, alpha=0.01)`: `cell_pairs[cell][seed]` = pair score; result with `accepted`,
  `threshold` (`z(1 - alpha / (2k))`), `pooled_threshold` (`z(1 - alpha / 2)`), `cells` (`(name, gain, se, z)` per
  cell), `cells_ok`, `pooled_gain`, `pooled_se`, `pooled_z`, `pooled_ok`, `n_seeds`, `n_excluded`;
- a seed missing from a cell is excluded from the pooled mean and counted in `n_excluded`, never read as 0.

Values are literal. Every cell below is built by hand; `v` alternates 6.0 / -4.0 over 100 seeds (mean 1.0, so
`gain = 50.0` BB/100, `z = 1.98997`), `v2` alternates 6.4 / -3.6 (mean 1.4, `z = 2.78596`).
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from pokerlm.benchhu import duels, freeze
from pokerlm.league.report import compute_stat

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data" / "bench-hu-v1"
SCALES = [1.2, 0.8, 1.0, 1.1, 0.9]  # sum 5.0: the per-seed mean of the cells is exactly `v`


def _alternating(high: float, low: float, n: int = 100) -> list:
    return [high if s % 2 == 0 else low for s in range(n)]


def _scaled_cells(values: list) -> dict:
    return {f"c{j}": {s: values[s] * SCALES[j] for s in range(len(values))} for j in range(5)}


def test_am1_correlated_cells_the_tagged_pooling_refuses_and_the_per_seed_pooling_accepts():
    """Amendment 1. Mutation caught: the naive pooling restored (`sqrt(sum se^2) / k`: the five cells are one
    observation, so the pooled z is 4.406 > 2.576 and the witness is refused although every cell has z = 1.99), a
    pooled threshold other than 2.576. The same five cells, as `(gain, se)` for the tagged rule, are refused."""
    cells = _scaled_cells(_alternating(6.0, -4.0))
    verdict = duels.accept_null_paired(cells)
    assert verdict.accepted is True and verdict.cells_ok is True and verdict.pooled_ok is True
    assert verdict.n_seeds == 100 and verdict.n_excluded == 0
    assert verdict.pooled_gain == pytest.approx(50.0, abs=1e-9)
    assert verdict.pooled_se == pytest.approx(25.12594538, abs=1e-6)
    assert verdict.pooled_z == pytest.approx(1.98997487, abs=1e-6)
    assert verdict.threshold == pytest.approx(3.0902323, abs=1e-6)
    assert verdict.pooled_threshold == pytest.approx(2.5758293, abs=1e-6)
    assert [name for name, *_ in verdict.cells] == ["c0", "c1", "c2", "c3", "c4"]
    assert [round(gain, 6) for _, gain, _, _ in verdict.cells] == [60.0, 40.0, 50.0, 55.0, 45.0]
    for _, _, _, z in verdict.cells:
        assert z == pytest.approx(1.98997487, abs=1e-6)
    tagged = duels.accept_null([(gain, se) for _, gain, se, _ in verdict.cells])
    assert tagged.cells_ok is True and tagged.pooled_ok is False and tagged.accepted is False
    assert tagged.pooled_z == pytest.approx(4.40587843, abs=1e-6)


def test_am1_a_real_common_bias_is_still_refused():
    """Amendment 1. Mutation caught: a pooled test that never refuses (pooled threshold widened, pooled condition
    dropped). The five cells share a real bias: each has z = 2.786 (below 3.09, so the per-cell condition passes) and
    the per-seed mean has z = 2.786 > 2.576: refused by the pooled condition alone."""
    verdict = duels.accept_null_paired(_scaled_cells(_alternating(6.4, -3.6)))
    assert verdict.cells_ok is True
    assert verdict.pooled_ok is False and verdict.accepted is False
    assert verdict.pooled_gain == pytest.approx(70.0, abs=1e-9)
    assert verdict.pooled_z == pytest.approx(2.78596482, abs=1e-6)


def test_am1_the_condition_per_cell_is_kept():
    """Amendment 1. Mutation caught: the per-cell condition removed. Two cells with opposite real biases (z = +3.98 and
    z = -3.98, both above the k = 2 threshold 2.807) cancel exactly in the per-seed mean (pooled gain 0.0, z 0.0, the
    pooled condition passes): only the per-cell condition refuses them."""
    first = {s: x for s, x in enumerate(_alternating(7.0, -3.0))}
    second = {s: -x for s, x in first.items()}
    verdict = duels.accept_null_paired({"a": first, "b": second})
    assert verdict.pooled_gain == 0.0 and verdict.pooled_z == 0.0 and verdict.pooled_ok is True
    assert verdict.threshold == pytest.approx(2.8070338, abs=1e-6)
    assert [round(z, 5) for _, _, _, z in verdict.cells] == [3.97995, -3.97995]
    assert verdict.cells_ok is False and verdict.accepted is False


def test_am1_a_seed_missing_from_a_cell_is_excluded_and_counted_not_read_as_zero():
    """Amendment 1. Mutation caught: a missing seed read as 0 (the pooled gain would be 51.0 instead of 52.5253), a
    missing seed silently dropped without being counted, the pooled mean taken over the seeds of the first cell.
    Cell `b` lacks seed 99 (an odd seed: value -4.0 in `a`)."""
    values = _alternating(6.0, -4.0)
    full = {s: values[s] for s in range(100)}
    short = {s: values[s] for s in range(99)}
    verdict = duels.accept_null_paired({"a": full, "b": short})
    assert verdict.n_seeds == 99 and verdict.n_excluded == 1
    assert verdict.pooled_gain == pytest.approx(52.5252525, abs=1e-6)
    assert verdict.pooled_se == pytest.approx(25.2525253, abs=1e-6)
    assert verdict.pooled_z == pytest.approx(2.08, abs=1e-9)
    gains = {name: gain for name, gain, _, _ in verdict.cells}
    assert gains["a"] == pytest.approx(50.0, abs=1e-9)  # the per-cell reading keeps the whole cell
    assert gains["b"] == pytest.approx(52.5252525, abs=1e-6)


def test_am1_the_pooled_figures_are_compute_stat_on_the_per_seed_mean():
    """Amendment 1. Mutation caught: the per-seed values SUMMED instead of averaged (gain 75.0 instead of 25.0), another
    estimator of the standard error, `compute_stat` bypassed. Three cells on 4 seeds, per-seed means 1, -1, 2, 0."""
    cells = {
        "a": {1: 2.0, 2: -1.0, 3: 4.0, 4: 0.0},
        "b": {1: 1.0, 2: -3.0, 3: 2.0, 4: 2.0},
        "c": {1: 0.0, 2: 1.0, 3: 0.0, 4: -2.0},
    }
    verdict = duels.accept_null_paired(cells)
    expected = compute_stat([1.0, -1.0, 2.0, 0.0], alpha=0.01)
    assert verdict.pooled_gain == expected.bb_per_100 == 25.0
    assert verdict.pooled_se == expected.se
    assert verdict.pooled_se == pytest.approx(32.2748612, abs=1e-6)
    assert verdict.pooled_z == pytest.approx(0.7745967, abs=1e-6)
    assert verdict.n_seeds == 4 and verdict.n_excluded == 0
    assert verdict.threshold == pytest.approx(2.9351995, abs=1e-6)
    assert verdict.accepted is True


def test_am1_the_tagged_rule_is_unchanged_on_the_five_z_of_bj9():
    """Amendment 1 leaves `accept_null` and the BJ9 values alone. Mutation caught: `accept_null` rewritten to the
    per-seed pooling (its signature takes `(gain, se)` cells, which cannot be pooled by seed), a threshold change.
    z = (0.4, -1.1, 2.0, -0.3, 2.9) accepted, z = 3.2 on one cell refused, five cells at z = 2.0 refused by the pooled
    condition (z = 4.472)."""
    z = [0.4, -1.1, 2.0, -0.3, 2.9]
    verdict = duels.accept_null([(v, 1.0) for v in z])
    assert verdict.accepted is True and verdict.cells_ok is True and verdict.pooled_ok is True
    assert verdict.threshold == pytest.approx(3.0902323, abs=1e-6)
    assert verdict.pooled_z == pytest.approx(0.78 * 5 ** 0.5, abs=1e-9)
    refused = duels.accept_null([(v, 1.0) for v in [0.4, -1.1, 3.2, -0.3, 2.9]])
    assert refused.accepted is False and refused.cells_ok is False
    common = duels.accept_null([(2.0, 1.0)] * 5)
    assert common.cells_ok is True and common.pooled_ok is False and common.accepted is False
    assert common.pooled_z == pytest.approx(2.0 * 5 ** 0.5, abs=1e-9)


def test_am1_the_pilot_witnesses_report_both_verdicts():
    """Amendment 1, data. Mutation caught: the tagged verdict overwritten by the amended one (the refusal under the tagged
    rule is kept and reported as measured), the amended reading not reported. The committed pilot witnesses carry the
    tagged verdict (refused, pooled z -2.92) and the secondary reading (accepted, z -1.99 over 1000 seeds, none excluded)."""
    null = json.loads((DATA / "pilot" / "witnesses.json").read_text(encoding="utf-8"))["null"]
    assert null["tagged_rule"]["accepted"] is False
    assert null["tagged_rule"]["pooled_ok"] is False and null["tagged_rule"]["cells_ok"] is True
    assert null["tagged_rule"]["pooled_z"] == pytest.approx(-2.92, abs=0.005)
    amended = null["amendment_1"]
    assert amended["n_seeds"] == 1000 and amended["n_excluded_seeds"] == 0
    assert [c["cell"] for c in amended["cells"]] == ["tight-aggressive", "maniac", "bluff-lo", "bluff-hi", "duel-b"]
    assert amended["pooled_z"] == pytest.approx(-1.9911, abs=1e-3)
    assert amended["pooled_gain"] == pytest.approx(-66.845, abs=1e-3)
    assert amended["pooled_se"] == pytest.approx(33.571, abs=1e-3)
    assert amended["pooled_threshold"] == pytest.approx(2.5758, abs=1e-4)
    assert amended["cells_ok"] is True and amended["pooled_ok"] is True and amended["accepted"] is True


def test_am1_the_protocol_files_name_the_amendment_and_keep_the_tagged_rule():
    """Amendment 1, text. Mutation caught: the original BC12 rewritten away (history rewritten), the amendment not
    written in `protocol.toml`, a level of the amendment that differs from the one of the code."""
    markdown = (DATA / "PROTOCOL.md").read_text(encoding="utf-8")
    assert "superseded by Amendment 1 for reads after 2026-12-10" in markdown
    assert "the pooled mean is compatible with 0 at the 1 percent level" in markdown  # the tagged text is still there
    assert (DATA / "AMENDMENT-1.md").is_file()
    doc = tomllib.loads((DATA / "protocol.toml").read_text(encoding="utf-8"))["witnesses"]
    assert doc["amendment_1_date"] == "2026-12-10"
    assert doc["amendment_1_family_level"] == duels.NULL_FAMILY_LEVEL == 0.01
    assert "per-seed mean" in doc["amendment_1"] and "compute_stat" in doc["amendment_1"]
    assert "null_acceptance" in doc  # the tagged rule is kept
    assert freeze.check_protocol(DATA / "protocol.toml") == []


def test_am1_the_protocol_check_flags_an_amendment_level_that_differs_from_the_code(tmp_path):
    """Amendment 1, text. Mutation caught: `check_protocol` ignoring the amendment keys."""
    text = (DATA / "protocol.toml").read_text(encoding="utf-8")
    assert "amendment_1_family_level = 0.01" in text
    edited = tmp_path / "protocol.toml"
    edited.write_text(text.replace("amendment_1_family_level = 0.01", "amendment_1_family_level = 0.05"), encoding="utf-8")
    problems = freeze.check_protocol(edited)
    assert any("amendment_1_family_level" in p for p in problems)
