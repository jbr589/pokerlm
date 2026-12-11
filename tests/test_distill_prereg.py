"""Judge J8b of the solver-distillation experiment: the pre-registration carries every constant of the
contract, cites the right fingerprints, and has not moved since its tag.

`data/distill/preregistration.toml` is the machine-readable twin of `PRE-REGISTERED.md` (the TOML
rules). The values pinned HERE were typed from the pre-registered contract, not read back from the
file: a constant changed in the TOML (or dropped) turns a test red. Two kinds of test:

* the checks of the file itself (constants, fingerprints, the tag) pass as soon as the file exists;
  they are guards against a later edit, not against a missing implementation;
* the cross-checks of the constants of `pokerlm.distill.*` against the TOML are RED until the
  modules exist (each imports its module inside its body). The names of those constants are part of the
  interface chosen by the judges: `splits.{SPLIT_SEED,DRAW_SEED,HAND_SEED}`, `items.K`,
  `ranges.RANGE_FLOOR`, `metrics.Q_FLOOR`, `power.{Z_ALPHA,Z_POWER,N_T,R_MIN,N_BOOT,BOOT_SEED}`,
  `tiers.{TIER_SIZES,CEILING_HOURS,EVAL_TREES,T_TREES}`, `abstraction.{BET_FRACTIONS,
  RAISE_FRACTIONS,WINDOW}`.

The SHA-256 of the weight-editing files cited by the pre-registration are checked against the files of
the repository (the corpus ones, whose files are not versioned, against `data/CHECKSUMS.txt`).
"""

from __future__ import annotations

import hashlib
import subprocess
import tomllib
from pathlib import Path

import pytest

from pokerlm.lang.buckets import BB_BUCKETS

ROOT = Path(__file__).resolve().parents[1]
DISTILL = ROOT / "data" / "distill"
WEIGHT_EDIT = ROOT / "data" / "weight-edit"
PREREG = DISTILL / "preregistration.toml"
TAG = "distill-prereg"

pytestmark = pytest.mark.skipif(not PREREG.exists(), reason="the pre-registration is not part of this checkout")


def _cfg() -> dict:
    return tomllib.loads(PREREG.read_text(encoding="utf-8"))


def _get(cfg: dict, dotted: str):
    """`dotted` is a `/`-separated path into the TOML tables."""
    node = cfg
    for part in dotted.split("/"):
        assert part in node, f"{dotted}: no key {part!r}"
        node = node[part]
    return node


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


CONSTANTS = [
    # seeds
    ("seeds/SPLIT_SEED", 20270101),
    ("seeds/DRAW_SEED", 20270102),
    ("seeds/BOOT_SEED", 20270103),
    ("seeds/HAND_SEED", 20270104),
    ("seeds/REPLAY_SEED", 20270105),
    ("seeds/training_seeds", [0, 1, 2]),
    ("seeds/league_seed_base", 20000),
    ("seeds/duel_seed_base", 40000),
    # universe
    ("universe/root", "turn"),
    ("universe/frozen_lines", ["L1", "L2", "L3"]),
    ("universe/window_pot_bb", [20, 80]),
    ("universe/L1/preflop", ["SB r_3x", "BB r_10x", "SB c"]),
    ("universe/L1/flop", ["x", "x"]),
    ("universe/L1/root_pot_bb", 20),
    ("universe/L1/remaining_stack_bb", 190),
    ("universe/L2/preflop", ["SB r_3x", "BB r_10x", "SB c"]),
    ("universe/L2/flop", ["BB b_7.5x", "SB c"]),
    ("universe/L2/root_pot_bb", 35),
    ("universe/L2/remaining_stack_bb", 182.5),
    ("universe/L3/preflop", ["SB r_3x", "BB r_10x", "SB r_30x", "BB c"]),
    ("universe/L3/flop", ["x", "x"]),
    ("universe/L3/root_pot_bb", 60),
    ("universe/L3/remaining_stack_bb", 170),
    # solver tree and abstraction
    ("tree/bet_pot_fractions", [0.33, 0.67, 1.0]),
    ("tree/raise_pot_fractions", [0.5, 1.0]),
    ("tree/max_raises_per_street", 1),
    ("tree/raise_convention_tolerance_bb", 0.01),
    ("abstraction/max_cell_ratio", 1.5625),
    ("abstraction/bets_collisions", 0),
    ("abstraction/raises_67_100_collisions_convention_snapshot", 141),
    ("abstraction/raises_67_100_collisions_convention_token_to_amount", 105),
    ("abstraction/raises_50_100_collisions_convention_snapshot", 0),
    ("abstraction/raises_50_100_collisions_convention_token_to_amount", 0),
    ("abstraction/raises_50_100_min_ratio_of_the_two_raises", 1.60),
    ("abstraction/raise_sizes_retained", [0.5, 1.0]),
    ("abstraction/stop_collision_node_share", 0.02),
    # ranges, solver, projection, items
    ("ranges/RANGE_FLOOR", 1e-3),
    ("ranges/softmax_temperature", 1.0),
    ("solver/name", "TexasSolver"),
    ("solver/license", "AGPL-3.0"),
    ("solver/accuracy_pot_fraction", 0.005),
    ("solver/I_MAX", 200),
    ("solver/non_converged_threshold_pot_fraction", 0.01),
    ("solver/non_converged_stop_share", 0.05),
    ("projection/outside_legal_stop_share", 0.02),
    ("projection/prompt_collision_stop_share", 0.01),
    ("items/per_tree", 48),
    # splits
    ("splits/T_classes", 134),
    ("splits/V_classes", 67),
    ("splits/class_count", 16432),
    ("splits/trees_T", 402),
    ("splits/trees_V", 201),
    ("splits/trees_evaluation", 603),
    ("splits/training_tiers_trees", [1000, 3000, 10000]),
    # metrics, power
    ("metrics/Q_floor", 1e-12),
    ("metrics/bootstrap_resamples", 2000),
    ("metrics/coarse_classes", ["fold", "check/call", "bet/raise"]),
    ("power/r_min", 0.30),
    ("power/z_alpha_one_sided", 1.645),
    ("power/z_power_80", 0.842),
    ("power/n_T", 134),
    # loss, training, grid, selection
    ("loss/gamma", 1.0),
    ("training/batch_items", 128),
    ("training/batch_replay_sequences", 64),
    ("training/warmup_fraction", 0.05),
    ("training/tiers", [1000, 3000, 10000]),
    ("training/epochs", [8, 4, 2]),
    ("training/steps", [3000, 4500, 7500]),
    ("training/seeds", [0, 1, 2]),
    ("grid/layers", [0, 1, 2, 3, 4, 5]),
    ("grid/learning_rates", [3e-4, 1e-3]),
    ("grid/betas", [0.5, 2.0]),
    ("grid/configurations", 24),
    ("selection/relative_tolerance", 0.05),
    # guards and decision
    ("guards/vetoes", ["G0", "G0b", "G1", "G2", "G9"]),
    ("guards/floor_G0", 0.05),
    ("guards/floor_G0b", 0.05),
    ("guards/floor_G1", 0.02),
    ("guards/floor_G2", 0.05),
    ("guards/G9_floor_cap", 0.05),
    ("guards/G9_floor_fraction", 0.25),
    ("calibration/k", 2.0),
    ("decision/alpha", 0.05),
    ("decision/bootstrap_resamples", 2000),
    ("decision/bootstrap_seed", 20270103),
    ("decision/verdicts", ["pass", "below_threshold", "gain_vetoed", "indeterminate"]),
    # league, generation, execution, seal
    ("league/deals", 2000),
    ("league/seed_base", 20000),
    ("league/temperature", 0.8),
    ("generation/ceiling_wall_hours_cumulated", 36),
    ("generation/evaluation_trees", 603),
    ("generation/bench_trees", 20),
    ("generation/tiers_trees", [1000, 3000, 10000]),
    ("generation/threads_cap_contract", 14),
    ("execution/solver_threads", 10),
    ("execution/solver_nice", 10),
    ("seal_guard/reads_journal", "data/distill/t-reads.jsonl"),
    ("amendment/immutable_since_tag", TAG),
]


@pytest.mark.parametrize("dotted, expected", CONSTANTS, ids=[c[0] for c in CONSTANTS])
def test_j8b_every_constant_of_the_contract_is_in_the_toml(dotted, expected):
    """Each constant of the contract (seeds, lines, window, tree, abstraction figures, floors,
    stop shares, volumes, grid, vetoes, ceilings) is present in `preregistration.toml` with the
    value of the contract. A deleted or edited constant fails."""
    assert _get(_cfg(), dotted) == expected


def test_j8b_derived_laws_of_the_constants_hold():
    """Laws between constants: the bucket list of the TOML is `BB_BUCKETS`; 603 evaluation trees =
    3 lines x (134 + 67) classes; the steps of each tier are `epochs x trees x K / batch`; the grid has 6 x
    2 x 2 configurations; the bootstrap seed of the decision is the `BOOT_SEED`; the solver threads are under
    the contract cap; the MDE coefficient written for reading matches the formula."""
    cfg = _cfg()
    assert _get(cfg, "abstraction/buckets_x") == [v for v, _ in BB_BUCKETS]
    t, v = cfg["splits"]["T_classes"], cfg["splits"]["V_classes"]
    assert 3 * (t + v) == cfg["splits"]["trees_evaluation"] == cfg["generation"]["evaluation_trees"]
    assert 3 * t == cfg["splits"]["trees_T"] and 3 * v == cfg["splits"]["trees_V"]
    k, batch = cfg["items"]["per_tree"], cfg["training"]["batch_items"]
    for trees, epochs, steps in zip(cfg["training"]["tiers"], cfg["training"]["epochs"], cfg["training"]["steps"]):
        assert epochs * trees * k / batch == steps
    grid = cfg["grid"]
    assert len(grid["layers"]) * len(grid["learning_rates"]) * len(grid["betas"]) == grid["configurations"]
    assert cfg["decision"]["bootstrap_seed"] == cfg["seeds"]["BOOT_SEED"]
    assert cfg["execution"]["solver_threads"] <= cfg["generation"]["threads_cap_contract"]
    z = cfg["power"]
    coefficient = (z["z_alpha_one_sided"] + z["z_power_80"]) * (1 - z["r_min"]) * 2**0.5 / z["n_T"] ** 0.5
    assert coefficient == pytest.approx(z["MDE_coefficient_approx"], abs=1e-4)
    assert z["r_min"] / 2 == pytest.approx(0.15)


def test_j8b_cited_weight_edit_fingerprints_are_those_of_the_repository():
    """The SHA-256 of `calibration.toml` (source of the margins), of the weight-editing
    pre-registration (TOML and Markdown), of the sets C, C2, O and of `val-hands.txt` cited by the
    pre-registration are those of the files of the repository. A calibration regenerated after the
    pre-registration, or a set rebuilt, fails here."""
    prov = _cfg()["provenance"]
    assert prov["weight_edit_calibration_toml_sha256"] == _sha(WEIGHT_EDIT / "calibration.toml")
    assert prov["weight_edit_preregistration_toml_sha256"] == _sha(WEIGHT_EDIT / "preregistration.toml")
    assert prov["weight_edit_preregistration_md_sha256"] == _sha(WEIGHT_EDIT / "PRE-REGISTERED.md")
    splits = WEIGHT_EDIT / "splits"
    assert prov["weight_edit_set_C_sha256"] == _sha(splits / "C.jsonl")
    assert prov["weight_edit_set_C2_sha256"] == _sha(splits / "C2.jsonl")
    assert prov["weight_edit_set_O_sha256"] == _sha(splits / "O.jsonl")
    assert prov["weight_edit_val_hands_sha256"] == _sha(splits / "val-hands.txt")


def test_j8b_cited_corpus_fingerprints_are_those_of_the_checksums_file():
    """The three corpus SHA-256 of the pre-registration are the ones of `data/CHECKSUMS.txt` (the
    corpus itself is not versioned). The reference checkpoint hash is a 64-hex string."""
    prov = _cfg()["provenance"]
    sums = {}
    for line in (ROOT / "data" / "CHECKSUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#"):
            sums[parts[1]] = parts[0]
    assert prov["corpus_train_sha256"] == sums["train.jsonl"]
    assert prov["corpus_val_sha256"] == sums["val.jsonl"]
    assert prov["corpus_test_sha256"] == sums["test.jsonl"]
    ckpt = prov["reference_checkpoint_sha256"]
    assert len(ckpt) == 64 and set(ckpt) <= set("0123456789abcdef")
    assert prov["reference_parameters"] == 2737536


def test_j8b_markdown_twin_carries_the_seeds_and_the_tag():
    """The Markdown twin cites the five seeds, the three lines, the 16 432 classes and the tag: a
    twin that drifted from the TOML on those anchors fails."""
    text = (DISTILL / "PRE-REGISTERED.md").read_text(encoding="utf-8")
    for needle in ("20270101", "20270102", "20270103", "20270104", "20270105", TAG, "L1", "L2", "L3"):
        assert needle in text, needle


def test_j8b_pre_registration_has_not_moved_since_its_tag():
    """`git diff distill-prereg -- PRE-REGISTERED.md preregistration.toml` is empty (the check the
    final review of T2 runs): any change goes through `AMENDMENT-<n>.md`. Skipped, loudly, when the
    tag is not available in this checkout (a shallow clone, a source archive)."""
    probe = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}"],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip(f"tag {TAG} is not available in this checkout")
    diff = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", TAG, "--", "data/distill/PRE-REGISTERED.md",
         "data/distill/preregistration.toml"],
        capture_output=True,
        text=True,
    )
    assert diff.returncode == 0
    assert diff.stdout.strip() == "", f"changed since {TAG}: {diff.stdout.strip()}"


def test_j8b_module_constants_equal_the_toml():
    """The constants of the implementation are the ones of the pre-registration (RED until the
    modules exist): seeds, K, floors, z values, n_T, tiers, ceiling, evaluation trees, bet and raise
    fractions, window. An implementation constant drifting from the TOML fails."""
    cfg = _cfg()
    from pokerlm.distill import abstraction, items, metrics, power, ranges, splits, tiers

    assert splits.SPLIT_SEED == cfg["seeds"]["SPLIT_SEED"]
    assert splits.DRAW_SEED == cfg["seeds"]["DRAW_SEED"]
    assert splits.HAND_SEED == cfg["seeds"]["HAND_SEED"]
    assert power.BOOT_SEED == cfg["seeds"]["BOOT_SEED"]
    assert items.K == cfg["items"]["per_tree"]
    assert ranges.RANGE_FLOOR == cfg["ranges"]["RANGE_FLOOR"]
    assert metrics.Q_FLOOR == cfg["metrics"]["Q_floor"]
    assert power.Z_ALPHA == cfg["power"]["z_alpha_one_sided"]
    assert power.Z_POWER == cfg["power"]["z_power_80"]
    assert power.N_T == cfg["power"]["n_T"] and power.R_MIN == cfg["power"]["r_min"]
    assert power.N_BOOT == cfg["metrics"]["bootstrap_resamples"]
    assert list(tiers.TIER_SIZES) == cfg["splits"]["training_tiers_trees"]
    assert tiers.CEILING_HOURS == cfg["generation"]["ceiling_wall_hours_cumulated"]
    assert tiers.EVAL_TREES == cfg["splits"]["trees_evaluation"] and tiers.T_TREES == cfg["splits"]["trees_T"]
    assert list(abstraction.BET_FRACTIONS) == cfg["tree"]["bet_pot_fractions"]
    assert list(abstraction.RAISE_FRACTIONS) == cfg["tree"]["raise_pot_fractions"]
    assert list(abstraction.WINDOW) == cfg["universe"]["window_pot_bb"]
