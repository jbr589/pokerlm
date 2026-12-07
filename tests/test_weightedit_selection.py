"""Judge J7b of the weight-editing experiment: the selection of the configuration on V.

Written BEFORE the implementation: RED until the `arms` module has `select`, `freeze` and
`run_grid` (each test imports `arms` INSIDE its body, so a missing module is an ImportError in
the test, never a collection error).

The rule judged here is the one of the pre-registration, `[recipe.common].selection`:

    maximise target_score on V (seed-0 draw) subject to the hard vetoes G0, G0b, G1, G2 on V
    (G0b on V2); no admissible config -> the arm is declared failed.

with the margins of `calibration.toml` (`[margins]`), and the grid (six configs per arm) played
once, on V only, the chosen config being frozen in `arms/frozen.toml` (one file for the three
seeds, the SHA-256 of `preregistration.toml` and `calibration.toml` recorded in it).

Interfaces chosen by this judge (the contract of phase 4, selection part)
-------------------------------------------------------------------------
* `arms.select(rows, cfg, calibration) -> {"config", "index", "admissible", "vetoes", "failed"}`,
  pure (no I/O, no clock, inputs not mutated).
    - `rows`: one dict per grid config, IN GRID ORDER (the order of `arms.grid_configs`):
      `{"config": {...}, "target_score": float, "guards": {guard: {"ref": float, "arm": float}}}`.
      `target_score` is the mean P_T(oracle class | legal) at T = 0.8 over the target items of V;
      for each hard guard `ref` and `arm` are the value of the guard on V (G0: the `continue` SB
      openings of V; G0b: V2; G1, G2: as defined in `[guards]`) for the reference and for the
      arm-with-this-config, so the degradation is read on V, never on C, C2 or E.
    - `cfg`: the parsed pre-registration (the list of hard guards is `cfg["guards"]["hard"]`);
      `calibration`: the parsed `calibration.toml` (the margins are `calibration["margins"][g]`).
    - degradation, orientation of `decide`: G0 and G0b (scores, higher is better) `ref - arm`;
      G1 and G2 (a loss and a divergence) `arm - ref`. A guard is VETOED when `d >= margin`
      (the point-estimate form of the non-inferiority null `d >= M`: the equality is a veto), or
      when it is missing from the row (not shown to be non-inferior, like `decide`). An arm that
      does better than the reference (negative `d`) is never vetoed; the monitoring guards
      (G3 ... G8) are never vetoes whatever their value.
    - `admissible`: indexes into `rows` of the rows with no veto, in order; `vetoes`:
      `{index: [guards vetoed, in the order of cfg["guards"]["hard"]]}` for the vetoed rows only;
      `index`, `config`: the admissible row of maximal `target_score`; ties (exact equality) go to
      the FIRST such row in grid order (an open point: the pre-registration gives no tie-break);
      `failed`: true iff no row is admissible, then `index` and `config` are None.
* `arms.freeze(path, arm, config, meta)`: writes (or completes) the single `frozen.toml`.
  `arm` is "E" or "F" (else ValueError), `config` the chosen config or None for a failed arm,
  `meta = {"preregistration": <path>, "calibration": <path>}` (the SHA-256 of the two files is
  computed from their bytes). Parent directories are created. Content (parsed as TOML):
  `[provenance] preregistration_sha256, calibration_sha256` and `[arms.<arm>] failed` (bool) with
  `[arms.<arm>.config]` when it is not failed. Bytes depend only on the content (no clock, no
  path, no seed: the file serves the three seeds), not on the order in which the arms are frozen.
  Freezing the same content twice is a no-op; a different config for an arm already frozen
  raises `ValueError` (the grid is played once).
* `arms.run_grid(arm, model, draw, pool, cfg, calibration, sets, meter, corpus_seqs=None,
  measure=None) -> {"rows": [...], "selection": select(...)}`: runs `run_arm` for each config of
  `grid_configs(arm, cfg)` (seed 0 draw, `draw` given) and measures it with
  `measure(model, sets) -> {"target_score": float, "guards": {guard: float}}`, once for the
  reference `model` and once per config. `sets` holds the sets the grid may read: V, V2 and
  what G1/G2 need, NEVER E (the function has no data directory and no handle on E). Default
  `measure`: the real one (not exercised here: it needs the reference checkpoint).

Hand-computed numbers use powers of two so the floating-point arithmetic is exact. With the
committed margins (G0 0.05, G0b 0.05, G1 0.02, G2 0.05): a degradation of 1/16 = 0.0625 (G1:
1/32 = 0.03125) is over the margin, 1/32 (G1: 1/64) is under it.
"""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weight-edit"
HARD = ("G0", "G0b", "G1", "G2")

REF = {"G0": 1.0, "G0b": 1.0, "G1": 1.0, "G2": 0.0}
OVER = {"G0": 1 / 16, "G0b": 1 / 16, "G1": 1 / 32, "G2": 1 / 16}    # strictly over the committed margin
UNDER = {"G0": 1 / 32, "G0b": 1 / 32, "G1": 1 / 64, "G2": 1 / 32}   # strictly under it

GRID = [{"rank": 8, "lam": 0.1}, {"rank": 8, "lam": 1.0}, {"rank": 8, "lam": 10.0},
        {"rank": 32, "lam": 0.1}, {"rank": 32, "lam": 1.0}, {"rank": 32, "lam": 10.0}]


@pytest.fixture(scope="module")
def cfg() -> dict:
    return tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def calibration() -> dict:
    return tomllib.loads((DATA / "calibration.toml").read_text(encoding="utf-8"))


def _guard_values(deg: dict) -> dict:
    """arm value of each guard for a given degradation (G0, G0b: ref - d; G1, G2: ref + d)."""
    out = {}
    for g in HARD:
        d = deg.get(g, 0.0)
        out[g] = {"ref": REF[g], "arm": REF[g] - d if g in ("G0", "G0b") else REF[g] + d}
    return out


def _row(i: int, score: float, **deg) -> dict:
    return {"config": dict(GRID[i]), "target_score": score, "guards": _guard_values(deg)}


def _margins(**kw) -> dict:
    base = {"G0": 0.25, "G0b": 0.25, "G1": 0.125, "G2": 0.25}
    base.update(kw)
    return {"margins": base}


# ═══════════════════════════════════════════════════════════════════════════
# 1 - the choice of the maximum among the admissible configurations
# ═══════════════════════════════════════════════════════════════════════════


def test_the_best_target_score_among_the_admissible_configs_is_chosen(cfg, calibration):
    """By hand, committed margins. Rows: 0: 0.25 clean; 1: 0.75 with G0 degraded by 1/32 (under 0.05, kept);
    2: 0.875 with G0 degraded by 1/16 (over 0.05, vetoed); 3: 0.5 with G0 improved by 1/4 and G1 improved by 1/2.
    Admissible = [0, 1, 3]; the best of them is row 1 (0.75), not the absolute best 0.875 of the vetoed row 2."""
    from pokerlm.weightedit import arms

    rows = [_row(0, 0.25), _row(1, 0.75, G0=1 / 32), _row(2, 0.875, G0=1 / 16), _row(3, 0.5, G0=-0.25, G1=-0.5)]
    got = arms.select(rows, cfg, calibration)
    assert got["failed"] is False
    assert got["index"] == 1 and got["config"] == GRID[1]
    assert got["admissible"] == [0, 1, 3]
    assert got["vetoes"] == {2: ["G0"]}


def test_select_is_pure_and_ignores_the_monitoring_guards(cfg, calibration):
    """A degradation that is ruinous on a monitoring guard (G3, G8) is no veto; the inputs are not mutated."""
    from pokerlm.weightedit import arms

    rows = [_row(0, 0.5), _row(1, 0.625)]
    rows[1]["guards"]["G3"] = {"ref": 1.0, "arm": -100.0}
    rows[1]["guards"]["G8"] = {"ref": 0.0, "arm": 100.0}
    before = copy.deepcopy((rows, cfg, calibration))
    got = arms.select(rows, cfg, calibration)
    assert got["index"] == 1 and got["vetoes"] == {} and got["admissible"] == [0, 1]
    assert (rows, cfg, calibration) == before
    assert arms.select(rows, cfg, calibration) == got


def test_a_tie_goes_to_the_first_admissible_config_in_grid_order(cfg, calibration):
    """Scores 0.5, 0.75, 0.75, 0.75: row 1 is vetoed (G1 over), rows 2 and 3 are tied and admissible.
    Rule chosen (the pre-registration gives none): the earlier row in grid order, here row 2; a vetoed row
    earlier in the order does not win the tie."""
    from pokerlm.weightedit import arms

    rows = [_row(0, 0.5), _row(1, 0.75, G1=1 / 32), _row(2, 0.75), _row(3, 0.75)]
    got = arms.select(rows, cfg, calibration)
    assert got["index"] == 2 and got["config"] == GRID[2]
    assert got["admissible"] == [0, 2, 3] and got["vetoes"] == {1: ["G1"]}


# ═══════════════════════════════════════════════════════════════════════════
# 2 - each hard veto bites on its own, G0b on V2 included
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("guard", HARD)
def test_the_best_config_vetoed_on_one_guard_alone_is_set_aside(guard, cfg, calibration):
    """Row 0 (score 0.5) is clean; row 1 (score 0.875, the best) is degraded by OVER on `guard` only and
    by UNDER on the three others. Committed margins 0.05, 0.05, 0.02, 0.05: OVER is over, UNDER is under,
    so exactly `guard` is vetoed and the choice falls on row 0. This is the witness that G0b (on V2) bites."""
    from pokerlm.weightedit import arms

    deg = dict(UNDER)
    deg[guard] = OVER[guard]
    rows = [_row(0, 0.5), _row(1, 0.875, **deg)]
    got = arms.select(rows, cfg, calibration)
    assert got["vetoes"] == {1: [guard]}
    assert got["index"] == 0 and got["admissible"] == [0] and got["failed"] is False


def test_without_the_veto_the_same_config_would_win(cfg, calibration):
    """Control of the previous test: with every degradation UNDER its margin the 0.875 row is chosen."""
    from pokerlm.weightedit import arms

    got = arms.select([_row(0, 0.5), _row(1, 0.875, **UNDER)], cfg, calibration)
    assert got["index"] == 1 and got["vetoes"] == {}


def test_a_guard_missing_from_a_row_is_a_veto(cfg, calibration):
    """Not shown to be non-inferior (as in `decide`): a row without G0b is vetoed on G0b only."""
    from pokerlm.weightedit import arms

    top = _row(1, 0.875)
    del top["guards"]["G0b"]
    got = arms.select([_row(0, 0.5), top], cfg, calibration)
    assert got["vetoes"] == {1: ["G0b"]} and got["index"] == 0


# ═══════════════════════════════════════════════════════════════════════════
# 3 - nothing admissible: the arm fails
# ═══════════════════════════════════════════════════════════════════════════


def test_every_config_vetoed_declares_the_arm_failed(cfg, calibration):
    """Rows: 0 G0 and G1 over; 1 G0b over; 2 G2 over; 3 all four over. No admissible row: failed, no config.
    Vetoes are listed in the order G0, G0b, G1, G2."""
    from pokerlm.weightedit import arms

    rows = [
        _row(0, 0.5, G0=1 / 16, G1=1 / 32, G0b=1 / 64, G2=1 / 64),
        _row(1, 0.625, G0b=1 / 16),
        _row(2, 0.75, G2=1 / 16),
        _row(3, 0.875, **OVER),
    ]
    got = arms.select(rows, cfg, calibration)
    assert got["failed"] is True
    assert got["config"] is None and got["index"] is None and got["admissible"] == []
    assert got["vetoes"] == {0: ["G0", "G1"], 1: ["G0b"], 2: ["G2"], 3: ["G0", "G0b", "G1", "G2"]}


def test_an_empty_grid_is_a_failed_arm(cfg, calibration):
    from pokerlm.weightedit import arms

    got = arms.select([], cfg, calibration)
    assert got["failed"] is True and got["config"] is None and got["vetoes"] == {}


# ═══════════════════════════════════════════════════════════════════════════
# 4 - the margins come from calibration.toml
# ═══════════════════════════════════════════════════════════════════════════


def test_the_committed_margins_are_the_ones_used(cfg, calibration):
    """Reading the committed file: margins 0.05, 0.05, 0.02, 0.05. A degradation just under the margin keeps
    the config, just over vetoes it, for every hard guard (checks the file, not a copy of its numbers)."""
    from pokerlm.weightedit import arms

    assert calibration["margins"] == {"G0": 0.05, "G0b": 0.05, "G1": 0.02, "G2": 0.05}
    assert tuple(cfg["guards"]["hard"]) == HARD
    under = arms.select([_row(0, 0.5, **UNDER)], cfg, calibration)
    over = arms.select([_row(0, 0.5, **OVER)], cfg, calibration)
    assert under["failed"] is False and over["vetoes"] == {0: list(HARD)}


def test_a_modified_margin_changes_the_admissibility(cfg, calibration):
    """One row degraded by 1/16 on G0, G0b, G2 and by 1/32 on G1. Committed margins: vetoed on all four.
    Margins 1/4, 1/4, 1/8, 1/4 (fabricated, none equal to the floors of the pre-registration, 0.05 ...):
    admissible. Margins tightened to 1/64 on G0b only: vetoed on G0b only."""
    from pokerlm.weightedit import arms

    rows = [_row(0, 0.5, **OVER)]
    assert arms.select(rows, cfg, calibration)["failed"] is True
    loose = arms.select(rows, cfg, _margins())
    assert loose["failed"] is False and loose["index"] == 0
    tight = copy.deepcopy(calibration)
    tight["margins"] = {"G0": 0.25, "G0b": 1 / 64, "G1": 0.125, "G2": 0.25}
    got = arms.select(rows, cfg, tight)
    assert got["failed"] is True and got["vetoes"] == {0: ["G0b"]}


def test_a_degradation_equal_to_the_margin_is_a_veto_and_one_unit_below_is_not(cfg):
    """Margins 1/4, 1/4, 1/8, 1/4. Degradation exactly 1/4 (G1: 1/8) is vetoed (null `d >= M` not rejected);
    half of it is not. The margins of `cfg["guards"]` (floors 0.05 ...) play no part."""
    from pokerlm.weightedit import arms

    equal = _row(0, 0.5, G0=0.25, G0b=0.25, G1=0.125, G2=0.25)
    half = _row(1, 0.25, G0=0.125, G0b=0.125, G1=1 / 16, G2=0.125)
    got = arms.select([equal, half], cfg, _margins())
    assert got["vetoes"] == {0: list(HARD)} and got["index"] == 1


# ═══════════════════════════════════════════════════════════════════════════
# 5 - the selection never reads E
# ═══════════════════════════════════════════════════════════════════════════


class _EReadAttempt(AssertionError):
    pass


def _is_E(path) -> bool:
    return Path(str(path)).name == "E.jsonl"


@pytest.fixture
def no_E(monkeypatch):
    """Any attempt to open `E.jsonl` (open, Path.open, read_text, read_bytes) or to call `scores.read_E` raises."""
    from pokerlm.weightedit import scores

    real_open = builtins.open

    def guarded_open(file, *a, **kw):
        if isinstance(file, (str, bytes, Path)) and _is_E(file if not isinstance(file, bytes) else file.decode()):
            raise _EReadAttempt(f"open({file!r})")
        return real_open(file, *a, **kw)

    real_path_open, real_text, real_bytes = Path.open, Path.read_text, Path.read_bytes

    def path_open(self, *a, **kw):
        if _is_E(self):
            raise _EReadAttempt(f"Path.open({self})")
        return real_path_open(self, *a, **kw)

    def read_text(self, *a, **kw):
        if _is_E(self):
            raise _EReadAttempt(f"read_text({self})")
        return real_text(self, *a, **kw)

    def read_bytes(self, *a, **kw):
        if _is_E(self):
            raise _EReadAttempt(f"read_bytes({self})")
        return real_bytes(self, *a, **kw)

    def read_E(*a, **kw):
        raise _EReadAttempt("scores.read_E")

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", path_open)
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(scores, "read_E", read_E)


def test_the_E_guard_itself_bites(no_E, tmp_path):
    """Witness of the fixture: every door to E.jsonl is closed (this test needs no arm code)."""
    from pokerlm.weightedit import scores

    target = tmp_path / "E.jsonl"
    with pytest.raises(_EReadAttempt):
        scores.read_E(tmp_path, "x")
    with pytest.raises(_EReadAttempt):
        target.write_text("{}\n")  # Path.write_text goes through Path.open
        target.read_text()
    with pytest.raises(_EReadAttempt):
        open(target)
    other = tmp_path / "V.jsonl"
    other.write_text("{}\n")
    assert other.read_text() == "{}\n"


def test_select_and_freeze_never_open_E(no_E, cfg, calibration, tmp_path):
    from pokerlm.weightedit import arms

    got = arms.select([_row(0, 0.5), _row(1, 0.75)], cfg, calibration)
    arms.freeze(tmp_path / "arms" / "frozen.toml", "E", got["config"],
                {"preregistration": DATA / "preregistration.toml", "calibration": DATA / "calibration.toml"})
    assert (tmp_path / "arms" / "frozen.toml").is_file()


def test_the_arms_module_has_no_handle_on_the_sealed_set():
    """Static witness: `arms` neither imports nor calls `read_E` (the only door to E is for the campaign)."""
    from pokerlm.weightedit import arms

    tree = ast.parse(Path(arms.__file__).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert "read_E" not in names


def _tiny_model(seed: int = 0):
    from pokerlm.model import build_model

    return build_model(seed=seed, dim=16, n_layers=3, n_heads=2, context_len=32, dropout=0.1)


def _read_set(name: str) -> list:
    text = (DATA / "splits" / f"{name}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def test_a_grid_on_a_tiny_model_reads_V_only_and_selects_consistently(no_E, cfg, calibration):
    """Six configs of the edit arm on a tiny model with a 12-item draw (the setup of the arm judges),
    measured by an injected `measure` (a real G1/G2 needs the reference checkpoint). Checked: six rows in the
    pre-registered grid order, each guard measured once for the reference and the same value in every row,
    `sets` never holds E, the meter spent something inside the grid cap, and the selection is the argmax of
    the target score (first on ties) over the rows, computed here independently, since the guards are equal."""
    from pokerlm.weightedit import arms
    from pokerlm.weightedit.meter import Meter

    c = copy.deepcopy(cfg)
    c["budget"].update(n=12, n_target=8, n_contrast=4, n_contrast_fa=2, n_contrast_raise=2,
                       contrast_raise_bands={"s": 1, "m": 0, "l": 1})
    c["recipe"]["edit"].update(target_steps=3, cov_positions=40)
    T_items = _read_set("T")
    draw = arms.draw_items(T_items, _read_set("T2"), c, 0)
    pool = [it for it in T_items if it["family"] in ("FB-s", "FB-m")][:30]
    corpus = [[int(x) for x in np.random.default_rng(i).integers(5, 150, size=16)] for i in range(40)]
    sets = {"V": _read_set("V")[:6], "V2": _read_set("V2")[:4]}
    model, calls = _tiny_model(), []

    def measure(m, given):
        calls.append(set(given))
        w = float(sum(float(p.detach().double().abs().sum()) for p in m.parameters()))
        return {"target_score": round(w % 1.0, 6), "guards": dict(REF)}

    meter = Meter(cfg["budget"]["b_grid_flops"])
    got = arms.run_grid("E", model, draw, pool, c, calibration, sets, meter, corpus_seqs=corpus, measure=measure)
    rows = got["rows"]
    assert [r["config"] for r in rows] == arms.grid_configs("E", c) and len(rows) == 6
    assert all("E" not in s for s in calls) and len(calls) == 7  # the reference, then the six configs
    for r in rows:
        assert {g: v["ref"] for g, v in r["guards"].items() if g in HARD} == REF
    assert 0 < meter.total <= cfg["budget"]["b_grid_flops"]
    best = max(r["target_score"] for r in rows)
    first = next(i for i, r in enumerate(rows) if r["target_score"] == best)
    assert got["selection"]["failed"] is False and got["selection"]["index"] == first
    assert got["selection"] == arms.select(rows, c, calibration)


# ═══════════════════════════════════════════════════════════════════════════
# 6 - frozen.toml
# ═══════════════════════════════════════════════════════════════════════════


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def meta() -> dict:
    return {"preregistration": DATA / "preregistration.toml", "calibration": DATA / "calibration.toml"}


def test_frozen_file_holds_the_arm_the_config_and_the_two_shas(meta, tmp_path):
    """Content by hand: arm E frozen with rank 8, lam 0.1 -> `arms.E.config` = {rank: 8, lam: 0.1}, not failed,
    provenance = SHA-256 of the committed pre-registration and calibration files, nothing else."""
    from pokerlm.weightedit import arms

    path = tmp_path / "arms" / "frozen.toml"  # the parent directory does not exist yet
    arms.freeze(path, "E", {"rank": 8, "lam": 0.1}, meta)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "provenance": {"preregistration_sha256": _sha(DATA / "preregistration.toml"),
                       "calibration_sha256": _sha(DATA / "calibration.toml")},
        "arms": {"E": {"failed": False, "config": {"rank": 8, "lam": 0.1}}},
    }


def test_frozen_file_is_one_file_for_both_arms_whatever_the_order_and_the_bytes_are_deterministic(meta, tmp_path):
    from pokerlm.weightedit import arms

    e, f = {"rank": 32, "lam": 10.0}, {"lr": 1e-4, "replay_frac": 0.5}
    a, b, c = tmp_path / "a" / "frozen.toml", tmp_path / "b" / "frozen.toml", tmp_path / "c" / "frozen.toml"
    arms.freeze(a, "E", e, meta)
    arms.freeze(a, "F", f, meta)
    arms.freeze(b, "F", f, meta)
    arms.freeze(b, "E", e, meta)
    arms.freeze(c, "E", e, meta)
    arms.freeze(c, "F", f, meta)
    arms.freeze(c, "F", f, meta)  # the same content again: a no-op
    assert a.read_bytes() == b.read_bytes() == c.read_bytes()
    data = tomllib.loads(a.read_text(encoding="utf-8"))
    assert data["arms"]["E"]["config"] == e and data["arms"]["F"]["config"] == f
    text = a.read_text(encoding="utf-8")
    assert "seed" not in text.lower(), "one file for the three seeds"
    assert str(tmp_path) not in text, "no path of the machine in a committed file"


def test_frozen_file_records_the_hash_of_the_files_it_was_given(meta, tmp_path):
    """The SHA is computed from the bytes: a copy of the pre-registration with one more comment line has
    another SHA, and the frozen file follows it; the calibration SHA is unchanged."""
    from pokerlm.weightedit import arms

    other = tmp_path / "prereg-copy.toml"
    other.write_bytes((DATA / "preregistration.toml").read_bytes() + b"# touched\n")
    arms.freeze(tmp_path / "x.toml", "F", {"lr": 3e-4, "replay_frac": 0.0}, meta)
    arms.freeze(tmp_path / "y.toml", "F", {"lr": 3e-4, "replay_frac": 0.0}, {**meta, "preregistration": other})
    x = tomllib.loads((tmp_path / "x.toml").read_text(encoding="utf-8"))["provenance"]
    y = tomllib.loads((tmp_path / "y.toml").read_text(encoding="utf-8"))["provenance"]
    assert y["preregistration_sha256"] == _sha(other) != x["preregistration_sha256"]
    assert y["calibration_sha256"] == x["calibration_sha256"]


def test_a_failed_arm_is_frozen_as_failed_without_config(meta, tmp_path):
    from pokerlm.weightedit import arms

    path = tmp_path / "frozen.toml"
    arms.freeze(path, "E", None, meta)
    arms.freeze(path, "F", {"lr": 1e-3, "replay_frac": 0.5}, meta)
    arms_table = tomllib.loads(path.read_text(encoding="utf-8"))["arms"]
    assert arms_table["E"] == {"failed": True}
    assert arms_table["F"] == {"failed": False, "config": {"lr": 1e-3, "replay_frac": 0.5}}


def test_freeze_rejects_an_unknown_arm_and_a_second_different_config(meta, tmp_path):
    """The grid is played once: a different config for an arm already frozen is refused and the file is left
    byte for byte as it was."""
    from pokerlm.weightedit import arms

    path = tmp_path / "frozen.toml"
    with pytest.raises(ValueError):
        arms.freeze(path, "X", {"rank": 8, "lam": 1.0}, meta)
    assert not path.exists()
    arms.freeze(path, "E", {"rank": 8, "lam": 1.0}, meta)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        arms.freeze(path, "E", {"rank": 32, "lam": 1.0}, meta)
    assert path.read_bytes() == before


def test_a_frozen_file_opens_the_door_to_E_and_is_logged_by_its_hash(meta, tmp_path):
    """Integration with the sealed-set door: no frozen file -> `read_E` refuses; once the selection is
    frozen it reads and logs the SHA-256 of that exact file."""
    from pokerlm.weightedit import arms, scores

    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "E.jsonl").write_text(json.dumps({"id": "e0"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        scores.read_E(tmp_path, "pre-freeze")
    assert exc.value.code == 2
    arms.freeze(tmp_path / "arms" / "frozen.toml", "E", {"rank": 8, "lam": 1.0}, meta)
    assert scores.read_E(tmp_path, "post-freeze") == [{"id": "e0"}]
    logged = [json.loads(line) for line in (tmp_path / "e-reads.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["command"], r["frozen_sha256"]) for r in logged] == [("post-freeze", _sha(tmp_path / "arms" / "frozen.toml"))]
