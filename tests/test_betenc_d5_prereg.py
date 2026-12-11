"""Judge DJ11 (D5, pre-registration, schemas, chronology) of `pokerlm.betenc.d5.{constants,prereg}` (contract DC10, RC10-RC12).

`data/bet-encoding/d5/preregistration.toml` is the machine twin that decides after the tag `betenc-d5-prereg`: every constant of
the contract is in it AND equal to the module constant (`constants`). The seeds are NEW (20270109-20270115; 20270116-20270119
reserved to amendments; the tranche 2 owns 20270120-20270129). Nothing of the sealed set T is read: no `frozen.toml`, no
`calibration.toml`, no `test.jsonl`, no `--tier te` in the code. No personal path in a committed file. The output schemas of the
tranche-2 interface are closed (a missing or extra key is refused). `check_chronology(log)` is pure.

API pinned by these judges:

- `pokerlm.betenc.d5.constants`: `TAU`, `W_FORT`, `CERTAINTY_GROUPS`, `EXTREME_GROUPS`, `PILOT_PAIRS_PER_CELL`, `WITNESS_PER_DOSE`,
  `AMOUNT_TOLERANCE_BB`, `ACCURACY_PCT`, `I_MAX`, `NON_CONVERGED_PCT`, `PRINT_INTERVAL`, `HOURS_CAP`, `N_BOOT`, `UNCONVERGED_MAX_SHARE`,
  `NULL_FRACTION_OF_TAU`, `MDE_FRACTION_OF_TAU`, `SCOPE` (the scope declared before the tag), `E1_TABLE`, the seven `D5_*_SEED`;
- `pokerlm.betenc.d5.prereg`: `validate_pair`, `validate_nodes_manifest`, `validate_decision`, `validate_compact_record` (each
  returns `None` or raises `ValueError`) and `check_chronology(log) -> [violation, ...]` with `log = [(unix_time, event)]`, `event` in
  `smoke`, `tag`, `pilot`, `sizes`, `main-read`, `prereg-modified`.

Mutations these judges must catch: a threshold modified after the tag, a smoke accepted after the tag, a constant of the contract
missing from the twin, a card slipping into `pairs.json`.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path

import pytest

from pokerlm.betenc.d5 import constants as C
from pokerlm.betenc.d5 import prereg as PR

ROOT = Path(__file__).resolve().parents[1]
D5_DATA = ROOT / "data" / "bet-encoding" / "d5"
BETENC = ROOT / "pokerlm" / "betenc"

SEEDS = {"D5_BOARD_SEED": 20270109, "D5_RIVER_SEED": 20270110, "D5_GROUP_SEED": 20270111, "D5_BOOT_SEED": 20270112,
         "D5_WITNESS_SEED": 20270113, "D5_PAIR_SEED": 20270114, "D5_EXTREME_SEED": 20270115}
VALUES = {"TAU": 5.0, "W_FORT": 0.605, "CERTAINTY_GROUPS": 40, "EXTREME_GROUPS": 12, "PILOT_PAIRS_PER_CELL": 8,
          "WITNESS_PER_DOSE": 12, "AMOUNT_TOLERANCE_BB": 0.02, "ACCURACY_PCT": 0.5, "I_MAX": 200, "NON_CONVERGED_PCT": 1.0,
          "PRINT_INTERVAL": 10, "HOURS_CAP": 6.0, "N_BOOT": 2000, "UNCONVERGED_MAX_SHARE": 0.05, "NULL_FRACTION_OF_TAU": 0.25,
          "MDE_FRACTION_OF_TAU": 0.5, **SEEDS}
E1 = [2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.5, 5, 6.1, 7.5, 8.7, 10, 12, 15, 17, 20, 24, 30, 35, 40, 49, 60, 69, 80, 98, 120, 150, 200]


def _find(doc, name):
    """The value of key `name` (case-insensitive) anywhere in a nested TOML document."""
    stack = [doc]
    while stack:
        node = stack.pop()
        for key, value in node.items():
            if key.lower() == name.lower():
                return value
            if isinstance(value, dict):
                stack.append(value)
    raise KeyError(name)


@pytest.fixture(scope="module")
def twin():
    return tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(VALUES))
def test_module_constant_and_machine_twin_carry_the_contract_value(name, twin):
    """The constant equals the contract AND the twin (mutation: a threshold edited in one place only)."""
    assert getattr(C, name) == VALUES[name]
    assert _find(twin, name) == VALUES[name]


def test_declared_scope_and_the_e1_table_are_in_the_twin(twin):
    assert C.SCOPE in ("turn+river", "turn-only") and _find(twin, "scope") == C.SCOPE
    assert list(C.E1_TABLE) == E1 and list(_find(twin, "e1_table")) == E1


def test_seeds_are_new_distinct_and_inside_the_d5_block():
    values = [SEEDS[k] for k in SEEDS]
    assert len(set(values)) == 7 and all(20270109 <= v <= 20270119 for v in values)
    found = set()
    for path in (ROOT / "pokerlm").rglob("*.py"):
        if BETENC in path.parents:
            continue
        found |= {int(m) for m in re.findall(r"\b(2027\d{4})\b", path.read_text(encoding="utf-8"))}
    assert found <= set(range(20270101, 20270109)), sorted(found)


def _sources():
    return [p for p in BETENC.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".toml", ".json"}] + \
           [p for p in D5_DATA.rglob("*") if p.is_file()]


def test_the_sealed_set_is_never_read():
    """No `frozen.toml`, `calibration.toml`, `test.jsonl` and no `--tier te` anywhere in the D5 code."""
    code = [p for p in BETENC.rglob("*.py")]
    assert code, "pokerlm/betenc is empty"
    for path in code:
        text = path.read_text(encoding="utf-8")
        for needle in ("frozen.toml", "calibration.toml", "test.jsonl"):
            assert needle not in text, (path, needle)
        assert not re.findall(r"--tier\W+te\b|tier\W+te\b", text), path


def test_no_personal_path_and_no_private_term_in_a_committed_file():
    files = _sources()
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        assert not re.findall("/home/|/Users/", text, re.IGNORECASE), path
        assert not _has_hashed_term(text), path


#: SHA-256 of the two private terms, lower-cased (7 characters each); the terms themselves are not published.
_PRIVATE_TERM_DIGESTS = frozenset({
    "5b30c2fc5fee797b0255c3a402ee6635f869c67fff1d58f57bdbfa1bbdd2cada",
    "1f4f4954cb64b1723252fd0090cc461eaf0162bbea0bb541402961e68104c5b7",
})
_PRIVATE_TERM_LENGTH = 7


def _has_hashed_term(text: str) -> bool:
    """Case-insensitive substring search of the private terms: every window of the text, lower-cased, is hashed."""
    folded = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    return any(hashlib.sha256(folded[i:i + _PRIVATE_TERM_LENGTH].encode("utf-8")).hexdigest() in _PRIVATE_TERM_DIGESTS
               for i in range(len(folded) - _PRIVATE_TERM_LENGTH + 1))


def test_the_pre_registration_documents_the_work_directory_variable():
    assert "POKERLM_BETENC_WORK" in (D5_DATA / "PRE-REGISTERED").with_suffix(".md").read_text(encoding="utf-8")


def test_no_raw_solver_output_in_the_d5_data_directory():
    """Only numeric summaries and fingerprints go to git: documents and small JSON / TOML files."""
    for path in D5_DATA.rglob("*"):
        if path.is_file():
            assert path.suffix in {".md", ".toml", ".json"} and path.stat().st_size < 2_000_000, path


PAIR = {"group": 3, "raw_a": [["PREFLOP", "r", 10.0], ["PREFLOP", "c", None], ["TURN", "b", 14.5]],
        "raw_b": [["PREFLOP", "r", 10.0], ["PREFLOP", "c", None], ["TURN", "b", 15.5]], "board": ["2c", "7d", "9h", "Ks"],
        "class": "2c7d9hKs", "weight": 3.0, "stratum": "certainty-turn", "identical": False,
        "tokens": ["r_10x", "c", "x", "x", "x", "b_15x"]}
MANIFEST = {"version": 1, "nodes": {"3|main|0|A": "a" * 64, "3|main|0|B": "b" * 64}}
DECISION = {"verdict": "go", "scope": "turn+river", "K_floor": {"point": 6.5, "ci": [5.2, 7.9]},
            "K_cross": {"point": 14.0, "ci": [11.0, 17.0]}, "tau": 5.0, "f_joueur": 1.6523, "nu": 0.1,
            "witnesses": {"null": [0.1], "intermediate": [0.5], "strong": [1.0], "monotone": True},
            "breakdown": {"stack_ge_20": 0.4, "cote_ge_0.02": 0.5, "mask": 0.1}, "share_removed_by_x2": 0.83,
            "e1_table": E1, "population": {"deals": 179327, "groups": 236}, "strata": {"certainty-turn": 22},
            "unconverged_share": 0.01, "hours": 4.2, "causes": [], "prereg_sha256": "c" * 64, "tag_sha": "d" * 40,
            "code_sha": "e" * 40, "solver_sha256": "f" * 64, "ckpt_sha256": "0" * 64}
COMPACT = {"board": ["2c", "7d", "9h", "Ks"], "bet_bb": 14.5, "pot_bb": 20.0, "actions": ["FOLD", "CALL"],
           "ranges": {"ip": {"AdAc": 1.0}, "oop": {"KhQh": 1.0}}, "w": {"KhQh": 1.0}, "Q": {"CALL": {"KhQh": 0.2}, "FOLD": {"KhQh": 0.0}},
           "strategy": {"KhQh": [0.0, 1.0]}}


@pytest.mark.parametrize("validator, good", [(PR.validate_pair, PAIR), (PR.validate_nodes_manifest, MANIFEST),
                                              (PR.validate_decision, DECISION), (PR.validate_compact_record, COMPACT)])
def test_literal_valid_documents_pass_and_missing_or_extra_keys_fail(validator, good):
    assert validator(good) is None
    for key in good:
        broken = {k: v for k, v in good.items() if k != key}
        with pytest.raises(ValueError):
            validator(broken)
    with pytest.raises(ValueError):
        validator({**good, "surprise": 1})


def test_pairs_json_carries_no_card_in_the_raw_histories():
    """The raw histories are in BB, without cards (the hands are never published)."""
    with pytest.raises(ValueError):
        PR.validate_pair({**PAIR, "raw_a": PAIR["raw_a"] + [["TURN", "x", "Ah"]]})
    with pytest.raises(ValueError):
        PR.validate_pair({**PAIR, "stratum": "everything"})


def test_decision_closed_vocabularies():
    for bad in ({"verdict": "maybe"}, {"scope": "flop"}, {"e1_table": E1[:-1]}):
        with pytest.raises(ValueError):
            PR.validate_decision({**DECISION, **bad})


GOOD_LOG = [(100, "smoke"), (200, "tag"), (300, "pilot"), (400, "sizes"), (500, "main-read")]


def test_chronology_accepts_the_contract_order_and_partial_progress():
    assert PR.check_chronology(GOOD_LOG) == []
    assert PR.check_chronology([]) == []
    assert PR.check_chronology(GOOD_LOG[:3]) == []
    assert PR.check_chronology([(100, "smoke"), (150, "prereg-modified"), (200, "tag")]) == []


def test_smoke_after_the_tag_is_refused():
    """Mutation: a smoke accepted after the tag (the instrument would have been tuned on the population)."""
    out = PR.check_chronology([(200, "tag"), (250, "smoke"), (300, "pilot")])
    assert len(out) == 1 and "smoke" in out[0]


def test_a_threshold_modified_after_the_tag_is_refused():
    """Mutation: the pre-registration edited after the tag (RC10 requires an AMENDMENT committed before the main read)."""
    out = PR.check_chronology([(100, "smoke"), (200, "tag"), (300, "prereg-modified"), (400, "pilot")])
    assert len(out) == 1 and "prereg-modified" in out[0]


@pytest.mark.parametrize("log, culprit", [
    ([(100, "smoke"), (200, "tag"), (250, "sizes"), (300, "pilot")], "sizes"),
    ([(100, "smoke"), (200, "tag"), (300, "pilot"), (350, "main-read"), (400, "sizes")], "main-read"),
    ([(100, "smoke"), (200, "pilot"), (300, "tag")], "pilot"),
])
def test_out_of_order_events_are_named(log, culprit):
    out = PR.check_chronology(log)
    assert out and any(culprit in v for v in out)
