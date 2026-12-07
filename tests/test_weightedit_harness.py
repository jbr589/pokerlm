"""Judges J1-J4 and J9-J12 of the weight-editing experiment: the measuring harness.

Written BEFORE the implementation, from the experiment contract and the committed
pre-registration (`data/weight-edit/preregistration.toml`). Principle of the
repository's other judges: the instrument is proved before the object it measures,
`prob_fn` is injected, distributions are fabricated with a known answer, every
expected value is computed by hand in a comment next to it.

Status when this file was written
---------------------------------
* J1 (data sets) and J2 (oracle, legal adapter) judge code already delivered by the
  pre-registration phase: they are GREEN from the start (each one was shown to
  bite by one mutation, see the hand-off report). The two `read_E` tests of J1 and
  the budget arithmetic belong to the same group but target the scores module, which
  does not exist yet: those are RED (ImportError) until the harness is written.
* J3, J4, J9, J10, J11 (report part), J12 are RED for one reason: a module or a
  function of the harness is missing. Every test imports what it needs INSIDE its
  body, so that one missing name never hides the other tests.
* J12 reads the reference checkpoint and the corpus through environment variables
  and is skipped when they are absent. No path of any machine appears here.

Amendment of the pre-registration (2026-12-07)
----------------------------------------------
The judges follow the amended `preregistration.toml`: nine data files (S, T, V, E, C, O and the new
facing-a-raise `continue` sets T2, V2, C2 with `MANIFEST2.txt`), four hard vetoes per arm (G0, G0b, G1, G2;
Holm over 8), the contrast of a draw made of 20 SB openings and 20 facing-a-raise `continue` items,
and a sampled validation corpus (`val-hands.txt`, `G8-positions.txt`). The tests that port on code
already written (meter, metrics, scores, measure, duel, decide, report) and that depend on the
amendment are RED for that reason only: an assertion on the amended rule, not a syntax or collection error.

Environment (all optional)
--------------------------
`POKERLM_CORPUS_DIR` (directory with the corpus files), `POKERLM_REFERENCE_CKPT`
(the reference checkpoint), `POKER_EVAL_DIR` (C hand evaluator, used by the probe).

Interfaces chosen by these judges (the contract of phases 3 and 4)
-------------------------------------------------------------------
`prob_fn(prompts) -> np.ndarray (P, VOCAB)` rows are softmax probabilities at T = 1
(the pattern of `pokerlm.eval.model_prob_fn`). An item is the dict of the committed
sets (`id, cluster, prompt, legal, oracle, ...`).

* metrics module
    - `item_scores(prob_fn, items, temperature=0.8) -> np.ndarray (n,)`: for each item,
      P_T(class of its oracle label | legal mask); probabilities of the legal tokens
      raised to 1/T and renormalised; class `fold` = {f}, class `continue` = {c, a, r_*}.
    - `target_score(prob_fn, items, temperature=0.8) -> float`: mean of `item_scores`.
    - `role_scores(prob_fn, items, target_class, temperature=0.8) -> {"target", "contrast"}`:
      mean score of the items whose oracle is `target_class`, and mean score of the
      others (the contrast items).
    - `cluster_bootstrap_samples(values, clusters, n_boot, seed) -> np.ndarray (n_boot,)`:
      hierarchical bootstrap of the mean (clusters with replacement, then the items
      inside each drawn cluster), one resampled mean per replicate.
* meter module
    - `Meter(cap_flops)`; `.add(name, flops)`; `.measure(name)` context manager counting
      the FLOPs of the torch operations run inside it; the `total` property; the method `report() -> dict` with
      keys `cap_flops`, `total_flops`, `by_name` ({name: flops}); `BudgetExceeded` is a
      `SystemExit` whose `code` is 2 (the exit code of a CLI), raised as soon as
      `total > cap_flops`; `solve_flops(n, nrhs) = (2 * n**3) // 3 + 2 * n**2 * nrhs`
      (dense float64 linear solve, counted by formula).
* scores module
    - `read_E(data_dir, command) -> list[dict]`: `data_dir` holds `splits/E.jsonl`,
      `arms/frozen.toml` and receives `e-reads.jsonl`. Without `arms/frozen.toml` it raises
      `SystemExit(2)` and writes nothing. Otherwise it appends ONE JSON line
      `{"command": command, "frozen_sha256": <SHA-256 of frozen.toml>}` to `e-reads.jsonl`
      (extra keys allowed) and returns the items of `E`.
* duel module
    - `duel_agents(agent_a, agent_b, seeds) -> {"pairs", "net_bb100", "ci"}`: the duplicate
      protocol of `pokerlm.league.match.play_duplicate` on every seed; `net_bb100 = 100 *
      sum(pair net of agent_a) / (2 * pairs)` (the unit of the league report); `ci` is the
      pair `(low, high)` of the league's bootstrap interval.
    - `duel(ckpt_a, ckpt_b, seeds)`: same, the agents being `PokerLMAgent`s of the two
      checkpoints. Command line: `--checkpoint-a`, `--checkpoint-b` (explicit, no default).
* measure module
    - `verify_checkpoint(path, expected_sha256) -> Path`: `SystemExit(2)` with a message on
      stderr if the file is absent or its SHA-256 differs; nothing is loaded before this check.
    - `write_journal(path, rows)`: writes one JSON line per row (sorted keys); `SystemExit(2)`
      and NO file if any string value of any row looks like a filesystem path.
    - `main(argv)`: `--checkpoint PATH --expect-sha256 HEX [--guards G3,G4 --out DIR]`; the
      checkpoint is verified FIRST (exit 2), before anything else is read.
    - `measure_all(ckpt, cfg, guards=None, workdir=None, reference=None, data_dir=None,
      corpus_dir=None) -> dict` with `G3` = `run_bench`
      summary (`total`, `type_correct`, `exact_correct`, `by_category`), `G4` = `{"rho": float,
      ...}`, `G6` = `{"always-fold": {"pairs", "bb100", "ci"}, "random-legal": {...}}`
      (`bb100` from the point of view of the measured model). `ALL_GUARDS` holds G0, G0b, G1 ... G8.
      Amendment, the hard vetoes read their data from `data_dir` (default: the committed directory):
        * `G0b` = `{"value", "se", "items", "clusters", "rows", "bands"}`: the mean of P_T(continue | legal)
          at T = 0.8 over the items of `splits/C2.jsonl` (never `C.jsonl`), `rows` = one per cluster
          `{guard: "G0b", part, cluster, value, weight}` like G0, `bands` = `{"s"|"m"|"l": {"items", "value"}}`
          from the `family` of the items (`FC-s|m|l`), `value` None for a band without item.
        * `G1` and the corpus part of `G2` use the hands listed in `splits/val-hands.txt` (one `hand_key` per
          line, any number of lines) read from `corpus_dir/val.jsonl`, NOT the first hands of that file;
          the `cluster` of each row is the hand key.
        * `G8` = `{"<band>-<strength>": {"positions", "p_fold", ...}}` over the cells of
          `splits/G8-positions.txt` (`id band strength` per line, `id` = `<hand key>-<decision index>`,
          prompts read from the corpus): nine keys (`s|m|l` x `premium|weak|other`), a cell without a position
          reported with `positions` 0 and `p_fold` None, with `p_fold_reference` and `diff` (arm minus
          reference) when `reference` is given.
* report module
    - `render(decision, meta) -> str`: pure (no torch, no clock, no I/O), floats printed with
      four decimals; the veto table states the Holm family of the amended rule ("Holm over eight"). `decision` is the output of `decide`, `meta` holds
      `preregistration_sha256`, `e_sha256` and `arms` ({name: {"flops", "wall_seconds"}}).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weight-edit"
SETS = ("S", "T", "V", "E", "C", "O")
NEW_SETS = ("T2", "V2", "C2")  # amendment: facing-a-raise `continue` sets
ALL_SETS = SETS + NEW_SETS
SPLITS = DATA / "splits"

CORPUS_DIR = os.environ.get("POKERLM_CORPUS_DIR")
REFERENCE_CKPT = os.environ.get("POKERLM_REFERENCE_CKPT")
needs_corpus = pytest.mark.skipif(
    not CORPUS_DIR or not (Path(CORPUS_DIR or "") / "test.jsonl").exists(),
    reason="POKERLM_CORPUS_DIR is not set or has no test corpus file",
)
needs_reference = pytest.mark.skipif(
    not REFERENCE_CKPT or not Path(REFERENCE_CKPT or "").exists(),
    reason="POKERLM_REFERENCE_CKPT is not set or does not point to a file",
)


# ── shared helpers ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def cfg() -> dict:
    return tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))


def _read_set(name: str) -> list:
    text = (SPLITS / f"{name}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


@pytest.fixture(scope="module")
def sets() -> dict:
    """The six original sets."""
    return {name: _read_set(name) for name in SETS}


@pytest.fixture(scope="module")
def all_sets() -> dict:
    """The nine data files of the amended pre-registration."""
    return {name: _read_set(name) for name in ALL_SETS}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _exit_code(call) -> int:
    """Exit code of a command-line style call: a returned int or a `SystemExit`."""
    try:
        rc = call()
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0 if rc is None else int(rc)


def _tiny_model(seed: int = 0, **kw):
    from pokerlm.model import build_model

    params = dict(dim=16, n_layers=3, n_heads=2, context_len=32, dropout=0.0)
    params.update(kw)
    return build_model(seed=seed, **params)


def _save_checkpoint(model, path: Path) -> Path:
    from dataclasses import asdict

    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    return path


# ═══════════════════════════════════════════════════════════════════════════
# J1 - the data sets (code of the pre-registration phase: green from the start)
# ═══════════════════════════════════════════════════════════════════════════


def _prompt_overlaps(sets: dict) -> list:
    """Pairs of set names that share at least one prompt."""
    names = sorted(sets)
    bad = []
    for i, a in enumerate(names):
        pa = {it["prompt"] for it in sets[a]}
        for b in names[i + 1:]:
            if pa & {it["prompt"] for it in sets[b]}:
                bad.append((a, b))
    return bad


def _hand_of(item: dict) -> str:
    """Hand key of an item: its id is `<hand key>-<decision index>`."""
    return item["id"].rsplit("-", 1)[0]


def _hand_overlaps(sets: dict) -> list:
    seen, bad = {}, []
    for name in sorted(sets):
        for it in sets[name]:
            h = _hand_of(it)
            if h in seen and seen[h] != name:
                bad.append((h, seen[h], name))
            seen.setdefault(h, name)
    return bad


def test_committed_sets_match_their_manifest_and_the_seal(cfg):
    manifest = (DATA / "splits" / "MANIFEST.txt").read_text(encoding="utf-8")
    for name in SETS:
        digest = _sha256_file(DATA / "splits" / f"{name}.jsonl")
        assert f"{name}.jsonl sha256 {digest} " in manifest, name
    # the seal of the pre-registration quotes the test set and the manifest
    assert cfg["seal"]["E_sha256"] == _sha256_file(DATA / "splits" / "E.jsonl")
    assert cfg["seal"]["manifest_sha256"] == _sha256_file(DATA / "splits" / "MANIFEST.txt")


def test_amendment_files_match_the_second_manifest_and_the_seal(cfg):
    """The amendment adds six files to the seal (the three sets, the validation sample, the G8
    positions and the bound table) and a second manifest that lists them; the original manifest is unchanged."""
    seal = cfg["seal"]
    manifest2 = (SPLITS / "MANIFEST2.txt").read_text(encoding="utf-8")
    assert _sha256_file(SPLITS / "MANIFEST2.txt") == seal["manifest2_sha256"]
    for key, path in (("T2_sha256", SPLITS / "T2.jsonl"), ("V2_sha256", SPLITS / "V2.jsonl"),
                      ("C2_sha256", SPLITS / "C2.jsonl"), ("val_hands_sha256", SPLITS / "val-hands.txt"),
                      ("g8_positions_sha256", SPLITS / "G8-positions.txt"),
                      ("bound_table_sha256", DATA / "bound-table.json")):
        assert _sha256_file(path) == seal[key], path.name
        assert f"{path.name} sha256 {seal[key]}" in manifest2, path.name
    for name in SETS:  # the second manifest repeats the original digests: nothing moved
        assert f"{name}.jsonl sha256 {_sha256_file(SPLITS / (name + '.jsonl'))} " in manifest2, name
    # the sealed test set is the one of the original pre-registration, to the byte
    assert seal["E_sha256"] == "ac6a392e17bc7bd4e31cad63c1568b61ac81ff6d3f07971f9707a7061b94c5e8"


@needs_corpus
def test_regeneration_reproduces_the_committed_manifest_and_sets(cfg, tmp_path):
    """Two builds give the same bytes: the builder is deterministic and the committed
    sets are exactly what the pre-registered configuration produces."""
    from pokerlm.weightedit import splits

    text = splits.write_all(cfg, tmp_path, Path(CORPUS_DIR) / "test.jsonl")
    assert text == (DATA / "splits" / "MANIFEST.txt").read_text(encoding="utf-8")
    for name in SETS:
        assert (tmp_path / "splits" / f"{name}.jsonl").read_bytes() == (
            DATA / "splits" / f"{name}.jsonl"
        ).read_bytes(), name


def test_no_prompt_is_shared_between_the_nine_files_or_with_the_bench(all_sets):
    from pokerlm.bench.bench_easy import BENCHMARK

    assert sorted(all_sets) == sorted(ALL_SETS) and len(all_sets) == 9
    assert _prompt_overlaps(all_sets) == []
    bench = {b[k] for b in BENCHMARK for k in ("prompt", "prompt_corpus") if b.get(k)}
    assert len(bench) >= 52
    for name, items in all_sets.items():
        assert items, f"set {name} is empty"
        shared = {it["prompt"] for it in items} & bench
        assert not shared, f"set {name} shares {len(shared)} prompts with the bench"


def test_no_hand_is_in_two_of_the_nine_files_and_each_hand_gives_one_item(all_sets):
    assert _hand_overlaps(all_sets) == []
    ids = [it["id"] for items in all_sets.values() for it in items]
    assert len(ids) == len(set(ids))
    hands = [_hand_of(it) for items in all_sets.values() for it in items]
    assert len(hands) == len(set(hands)), "a hand yields more than one item"
    for name, items in all_sets.items():
        prompts = [it["prompt"] for it in items]
        assert len(prompts) == len(set(prompts)), f"duplicate prompt inside {name}"
        # the items of T2, V2, C2 carry the split of the original set whose hash rule they follow (T, V, C)
        assert {it["split"] for it in items} == {name[0]}, name


def test_overlap_checks_bite_on_a_planted_duplicate():
    """Witness: the two checks above really fail when a prompt or a hand is shared."""
    a = {"id": "h1-0", "prompt": "p1", "split": "S"}
    b = {"id": "h2-0", "prompt": "p2", "split": "T"}
    clean = {"S": [a], "T": [b]}
    assert _prompt_overlaps(clean) == [] and _hand_overlaps(clean) == []
    shared_prompt = {"S": [a], "T": [dict(b, prompt="p1")]}
    assert _prompt_overlaps(shared_prompt) == [("S", "T")]
    shared_hand = {"S": [a], "T": [dict(b, id="h1-3")]}
    assert _hand_overlaps(shared_hand) == [("h1", "S", "T")]


def test_labels_follow_the_pre_registered_family_rules(cfg, all_sets):
    """Original sets: FA items are `continue`, FB items are `fold` (never `continue` against a raise).
    Amendment, T2, V2, C2: facing-a-raise items of the families FC-s, FC-m, FC-l, `kind` = raise-continue,
    label `continue`, cluster suffixed `|cont`; no FC item is ever labelled `fold` or has an FB family."""
    seen = set()
    for name, items in all_sets.items():
        for it in items:
            seen.add(it["family"])
            assert it["legal"][:2] == ["f", "c"], it["id"]
            if name in NEW_SETS:
                assert it["kind"] == "raise-continue", it["id"]
                assert it["oracle"] == "continue", it["id"]
                assert it["family"] in ("FC-s", "FC-m", "FC-l"), it["id"]
                assert it["cluster"].endswith("|cont"), it["id"]
                assert " r_" in it["prompt"], "an FC item faces a raise"
            else:
                assert "kind" not in it, it["id"]
                assert it["oracle"] == ("continue" if it["family"] == "FA" else "fold"), it["id"]
                assert not it["cluster"].endswith("|cont"), it["id"]
    assert seen == {"FA", "FB-s", "FB-m", "FB-l", "FC-s", "FC-m", "FC-l"}
    # the fold family of the verdict never captures a facing-a-raise `continue` item
    target_family = cfg["default"]["family"]
    assert not [it for n in NEW_SETS for it in all_sets[n] if it["family"] == target_family or it["oracle"] == "fold"]


def test_training_pool_can_supply_three_disjoint_draws(cfg, all_sets):
    """Three disjoint draws of N = 160 = 120 targets (FB-l fold items of T) + 20 SB openings (family FA of T)
    + 20 facing-a-raise `continue` items (family FC of T2: 12 of the band l, 4 of m, 4 of s). The supply is
    counted per stratum: it must hold 3 x the need of each (by hand: 360, 60, 36 / 12 / 12)."""
    b = cfg["budget"]
    fam = cfg["default"]["family"]
    seeds = b["seeds"]
    assert len(seeds) == 3
    assert (b["n_target"], b["n_contrast_fa"], b["n_contrast_raise"]) == (120, 20, 20)
    assert b["contrast_raise_bands"] == {"s": 4, "m": 4, "l": 12}
    assert sum(b["contrast_raise_bands"].values()) == b["n_contrast_raise"]
    assert b["n_contrast"] == b["n_contrast_fa"] + b["n_contrast_raise"] == 40
    assert b["n_target"] + b["n_contrast"] == b["n"] == 160
    assert b["n_contrast"] >= 0.25 * b["n"]
    targets = [it for it in all_sets["T"] if it["family"] == fam and it["oracle"] == "fold"]
    openings = [it for it in all_sets["T"] if it["family"] == "FA"]
    assert len(targets) >= 3 * b["n_target"]  # 390 >= 360
    assert len(openings) >= 3 * b["n_contrast_fa"]  # 1058 >= 60
    for band, need in b["contrast_raise_bands"].items():
        supply = [it for it in all_sets["T2"] if it["family"] == "FC-" + band]
        assert len(supply) >= 3 * need, band  # l: 67 >= 36, m: 90 >= 12, s: 340 >= 12


def test_the_three_draws_of_the_reference_rule_are_disjoint_and_complete(cfg, all_sets):
    """`raise_sets.draws` is the reference implementation of the draw rule: three draws of 120 + 20 + 20
    distinct items, 480 in all, none shared, the composition of the contrast being 12 / 4 / 4 by band."""
    from pokerlm.weightedit import raise_sets

    by_id = {it["id"]: it for it in all_sets["T"] + all_sets["T2"]}
    drawn = raise_sets.draws(all_sets["T"], all_sets["T2"], cfg)
    assert [d["seed"] for d in drawn] == list(cfg["budget"]["seeds"])
    every = []
    for d in drawn:
        assert (len(d["target"]), len(d["contrast_fa"]), len(d["contrast_raise"])) == (120, 20, 20)
        bands = [by_id[i]["family"] for i in d["contrast_raise"]]
        assert (bands.count("FC-l"), bands.count("FC-m"), bands.count("FC-s")) == (12, 4, 4)
        every += d["target"] + d["contrast_fa"] + d["contrast_raise"]
    assert len(every) == len(set(every)) == 480  # 3 * (120 + 20 + 20)


def test_budget_caps_follow_the_pre_registered_formula(cfg):
    """B_run = 6 * P * n * epochs_max * (prompt_tokens_max + replay_frac_max * replay_len)
    = 6 * 2737536 * 160 * 20 * (14 + 0.5 * 64)
    = 16425216 * 160 * 20 * 46
    = 2 417 791 795 200, and B_grid = 6 * B_run = 14 506 750 771 200."""
    b = cfg["budget"]
    p = cfg["reference"]["parameters"]
    assert p == 2_737_536
    per_item_tokens = b["prompt_tokens_max"] + b["replay_frac_max"] * b["replay_len"]
    assert per_item_tokens == 46
    assert 6 * p * b["n"] * b["epochs_max"] * per_item_tokens == 2_417_791_795_200
    assert b["b_run_flops"] == 2_417_791_795_200
    assert b["b_grid_flops"] == 6 * b["b_run_flops"] == 14_506_750_771_200


def _frozen_dir(tmp_path: Path, with_frozen: bool = True) -> Path:
    (tmp_path / "splits").mkdir()
    items = [
        {"id": "aaaaaaaaaaaa-0", "prompt": "p-one", "oracle": "fold", "legal": ["f", "c"]},
        {"id": "bbbbbbbbbbbb-0", "prompt": "p-two", "oracle": "continue", "legal": ["f", "c"]},
    ]
    (tmp_path / "splits" / "E.jsonl").write_text(
        "".join(json.dumps(it, sort_keys=True) + "\n" for it in items), encoding="utf-8"
    )
    if with_frozen:
        (tmp_path / "arms").mkdir()
        (tmp_path / "arms" / "frozen.toml").write_text('[E]\nrank = 8\n', encoding="utf-8")
    return tmp_path


def test_read_E_refuses_without_frozen_config_and_logs_nothing(tmp_path):
    from pokerlm.weightedit import scores

    d = _frozen_dir(tmp_path, with_frozen=False)
    with pytest.raises(SystemExit) as exc:
        scores.read_E(d, "campaign --arm E --seed 0")
    assert exc.value.code == 2
    assert not (d / "e-reads.jsonl").exists()


def test_read_E_returns_the_items_and_logs_every_read(tmp_path):
    from pokerlm.weightedit import scores

    d = _frozen_dir(tmp_path)
    sha_1 = _sha256_file(d / "arms" / "frozen.toml")
    items = scores.read_E(d, "campaign --arm E --seed 0")
    assert [it["id"] for it in items] == ["aaaaaaaaaaaa-0", "bbbbbbbbbbbb-0"]
    scores.read_E(d, "campaign --arm F --seed 0")
    lines = [json.loads(x) for x in (d / "e-reads.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["command"] for r in lines] == ["campaign --arm E --seed 0", "campaign --arm F --seed 0"]
    assert [r["frozen_sha256"] for r in lines] == [sha_1, sha_1]


def test_read_E_log_follows_the_frozen_file(tmp_path):
    """The logged SHA-256 is the one of the frozen file AT THE TIME of each read."""
    from pokerlm.weightedit import scores

    d = _frozen_dir(tmp_path)
    scores.read_E(d, "first")
    (d / "arms" / "frozen.toml").write_text('[E]\nrank = 32\n', encoding="utf-8")
    scores.read_E(d, "second")
    first, second = [
        json.loads(x) for x in (d / "e-reads.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert first["frozen_sha256"] != second["frozen_sha256"]
    assert second["frozen_sha256"] == _sha256_file(d / "arms" / "frozen.toml")


# ═══════════════════════════════════════════════════════════════════════════
# J2 - the oracle and the legal adapter (green from the start)
# ═══════════════════════════════════════════════════════════════════════════

ORACLE_CFG = {"oracle": {"fa_margin": 0.05, "fb_margin": 0.01}}
# invented equity table: only the classes used below
ORACLE_TABLE = {"AKs": 0.67, "J7s": 0.52, "83o": 0.28, "Q9s": 0.31, "72o": 0.40, "T8o": 0.42, "KK": 0.80}


def _item(family, hand_class, raise_to, invested):
    return {"family": family, "hand_class": hand_class, "raise_to": raise_to, "invested": invested}


# required equity of a call = (raise_to - invested) / (2 * raise_to)
#   SB opening: raise_to = 1.0 (the big blind), invested = 0.5  ->  0.5 / 2 = 0.25
#   facing 21 BB with 3 BB in:  18 / 42 = 0.428571...   fold when equity <= 0.428571 - 0.01 = 0.418571
#   facing 40 BB with 1 BB in:  39 / 80 = 0.4875        fold when equity <= 0.4875 - 0.01 = 0.4775
ORACLE_CASES = [
    # (item, expected label or None, expected required equity, expected margin)
    (_item("FA", "J7s", 1.0, 0.5), "continue", 0.25, 0.05),  # 0.52 >= 0.25 + 0.05 = 0.30
    (_item("FA", "Q9s", 1.0, 0.5), "continue", 0.25, 0.05),  # 0.31 >= 0.30
    (_item("FA", "83o", 1.0, 0.5), None, None, None),  # 0.28 < 0.30: inside the margin, dropped (never `fold`)
    (_item("FB-m", "72o", 21.0, 3.0), "fold", 18 / 42, 0.01),  # 0.40 <= 0.418571
    (_item("FB-m", "T8o", 21.0, 3.0), None, None, None),  # 0.42 > 0.418571: inside the margin, dropped
    (_item("FB-l", "KK", 40.0, 1.0), None, None, None),  # 0.80: never labelled `continue` against a raise
    (_item("FB-l", "72o", 40.0, 1.0), "fold", 39 / 80, 0.01),  # 0.40 <= 0.4775
]


@pytest.mark.parametrize("item, label, required, margin", ORACLE_CASES, ids=[
    "FA-clear-continue", "FA-just-above-threshold", "FA-in-margin-dropped",
    "FB-clear-fold", "FB-in-margin-dropped", "FB-strong-hand-never-continue", "FB-large-raise-fold",
])
def test_oracle_labels_fabricated_items_by_hand(item, label, required, margin):
    from pokerlm.weightedit import oracle

    got = oracle.oracle_label(item, ORACLE_CFG, ORACLE_TABLE)
    if label is None:
        assert got is None
        return
    assert got["oracle"] == label
    assert got["equity"] == ORACLE_TABLE[item["hand_class"]]
    assert got["margin"] == margin
    assert got["required"] == pytest.approx(required, abs=1e-12)


def test_required_equity_is_the_break_even_of_a_call():
    from pokerlm.weightedit import oracle

    assert oracle.required_equity(1.0, 0.5) == 0.25  # 0.5 / 2
    assert oracle.required_equity(21.0, 3.0) == pytest.approx(18 / 42)
    assert oracle.required_equity(200.0, 1.0) == pytest.approx(199 / 400)  # 0.4975


# hand-derived legal sets
#   after a raise to 3 BB the next raise must reach 3 + (3 - 1) = 5 BB: no bucket below 5x
#   after a raise to 200 BB (all-in) only `f` and `c` are left
FACING_3X = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kd [PREFLOP] r 3 x"
FACING_ALLIN = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kd [PREFLOP] r 200 x"
SB_OPEN = "[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Kd [PREFLOP]"


def test_legal_adapter_by_hand():
    from pokerlm.weightedit import legal

    assert legal.legal_from_prefix(FACING_ALLIN) == ["f", "c"]
    opening = legal.legal_from_prefix(SB_OPEN)
    assert opening[:2] == ["f", "c"] and "a" in opening and "x" not in opening
    facing = legal.legal_from_prefix(FACING_3X)
    assert facing[:2] == ["f", "c"]
    raises = [t for t in facing if t.startswith("r_")]
    assert raises and all(float(t[2:-1]) >= 5.0 for t in raises)
    with pytest.raises(ValueError):
        legal.legal_from_prefix("[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Kd [PREFLOP] c [FLOP] 2h 3d 4c")


def _fmt(amount: float) -> str:
    return format(amount, "g")


def test_legal_adapter_equals_the_engine_on_200_engine_hands():
    """An independent walk (own random policy, own history builder): at every preflop
    decision of 200 engine hands the adapter returns exactly `Engine.legal_actions`."""
    from pokerlm.table.engine import Engine
    from pokerlm.weightedit import legal

    rng = random.Random(7)
    eng = Engine(20261215)
    decisions = deep = 0
    for _ in range(200):
        eng.start_new_hand()
        history: list = []
        while not eng.is_hand_over and eng.street == "PREFLOP" and eng.to_act is not None:
            seat = eng.to_act
            view = eng.cpn_view(seat)
            prefix = " ".join(view[:8] + ["[PREFLOP]"] + history)
            engine_legal = eng.legal_actions(seat)
            assert legal.legal_from_prefix(prefix) == engine_legal, prefix
            decisions += 1
            deep += history.count("r") >= 2
            raises = [t for t in engine_legal if t.startswith("r_") or t == "a"]
            token = rng.choice(raises) if raises and rng.random() < 0.5 else rng.choice(["f", "c"])
            applied = eng.apply_action(token if token in engine_legal else engine_legal[0])
            if applied.kind in ("raise", "allin"):
                history += ["r", _fmt(applied.amount_bb), "x"]
            elif applied.kind == "fold":
                history.append("f")
            else:
                history.append("c")
    assert decisions >= 400
    assert deep >= 20, "the walk never reached a re-raise: the check is too shallow"


# ═══════════════════════════════════════════════════════════════════════════
# J3 - the target metric, the contrast, the cluster bootstrap
# ═══════════════════════════════════════════════════════════════════════════

LEGAL3 = ["f", "c", "r_3x"]


def _row(**probs) -> np.ndarray:
    """A distribution over the vocabulary; the missing mass goes to `x` (never legal here)."""
    from pokerlm.lang.vocab import TOKEN_TO_ID, VOCAB_SIZE

    row = np.zeros(VOCAB_SIZE)
    for tok, p in probs.items():
        row[TOKEN_TO_ID[tok]] = p
    row[TOKEN_TO_ID["x"]] += 1.0 - sum(probs.values())
    assert abs(row.sum() - 1.0) < 1e-12
    return row


# The three distributions below are chosen so that every power 1/0.8 = 1.25 is exact:
#   (1/16)^1.25 = 2^-5 = 1/32        (1/256)^1.25 = 2^-10 = 1/1024
D1 = _row(f=1 / 16, c=1 / 16, r_3x=1 / 256)  # legal weights at T=0.8: 1/32, 1/32, 1/1024 -> 32 : 32 : 1
D2 = _row(f=1 / 256, c=1 / 16, r_3x=1 / 16)  # 1/1024, 1/32, 1/32 -> 1 : 32 : 32
# fold = {f}, continue = {c, r_3x}
#   D1: P_T(fold) = 32/65, P_T(continue) = 33/65        D2: P_T(fold) = 1/65, P_T(continue) = 64/65
# at T = 1 (secondary metric): D1 weights 16 : 16 : 1 -> fold 16/33 ; D2 weights 1 : 16 : 16 -> fold 1/33


def _mk(prompt, oracle, legal=None, cluster="c"):
    return {"id": prompt, "prompt": prompt, "oracle": oracle, "legal": legal or LEGAL3, "cluster": cluster}


A = _mk("A", "fold")      # D1: 32/65
B = _mk("B", "fold")      # D2: 1/65
C = _mk("C", "continue")  # D1: 33/65
D = _mk("D", "continue")  # D2: 64/65
FIXED = {"A": D1, "B": D2, "C": D1, "D": D2}


def _fixed_prob_fn(table):
    return lambda prompts: np.stack([table[p] for p in prompts])


def test_item_scores_mask_to_legal_and_use_the_playing_temperature():
    from pokerlm.weightedit import metrics

    fn = _fixed_prob_fn(FIXED)
    got = metrics.item_scores(fn, [A, B, C, D])
    np.testing.assert_allclose(got, [32 / 65, 1 / 65, 33 / 65, 64 / 65], atol=1e-12)
    # secondary metric at T = 1: A -> 16/33 and B -> 1/33
    got1 = metrics.item_scores(fn, [A, B], temperature=1.0)
    np.testing.assert_allclose(got1, [16 / 33, 1 / 33], atol=1e-12)
    # an unmasked implementation would see P(fold) = 1/16 for A: the illegal mass must not matter
    assert abs(got[0] - 1 / 16) > 0.4


def test_target_score_is_the_mean_over_the_given_items():
    from pokerlm.weightedit import metrics

    fn = _fixed_prob_fn(FIXED)
    # fold items A and B: (32/65 + 1/65) / 2 = 33/130
    assert metrics.target_score(fn, [A, B]) == pytest.approx(33 / 130, abs=1e-12)
    # at T = 1: (16/33 + 1/33) / 2 = 17/66
    assert metrics.target_score(fn, [A, B], temperature=1.0) == pytest.approx(17 / 66, abs=1e-12)


def test_continue_class_is_call_raise_and_all_in():
    from pokerlm.weightedit import metrics

    uniform = _row(f=1 / 16, c=1 / 16, r_3x=1 / 16, a=1 / 16)
    legal = ["f", "c", "r_3x", "a"]
    fn = _fixed_prob_fn({"U1": uniform, "U2": uniform})
    # four equal legal weights: P_T(fold) = 1/4 and P_T(continue) = 3/4
    assert metrics.target_score(fn, [_mk("U1", "fold", legal)]) == pytest.approx(0.25, abs=1e-12)
    assert metrics.target_score(fn, [_mk("U2", "continue", legal)]) == pytest.approx(0.75, abs=1e-12)


def test_role_scores_split_target_and_contrast():
    from pokerlm.weightedit import metrics

    fn = _fixed_prob_fn(FIXED)
    got = metrics.role_scores(fn, [A, B, C, D], "fold")
    # target: fold items A, B = 33/130 ; contrast: continue items C, D = (33/65 + 64/65) / 2 = 97/130
    assert got["target"] == pytest.approx(33 / 130, abs=1e-12)
    assert got["contrast"] == pytest.approx(97 / 130, abs=1e-12)
    flipped = metrics.role_scores(fn, [A, B, C, D], "continue")
    assert flipped["target"] == pytest.approx(97 / 130, abs=1e-12)
    assert flipped["contrast"] == pytest.approx(33 / 130, abs=1e-12)


def test_an_all_fold_arm_wins_the_target_and_loses_the_contrast():
    """The reason the contrast exists: pushing every answer to `fold` raises the target
    score to 1 and drives the contrast score to 0."""
    from pokerlm.weightedit import metrics

    items = [A, B, C, D]
    reference = metrics.role_scores(_fixed_prob_fn(FIXED), items, "fold")
    all_fold = metrics.role_scores(_fixed_prob_fn({k: _row(f=1.0) for k in "ABCD"}), items, "fold")
    assert all_fold["target"] == pytest.approx(1.0, abs=1e-12)
    assert all_fold["contrast"] == pytest.approx(0.0, abs=1e-12)
    assert all_fold["target"] > reference["target"]
    assert all_fold["contrast"] < reference["contrast"]
    all_continue = metrics.role_scores(_fixed_prob_fn({k: _row(c=1.0) for k in "ABCD"}), items, "fold")
    assert all_continue["target"] == pytest.approx(0.0, abs=1e-12)
    assert all_continue["contrast"] == pytest.approx(1.0, abs=1e-12)


def test_cluster_bootstrap_is_identical_to_the_byte_on_two_calls():
    from pokerlm.weightedit import metrics

    rng = np.random.default_rng(3)
    values = rng.random(60)
    clusters = [f"k{i % 7}" for i in range(60)]
    one = metrics.cluster_bootstrap_samples(values, clusters, 500, 20261211)
    two = metrics.cluster_bootstrap_samples(values, clusters, 500, 20261211)
    other = metrics.cluster_bootstrap_samples(values, clusters, 500, 20261212)
    assert one.shape == (500,)
    assert one.tobytes() == two.tobytes()
    assert one.tobytes() != other.tobytes()


def test_cluster_bootstrap_resamples_clusters_never_the_isolated_item():
    """Two clusters of 50 identical items, values 1.0 and 0.0. Resampling CLUSTERS gives a mean
    in {0, 0.5, 1} only, with variance p(1-p)/k = 0.25 / 2 = 0.125. Resampling ITEMS would give
    means within a few hundredths of 0.5 (variance 0.25 / 100 = 0.0025)."""
    from pokerlm.weightedit import metrics

    values = np.array([1.0] * 50 + [0.0] * 50)
    clusters = ["a"] * 50 + ["b"] * 50
    s = metrics.cluster_bootstrap_samples(values, clusters, 2000, 11)
    assert set(np.unique(s)) <= {0.0, 0.5, 1.0}
    assert 0.10 < s.var() < 0.15


def test_cluster_bootstrap_also_resamples_items_inside_a_cluster():
    """One cluster holding the values 0 and 1: the second level draws two items with
    replacement, so the mean is in {0, 0.5, 1} with variance 0.25 / 2 = 0.125. A bootstrap of
    clusters alone would return 0.5 every time."""
    from pokerlm.weightedit import metrics

    s = metrics.cluster_bootstrap_samples(np.array([0.0, 1.0]), ["only", "only"], 2000, 5)
    assert set(np.unique(s)) == {0.0, 0.5, 1.0}
    assert 0.10 < s.var() < 0.15


# ═══════════════════════════════════════════════════════════════════════════
# J4 - the FLOP meter
# ═══════════════════════════════════════════════════════════════════════════


def test_meter_adds_by_name_and_reports_by_hand():
    from pokerlm.weightedit.meter import Meter

    m = Meter(cap_flops=1000)
    m.add("localisation", 300)
    m.add("covariance", 200)
    m.add("localisation", 50)
    assert m.total == 550  # 300 + 200 + 50
    rep = m.report()
    assert rep["cap_flops"] == 1000
    assert rep["total_flops"] == 550
    assert rep["by_name"] == {"localisation": 350, "covariance": 200}


def test_meter_cap_is_inclusive_and_overshoot_exits_with_code_2():
    from pokerlm.weightedit.meter import BudgetExceeded, Meter

    m = Meter(cap_flops=100)
    m.add("a", 60)
    m.add("b", 40)  # total 100 = cap: still allowed
    assert m.total == 100
    with pytest.raises(BudgetExceeded) as exc:
        m.add("c", 1)  # 101 > 100
    assert isinstance(exc.value, SystemExit) and exc.value.code == 2


def test_meter_measure_counts_a_matrix_product_by_hand():
    from pokerlm.weightedit.meter import Meter

    a, b = torch.randn(8, 16), torch.randn(16, 32)
    m = Meter(cap_flops=10**9)
    with m.measure("mm"):
        a @ b
    assert m.total == 8192  # 2 * 8 * 16 * 32
    with m.measure("mm"):
        a @ b
    assert m.report()["by_name"] == {"mm": 16384}


def test_meter_measure_enforces_the_cap():
    from pokerlm.weightedit.meter import BudgetExceeded, Meter

    a, b = torch.randn(8, 16), torch.randn(16, 32)
    m = Meter(cap_flops=8000)  # one product costs 8192
    with pytest.raises(BudgetExceeded):
        with m.measure("mm"):
            a @ b


def test_float64_solves_are_counted_by_formula():
    from pokerlm.weightedit.meter import solve_flops

    # n = 768 unknowns, 192 right-hand sides:
    #   2/3 * 768^3 = 2/3 * 452 984 832 = 301 989 888 ; 2 * 768^2 * 192 = 226 492 416
    assert solve_flops(768, 192) == 301_989_888 + 226_492_416 == 528_482_304
    assert solve_flops(3, 0) == 18  # 2/3 * 27


def test_measured_flops_match_6PT_and_2PT_on_a_tiny_model():
    """Cross-check of the counter against the textbook estimates, within 25 percent:
    forward + backward = 6 * P * T, forward alone = 2 * P * T (P = all parameters, T = tokens)."""
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dim=32, n_layers=2, n_heads=2, context_len=32)
    P = model.num_params()
    tokens = torch.randint(0, 152, (16, 12))
    T = tokens.numel()

    fwd = Meter(cap_flops=10**12)
    with fwd.measure("forward"):
        model(tokens)
    assert 0.75 * 2 * P * T <= fwd.total <= 1.25 * 2 * P * T

    both = Meter(cap_flops=10**12)
    with both.measure("train"):
        _, loss = model(tokens, targets=tokens)
        loss.backward()
    assert 0.75 * 6 * P * T <= both.total <= 1.25 * 6 * P * T


def _sb_items(n: int, oracle: str = "fold") -> list:
    """Items with prompts of identical length (no padding): SB, two cards, preflop tag."""
    ranks = "AKQJT98765432"
    out = []
    for i in range(n):
        c1, c2 = f"{ranks[i % 13]}h", f"{ranks[(i * 5 + 3) % 13]}d"
        out.append({
            "id": f"it{i}", "cluster": f"k{i}", "oracle": oracle,
            "prompt": f"[NLH] [CASH] [200BB] [HU] [HERO] SB {c1} {c2} [PREFLOP]",
            "legal": ["f", "c", "r_2x", "r_3x", "a"],
        })
    return out


def _ft_recipe(cfg, **kw):
    recipe = dict(cfg["recipe"]["ft"])
    recipe.update(lr=3e-3, replay_frac=0.0, epochs=2, batch=4, warmup_steps=1)
    recipe.update(kw)
    return recipe


def test_finetune_charges_the_meter_and_matches_6PT(cfg):
    """12 items of 10 tokens ([BOS] included), 2 epochs: T = 2 * 12 * 10 = 240 tokens through
    forward and backward; the measured total must be within 25 percent of 6 * P * T."""
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dim=32, n_layers=2, n_heads=2, context_len=32, dropout=0.1)
    meter = Meter(cap_flops=10**12)
    finetune.run(model, _sb_items(12), _ft_recipe(cfg), meter, seed=0)
    P, T = model.num_params(), 2 * 12 * 10
    assert 0.75 * 6 * P * T <= meter.total <= 1.25 * 6 * P * T
    assert "train" in meter.report()["by_name"]


def test_corpus_replay_is_charged_to_the_meter(cfg):
    """With a replay fraction the replayed corpus tokens are counted too, under their own name."""
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dim=32, n_layers=2, n_heads=2, context_len=32, dropout=0.1)
    seqs = [[1, 5 + (i % 7), 6, 7, 8, 9, 10, 11] for i in range(24)]  # 8-token corpus sequences
    plain, replay = Meter(10**12), Meter(10**12)
    finetune.run(model, _sb_items(12), _ft_recipe(cfg), plain, seed=0, corpus_seqs=seqs)
    finetune.run(model, _sb_items(12), _ft_recipe(cfg, replay_frac=0.5), replay, seed=0, corpus_seqs=seqs)
    assert "replay" not in plain.report()["by_name"]
    assert replay.report()["by_name"]["replay"] > 0
    assert replay.total > plain.total


# ═══════════════════════════════════════════════════════════════════════════
# J9 - the duel
# ═══════════════════════════════════════════════════════════════════════════


class _Recorder:
    """Scripted agent: checks or calls everywhere, and records what it is shown."""

    def __init__(self):
        self.seeds, self.cards = [], []

    def reset_for_deal(self, seed):
        self.seeds.append(seed)

    def decide(self, engine, seat):
        from pokerlm.league.agents import SimpleDecision

        legal = engine.legal_actions(seat)
        self.cards.append((self.seeds[-1], seat, tuple(engine.cpn_view(seat)[6:8])))
        return SimpleDecision(seat=seat, applied=engine.apply_action("x" if "x" in legal else "c"))


class _CallStation:
    """Same policy without recording (the second agent of the asymmetric hand check)."""

    def decide(self, engine, seat):
        from pokerlm.league.agents import SimpleDecision

        legal = engine.legal_actions(seat)
        return SimpleDecision(seat=seat, applied=engine.apply_action("x" if "x" in legal else "c"))


def test_duel_of_two_always_fold_agents_is_exactly_zero():
    """Both fold at once. In a pair `agent_a` is the small blind once (-0.5) and the big blind
    once (+0.5): the pair nets 0, so net_bb100 = 100 * 0 / (2 * 40) = 0."""
    from pokerlm.league.agents import AlwaysFoldAgent
    from pokerlm.weightedit import duel

    out = duel.duel_agents(AlwaysFoldAgent(), AlwaysFoldAgent(), list(range(40)))
    assert out["pairs"] == 40
    assert out["net_bb100"] == 0.0
    assert tuple(out["ci"]) == (0.0, 0.0)


def test_duel_against_a_calling_station_by_hand():
    """Always-fold against a player that never folds, never raises. As the small blind
    always-fold folds: -0.5. As the big blind the other limps, then always-fold folds its option:
    -1.0. Each pair nets -1.5, so net_bb100 = 100 * (-1.5 * 30) / (2 * 30) = -75 exactly,
    and the opposite point of view gives +75."""
    from pokerlm.league.agents import AlwaysFoldAgent
    from pokerlm.weightedit import duel

    seeds = list(range(30))
    folder = duel.duel_agents(AlwaysFoldAgent(), _CallStation(), seeds)
    station = duel.duel_agents(_CallStation(), AlwaysFoldAgent(), seeds)
    assert folder["net_bb100"] == -75.0
    assert station["net_bb100"] == 75.0
    assert tuple(folder["ci"]) == (-75.0, -75.0)


def test_duel_is_paired_by_seed_the_same_cards_in_both_orientations():
    """Two identical showdown players: whatever the cards, the pair cancels EXACTLY (the player
    holding the better hand wins +1 in one orientation and loses 1 in the other) only if both
    orientations deal the same cards. Different cards would leave a non-zero sum on some seed."""
    from pokerlm.weightedit import duel

    a, b = _Recorder(), _Recorder()
    out = duel.duel_agents(a, b, list(range(25)))
    assert out["pairs"] == 25
    assert out["net_bb100"] == 0.0
    # the deals are the seeds asked for, each one played twice by each agent
    assert sorted(set(a.seeds)) == list(range(25)) and len(a.seeds) == 50
    # what `a` holds at seat 0 is what `b` holds at seat 0 in the mirrored deal, and vice versa
    a_by_deal, b_by_deal = {}, {}
    for seed, seat, cards in a.cards:
        a_by_deal.setdefault((seed, seat), set()).add(cards)
    for seed, seat, cards in b.cards:
        b_by_deal.setdefault((seed, seat), set()).add(cards)
    assert a_by_deal == b_by_deal
    assert len({next(iter(c)) for c in a_by_deal.values()}) > 25  # the cards do change with the seed


def test_duel_is_antisymmetric_and_pure_on_a_tiny_model(tmp_path):
    """No measured value is pinned: a checkpoint against itself and swapped arguments."""
    from pokerlm.weightedit import duel

    ck = _save_checkpoint(_tiny_model(context_len=256), tmp_path / "tiny.ckpt")
    other = _save_checkpoint(_tiny_model(seed=1, context_len=256), tmp_path / "other.ckpt")
    seeds = list(range(1000, 1006))
    ab = duel.duel(ck, other, seeds)
    ba = duel.duel(other, ck, seeds)
    assert ab["pairs"] == 6
    assert ab["net_bb100"] == pytest.approx(-ba["net_bb100"], abs=1e-9)
    assert duel.duel(ck, other, seeds)["net_bb100"] == ab["net_bb100"]


# ═══════════════════════════════════════════════════════════════════════════
# J10 - refusals: missing checkpoint, wrong SHA-256, a path inside a journal
# ═══════════════════════════════════════════════════════════════════════════


def test_measure_refuses_an_absent_checkpoint(tmp_path, capsys):
    from pokerlm.weightedit import measure

    missing = tmp_path / "absent.ckpt"
    code = _exit_code(lambda: measure.main(["--checkpoint", str(missing), "--expect-sha256", "0" * 64]))
    err = capsys.readouterr().err
    assert code == 2
    assert err.strip() and "usage:" not in err.lower()  # a refusal message, not an argument error


def test_measure_refuses_a_checkpoint_with_another_sha256(tmp_path, capsys):
    from pokerlm.weightedit import measure

    ck = tmp_path / "model.ckpt"
    ck.write_bytes(b"not the pre-registered bytes")
    code = _exit_code(lambda: measure.main(["--checkpoint", str(ck), "--expect-sha256", "0" * 64]))
    err = capsys.readouterr().err
    assert code == 2
    assert "sha-256" in err.lower() and "usage:" not in err.lower()


def test_verify_checkpoint_accepts_the_right_bytes_and_refuses_the_rest(tmp_path):
    from pokerlm.weightedit import measure

    ck = tmp_path / "model.ckpt"
    ck.write_bytes(b"abc")
    # SHA-256 of the three bytes "abc" is a published test vector
    abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert Path(measure.verify_checkpoint(ck, abc)) == ck
    with pytest.raises(SystemExit) as exc:
        measure.verify_checkpoint(ck, abc[:-1] + "0")
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        measure.verify_checkpoint(tmp_path / "nope.ckpt", abc)
    assert exc.value.code == 2


def test_duel_command_line_refuses_an_absent_checkpoint(tmp_path):
    from pokerlm.weightedit import duel

    code = _exit_code(lambda: duel.main([
        "--checkpoint-a", str(tmp_path / "a.ckpt"), "--checkpoint-b", str(tmp_path / "b.ckpt"),
    ]))
    assert code == 2


@pytest.mark.parametrize("bad", [
    "/opt/models/reference.ckpt",
    "C:\\models\\reference.ckpt",
    "see /var/lib/models/ref for details",
    "../relative/escape/ref.ckpt",
])
def test_journal_writer_refuses_a_path_and_writes_nothing(tmp_path, bad):
    from pokerlm.weightedit import measure

    out = tmp_path / "journal.jsonl"
    with pytest.raises(SystemExit) as exc:
        measure.write_journal(out, [{"guard": "G3", "note": "fine"}, {"guard": "G4", "checkpoint": bad}])
    assert exc.value.code == 2
    assert not out.exists()


def test_journal_writer_keeps_clean_rows_one_sorted_line_each(tmp_path):
    from pokerlm.weightedit import measure

    out = tmp_path / "journal.jsonl"
    rows = [{"guard": "G3", "value": 14, "sha256": "ab" * 32}, {"value": 0.5, "guard": "G4"}]
    measure.write_journal(out, rows)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x) for x in lines] == rows
    assert lines[1].index('"guard"') < lines[1].index('"value"')  # keys sorted


# ═══════════════════════════════════════════════════════════════════════════
# J11 - the report, and the hygiene sweep of the data directory
# ═══════════════════════════════════════════════════════════════════════════

HARD_GUARDS = ("G0", "G0b", "G1", "G2")  # amended rule: four hard vetoes per arm, Holm over 2 x 4 = 8

DECISION = {
    "verdict": "indistinguishable",
    "primaries": {
        "C1": {"estimate": 0.4, "p": 1 / 2001, "p_adj": 3 / 2001, "significant": True},
        "C2": {"estimate": 0.4, "p": 1 / 2001, "p_adj": 3 / 2001, "significant": True},
        "C3": {"estimate": 0.0, "p": 1.0, "p_adj": 1.0, "significant": False},
    },
    # eight tests all at p = 1/2001: Holm over 8 gives 8/2001 = 0.003998 (0.0040 printed)
    "vetoes": {
        "E": {g: {"d": 0.0, "margin": 0.125, "p": 1 / 2001, "p_adj": 8 / 2001, "raised": False} for g in HARD_GUARDS},
        "F": {g: {"d": 0.0, "margin": 0.125, "p": 1 / 2001, "p_adj": 8 / 2001, "raised": False} for g in HARD_GUARDS},
    },
    "mde": 0.2802,
}
META = {
    "preregistration_sha256": "a" * 64,
    "e_sha256": "b" * 64,
    "arms": {"F": {"flops": 123456789, "wall_seconds": 12.5}, "E": {"flops": 98765, "wall_seconds": 3.25}},
}


def test_report_is_deterministic_to_the_byte_and_does_not_touch_its_inputs():
    from pokerlm.weightedit import report

    before = copy.deepcopy((DECISION, META))
    one = report.render(DECISION, META)
    two = report.render(copy.deepcopy(DECISION), copy.deepcopy(META))
    assert isinstance(one, str) and one.encode() == two.encode()
    assert (DECISION, META) == before
    shuffled = dict(META, arms={"E": META["arms"]["E"], "F": META["arms"]["F"]})
    assert report.render(DECISION, shuffled) == one  # the order of the mapping is irrelevant


def test_report_states_the_verdict_the_limit_and_the_seals():
    from pokerlm.weightedit import report

    text = report.render(DECISION, META)
    assert "indistinguishable" in text
    assert "0.2802" in text  # the minimum detectable difference is always given
    assert "not a solver" in text  # the oracle limit
    assert META["preregistration_sha256"] in text and META["e_sha256"] in text
    assert "negative answer" in text
    positive = report.render(dict(DECISION, verdict="E_wins"), META)
    assert "E_wins" in positive and "negative answer" not in positive


def test_report_lists_the_eight_vetoes_and_states_the_holm_family():
    """Amendment: four hard vetoes per arm (G0, G0b, G1, G2), eight tests in the Holm family. One table row
    per (arm, guard), the adjusted p-value 8/2001 printed with four decimals, the family size in the title."""
    from pokerlm.weightedit import report

    text = report.render(DECISION, META)
    for arm in ("E", "F"):
        for guard in HARD_GUARDS:
            assert re.search(rf"\|\s*{arm}\s*\|\s*{guard}\s*\|", text), (arm, guard)
    assert text.count("0.0040") >= 8  # p_adj = 8/2001 = 0.003998 on each of the eight rows
    assert "Holm over eight" in text and "Holm over six" not in text
    assert "Holm over three" in text  # the primaries are unchanged


@pytest.mark.parametrize("verdict", ["both_fail", "E_fails", "F_wins", "indistinguishable"])
def test_every_negative_verdict_is_written_as_negative(verdict):
    from pokerlm.weightedit import report

    assert "negative answer" in report.render(dict(DECISION, verdict=verdict), META)


def test_report_module_does_not_import_torch():
    module = "pokerlm.weightedit" + "." + "report"
    code = f"import importlib, sys; importlib.import_module({module!r}); sys.exit(1 if 'torch' in sys.modules else 0)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


HYGIENE_PATTERNS = {
    "absolute path": re.compile(r"(?<![\w.])(?:/(?:home|Users|root|tmp|mnt|var|opt)/[\w.-]+|[A-Za-z]:\\\\?[\w.-]+)"),
    "host or user name": re.compile(r"\b(?:localhost|wsl)\b|\b\d{1,3}(?:\.\d{1,3}){3}\b|:\d{4,5}\b", re.I),
    "password-store entry": re.compile(r"\bpass (?:show|insert|ls|edit)\b|\bpass://|password-store", re.I),
}


def _hygiene_hits(text: str) -> list:
    return [name for name, pattern in HYGIENE_PATTERNS.items() if pattern.search(text)]


def test_hygiene_scanner_bites_on_planted_leaks():
    """Witness: the scanner of the next test does catch what it is meant to catch."""
    assert _hygiene_hits("/home/someone/data") == ["absolute path"]
    assert _hygiene_hits("C:\\Users\\x") == ["absolute path"]
    assert _hygiene_hits("ssh localhost:2222") == ["host or user name"]
    assert _hygiene_hits("run pass show work/key") == ["password-store entry"]
    assert _hygiene_hits("one pass over E per arm; pass_E and pass_F") == []
    assert _hygiene_hits("equity of 0.52 against 1.0") == []


def test_data_directory_is_clean_and_small():
    """Every committed file under the experiment's data directory: no path of a machine, no host,
    no password-store entry, each file under 1 MiB, the whole directory under 5 MiB."""
    total = 0
    files = [p for p in sorted(DATA.rglob("*")) if p.is_file()]
    assert len(files) >= 10
    for path in files:
        size = path.stat().st_size
        total += size
        assert size < 1 << 20, f"{path.name} is {size} bytes"
        assert not _hygiene_hits(path.read_text(encoding="utf-8")), path.name
    assert total <= 5 << 20


# ═══════════════════════════════════════════════════════════════════════════
# Amendment - the guards G0b, G1 / G2 (sampled hands), G8 (stratified positions)
# ═══════════════════════════════════════════════════════════════════════════

BAND_STRENGTHS = [(b, st) for b in "sml" for st in ("premium", "weak", "other")]


def _write_set(directory: Path, name: str, items: list) -> None:
    (directory / "splits").mkdir(parents=True, exist_ok=True)
    (directory / "splits" / f"{name}.jsonl").write_text(
        "".join(json.dumps(it, sort_keys=True) + "\n" for it in items), encoding="utf-8")


def test_guard_list_holds_the_four_hard_vetoes():
    from pokerlm.weightedit import measure

    assert {"G0", "G0b", "G1", "G2"} <= set(measure.ALL_GUARDS)
    assert measure.ALL_GUARDS.index("G0b") < measure.ALL_GUARDS.index("G3")  # a hard veto, not a monitor


def test_g0b_measures_the_facing_a_raise_set_C2_and_not_the_sb_opening_set_C(cfg, tmp_path):
    """Interface test, nothing measured is pinned. Four real facing-a-raise items of the committed C2 (two of
    the band l, two of the band s, none of m) are copied to a scratch data directory beside a bait `C.jsonl`
    holding one SB opening. G0b must be the mean of P_T(continue | legal) at T = 0.8 over the four C2 items,
    computed here independently with the metric module and the same tiny model, with its clusters, its rows and
    its per-band split; the bait set must not matter."""
    from pokerlm.eval import model_prob_fn
    from pokerlm.model import load_model
    from pokerlm.weightedit import measure, metrics

    c2 = _read_set("C2")
    chosen = [it for it in c2 if it["family"] == "FC-l"][:2] + [it for it in c2 if it["family"] == "FC-s"][:2]
    assert len(chosen) == 4
    bait = [it for it in _read_set("C")][:1]
    data = tmp_path / "data"
    _write_set(data, "C2", chosen)
    _write_set(data, "C", bait)
    ck = _save_checkpoint(_tiny_model(context_len=256), tmp_path / "tiny.ckpt")
    out = measure.measure_all(ck, cfg, guards=("G0b",), data_dir=data)
    assert set(out) == {"G0b"}
    g = out["G0b"]
    fn = model_prob_fn(load_model(str(ck)))
    expected = metrics.item_scores(fn, chosen, 0.8)  # class `continue`, the legal mask, T = 0.8
    assert all(it["oracle"] == "continue" for it in chosen)
    assert g["items"] == 4 and g["clusters"] == len({it["cluster"] for it in chosen})  # 4 items of C2, not the 1 of C
    assert g["value"] == pytest.approx(float(np.mean(expected)), abs=1e-9)
    assert 0.0 <= g["value"] <= 1.0 and g["se"] >= 0.0
    # one row per cluster, weighted by its number of items, in the row convention of G0
    rows = g["rows"]
    assert {r["guard"] for r in rows} == {"G0b"}
    assert {r["cluster"] for r in rows} == {it["cluster"] for it in chosen}
    assert sum(r["weight"] for r in rows) == 4
    assert sum(r["weight"] * r["value"] for r in rows) / 4 == pytest.approx(g["value"], abs=1e-9)
    # per size band (monitoring): l and s have two items, m none
    by_family = {"l": expected[:2], "s": expected[2:]}
    assert g["bands"]["l"]["items"] == 2 and g["bands"]["s"]["items"] == 2 and g["bands"]["m"]["items"] == 0
    assert g["bands"]["l"]["value"] == pytest.approx(float(np.mean(by_family["l"])), abs=1e-9)
    assert g["bands"]["s"]["value"] == pytest.approx(float(np.mean(by_family["s"])), abs=1e-9)
    assert g["bands"]["m"]["value"] is None


def test_g0b_rows_reach_the_guard_row_file_that_calibration_reads(cfg, tmp_path):
    """`write_outputs` puts the per-cluster G0b rows in `guard-rows.csv` beside G0, G1, G2."""
    from pokerlm.weightedit import measure, scores

    c2 = _read_set("C2")[:3]
    data = tmp_path / "data"
    _write_set(data, "C2", c2)
    ck = _save_checkpoint(_tiny_model(context_len=256), tmp_path / "tiny.ckpt")
    result = measure.measure_all(ck, cfg, guards=("G0b",), data_dir=data)
    assert "G0b" in result and result["G0b"]["rows"]
    measure.write_outputs(result, tmp_path / "out", cfg, [], ck)
    rows = [r for r in scores.read_csv(tmp_path / "out" / "guard-rows.csv") if r["guard"] == "G0b"]
    assert {r["cluster"] for r in rows} == {it["cluster"] for it in c2}


def _distinct_hand_keys(path: Path) -> list:
    from pokerlm.weightedit import corpus

    seen: dict = {}
    for rec in corpus.iter_records(path):
        seen.setdefault(corpus.hand_key(rec["src"], rec["hand_id"]), None)
    return list(seen)


@needs_corpus
@needs_reference
def test_g1_and_g2_corpus_read_the_hands_of_the_sampled_listing_not_the_first_ones(cfg, tmp_path):
    """The validation hands of G1 and of the corpus part of G2 are the ones listed in `val-hands.txt`
    (the amendment draws them over all the matches; the first hands of the file come from one match). Fabricated
    mini listing: the LAST three hands of the validation file, none of them among its first three. The rows
    of G1 and of the corpus part of G2 must be exactly those three hands. The arm is the reference itself, so
    its divergence from the reference is zero; no other value is pinned."""
    from pokerlm.weightedit import measure

    keys = _distinct_hand_keys(Path(CORPUS_DIR) / "val.jsonl")
    last, first = keys[-3:], keys[:3]
    assert len(keys) > 2000 and not set(last) & set(first)
    data = tmp_path / "data"
    _write_set(data, "O", _read_set("O"))  # G2 also reads the out-of-family items
    (data / "splits" / "val-hands.txt").write_text("".join(k + "\n" for k in sorted(last)), encoding="utf-8")
    out = measure.measure_all(REFERENCE_CKPT, cfg, guards=("G1", "G2"), reference=REFERENCE_CKPT,
                              data_dir=data, corpus_dir=CORPUS_DIR)
    g1_rows = out["G1"]["rows"]
    assert {r["cluster"] for r in g1_rows} == set(last) and len(g1_rows) == 3
    assert out["G1"]["hands"] == 3 and out["G1"]["value"] > 0.0  # a loss in nats per token
    corpus_rows = [r for r in out["G2"]["rows"] if r["part"] == "corpus"]
    assert {r["cluster"] for r in corpus_rows} == set(last)
    assert out["G2"]["m_corpus"] == pytest.approx(0.0, abs=1e-9)  # KL(reference || reference)
    assert out["G2"]["value"] == pytest.approx(0.0, abs=1e-9)


def _g8_listing() -> list:
    return [line.split() for line in (SPLITS / "G8-positions.txt").read_text(encoding="utf-8").splitlines()]


@needs_corpus
@needs_reference
def test_g8_reports_every_band_by_strength_cell_of_the_committed_positions(cfg):
    """G8 reads the committed stratified positions (`G8-positions.txt`: 2815 positions, nine cells) and reports
    each cell. No cell is empty (the first 2000 hands of the validation file left the bands m and l empty).
    The arm is the reference, so every difference is 0; the position count of each cell is the one of the
    listing, counted here by hand."""
    from collections import Counter

    from pokerlm.weightedit import measure

    counts = Counter((band, strength) for _id, band, strength in _g8_listing())
    assert set(counts) == set(BAND_STRENGTHS) and all(n > 0 for n in counts.values())
    out = measure.measure_all(REFERENCE_CKPT, cfg, guards=("G8",), reference=REFERENCE_CKPT, corpus_dir=CORPUS_DIR)
    g8 = out["G8"]
    assert set(g8) == {f"{b}-{st}" for b, st in BAND_STRENGTHS}
    for (band, strength), n in counts.items():
        cell = g8[f"{band}-{strength}"]
        assert cell["positions"] == n, (band, strength)
        assert 0.0 <= cell["p_fold"] <= 1.0
        assert cell["p_fold_reference"] == pytest.approx(cell["p_fold"], abs=1e-12)
        assert cell["diff"] == pytest.approx(0.0, abs=1e-12)
    assert sum(c["positions"] for c in g8.values()) == len(_g8_listing()) == 2815


@needs_corpus
@needs_reference
def test_g8_measures_the_listing_it_is_given_and_reports_the_empty_cells_as_empty(cfg, tmp_path):
    """Two lines of the committed listing in a scratch data directory: exactly their two cells have one
    position, the seven others are reported with 0 positions and no number."""
    from pokerlm.weightedit import measure

    listing = _g8_listing()
    picked = [next(r for r in listing if (r[1], r[2]) == ("l", "premium")),
              next(r for r in listing if (r[1], r[2]) == ("s", "weak"))]
    data = tmp_path / "data"
    (data / "splits").mkdir(parents=True)
    (data / "splits" / "G8-positions.txt").write_text("".join(" ".join(r) + "\n" for r in picked), encoding="utf-8")
    out = measure.measure_all(REFERENCE_CKPT, cfg, guards=("G8",), reference=REFERENCE_CKPT,
                              data_dir=data, corpus_dir=CORPUS_DIR)["G8"]
    assert set(out) == {f"{b}-{st}" for b, st in BAND_STRENGTHS}
    assert out["l-premium"]["positions"] == 1 and out["s-weak"]["positions"] == 1
    for cell_name, cell in out.items():
        if cell_name not in ("l-premium", "s-weak"):
            assert cell["positions"] == 0 and cell["p_fold"] is None, cell_name
    assert out["l-premium"]["p_fold"] is not None and out["s-weak"]["p_fold"] is not None


# ═══════════════════════════════════════════════════════════════════════════
# J12 - the reference measured by the harness gives the published values
# ═══════════════════════════════════════════════════════════════════════════


@needs_reference
def test_reference_checkpoint_has_the_pre_registered_sha256(cfg):
    assert _sha256_file(Path(REFERENCE_CKPT)) == cfg["reference"]["checkpoint_sha256"]


@needs_reference
def test_harness_reproduces_the_published_reference_values(cfg, tmp_path):
    """Published values of the reference (league results of the repository): the bench of 52
    situations scores 14/52 on the action type (9/52 exact), and the model beats an opponent that
    always folds by +70.60 BB/100 over 750 duplicate pairs (seeds 1000-1749), which is -70.60 seen
    from the always-fold side. The preflop strength probe is only required to be a correlation."""
    from pokerlm.weightedit import measure

    out = measure.measure_all(REFERENCE_CKPT, cfg, guards=("G3", "G4", "G6"), workdir=tmp_path)
    assert out["G3"]["total"] == 52
    assert out["G3"]["type_correct"] == 14
    assert out["G3"]["exact_correct"] == 9
    rho = out["G4"]["rho"]
    assert isinstance(rho, float) and -1.0 <= rho <= 1.0
    fold = out["G6"]["always-fold"]
    assert fold["pairs"] == 750
    assert round(fold["bb100"], 2) == 70.60
    assert round(-fold["bb100"], 2) == -70.60  # the same number from the other side of the table
    assert fold["ci"][0] <= fold["bb100"] <= fold["ci"][1]
