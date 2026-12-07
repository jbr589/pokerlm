"""Amendment of the weight-editing pre-registration: bound table, facing-a-raise `continue` sets
(T2, V2, C2), the three draws, the validation sample.

Everything but the two rebuild tests reads only committed files (no corpus, no model). The rebuild
tests need the corpus directory in `POKERLM_CORPUS_DIR` and are skipped without it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from pathlib import Path

import pytest

from pokerlm.weightedit import bounds, oracle, raise_sets, splits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weight-edit"
SPLITS = DATA / "splits"
ORIGINAL = ("S", "T", "V", "E", "C", "O")
NEW = ("T2", "V2", "C2")
CORPUS = os.environ.get("POKERLM_CORPUS_DIR")
needs_corpus = pytest.mark.skipif(not CORPUS or not (Path(CORPUS) / "val.jsonl").exists(),
                                  reason="POKERLM_CORPUS_DIR not set")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(name: str) -> list:
    return [json.loads(line) for line in (SPLITS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def cfg() -> dict:
    return tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sets() -> dict:
    return {n: _load(n) for n in ORIGINAL + NEW}


# ── the bound ──────────────────────────────────────────────────────────────────

def test_lower_q_is_the_mean_of_the_lowest_combinations():
    rows = [("a", 1, 0.2, ""), ("b", 2, 0.5, ""), ("c", 1, 0.9, "")]
    assert bounds.lower_q(rows, 0.5) == pytest.approx((0.2 + 0.5) / 2)          # 2 of 4 combinations
    assert bounds.lower_q(rows, 0.125) == pytest.approx(0.2)                    # half of the lowest one
    assert bounds.lower_q(rows, 0.375) == pytest.approx((0.2 + 0.5 * 0.5) / 1.5)  # the boundary one is fractional
    assert bounds.lower_q(rows, 1.0) == pytest.approx(bounds.mean_equity(rows)) == pytest.approx(0.525)
    assert bounds.lower_q(rows[::-1], 0.5) == bounds.lower_q(rows, 0.5)         # order of the rows is irrelevant


def test_bound_table_is_committed_sealed_and_consistent(cfg):
    t = json.loads((DATA / "bound-table.json").read_text(encoding="utf-8"))
    eq = oracle.load_table()
    assert set(t["bound"]) == set(eq) and len(eq) == 169
    assert t["q"] == cfg["amend"]["bound"]["q"] and t["seed"] == cfg["amend"]["bound"]["matrix_seed"]
    assert t["samples_per_pattern"] == cfg["amend"]["bound"]["matrix_samples"]
    assert _sha(DATA / "bound-table.json") == cfg["seal"]["bound_table_sha256"] == bounds.table_sha256()
    for h in eq:
        assert t["bound"][h] <= t["equity_vs_random"][h] + 1e-9                  # a lower bound
    assert t["bound"]["AA"] > t["bound"]["KK"] > t["bound"]["72o"]
    assert max(abs(t["equity_vs_random"][h] - eq[h]) for h in eq) < 0.002       # q = 1 reproduces the committed table


# ── seal and manifests ─────────────────────────────────────────────────────────

def test_original_sets_and_their_manifest_are_unchanged(cfg):
    assert _sha(SPLITS / "E.jsonl") == cfg["seal"]["E_sha256"] == "ac6a392e17bc7bd4e31cad63c1568b61ac81ff6d3f07971f9707a7061b94c5e8"
    assert _sha(SPLITS / "MANIFEST.txt") == cfg["seal"]["manifest_sha256"] == \
        "868c5a792c36e32ee75a97dbffae775638bf0cefd656b9cfadc513b4f88f46db"
    manifest = (SPLITS / "MANIFEST.txt").read_text(encoding="utf-8")
    # the amendment did not touch the three sections the original sets depend on
    assert f"config (family+oracle+splits) sha256 {splits.build_cfg_sha(cfg)}" in manifest
    for n in ORIGINAL:
        assert f"{n}.jsonl sha256 {_sha(SPLITS / (n + '.jsonl'))} " in manifest


def test_new_files_are_sealed_and_listed_in_the_second_manifest(cfg):
    seal = cfg["seal"]
    m2 = (SPLITS / "MANIFEST2.txt").read_text(encoding="utf-8")
    assert _sha(SPLITS / "MANIFEST2.txt") == seal["manifest2_sha256"]
    for key, name in (("T2_sha256", "T2.jsonl"), ("V2_sha256", "V2.jsonl"), ("C2_sha256", "C2.jsonl"),
                      ("val_hands_sha256", "val-hands.txt"), ("g8_positions_sha256", "G8-positions.txt")):
        assert _sha(SPLITS / name) == seal[key], name
        assert f"{name} sha256 {seal[key]} " in m2
    assert f"bound-table.json sha256 {seal['bound_table_sha256']}" in m2
    assert f"config (family+oracle+splits+amend) sha256 {raise_sets.build_cfg2_sha(cfg)}" in m2
    for n in ORIGINAL:
        assert f"{n}.jsonl sha256 {_sha(SPLITS / (n + '.jsonl'))} " in m2
    assert not (SPLITS / "O2.jsonl").exists() and not (SPLITS / "E2.jsonl").exists() and not (SPLITS / "S2.jsonl").exists()


# ── the new items ──────────────────────────────────────────────────────────────

def test_new_items_are_facing_a_raise_continue_items_by_the_bound(cfg, sets):
    bound = bounds.load_table()
    a = cfg["amend"]["bound"]
    for name in NEW:
        items = sets[name]
        assert len(items) >= 80
        assert [i["id"] for i in items] == sorted(i["id"] for i in items)
        for it in items:
            assert it["kind"] == raise_sets.KIND and raise_sets.is_raise_continue(it)
            assert it["oracle"] == "continue" and it["family"] in ("FC-s", "FC-m", "FC-l")
            assert it["family"] == "FC-" + raise_sets.band_name(it["raise_to"], cfg)
            assert it["split"] == name[0] == splits.set_of(it["prompt"], cfg)
            hand_class = it["cluster"].split("|")[0]
            assert it["equity"] == bound[hand_class] and it["bound_q"] == a["q"] and it["margin"] == a["margin"]
            assert it["required"] == pytest.approx(oracle.required_equity(it["raise_to"], it["invested"]))
            assert it["equity"] >= it["required"] + a["margin"]
            assert raise_sets.bound_ok(hand_class, it["raise_to"], it["invested"], cfg, bound)
            assert it["cluster"].endswith("|cont") and it["raise_to"] > it["invested"]
            assert " r_" in it["prompt"]                                          # a raise is in the prefix
            assert "f" in it["legal"] and "c" in it["legal"]
            # the membership test of the fold family does not capture them
            assert not splits.in_family(it, "FB") and not splits.in_family(it, cfg["default"]["family"])
            assert it["id"].count("-") == 1


def test_no_prompt_and_no_hand_is_shared_between_the_nine_sets_or_with_the_bench(sets):
    from pokerlm.bench.bench_easy import BENCHMARK

    bench = {b[k] for b in BENCHMARK for k in ("prompt", "prompt_corpus") if b.get(k)}
    seen_prompts, seen_hands = {}, {}
    for name, items in sets.items():
        for it in items:
            assert it["prompt"] not in seen_prompts, (name, seen_prompts.get(it["prompt"]))
            seen_prompts[it["prompt"]] = name
            hand = it["id"].rsplit("-", 1)[0]
            assert hand not in seen_hands, (name, seen_hands.get(hand))
            seen_hands[hand] = name
    assert not set(seen_prompts) & bench
    assert len(seen_prompts) == sum(len(v) for v in sets.values())


def test_final_counts_of_the_new_sets(sets):
    def tally(name):
        items = sets[name]
        return {b: (sum(i["family"] == "FC-" + b for i in items),
                    len({i["cluster"] for i in items if i["family"] == "FC-" + b})) for b in "sml"}, \
               (len(items), len({i["cluster"] for i in items}))

    assert tally("T2") == ({"s": (340, 50), "m": (90, 30), "l": (67, 36)}, (497, 116))
    assert tally("V2") == ({"s": (88, 33), "m": (22, 13), "l": (15, 13)}, (125, 59))
    assert tally("C2") == ({"s": (61, 30), "m": (13, 12), "l": (9, 9)}, (83, 51))


# ── the three draws ────────────────────────────────────────────────────────────

def test_three_disjoint_draws_are_available_and_deterministic(cfg, sets):
    b = cfg["budget"]
    assert b["n_contrast"] == b["n_contrast_fa"] + b["n_contrast_raise"] == 40
    assert sum(b["contrast_raise_bands"].values()) == b["n_contrast_raise"]
    assert b["n_target"] + b["n_contrast"] == b["n"] == 160
    d = raise_sets.draws(sets["T"], sets["T2"], cfg)
    assert d == raise_sets.draws(sets["T"], sets["T2"], cfg)
    assert [x["seed"] for x in d] == [0, 1, 2]
    by_id = {i["id"]: i for i in sets["T"] + sets["T2"]}
    everything = []
    for x in d:
        assert len(x["target"]) == 120 and len(x["contrast_fa"]) == 20 and len(x["contrast_raise"]) == 20
        assert all(by_id[i]["family"] == "FB-l" and by_id[i]["oracle"] == "fold" for i in x["target"])
        assert all(by_id[i]["family"] == "FA" for i in x["contrast_fa"])
        bands = [by_id[i]["family"] for i in x["contrast_raise"]]
        assert {k: bands.count(k) for k in ("FC-l", "FC-m", "FC-s")} == {"FC-l": 12, "FC-m": 4, "FC-s": 4}
        everything += x["target"] + x["contrast_fa"] + x["contrast_raise"]
    assert len(everything) == len(set(everything)) == 480                       # the draws are disjoint
    assert len({by_id[i]["prompt"] for i in everything}) == 480


def test_a_draw_refuses_an_insufficient_supply(cfg, sets):
    with pytest.raises(ValueError):
        raise_sets.draws(sets["T"], [i for i in sets["T2"] if i["family"] != "FC-l"], cfg)


# ── the configuration ──────────────────────────────────────────────────────────

def test_configuration_carries_the_amendment(cfg):
    g = cfg["guards"]
    assert g["hard"] == ["G0", "G0b", "G1", "G2"] and "G8" in g["monitor"]
    assert g["floor_G0b"] == 0.05 and g["k"] == 2.0 and "G0b" in g
    assert "over these 8" in cfg["decision"]["vetoes"] and "G0b" in cfg["decision"]["pass_X"]
    assert cfg["amend"]["bound"]["q"] == 0.05 and cfg["amend"]["bound"]["margin"] == 0.05
    assert cfg["amend"]["val"]["g8_caps"] == {"premium": 300, "weak": 300, "other": 400}
    assert cfg["amend"]["sets"] == ["T2", "V2", "C2"]
    assert g["n_val"] == 2000


HYGIENE = (
    re.compile(r"(?<![\w.])(?:/(?:home|Users|root|tmp|mnt|var|opt)/[\w.-]+|[A-Za-z]:\\\\?[\w.-]+)"),
    re.compile(r"\blocalhost\b|\b\d{1,3}(?:\.\d{1,3}){3}\b|:\d{4,5}\b", re.I),
)


def test_new_files_are_clean_and_small():
    total = 0
    for p in sorted(DATA.rglob("*")):
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            assert len(text.encode()) < 1 << 20, p.name
            total += len(text.encode())
            assert not any(h.search(text) for h in HYGIENE), p.name
    assert total <= 5 << 20


# ── rebuild (needs the corpus) ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def rebuilt(cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("amend")
    (out / "splits").mkdir()
    raise_sets.write_all(cfg, out, Path(CORPUS), check_existing=False)
    return out / "splits"


@needs_corpus
def test_rebuild_gives_the_committed_new_files_to_the_byte(rebuilt):
    for name in ("T2.jsonl", "V2.jsonl", "C2.jsonl", "val-hands.txt", "G8-positions.txt", "MANIFEST2.txt"):
        assert (rebuilt / name).read_bytes() == (SPLITS / name).read_bytes(), name


@needs_corpus
def test_rebuild_of_the_original_sets_is_untouched_by_the_amendment(cfg, tmp_path):
    sp = splits.build_splits(cfg, path=Path(CORPUS) / "test.jsonl")
    for n in ORIGINAL:
        sha = splits.write_split(tmp_path / f"{n}.jsonl", sp[n])
        assert sha == _sha(SPLITS / f"{n}.jsonl"), n


@needs_corpus
def test_validation_sample_has_the_planned_shape(cfg, rebuilt):
    keys = (rebuilt / "val-hands.txt").read_text().split()
    assert len(keys) == len(set(keys)) == cfg["guards"]["n_val"] == 2000
    rows = [line.split() for line in (rebuilt / "G8-positions.txt").read_text().splitlines()]
    cells = {}
    for _id, band, strength in rows:
        cells[(band, strength)] = cells.get((band, strength), 0) + 1
    caps = cfg["amend"]["val"]["g8_caps"]
    assert set(cells) == {(b, s) for b in "sml" for s in caps}              # no empty cell, unlike the first 2000 hands
    assert all(0 < n <= caps[s] for (b, s), n in cells.items())


def test_new_clusters_never_collide_with_original_clusters(sets):
    original = {i["cluster"] for n in ORIGINAL for i in sets[n]}
    new = {i["cluster"] for n in NEW for i in sets[n]}
    assert new and not new & original
    assert not {c.rsplit("|", 1)[0] for c in new} & original      # not even without the suffix
