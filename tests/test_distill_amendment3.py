"""Judges of AMENDMENT-3 of the solver-distillation experiment: points 1 (flop separation of Tr) and 4
(breakdown of the losses of the reference on development deals). Written BEFORE the implementation.

Each test imports what it needs inside its body, so a missing symbol is a failure of the test, never a
collection error. The mutation each test must catch is named in its docstring. The expected values are
stated independently of the code under test: the flop rule and the ranking are re-derived below from the
text of the pre-registration (section Splits) and of the amendment, with their own code; the numbers of the
breakdown are worked out by hand from the actions (the pot of a street is the sum of the street totals).

Interfaces pinned by these judges (names and shapes the implementation must follow):

* `splits.flop_class(class_string) -> str`: the flop of `splits.instance(class_string)` (the three cards other
  than the turn card) as an unordered three-card set canonised up to the 24 suit permutations, written like a
  class (`"2c3c4d"`).
* `splits.tr_flop_excluded(class_string) -> bool`: True when the flop class of a Tr class equals the flop
  class of a class of T or of V.
* `splits.tier_trees(n)`: the first `n` trees of Tr by the UNCHANGED rank, after dropping every tree whose
  class is flop-excluded; nested; `ValueError` beyond what exists. Callers (`generate.trees_of`, the report
  and the CLI) must reach it as `splits.tier_trees(...)` through the module (the judges replace it to
  simulate a broken filter).
* `generate.bench_trees(20)` is unchanged (the unfiltered ranks 10000..10019, as in `bench.json`);
  `splits.trees("V")` (201) and `splits.trees("T")` (402) are unchanged.
* `report.overlap(tier_classes) -> dict`: pure, over the class strings of the tier (a class is counted once
  whatever its number of lines). Keys:
    - `class_overlap`: `{"T_V": int, "T_tier": int, "V_tier": int}` (classes shared between two sets);
    - `flop_overlap`: `{"tier_T": int, "tier_V": int, "V_T": int}` (classes of the first set whose flop class
      equals the flop class of a class of the second set);
    - `sub_board_sharing`: `{"T": int, "V": int, "tier": int}` (classes of each set that share any
      three-card sub-board, up to suit permutations, with a class of one of the other two sets);
    - `stop`: True iff a class overlap is positive or `tier_T` or `tier_V` is positive (`V_T` never stops).
* `report.manifest(work, tiers, n=None)` and `report.stats(work, tiers, n=None)`: with `"tr"` in `tiers`, `n`
  is required and the directory of `tr` must hold exactly the files of `splits.tier_trees(n)`; any extra or
  missing tree file raises `generate.GenerateError` naming the tree. `stats(...)["overlap"]` is the
  `overlap` block of the classes of the tier files, and `all_thresholds_met` is False when `stop`.
* CLI: `manifest` and `stats` take `--n`; they refuse (exit 2) when `tr` is asked without `--n` or when the
  directory does not match; `stats` exits 4 on an overlap STOP and still writes `--out`;
  `prune --work W --tier tr --n N [--dry-run]` deletes the tree files that are not in the tier list, prints
  each of them (id or stem), never touches a file of the list.
* `pokerlm.distill.losses.breakdown(records) -> dict`, `{"adversaries": {<model>: {"n_hands", "total_net_bb",
  "cells": {"<street>|<size faced>": {"n_hands", "share_hands", "sum_net_bb", "mean_net_bb",
  "share_of_total"}}, "in_slice": {"n_hands", "share_hands", "sum_net_bb", "share_of_total"}}}}`.
  The adversary is the `model` of the record; the reference (pokerlm) seat is seat 1 on a `direct` line and
  seat 0 on a `mirror` line; streets are `preflop|flop|turn|river|showdown`; the size faced is the token of the
  largest bet or raise of the adversary (by amount, `a` the largest), `"none"` if there is none. A seed outside
  60000-61999, a hand that does not replay on the engine (illegal or out-of-turn action) and a logged net BB that
  differs from the replayed one raise `ValueError`.
* CLI `loss-breakdown --journals DIR --out FILE`: reads the `*.jsonl` directly under DIR and under its `vs-*`
  sub-directories, writes `breakdown(records)` as JSON; exits 2 (no file written) on a refusal.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "distill" / "bench.json"

SPLIT_SEED = 20270101
DRAW_SEED = 20270102
RANKS = "23456789TJQKA"
SUITS = "cdhs"
LINES = ("L1", "L2", "L3")
PERMS = tuple(itertools.permutations(range(4)))


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# Independent reference of the rules of the pre-registration (section Splits) and of the amendment.
# ──────────────────────────────────────────────────────────────────────────────────────────────────


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canon(cards) -> str:
    """Unordered set of cards, smallest of the 24 suit relabellings sorted by (rank, suit)."""
    best = min(
        tuple(sorted((RANKS.index(c[0]), perm[SUITS.index(c[1])]) for c in cards)) for perm in PERMS
    )
    return "".join(RANKS[r] + SUITS[s] for r, s in best)


def _cards(cls: str):
    return [cls[i : i + 2] for i in range(0, len(cls), 2)]


def _flop_cards(cls: str):
    canon = _cards(cls)
    turn = int(_sha(f"{DRAW_SEED}|{cls}")[:8], 16) % 4
    return [c for i, c in enumerate(canon) if i != turn]


def ref_flop(cls: str) -> str:
    return _canon(_flop_cards(cls))


@lru_cache(maxsize=None)
def _split():
    from pokerlm.distill import splits

    sc = splits.split_classes()
    return tuple(sc["T"]), tuple(sc["V"]), tuple(sc["Tr"])


@lru_cache(maxsize=None)
def _flops():
    t, v, tr = _split()
    return {c: ref_flop(c) for c in t + v + tr}


@lru_cache(maxsize=None)
def _flops_of(name: str):
    t, v, _ = _split()
    return frozenset(_flops()[c] for c in {"T": t, "V": v}[name])


def ref_excluded(cls: str) -> bool:
    return _flops()[cls] in _flops_of("T") | _flops_of("V")


@lru_cache(maxsize=None)
def ref_unfiltered():
    """All the trees of Tr by ascending sha256(SPLIT_SEED|class|line)."""
    _, _, tr = _split()
    pairs = [(c, line) for c in tr for line in LINES]
    pairs.sort(key=lambda t: _sha(f"{SPLIT_SEED}|{t[0]}|{t[1]}"))
    return tuple(pairs)


def ref_tier(n: int):
    return [t for t in ref_unfiltered() if not ref_excluded(t[0])][:n]


def _subboards(cls: str):
    return {_canon(three) for three in itertools.combinations(_cards(cls), 3)}


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# flop_class
# ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_flop_class_literal():
    """Hand-worked: the instance of `2c2d3c4h` has the turn `2d` (draw rule), the flop `2c 3c 4h`, whose class
    is `2c3c4d` (the heart is relabelled as the smallest free suit). Mutation: the flop taken as the four
    cards, or the turn card kept, or a flop left as dealt (`2c3c4h`)."""
    from pokerlm.distill import splits

    assert splits.flop_class("2c2d3c4h") == "2c3c4d"


def test_flop_class_follows_the_rule_on_a_sample_of_classes():
    """For 300 classes spread over T, V and Tr: the flop class is the canon of the three non-turn cards.
    Mutation: a flop taken from another card than the draw rule's turn."""
    from pokerlm.distill import splits

    t, v, tr = _split()
    for cls in list(t[:60]) + list(v[:60]) + list(tr[:180]):
        assert splits.flop_class(cls) == ref_flop(cls)


def test_flop_class_is_invariant_under_suit_permutations_and_canonical():
    """Whatever the suit relabelling of the dealt flop, the canon is the same, and the output is itself
    canonical (idempotent). Mutation: a canon that is not suit-blind (the dealt flop as is, or sorted only)."""
    from pokerlm.distill import splits

    t, v, tr = _split()
    for cls in list(t[:15]) + list(v[:15]) + list(tr[:20]):
        out = splits.flop_class(cls)
        assert len(out) == 6 and out == _canon(_cards(out))
        flop, _turn = splits.instance(cls)
        for perm in PERMS[::5]:
            relabelled = [c[0] + SUITS[perm[SUITS.index(c[1])]] for c in flop]
            assert _canon(relabelled) == out
            assert _canon(list(reversed(relabelled))) == out  # unordered


def test_some_pairs_share_a_flop_class_without_sharing_the_dealt_cards():
    """Guard of the fixtures below: there are Tr classes whose dealt flop differs as a set of cards from the
    flop of a V class and is the same up to the suits; the canon must see them as one."""
    from pokerlm.distill import splits

    _, v, tr = _split()
    by_flop = {}
    for c in v:
        by_flop.setdefault(ref_flop(c), []).append(c)
    found = [
        (c, w)
        for c in tr
        for w in by_flop.get(ref_flop(c), [])
        if set(splits.instance(c)[0]) != set(splits.instance(w)[0])
    ]
    assert found, "no Tr class shares a flop with a V class under a suit relabelling"
    for c, w in found[:10]:
        assert splits.flop_class(c) == splits.flop_class(w)


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# the filter and the tiers
# ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_filter_has_the_measured_size():
    """AMENDMENT-3 measured: 4 classes of V share the flop of a class of T (reported, not filtered), about 8 %
    (T) and 5 % (V) of the classes of the tier of 1,000 trees share a flop. Pinned on the independent
    reference: 78 and 47 of the 976 classes of the first 1,000 unfiltered trees, 122 trees to exclude."""
    t, v, _ = _split()
    assert sum(ref_flop(c) in _flops_of("T") for c in v) == 4
    first = ref_unfiltered()[:1000]
    classes = {c for c, _ in first}
    assert len(classes) == 976
    assert sum(_flops()[c] in _flops_of("T") for c in classes) == 78
    assert sum(_flops()[c] in _flops_of("V") for c in classes) == 47
    assert sum(ref_excluded(c) for c, _ in first) == 122


def test_tr_flop_excluded_on_hand_built_cases():
    """A Tr class whose flop is a suit relabelling of the flop of a V class (different dealt cards) is
    excluded; same with T; a Tr class with no shared flop is kept. Mutation: filter off; filter on V only
    or T only; a raw (non-canonical) comparison of the dealt flops, which misses the relabelled ones."""
    from pokerlm.distill import splits

    t, v, tr = _split()
    for name, ref_set, other in (("V", v, "T"), ("T", t, "V")):
        flops = {ref_flop(c) for c in ref_set}
        raw = {frozenset(splits.instance(c)[0]) for c in ref_set}
        only_this = [
            c
            for c in tr
            if ref_flop(c) in flops
            and frozenset(splits.instance(c)[0]) not in raw
            and ref_flop(c) not in _flops_of(other)
        ]
        assert only_this, f"no Tr class sharing a relabelled flop with {name} only"
        for cls in only_this[:5]:
            assert splits.tr_flop_excluded(cls) is True
    clean = [c for c in tr if not ref_excluded(c)]
    assert len(clean) == len(tr) - 1922
    for cls in clean[:50]:
        assert splits.tr_flop_excluded(cls) is False


def test_tier_trees_exclude_every_flop_of_t_and_v():
    """No tree of the tier has a class whose flop class is the flop class of a class of T or of V, and no
    class of T or V is in the tier. Mutation: filter off, filter on V only or T only."""
    from pokerlm.distill import splits

    tier = splits.tier_trees(1500)
    assert len(tier) == 1500
    t, v, _ = _split()
    assert not {c for c, _ in tier} & set(t + v)
    assert not [c for c, _ in tier if ref_flop(c) in _flops_of("T")]
    assert not [c for c, _ in tier if ref_flop(c) in _flops_of("V")]


@pytest.mark.parametrize("n", [0, 1, 7, 100, 1000, 3000])
def test_tier_trees_are_the_first_n_of_the_filtered_ranking(n):
    """The tier is EXACTLY the first n trees of the filtered ranking, the rank being unchanged: the n requested
    (not n minus the excluded), in the order of the hash. Mutation: filtering after taking n (fewer than n
    trees), n off by one, the filter reordering the trees, the excluded trees replaced by anything else than
    the next ranks."""
    from pokerlm.distill import splits

    got = splits.tier_trees(n)
    assert len(got) == n
    assert [tuple(t) for t in got] == ref_tier(n)


def test_tiers_are_nested_after_the_filter():
    """The tier of 100 is the prefix of 300 which is the prefix of 1,000 which is the prefix of 3,000.
    Mutation: a filter applied per tier on a different base, a rank by class."""
    from pokerlm.distill import splits

    a, b, c, d = (splits.tier_trees(n) for n in (100, 300, 1000, 3000))
    assert b[:100] == a and c[:300] == b and d[:1000] == c


def test_the_filter_actually_changes_the_tier_of_1000():
    """Of the first 1,000 unfiltered trees, 122 are excluded: the tier of 1,000 drops them (all the lines of a
    class go together) and its replacements are the next ranks. Mutation: filter off."""
    from pokerlm.distill import splits

    tier = {tuple(t) for t in splits.tier_trees(1000)}
    first = ref_unfiltered()[:1000]
    dropped = [t for t in first if ref_excluded(t[0])]
    assert len(dropped) == 122 and not set(dropped) & tier
    assert {t for t in first if not ref_excluded(t[0])} <= tier
    replacements = tier - set(first)
    assert len(replacements) == 122
    next_ranks = [t for t in ref_unfiltered()[1000:] if not ref_excluded(t[0])][:122]
    assert replacements == set(next_ranks)
    excluded_classes = {c for c, _ in dropped}
    wide = {tuple(t) for t in splits.tier_trees(3000)}
    assert not {t for t in wide if t[0] in excluded_classes}  # every line of an excluded class is out


def test_tier_trees_refuse_more_than_exists_or_negative():
    """Mutation: a silent short list when n is above the filtered Tr."""
    from pokerlm.distill import splits

    with pytest.raises(ValueError):
        splits.tier_trees(10**6)
    with pytest.raises(ValueError):
        splits.tier_trees(-1)


def test_v_and_t_are_not_filtered():
    """V keeps its 201 trees and T its 402, 3 lines per class of the unchanged split, although 4 classes of V
    share a flop with T (reported, not filtered). Mutation: the filter applied to V."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import splits

    t, v, _ = _split()
    assert len(splits.trees("V")) == 201 and len(splits.trees("T")) == 402
    assert [c for c, _ in splits.trees("V")][::3] == list(v)
    assert [c for c, _ in splits.trees("T")][::3] == list(t)
    assert len(gen.trees_of("v")) == 201 and len(gen.trees_of("te")) == 402
    assert sum(ref_flop(c) in _flops_of("T") for c in v) == 4


def test_bench_trees_are_historical_and_unchanged():
    """The bench trees are the ones recorded in `bench.json` (unfiltered ranks 10000..10019), and stay out of
    T, V and of the tiers that will be used. Mutation: bench_trees following the filter (other trees), the
    reordered list."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import splits

    recorded = [tuple(x.split("|")) for x in json.loads(BENCH.read_text(encoding="utf-8"))["trees"]]
    assert len(recorded) == 20
    assert gen.bench_trees(20) == recorded
    assert recorded == list(ref_unfiltered()[10000:10020])
    t, v, _ = _split()
    assert not {c for c, _ in recorded} & set(t + v)
    assert not set(recorded) & {tuple(x) for x in splits.tier_trees(3000)}


def test_trees_of_tr_goes_through_the_filter():
    """The generation uses the filtered tier (`generate.trees_of`). Mutation: `trees_of` bypassing the filter."""
    from pokerlm.distill import generate as gen

    assert [tuple(t) for t in gen.trees_of("tr", 1000)] == ref_tier(1000)


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# overlap block
# ──────────────────────────────────────────────────────────────────────────────────────────────────


def _classes(trees):
    return [c for c, _ in trees]


def test_overlap_of_the_real_tier_is_clear_and_reports_v_t():
    """The filtered tier shares no class and no flop with T or V; V and T share 4 flops (reported only).
    Mutation: filter off (flop overlaps positive), V_T not reported, a stop on V_T."""
    from pokerlm.distill import report, splits

    block = report.overlap(_classes(splits.tier_trees(1000)))
    assert block["class_overlap"] == {"T_V": 0, "T_tier": 0, "V_tier": 0}
    assert block["flop_overlap"] == {"tier_T": 0, "tier_V": 0, "V_T": 4}
    assert block["stop"] is False
    assert set(block["sub_board_sharing"]) == {"T", "V", "tier"}


def test_a_class_listed_on_its_three_lines_counts_once():
    """Mutation: counting trees instead of classes."""
    from pokerlm.distill import report

    t, _, _ = _split()
    block = report.overlap([t[0], t[0], t[0]])
    assert block["class_overlap"]["T_tier"] == 1


def test_class_overlap_is_counted_per_pair_and_stops():
    """A class of T in the tier, a class of V in the tier: counted on the right pair, STOP. Mutation: the
    pairs mixed up (T and V swapped), a class overlap that does not stop."""
    from pokerlm.distill import report, splits

    t, v, _ = _split()
    base = _classes(splits.tier_trees(20))
    only_t = report.overlap(base + [t[3]])
    assert only_t["class_overlap"] == {"T_V": 0, "T_tier": 1, "V_tier": 0} and only_t["stop"] is True
    only_v = report.overlap(base + [v[3], v[4]])
    assert only_v["class_overlap"] == {"T_V": 0, "T_tier": 0, "V_tier": 2} and only_v["stop"] is True
    assert only_v["flop_overlap"]["tier_V"] >= 2  # a class shares its own flop


def test_flop_overlap_alone_stops_and_is_counted_by_the_independent_reference():
    """The first 1,000 UNFILTERED trees (what was generated before the amendment) are 976 classes: 78 share a
    flop with T, 47 with V, none shares a class. The flop overlap alone raises the STOP. Mutation: a STOP on
    class overlap only, T and V swapped, a flop comparison without the canon."""
    from pokerlm.distill import report

    block = report.overlap(_classes(ref_unfiltered()[:1000]))
    assert block["class_overlap"] == {"T_V": 0, "T_tier": 0, "V_tier": 0}
    assert block["flop_overlap"]["tier_T"] == 78 and block["flop_overlap"]["tier_V"] == 47
    assert block["flop_overlap"]["V_T"] == 4
    assert block["stop"] is True


def test_flop_overlap_of_a_single_hand_built_class_with_v_only_or_t_only():
    """One Tr class sharing a flop with V and not with T: tier_V == 1, tier_T == 0, STOP; and the converse.
    Mutation: the `tier_V` count taken from T."""
    from pokerlm.distill import report

    _, _, tr = _split()
    cls = next(c for c in tr if ref_flop(c) in _flops_of("V") and ref_flop(c) not in _flops_of("T"))
    block = report.overlap([cls])
    assert block["flop_overlap"]["tier_V"] == 1 and block["flop_overlap"]["tier_T"] == 0
    assert block["class_overlap"] == {"T_V": 0, "T_tier": 0, "V_tier": 0} and block["stop"] is True
    cls_t = next(c for c in tr if ref_flop(c) in _flops_of("T") and ref_flop(c) not in _flops_of("V"))
    block = report.overlap([cls_t])
    assert block["flop_overlap"]["tier_T"] == 1 and block["flop_overlap"]["tier_V"] == 0 and block["stop"] is True


def test_sub_board_sharing_matches_a_brute_force_count():
    """Classes of each set sharing any three-card sub-board (4 per class, up to the suits) with a class of
    one of the other two sets: reported, never a STOP. Mutation: only the dealt flop compared, the set
    compared with itself, the sub-boards compared without the canon."""
    from pokerlm.distill import report

    t, v, _ = _split()
    tier = list(dict.fromkeys(c for c, _ in ref_tier(120)))
    sets = {"T": list(t), "V": list(v), "tier": tier}
    subs = {k: [_subboards(c) for c in cs] for k, cs in sets.items()}
    expected = {}
    for name in sets:
        others = set().union(*[s for k, lst in subs.items() if k != name for s in lst])
        expected[name] = sum(1 for s in subs[name] if s & others)
    block = report.overlap(tier)
    assert block["sub_board_sharing"] == expected
    assert 0 < expected["tier"] <= len(tier) and expected["T"] > 0
    assert block["stop"] is False  # sub-board sharing does not stop


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# the tier directory, stats and manifest, prune
# ──────────────────────────────────────────────────────────────────────────────────────────────────


def _tree_record(cls: str, line: str) -> dict:
    from pokerlm.distill import items as items_mod

    return {
        "tree": f"{cls}|{line}",
        "converged": True,
        "stats": {
            "window_nodes": 10,
            "collision_nodes": 0,
            "rounding_errors": [0.01],
            "items_drawn": 5,
            "items_outside_legal": 0,
            "items_unreplayable": 0,
            "prompt_collisions": 0,
            "river_dropped": 0,
            "items": 1,
            "raise_gap_max_bb": 0.0,
        },
        "items": [{"category": items_mod.CATEGORIES[0]}],
    }


def _write_trees(work: Path, trees, tier: str = "tr") -> Path:
    from pokerlm.distill import generate as gen

    directory = gen.tier_dir(work, tier)
    directory.mkdir(parents=True, exist_ok=True)
    for cls, line in trees:
        (directory / (gen.tree_stem(cls, line) + ".json")).write_text(
            json.dumps(_tree_record(cls, line)), encoding="utf-8"
        )
    return directory


def _names(directory: Path):
    return sorted(p.name for p in directory.glob("*.json") if p.name != "manifest.json")


def _stems(trees):
    from pokerlm.distill import generate as gen

    return sorted(gen.tree_stem(c, line) + ".json" for c, line in trees)


def test_manifest_and_stats_accept_exactly_the_tier_list(tmp_path):
    """Positive control of the next tests: the directory holds exactly `tier_trees(6)`. Mutation: a check
    that refuses always."""
    from pokerlm.distill import report, splits

    tier = splits.tier_trees(6)
    _write_trees(tmp_path, tier)
    m = report.manifest(tmp_path, ["tr"], n=6)
    assert m["tiers"]["tr"]["n"] == 6
    s = report.stats(tmp_path, ["tr"], n=6)
    assert s["trees"] == 6 and s["overlap"]["stop"] is False and s["all_thresholds_met"] is True
    assert s["overlap"] == report.overlap(_classes(tier))


def test_manifest_and_stats_refuse_a_file_outside_the_tier_list(tmp_path):
    """The tier of 1,000 generated before the amendment holds trees that the filter excludes: the report must
    refuse, naming the tree. Mutation: no check, a check in `manifest` only or in `stats` only, a check that
    only compares counts (an extra file and a missing one cancel out)."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import report, splits

    tier = splits.tier_trees(6)
    extra = next(t for t in ref_unfiltered() if ref_excluded(t[0]))
    _write_trees(tmp_path, tier + [extra])
    for func in (report.manifest, report.stats):
        with pytest.raises(gen.GenerateError, match=extra[0]):
            func(tmp_path, ["tr"], n=6)
    # an extra file replacing a missing one: same count, still refused
    (gen.tier_dir(tmp_path, "tr") / (gen.tree_stem(*tier[0]) + ".json")).unlink()
    for func in (report.manifest, report.stats):
        with pytest.raises(gen.GenerateError):
            func(tmp_path, ["tr"], n=6)


def test_manifest_and_stats_refuse_a_missing_tree(tmp_path):
    """Mutation: a report over an incomplete tier (the replacements not yet generated)."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import report, splits

    tier = splits.tier_trees(6)
    _write_trees(tmp_path, tier[:-1])
    for func in (report.manifest, report.stats):
        with pytest.raises(gen.GenerateError, match=tier[-1][0]):
            func(tmp_path, ["tr"], n=6)
    with pytest.raises(gen.GenerateError):
        report.manifest(tmp_path / "nowhere", ["tr"], n=6)


def test_the_tier_needs_its_size_to_be_checked(tmp_path):
    """Asking `tr` without `n` is an error, not an unchecked report. Mutation: `n=None` skipping the check."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import report, splits

    _write_trees(tmp_path, splits.tier_trees(3))
    for func in (report.manifest, report.stats):
        with pytest.raises(gen.GenerateError):
            func(tmp_path, ["tr"])


def test_v_directory_is_not_checked_against_the_tier_list(tmp_path):
    """Only `tr` is bound to `n`: V stays as generated (reports on a few trees of V keep working)."""
    from pokerlm.distill import report, splits

    _write_trees(tmp_path, splits.tier_trees(3))
    _write_trees(tmp_path, [splits.trees("V")[0], splits.trees("V")[3]], tier="v")
    assert report.stats(tmp_path, ["v", "tr"], n=3)["trees"] == 5
    assert report.manifest(tmp_path, ["v"])["tiers"]["v"]["n"] == 2


def test_cli_stats_and_manifest_need_n_and_a_matching_directory(tmp_path, capsys):
    """Exit 0 on a clean tier (the block is written), exit 2 when `--n` is missing or the directory does not
    match. Mutation: refusal exit code lost, block missing from the output file."""
    from pokerlm.distill import splits
    from pokerlm.distill.__main__ import main

    _write_trees(tmp_path / "w", splits.tier_trees(6))
    out = tmp_path / "stats.json"
    assert main(["stats", "--work", str(tmp_path / "w"), "--tiers", "tr", "--n", "6", "--out", str(out)]) == 0
    block = json.loads(out.read_text())["overlap"]
    assert block["stop"] is False and block["flop_overlap"]["V_T"] == 4
    capsys.readouterr()
    assert main(["stats", "--work", str(tmp_path / "w"), "--tiers", "tr"]) == 2
    assert "--n" in capsys.readouterr().err
    assert main(["manifest", "--work", str(tmp_path / "w"), "--tiers", "tr"]) == 2
    assert "--n" in capsys.readouterr().err
    assert main(["manifest", "--work", str(tmp_path / "w"), "--tiers", "tr", "--n", "7"]) == 2
    assert main(["manifest", "--work", str(tmp_path / "w"), "--tiers", "tr", "--n", "6"]) == 0
    capsys.readouterr()


def test_cli_stats_exits_4_on_a_flop_overlap_and_writes_the_block(tmp_path, monkeypatch, capsys):
    """A broken filter (simulated: `splits.tier_trees` answers with a class that shares a flop with V) is a
    STOP: exit 4, the block names it, the file is still written. Mutation: a STOP on class overlap only, an
    exit code 0, no `--out` on a STOP."""
    from pokerlm.distill import splits
    from pokerlm.distill.__main__ import main

    _, _, tr = _split()
    bad = next(c for c in tr if ref_flop(c) in _flops_of("V") and ref_flop(c) not in _flops_of("T"))
    patched = list(splits.tier_trees(2)) + [(bad, "L1")]
    monkeypatch.setattr(splits, "tier_trees", lambda n: list(patched))
    _write_trees(tmp_path, patched)
    out = tmp_path / "stats.json"
    assert main(["stats", "--work", str(tmp_path), "--tiers", "tr", "--n", "3", "--out", str(out)]) == 4
    block = json.loads(out.read_text())["overlap"]
    assert block["stop"] is True and block["flop_overlap"]["tier_V"] == 1 and block["flop_overlap"]["tier_T"] == 0
    assert block["class_overlap"] == {"T_V": 0, "T_tier": 0, "V_tier": 0}
    capsys.readouterr()


def test_cli_stats_exits_4_on_a_class_overlap(tmp_path, monkeypatch, capsys):
    """A tree of T in the tier (simulated the same way): exit 4, `T_tier` == 1. Mutation: the class pair
    not counted or not stopping."""
    from pokerlm.distill import splits
    from pokerlm.distill.__main__ import main

    t, _, _ = _split()
    patched = list(splits.tier_trees(2)) + [(t[0], "L2")]
    monkeypatch.setattr(splits, "tier_trees", lambda n: list(patched))
    _write_trees(tmp_path, patched)
    out = tmp_path / "stats.json"
    assert main(["stats", "--work", str(tmp_path), "--tiers", "tr", "--n", "3", "--out", str(out)]) == 4
    block = json.loads(out.read_text())["overlap"]
    assert block["class_overlap"]["T_tier"] == 1 and block["stop"] is True
    capsys.readouterr()


def _old_tier_dir(tmp_path: Path) -> Path:
    """The state of the work directory at the amendment: the 1,000 UNFILTERED trees were generated."""
    return _write_trees(tmp_path, list(ref_unfiltered()[:1000]))


def test_cli_refuses_the_pre_amendment_tier_directory(tmp_path, capsys):
    """The 1,000 trees generated before the amendment include 122 excluded ones and miss their 122
    replacements: manifest and stats refuse (exit 2, a message on stderr). With a single extra tree the
    message names it. Mutation: no check."""
    from pokerlm.distill import splits
    from pokerlm.distill.__main__ import main

    _old_tier_dir(tmp_path)
    for command in ("manifest", "stats"):
        assert main([command, "--work", str(tmp_path), "--tiers", "tr", "--n", "1000"]) == 2
        assert capsys.readouterr().err.strip()
    extra = next(t for t in ref_unfiltered() if ref_excluded(t[0]))
    _write_trees(tmp_path / "small", list(splits.tier_trees(6)) + [extra])
    for command in ("manifest", "stats"):
        assert main([command, "--work", str(tmp_path / "small"), "--tiers", "tr", "--n", "6"]) == 2
        assert extra[0] in capsys.readouterr().err


def _mentions(text: str, tree) -> bool:
    from pokerlm.distill import generate as gen

    cls, line = tree
    return any(form in text for form in (gen.tree_id(cls, line), gen.tree_stem(cls, line)))


def test_prune_deletes_exactly_the_trees_outside_the_tier_list(tmp_path, capsys):
    """`prune` removes the 122 excluded trees of the old directory, prints each, keeps the 878 others, then the
    replacements are the only missing trees. Mutation: deleting a tier file, deleting too few or too many,
    not printing, using the unfiltered list as the keep list."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import report, splits
    from pokerlm.distill.__main__ import main

    directory = _old_tier_dir(tmp_path)
    tier = [tuple(t) for t in splits.tier_trees(1000)]
    old = list(ref_unfiltered()[:1000])
    extras = [t for t in old if t not in set(tier)]
    kept = [t for t in old if t in set(tier)]
    assert len(extras) == 122 and len(kept) == 878
    assert main(["prune", "--work", str(tmp_path), "--tier", "tr", "--n", "1000"]) == 0
    printed = capsys.readouterr().out
    assert all(_mentions(printed, t) for t in extras)
    assert not any(_mentions(printed, t) for t in kept[:100])
    assert _names(directory) == _stems(kept)
    with pytest.raises(gen.GenerateError):  # the replacements are still to generate
        report.manifest(tmp_path, ["tr"], n=1000)
    missing = [t for t in tier if t not in set(kept)]
    _write_trees(tmp_path, missing)
    assert report.manifest(tmp_path, ["tr"], n=1000)["tiers"]["tr"]["n"] == 1000
    assert main(["prune", "--work", str(tmp_path), "--tier", "tr", "--n", "1000"]) == 0  # nothing left to do
    assert _names(directory) == _stems(tier)
    capsys.readouterr()


def test_prune_dry_run_lists_and_deletes_nothing(tmp_path, capsys):
    """Mutation: `--dry-run` deleting, or not listing."""
    from pokerlm.distill import splits
    from pokerlm.distill.__main__ import main

    tier = [tuple(t) for t in splits.tier_trees(6)]
    extra = [t for t in ref_unfiltered()[:1000] if ref_excluded(t[0])][:3]
    directory = _write_trees(tmp_path, tier + extra)
    before = _names(directory)
    assert main(["prune", "--work", str(tmp_path), "--tier", "tr", "--n", "6", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert all(_mentions(printed, t) for t in extra) and not any(_mentions(printed, t) for t in tier)
    assert _names(directory) == before
    assert main(["prune", "--work", str(tmp_path), "--tier", "tr", "--n", "6"]) == 0
    assert _names(directory) == _stems(tier)
    capsys.readouterr()


def test_prune_never_touches_the_manifest_file_or_other_tiers(tmp_path, capsys):
    """Mutation: a prune that wipes the directory, or reaches the V directory."""
    from pokerlm.distill import splits
    from pokerlm.distill.__main__ import main

    tier = [tuple(t) for t in splits.tier_trees(4)]
    v_trees = [splits.trees("V")[0], splits.trees("V")[3]]
    directory = _write_trees(tmp_path, tier + [v_trees[0]])
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    vdir = _write_trees(tmp_path, v_trees, tier="v")
    assert main(["prune", "--work", str(tmp_path), "--tier", "tr", "--n", "4"]) == 0
    assert (directory / "manifest.json").is_file()
    assert _names(directory) == _stems(tier)
    assert _names(vdir) == _stems(v_trees)
    capsys.readouterr()


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# loss breakdown: fixtures worked out by hand
# ──────────────────────────────────────────────────────────────────────────────────────────────────
#
# Seats: the deal has the button (small blind, acts first preflop) on seat 0; postflop the big blind (seat 1)
# acts first. On a `direct` line the adversary (agent_a) is seat 0 and the reference (pokerlm) seat 1; on a
# `mirror` line the reverse. Amounts are street totals in BB: the pot after a called street is twice the
# total, and the pot at the start of the turn is the sum, over preflop and flop, of twice the called total.


def _row(model, seed, orientation, actions):
    """A journal line in the format of the league witnesses; the logged net BB come from the engine."""
    from pokerlm.table.engine import Engine

    engine = Engine(seed=seed)
    engine.start_new_hand()
    for seat, token in actions:
        assert engine.to_act == seat, (seat, token)
        assert engine.apply_action(token).token == token
    assert engine.is_hand_over
    net = engine.net_bb
    return {
        "abort_reason": None,
        "actions": [list(a) for a in actions],
        "idempotency_key": f"{model}|{seed}|{orientation}",
        "model": model,
        "net_bb_llm_seat0": net[0],
        "net_bb_llm_seat1": net[1],
        "opponent": "pokerlm",
        "orientation": orientation,
        "seed": seed,
        "status": "ok",
    }


def _hand_a1():  # preflop fold of the adversary: pokerlm (BB) wins the small blind
    return _row("bot-a", 60001, "direct", [[0, "f"]])


def _hand_a2():  # pokerlm (SB, mirror) raises, the adversary folds: +1 BB, nothing faced
    return _row("bot-a", 60001, "mirror", [[0, "r_3x"], [1, "f"]])


def _hand_a3():  # showdown after a river raise: pokerlm bets 10x, is raised to 30x, calls, loses 33
    return _row(
        "bot-a", 60000, "direct",
        [[0, "r_3x"], [1, "c"], [1, "x"], [0, "x"], [1, "x"], [0, "x"], [1, "b_10x"], [0, "r_30x"], [1, "c"]],
    )


def _hand_a4():  # turn hand, pot 19 at the start of the turn (7.5 + 2 each, twice), folds to a 2x bet
    return _row(
        "bot-a", 60005, "direct",
        [[0, "r_7.5x"], [1, "c"], [1, "b_2x"], [0, "c"], [1, "x"], [0, "b_2x"], [1, "f"]],
    )


def _hand_a5():  # pot 20 on the flop, folds on the flop: never reaches the turn
    return _row("bot-a", 60006, "direct", [[0, "r_10x"], [1, "c"], [1, "x"], [0, "b_5x"], [1, "f"]])


def _hand_b1():  # turn hand, pot 20 at the start of the turn (10 each), pokerlm bets 5x, the adversary folds
    return _row("bot-b", 60002, "direct", [[0, "r_10x"], [1, "c"], [1, "x"], [0, "x"], [1, "b_5x"], [0, "f"]])


def _hand_b2():  # mirror: pokerlm (SB) raises to 40x, called: pot 80 on the turn, folds to a 5x bet: -40
    return _row("bot-b", 60003, "mirror", [[0, "r_40x"], [1, "c"], [1, "x"], [0, "x"], [1, "b_5x"], [0, "f"]])


def _hand_b3():  # pot 84 at the start of the turn (40 + 2 each, twice), folds on the turn: -42
    return _row(
        "bot-b", 60004, "direct",
        [[0, "r_40x"], [1, "c"], [1, "b_2x"], [0, "c"], [1, "x"], [0, "b_5x"], [1, "f"]],
    )


def _hand_b4():  # preflop all-in called, runs out, pokerlm loses its 200 BB
    return _row("bot-b", 60007, "direct", [[0, "a"], [1, "c"]])


HANDS_A = (_hand_a1, _hand_a2, _hand_a3, _hand_a4, _hand_a5)
HANDS_B = (_hand_b1, _hand_b2, _hand_b3, _hand_b4)


def _records():
    return [h() for h in HANDS_A + HANDS_B]


def test_fixtures_have_the_hand_worked_out_results():
    """Guard of the fixtures: the net BB of the reference seat worked out by hand from the actions (the two
    showdown results were checked on the engine for these seeds)."""
    nets = {
        "a1": (_hand_a1(), 1, +0.5),
        "a2": (_hand_a2(), 0, +1.0),
        "a3": (_hand_a3(), 1, -33.0),
        "a4": (_hand_a4(), 1, -9.5),
        "a5": (_hand_a5(), 1, -10.0),
        "b1": (_hand_b1(), 1, +10.0),
        "b2": (_hand_b2(), 0, -40.0),
        "b3": (_hand_b3(), 1, -42.0),
        "b4": (_hand_b4(), 1, -200.0),
    }
    for name, (row, seat, expected) in nets.items():
        assert row[f"net_bb_llm_seat{seat}"] == expected, name
        assert row[f"net_bb_llm_seat{1 - seat}"] == -expected, name


def test_breakdown_exact_cells_of_the_first_adversary():
    """5 hands, total -51 BB. Per cell: n, share of hands, sum, mean, share of the total (cell sum / total).
    Mutation: wrong seat (the adversary's net), denominator of the share (hands of all adversaries, or the
    cell instead of the total), a mean over the wrong count, a last street off by one, the largest faced
    replaced by the smallest or the first or the last."""
    from pokerlm.distill.losses import breakdown

    adv = breakdown(_records())["adversaries"]["bot-a"]
    assert adv["n_hands"] == 5 and adv["total_net_bb"] == pytest.approx(-51.0)
    assert set(adv["cells"]) == {"preflop|none", "showdown|r_30x", "turn|r_7.5x", "flop|r_10x"}
    expected = {
        "preflop|none": (2, 0.4, 1.5, 0.75, 1.5 / -51.0),
        "showdown|r_30x": (1, 0.2, -33.0, -33.0, 33.0 / 51.0),
        "turn|r_7.5x": (1, 0.2, -9.5, -9.5, 9.5 / 51.0),
        "flop|r_10x": (1, 0.2, -10.0, -10.0, 10.0 / 51.0),
    }
    for key, (n, share, total, mean, of_total) in expected.items():
        cell = adv["cells"][key]
        assert cell["n_hands"] == n, key
        assert cell["share_hands"] == pytest.approx(share), key
        assert cell["sum_net_bb"] == pytest.approx(total), key
        assert cell["mean_net_bb"] == pytest.approx(mean), key
        assert cell["share_of_total"] == pytest.approx(of_total), key
    assert sum(c["share_hands"] for c in adv["cells"].values()) == pytest.approx(1.0)
    assert sum(c["share_of_total"] for c in adv["cells"].values()) == pytest.approx(1.0)
    assert adv["in_slice"]["n_hands"] == 0 and adv["in_slice"]["sum_net_bb"] == 0.0
    assert adv["in_slice"]["share_of_total"] == pytest.approx(0.0) and adv["in_slice"]["share_hands"] == 0.0


def test_breakdown_exact_cells_of_the_second_adversary_and_the_slice():
    """4 hands, total -272 BB; the in-slice hands are the pot-20 and the pot-80 ones (-30 BB, 11.03 % of the
    total), not the pot-84 one. Mutation: bounds exclusive (the two bound hands drop out), a bound at 85 or
    at 90 (pot 84 in), the pot taken at the flop instead of the turn (pot 80 flop / 84 turn), the all-in
    (pot 400 at the turn) counted in the slice."""
    from pokerlm.distill.losses import breakdown

    adv = breakdown(_records())["adversaries"]["bot-b"]
    assert adv["n_hands"] == 4 and adv["total_net_bb"] == pytest.approx(-272.0)
    assert set(adv["cells"]) == {"turn|r_10x", "turn|b_5x", "turn|r_40x", "showdown|a"}
    expected = {
        "turn|r_10x": (10.0, 10.0 / -272.0),
        "turn|b_5x": (-40.0, 40.0 / 272.0),
        "turn|r_40x": (-42.0, 42.0 / 272.0),
        "showdown|a": (-200.0, 200.0 / 272.0),
    }
    for key, (total, of_total) in expected.items():
        cell = adv["cells"][key]
        assert cell["n_hands"] == 1 and cell["share_hands"] == pytest.approx(0.25), key
        assert cell["sum_net_bb"] == pytest.approx(total) and cell["mean_net_bb"] == pytest.approx(total), key
        assert cell["share_of_total"] == pytest.approx(of_total), key
    sl = adv["in_slice"]
    assert sl["n_hands"] == 2 and sl["share_hands"] == pytest.approx(0.5)
    assert sl["sum_net_bb"] == pytest.approx(-30.0)
    assert sl["share_of_total"] == pytest.approx(-30.0 / -272.0)


def test_breakdown_keeps_the_adversaries_apart_whatever_the_record_order():
    """Mutation: one pool for all the adversaries, an adversary read from the file instead of `model`."""
    from pokerlm.distill.losses import breakdown

    records = _records()
    a, b = breakdown(records), breakdown(records[::-1])
    assert set(a["adversaries"]) == {"bot-a", "bot-b"}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_breakdown_is_plain_json():
    """The result is written as is by the command. Mutation: tuple keys or numpy scalars."""
    from pokerlm.distill.losses import breakdown

    assert json.loads(json.dumps(breakdown(_records())))["adversaries"]["bot-a"]["n_hands"] == 5


def _pot_hand(preflop, flop_bet=None):
    """Direct hand reaching the turn: `preflop` called, the flop checked down or `flop_bet` called, then the
    adversary bets 2x on the turn and the reference folds."""
    actions = [[0, preflop], [1, "c"]]
    actions += [[1, flop_bet], [0, "c"]] if flop_bet else [[1, "x"], [0, "x"]]
    actions += [[1, "x"], [0, "b_2x"], [1, "f"]]
    return _row("bot-s", 60010, "direct", actions)


@pytest.mark.parametrize(
    "preflop, flop_bet, turn_pot, in_slice",
    [
        ("r_3x", None, 6, False),
        ("r_7.5x", "b_2x", 19, False),
        ("r_10x", None, 20, True),
        ("r_7.5x", "b_2.5x", 20, True),
        ("r_20x", None, 40, True),
        ("r_40x", None, 80, True),
        ("r_40x", "b_2x", 84, False),
        ("r_60x", None, 120, False),
    ],
)
def test_in_slice_is_the_pot_at_the_start_of_the_turn_in_20_80_bounds_included(preflop, flop_bet, turn_pot, in_slice):
    """The pot at the start of the turn (worked out: twice the called totals) against [20, 80], bounds
    included. The cases 20 (from a pot of 15 on the flop) and 84 (from 80 on the flop) separate the pot of
    the turn from the pot of the flop. Mutation: 20 or 80 exclusive, a wider window, the pot read on the
    wrong street or at the end of the hand."""
    from pokerlm.distill.losses import breakdown

    adv = breakdown([_pot_hand(preflop, flop_bet)])["adversaries"]["bot-s"]
    assert adv["in_slice"]["n_hands"] == (1 if in_slice else 0), turn_pot
    assert adv["in_slice"]["share_hands"] == (1.0 if in_slice else 0.0)
    assert adv["in_slice"]["share_of_total"] == pytest.approx(1.0 if in_slice else 0.0)


def test_a_hand_with_a_pot_in_the_window_that_never_reaches_the_turn_is_not_in_slice():
    """Pot 20 on the flop, fold on the flop. Mutation: in_slice read from the pot of the last street reached."""
    from pokerlm.distill.losses import breakdown

    adv = breakdown([_hand_a5()])["adversaries"]["bot-a"]
    assert adv["in_slice"]["n_hands"] == 0 and adv["cells"]["flop|r_10x"]["n_hands"] == 1


CHECK = [[1, "x"], [0, "x"]]  # a street checked down (the big blind, seat 1, first)


@pytest.mark.parametrize(
    "actions, key",
    [
        ([[0, "f"]], "preflop|none"),
        ([[0, "r_3x"], [1, "c"], [1, "x"], [0, "b_2x"], [1, "f"]], "flop|r_3x"),
        ([[0, "r_3x"], [1, "c"]] + CHECK + [[1, "x"], [0, "b_2x"], [1, "f"]], "turn|r_3x"),
        ([[0, "r_3x"], [1, "c"]] + CHECK + CHECK + [[1, "x"], [0, "b_2x"], [1, "f"]], "river|r_3x"),
        ([[0, "r_3x"], [1, "c"]] + CHECK + CHECK + CHECK, "showdown|r_3x"),
        ([[0, "a"], [1, "c"]], "showdown|a"),
    ],
)
def test_last_street_reached_and_the_showdown(actions, key):
    """preflop / flop / turn / river by where the hand ends, `showdown` when the hands are compared (check
    down, or an all-in run out). Mutation: a last street off by one (the next street, or a showdown reported
    as river), the run-out of an all-in reported as preflop."""
    from pokerlm.distill.losses import breakdown

    row = _row("bot-s", 60020, "direct", actions)
    assert set(breakdown([row])["adversaries"]["bot-s"]["cells"]) == {key}


def test_a_river_fold_is_the_river_not_the_showdown():
    """The hand ends on the river with a fold: no showdown. Mutation: any hand that reaches the river
    reported as showdown."""
    from pokerlm.distill.losses import breakdown

    actions = [[0, "r_3x"], [1, "c"]] + CHECK + CHECK + [[1, "b_5x"], [0, "f"]]
    row = _row("bot-s", 60020, "direct", actions)
    assert set(breakdown([row])["adversaries"]["bot-s"]["cells"]) == {"river|r_3x"}  # r_3x preflop is the largest faced


@pytest.mark.parametrize(
    "orientation, actions, key",
    [
        # the largest is the first: 10x preflop, then 2x and 5x
        ("direct", [[0, "r_10x"], [1, "c"], [1, "x"], [0, "b_2x"], [1, "c"], [1, "x"], [0, "b_5x"], [1, "f"]], "turn|r_10x"),
        # the largest is the last: 3x preflop, 2x, then 10x
        ("direct", [[0, "r_3x"], [1, "c"], [1, "x"], [0, "b_2x"], [1, "c"], [1, "x"], [0, "b_10x"], [1, "f"]], "turn|b_10x"),
        # the reference opens, the adversary re-raises
        ("mirror", [[0, "r_3x"], [1, "r_10x"], [0, "f"]], "preflop|r_10x"),
        # the adversary never bets (it checks and calls): nothing faced, whatever the reference bets
        (
            "mirror",
            [[0, "r_3x"], [1, "c"], [1, "x"], [0, "x"], [1, "x"], [0, "b_5x"], [1, "c"], [1, "x"], [0, "x"]],
            "showdown|none",
        ),
    ],
)
def test_largest_bet_or_raise_faced(orientation, actions, key):
    """The token of the largest aggression of the ADVERSARY, over all the streets; the reference's own bets
    and raises are not faced. Mutation: the smallest, the first, the last, or the reference's own largest."""
    from pokerlm.distill.losses import breakdown

    row = _row("bot-s", 60021, orientation, actions)
    assert set(breakdown([row])["adversaries"]["bot-s"]["cells"]) == {key}


def test_the_reference_seat_follows_the_orientation():
    """The same actions on a direct and a mirror line give the opposite seat to the reference: on `direct` the
    reference is the big blind (seat 1) and wins the blind when the opponent folds, on `mirror` it is on seat 0
    and loses its blind when it folds. Mutation: the seat taken as 0 always or 1 always, the sign of the net."""
    from pokerlm.distill.losses import breakdown

    direct = breakdown([_row("bot-s", 60030, "direct", [[0, "f"]])])["adversaries"]["bot-s"]
    mirror = breakdown([_row("bot-s", 60030, "mirror", [[0, "f"]])])["adversaries"]["bot-s"]
    assert direct["total_net_bb"] == pytest.approx(+0.5)
    assert mirror["total_net_bb"] == pytest.approx(-0.5)


def test_breakdown_replays_on_the_engine_and_refuses_what_does_not_replay():
    """An action out of turn, an illegal action, and a logged net BB that differs from the replayed one are
    refused (a falsified line is never silently accepted). Mutation: the logged net trusted, the actions not
    replayed."""
    from pokerlm.distill.losses import breakdown

    out_of_turn = dict(_hand_a1(), actions=[[1, "f"]])
    with pytest.raises(ValueError):
        breakdown([out_of_turn])
    illegal = dict(_hand_a1(), actions=[[0, "x"]])  # no check preflop
    with pytest.raises(ValueError):
        breakdown([illegal])
    falsified = _hand_a1()
    falsified["net_bb_llm_seat1"] = -3.0
    falsified["net_bb_llm_seat0"] = 3.0
    with pytest.raises(ValueError):
        breakdown([falsified])


# ── the seed guard ─────────────────────────────────────────────────────────────────────────────────


def _row_with_seed(seed):
    """A fold line carrying the seed (a fold ends the hand whatever the cards)."""
    return _row("bot-s", seed, "direct", [[0, "f"]])


@pytest.mark.parametrize("seed", [20000, 21999, 40000, 59999, 62000, 0])
def test_seeds_outside_the_development_range_are_refused(seed):
    """The league seeds (20000-21999) and everything else outside 60000-61999 are refused with a message that
    names the seed and the range. Mutation: the guard removed, a range widened to the league, a bound off by
    one."""
    from pokerlm.distill.losses import breakdown

    with pytest.raises(ValueError) as exc:
        breakdown([_row_with_seed(seed)])
    assert str(seed) in str(exc.value) and "60000" in str(exc.value) and "61999" in str(exc.value)


@pytest.mark.parametrize("seed", [60000, 61999])
def test_the_bounds_of_the_development_range_are_accepted(seed):
    """Mutation: a bound off by one on either side."""
    from pokerlm.distill.losses import breakdown

    assert breakdown([_row_with_seed(seed)])["adversaries"]["bot-s"]["n_hands"] == 1


def test_one_bad_seed_refuses_the_whole_batch():
    """No partial result: a batch with one league seed among good ones is refused. Mutation: a guard that
    skips the bad records instead of refusing."""
    from pokerlm.distill.losses import breakdown

    with pytest.raises(ValueError):
        breakdown(_records() + [_row_with_seed(20000)])


# ── the command ─────────────────────────────────────────────────────────────────────────────────────


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def test_cli_loss_breakdown_reads_flat_and_vs_directories_and_writes_the_result(tmp_path, capsys):
    """The command reads `*.jsonl` under DIR and under `vs-*`, and writes exactly `breakdown(records)`.
    Mutation: a sub-directory ignored, an output that differs from the function."""
    from pokerlm.distill.__main__ import main
    from pokerlm.distill.losses import breakdown

    _write_jsonl(tmp_path / "dev" / "bot-a.jsonl", [h() for h in HANDS_A])
    _write_jsonl(tmp_path / "dev" / "vs-bot-b" / "bot-b.jsonl", [h() for h in HANDS_B])
    out = tmp_path / "out" / "loss-breakdown.json"
    assert main(["loss-breakdown", "--journals", str(tmp_path / "dev"), "--out", str(out)]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(breakdown(_records())))
    assert set(written["adversaries"]) == {"bot-a", "bot-b"}
    capsys.readouterr()


def test_cli_loss_breakdown_refuses_the_league_seeds_and_writes_nothing(tmp_path, capsys):
    """A journal with a league seed (20000) is refused: exit 2, a message naming the seed and the allowed
    range, no output file. Mutation: the guard missing in the command, the file written before the check."""
    from pokerlm.distill.__main__ import main

    _write_jsonl(tmp_path / "dev" / "bot-a.jsonl", [_hand_a1(), _row_with_seed(20000)])
    out = tmp_path / "out" / "loss-breakdown.json"
    assert main(["loss-breakdown", "--journals", str(tmp_path / "dev"), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "20000" in err and "60000" in err and "61999" in err
    assert not out.exists()


def test_cli_loss_breakdown_refuses_an_empty_directory(tmp_path, capsys):
    """No journal: a refusal, not an empty result that looks like a computation. Mutation: an empty
    breakdown written."""
    from pokerlm.distill.__main__ import main

    (tmp_path / "dev").mkdir()
    out = tmp_path / "out.json"
    assert main(["loss-breakdown", "--journals", str(tmp_path / "dev"), "--out", str(out)]) == 2
    assert not out.exists()
    capsys.readouterr()
