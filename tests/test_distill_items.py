"""Judge J6 of the solver-distillation experiment: the draw of the items of a tree, their category
and their fields.

Written BEFORE the implementation: RED until `pokerlm.distill.items` exists (each test imports it
inside its body). Per tree, `K = 48` (node, combo) pairs are drawn WITHOUT replacement, in
proportion to their play probability (probability of reaching the node under the equilibrium times
the normalised range weight of the actor), with the seed of the tree.

Interfaces chosen by this judge (the contract of phase 3, `items` part):

* `K = 48`;
* `draw_seed(draw_seed, tree_id) -> int`: the first 8 hex digits of `sha256(f"{draw_seed}|{tree_id}")`
  read in base 16 (`draw_seed` in decimal, UTF-8; `tree_id = "<class>|<line>"`);
* `play_weight(node, combo) = node.reach * node.range_weights[combo]` (0 if the combo is absent) and
  `candidates(nodes) -> [(path_text, combo, weight)]` for the combos of positive weight, `path_text`
  being `" ".join(node.path)`;
* `draw_pairs(candidates, k, seed) -> [(path_text, combo)]`: the candidates are sorted ascending by
  `(path_text, combo)`, the indices are `numpy.random.default_rng(seed).choice(n, size=k,
  replace=False, p=weights / weights.sum())`; when at most `k` candidates have a positive weight,
  all of them are returned (ascending order) and none of zero weight;
* `draw_tree_items(nodes, tree_id, draw_seed, k=K)`: `candidates` then `draw_pairs` with `draw_seed(...)`;
* `pot_band(pot_bb)` -> `"20-35"`, `"35-55"` or `"55-80"` (lower bound included, upper excluded,
  the last band closed at 80; outside `[20, 80]` is a `ValueError`: a CONVENTION of this judge, the
  pre-registration names the bands without the boundary rule);
* `role_of(street_tokens)`: the aggressive tokens (`b_*`, `r_*`, `a`) played so far on the street:
  none -> `"opens"`, one -> `"facing_bet"`, two or more -> `"facing_raise"`;
* `category(street, role, pot_bb) -> "<street>|<role>|<band>"`, e.g. `"turn|opens|20-35"`; `CATEGORIES`
  lists the 2 x 3 x 3 = 18 of them;
* `build_item(*, tree, cluster, path_text, combo, prompt, legal, P, pot_bb, street, role) -> dict`
  with exactly the keys `id, cluster, tree, prompt, legal, P, category, pot_bb`.

The two literal draws (`test_j6_draw_pairs_literal_stream`) pin the numpy generator stream of the
pre-registered algorithm: a numpy upgrade that changed `Generator.choice` would fail them, which is
the point (the draw is part of the pre-registration).
"""

from __future__ import annotations

import pytest


def _items():
    from pokerlm.distill import items

    return items


def _node(path, reach, weights):
    from pokerlm.distill.projection import SolvedNode

    return SolvedNode(
        path=tuple(path),
        actor="BB",
        pot_bb=40.0,
        to_call_bb=0.0,
        stack_bb=180.0,
        actions=[("check", None)],
        strategy={},
        reach=reach,
        range_weights=dict(weights),
    )


def test_j6_k_is_48_and_the_draw_seed_is_the_hash_of_the_tree():
    """`K = 48`; the seed of a tree is the first 8 hex digits of `sha256("20270102|<class>|<line>")`:
    2358274963 for `2c7c8cQd|L1`, 3975541082 for `2c7c8cQd|L2` (another separator, the line left
    out, or a different seed changes them)."""
    i = _items()
    assert i.K == 48
    assert i.draw_seed(20270102, "2c7c8cQd|L1") == 2358274963
    assert i.draw_seed(20270102, "2c7c8cQd|L2") == 3975541082
    assert i.draw_seed(20270103, "2c7c8cQd|L1") != 2358274963


def test_j6_play_weight_is_reach_times_range_weight():
    """A node of reach 0.8 with a normalised actor range gives each combo `0.8 x its weight`; a combo
    outside the range, or of weight 0, is not a candidate."""
    i = _items()
    node = _node(["b_15x"], 0.8, {"AhKd": 0.25, "QsQc": 0.75, "Jh3h": 0.0})
    assert i.play_weight(node, "AhKd") == pytest.approx(0.2)
    assert i.play_weight(node, "QsQc") == pytest.approx(0.6)
    assert i.play_weight(node, "7h2d") == 0.0
    cands = i.candidates([node])
    assert sorted(cands) == [("b_15x", "AhKd", pytest.approx(0.2)), ("b_15x", "QsQc", pytest.approx(0.6))]


def test_j6_draw_is_proportional_to_play_probability_on_two_nodes():
    """Two nodes of play weight 0.8 and 0.2 (ten combos each): over 4 000 seeds, one pair drawn each
    time falls on the 0.8 node 80 % of the time (3 sigma = 1.9 points), not 50 %. M8 (a uniform draw,
    over the pairs or over the nodes) gives 50 %; a draw ignoring the reach gives 50 % as well."""
    i = _items()
    heavy = _node(["x"], 0.8, {f"A{n}": 0.1 for n in range(10)})
    light = _node(["b_15x"], 0.2, {f"B{n}": 0.1 for n in range(10)})
    cands = i.candidates([heavy, light])
    assert sum(w for _, _, w in cands) == pytest.approx(1.0)
    on_heavy = sum(1 for seed in range(4000) if i.draw_pairs(cands, 1, seed)[0][0] == "x")
    assert 0.77 <= on_heavy / 4000 <= 0.83


def test_j6_draw_has_no_replacement_and_keeps_only_positive_weights():
    """48 drawn from 60 pairs give 48 DISTINCT pairs, whatever the seed (a draw with replacement
    repeats the heavy ones); with weights (100, 1, 1, 1, 1) and k = 3 the three are distinct too;
    with only two positive-weight pairs and k = 3 exactly those two come back, in ascending order,
    and the zero-weight pairs never do."""
    i = _items()
    cands = [("n", f"c{n:02d}", 1.0 + (n % 7)) for n in range(60)]
    for seed in (0, 1, 2, 3, 20270102):
        drawn = i.draw_pairs(cands, 48, seed)
        assert len(drawn) == 48 and len(set(drawn)) == 48
    skewed = [("n", "heavy", 100.0)] + [("n", f"c{n}", 1.0) for n in range(4)]
    for seed in range(50):
        drawn = i.draw_pairs(skewed, 3, seed)
        assert len(set(drawn)) == 3
    few = [("a", "z", 0.5), ("a", "b", 0.5), ("a", "w", 0.0), ("b", "w", 0.0)]
    assert i.draw_pairs(few, 3, 1) == [("a", "b"), ("a", "z")]


def test_j6_draw_is_deterministic_for_one_seed_and_independent_of_the_input_order():
    """Same candidates, same seed: same pairs, to the item; the candidates are sorted by (path text,
    combo) before the draw, so a shuffled or reversed input gives the same result. Another seed
    gives a different draw."""
    i = _items()
    cands = [("n1", "AhKd", 0.5), ("n1", "QsQc", 0.2), ("n2", "7h2d", 0.1), ("n2", "Jh3h", 0.15), ("n3", "9c9d", 0.05)]
    a = i.draw_pairs(cands, 3, 12345)
    assert a == i.draw_pairs(cands, 3, 12345)
    assert a == i.draw_pairs(list(reversed(cands)), 3, 12345)
    assert a == i.draw_pairs(cands[2:] + cands[:2], 3, 12345)
    assert {p for p in a} != {p for p in i.draw_pairs(cands, 3, 12346)}


def test_j6_draw_pairs_literal_stream():
    """The pre-registered algorithm on five candidates: seed 12345 / k = 3 gives (n1, AhKd), (n2,
    7h2d), (n2, Jh3h), in that order; seed 12346 gives (n1, AhKd), (n1, QsQc), (n2, Jh3h); and seed
    `draw_seed(20270102, "T|L1")` with k = 2 gives (n1, AhKd), (n1, QsQc)."""
    i = _items()
    cands = [("n1", "AhKd", 0.5), ("n1", "QsQc", 0.2), ("n2", "7h2d", 0.1), ("n2", "Jh3h", 0.15), ("n3", "9c9d", 0.05)]
    assert i.draw_pairs(cands, 3, 12345) == [("n1", "AhKd"), ("n2", "7h2d"), ("n2", "Jh3h")]
    assert i.draw_pairs(cands, 3, 12346) == [("n1", "AhKd"), ("n1", "QsQc"), ("n2", "Jh3h")]
    assert i.draw_pairs(cands, 2, i.draw_seed(20270102, "T|L1")) == [("n1", "AhKd"), ("n1", "QsQc")]


def test_j6_a_tree_draws_k_items_with_the_seed_of_the_tree():
    """A tree of two nodes and 100 combos draws 48 pairs by `draw_tree_items`; the same tree id
    gives the same pairs, another tree id other pairs; a node of reach 0 never contributes."""
    i = _items()
    a = _node(["x"], 0.6, {f"c{n:03d}": 0.01 for n in range(100)})
    b = _node(["b_15x"], 0.4, {f"d{n:03d}": 0.01 for n in range(100)})
    dead = _node(["b_30x"], 0.0, {"zz": 1.0})
    drawn = i.draw_tree_items([a, b, dead], "2c7c8cQd|L1", 20270102)
    assert len(drawn) == 48 and len(set(drawn)) == 48
    assert all(path != "b_30x" for path, _ in drawn)
    assert drawn == i.draw_tree_items([a, b, dead], "2c7c8cQd|L1", 20270102)
    assert drawn != i.draw_tree_items([a, b, dead], "2c7c8cQd|L2", 20270102)
    assert len(i.draw_tree_items([a], "t", 1, k=5)) == 5


@pytest.mark.parametrize(
    "pot, band",
    [(20.0, "20-35"), (34.99, "20-35"), (35.0, "35-55"), (54.99, "35-55"), (55.0, "55-80"), (80.0, "55-80")],
)
def test_j6_pot_bands(pot, band):
    """The three pot bands of the category, boundaries included on the lower side (a judge
    convention): 35 is `35-55`, 55 is `55-80`, 80 closes the last band."""
    assert _items().pot_band(pot) == band


@pytest.mark.parametrize("pot", [19.99, 80.01, 0.0, 200.0])
def test_j6_pot_outside_the_window_has_no_band(pot):
    """A pot outside `[20, 80]` is never an item: `ValueError`, not a clamp to the nearest band."""
    with pytest.raises(ValueError):
        _items().pot_band(pot)


def test_j6_role_counts_the_aggressive_tokens_of_the_street():
    """Nothing or a check opens; one bet or an all-in shove is a bet to face; a raise over it, or
    two aggressive tokens, is a raise to face. A count of `x` or `c` tokens does not matter."""
    i = _items()
    assert i.role_of([]) == "opens"
    assert i.role_of(["x"]) == "opens"
    assert i.role_of(["b_15x"]) == "facing_bet"
    assert i.role_of(["x", "b_30x"]) == "facing_bet"
    assert i.role_of(["a"]) == "facing_bet"
    assert i.role_of(["b_15x", "r_40x"]) == "facing_raise"
    assert i.role_of(["b_15x", "a"]) == "facing_raise"


def test_j6_categories_are_street_role_and_pot_band():
    """18 categories (2 streets x 3 roles x 3 pot bands), pinned strings; a street or role outside
    the closed vocabulary is a `ValueError`."""
    i = _items()
    assert i.category("turn", "opens", 20.0) == "turn|opens|20-35"
    assert i.category("river", "facing_raise", 60.0) == "river|facing_raise|55-80"
    assert i.category("turn", "facing_bet", 47.5) == "turn|facing_bet|35-55"
    assert len(i.CATEGORIES) == 18 and len(set(i.CATEGORIES)) == 18
    assert "river|opens|35-55" in i.CATEGORIES
    with pytest.raises(ValueError):
        i.category("flop", "opens", 30.0)
    with pytest.raises(ValueError):
        i.category("turn", "limps", 30.0)


def test_j6_item_has_exactly_the_eight_fields():
    """`{id, cluster, tree, prompt, legal, P, category, pot_bb}`, `P` aligned with `legal`, the
    category computed from street, role and pot, the id stable for one (tree, path, combo)."""
    i = _items()
    item = i.build_item(
        tree="2c7c8cQd|L1",
        cluster="2c7c8cQd",
        path_text="b_15x",
        combo="AhKd",
        prompt="[NLH] ...",
        legal=["f", "c", "r_30x", "a"],
        P=[0.1, 0.5, 0.3, 0.1],
        pot_bb=36.5,
        street="turn",
        role="facing_bet",
    )
    assert set(item) == {"id", "cluster", "tree", "prompt", "legal", "P", "category", "pot_bb"}
    assert item["category"] == "turn|facing_bet|35-55"
    assert item["cluster"] == "2c7c8cQd" and item["tree"] == "2c7c8cQd|L1"
    assert len(item["P"]) == len(item["legal"]) == 4
    assert item["id"] == i.build_item(
        tree="2c7c8cQd|L1", cluster="2c7c8cQd", path_text="b_15x", combo="AhKd", prompt="other",
        legal=["f", "c"], P=[0.5, 0.5], pot_bb=36.5, street="turn", role="facing_bet",
    )["id"]
    other = i.build_item(
        tree="2c7c8cQd|L1", cluster="2c7c8cQd", path_text="b_15x", combo="QsQc", prompt="p",
        legal=["f", "c"], P=[0.5, 0.5], pot_bb=36.5, street="turn", role="facing_bet",
    )
    assert other["id"] != item["id"]


def test_j6_item_p_is_the_given_vector_in_the_order_of_legal():
    """`P[i]` is the mass of `legal[i]`: the vector is stored as given, never reordered (the items
    are consumed positionally against `legal`). Mutation M8r (P copied sorted) turns
    `[0.5, 0.125, 0.25, 0.125]` into `[0.125, 0.125, 0.25, 0.5]`."""
    i = _items()
    item = i.build_item(
        tree="2c7c8cQd|L1", cluster="2c7c8cQd", path_text="b_15x", combo="AhKd", prompt="p",
        legal=["f", "c", "r_30x", "a"], P=[0.5, 0.125, 0.25, 0.125], pot_bb=36.5, street="turn", role="facing_bet",
    )
    assert item["P"] == [0.5, 0.125, 0.25, 0.125]
    assert item["legal"] == ["f", "c", "r_30x", "a"]
    assert dict(zip(item["legal"], item["P"])) == {"f": 0.5, "c": 0.125, "r_30x": 0.25, "a": 0.125}
