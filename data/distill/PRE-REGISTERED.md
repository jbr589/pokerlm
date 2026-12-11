# Pre-registration: distilling an equilibrium solver into PokerLM by training one weight matrix

Written on 2026-12-09 and committed, tagged `distill-prereg` and pushed **before any solver output, any target, any
training run and any read of the sealed test set T exists**. Every number below is also in `preregistration.toml` (the
machine-readable twin; if the two ever differ, the TOML file rules and the difference is a defect to report). Nothing
here is "to be decided later": margins and the G9 floor are formulas whose only free inputs are measured on the reference
model alone (calibration, before any training). Nothing in this file is a result.

## Question and hypotheses

On a narrow slice of the game (turn and river, heads-up, 200 BB, pots of 20 to 80 BB), can the reference model
(2,737,536 parameters, checkpoint SHA-256 in `preregistration.toml`) be brought **closer to the strategy of an
equilibrium solver** by training **one weight matrix** (`blocks.<l>.mlp.fc2.weight`, the layer `l` chosen on a
grid) on solver targets, **at an acceptable price for the rest of its behaviour**?

* **HA (gain).** On boards never seen (the sealed set T), the relative reduction of the KL to the targets,
  `R = 1 - KL_theta / KL_ref`, is greater than `r_min = 0.30`.
* **HB (no collateral damage).** None of the five veto guards (G0, G0b, G1, G2, G9) degrades beyond its margin.
* **HC (exploratory).** Without the anchor term the collateral damage appears (arms D0 and D0'); the arm D-all keeps the
  anchor and tests the constraint "one weight matrix only". They never enter the verdict.

**A negative result is published** as it stands. "Inconclusive" never means "equal".

## What the target is, and what it is not

The target of an item is the strategy of a **sub-game solution**: the solver is given the board, the pot and
**ranges derived from the reference model itself** (see Ranges). It is therefore **not a global equilibrium**
(GTO): it is the equilibrium of a spot against opponents who play like the reference played to get there. This is
written again in Limits.

## Universe

Root of every tree = the **turn**, heads-up, 200 BB effective at the start of the hand. Three frozen lines (the
preflop and flop actions are scripted, not solved):

| line | preflop | flop | pot at the root (BB) | remaining stack (BB) |
|---|---|---|---|---|
| L1 | SB `r_3x`, BB `r_10x`, SB `c` | `x x` | 20 | 190 |
| L2 | SB `r_3x`, BB `r_10x`, SB `c` | BB `b_7.5x`, SB `c` | 35 | 182.5 |
| L3 | SB `r_3x`, BB `r_10x`, SB `r_30x`, BB `c` | `x x` | 60 | 170 |

Window: `[20, 80]` BB (bounds included) on `pot_bb` **of the node** (the `Engine.snapshot` convention: the bets of the street are
included). A node outside the window is never an item. Turn and river nodes both exist.

**Solver tree, per street.** First actor: check | bet {33 %, 67 %, 100 % of the pot} | all-in. After a check, the
second actor: the same. Facing a bet: fold | call | raise {50 %, 100 % of the pot after the call} | all-in. **One raise
per street**: after it, fold or call only (no re-raise, all-in included). Raise convention:
`raise_to = bet_faced + f x (node_pot + bet_faced)`, `node_pot` in the `Engine.snapshot` sense (street bets, the faced
bet included). The adapter **verifies this convention on the real amounts of a solved tree** (gap at most 0.01 BB);
otherwise it stops and reports.

## Abstraction and the collision calculation

Sizings map to the `x` buckets of `pokerlm.lang.buckets` (2, 2.5, 3, 3.5, 4, 5, 7.5, 10, 15, 20, 30, 40, 60, 80, 120, 200
BB; relative distance; ties to the smaller bucket; all-in beyond 300 BB). Between two consecutive buckets `a < b` the
cell boundary is `2ab/(a+b)`; the widest cell is that of `120x`, `[96, 150]`, upper-to-lower ratio **1.5625**, within the reachable range (`bb_stack <= 200`; buckets `>= bb_stack` map to `a`, see `pokerlm/table/sizing`); in that range (amounts at most 80 BB for bets;
raises above 150 BB map to `a`) every other cell has a ratio of at most 1.4286.

**Calculation of drafting (replayed by `tests/test_distill_abstraction`, the abstraction test, to be written before the implementation, see the acceptance tests; never a result of the experiment).**

* **Bets {33, 67, 100 %}.** Over every node pot from 20 to 80 BB (step 0.05, 1,201 pots): **0 collision**. Reason: the
  ratio of the two largest bets, 100/67 = 1.49, exceeds the ratio of every cell other than `120x`, and a pair of bets can
  share the `120x` cell only from a pot of 143 BB. Rounding error of the bet to its bucket, relative to the amount: median
  9 %, maximum 25 %.
* **Raises.** Grid: node pot 20 to 80 BB (step 0.25, 241 pots, the faced bet included) x faced bet of 33, 67 or 100 % of
  the pre-bet pot = 723 points. **{67 %, 100 %} collides**: 141 of 723 points with the convention above, 105 with the
  `token_to_amount_bb` convention (raise to the bet faced plus `f x (node_pot + 2 x bet_faced)`); for example node pot 22.25
  facing 33 %: 24.13 and 33.29, both `30x`. **{50 %, 100 %} gives 0 of 723 under both conventions**: the ratio of the
  two raises is at least 1.60, above the largest cell ratio 1.5625, so two raises never fall in one bucket. **The retained
  raise sizes are {50 %, 100 %}.**
* **Exact tree of the three lines inside the window**: the law is **0 collision and 0 token outside `legal`** on the
  exact tree, under the retained raise convention (`raise_to = facing + f x (node_pot + facing)`, node pot as in
  `Engine.snapshot`); the abstraction test re-derives it by exact enumeration. The node and action counts of the tree are
  printed by `tests/test_distill_abstraction` (to be written before the implementation, see the acceptance tests) under the definition "full tree by path, turn and river"; they are not
  asserted here. Under the `token_to_amount_bb` convention the 100 % raise can coincide with the all-in on some river nodes,
  hence the verification on **real** amounts of a solved tree and the summing / stop rule below.
* If the **real** convention of the solver gives collisions (for example a raise equal to the all-in), they are
  **summed** by the projection law and **measured** on the exact tree; more than 2 % of the nodes of the window: stop and report.

## Splits (T, V, Tr)

"T", "V" and "Tr" name the sets of **this** experiment, unrelated to the T and V sets of the weight-editing experiment.

* **Board class** = the **unordered** set of the four turn cards, canonised up to the 24 permutations of the suits. A card is
  written as a rank character (`23456789TJQKA`) then a suit character (`cdhs`). For each suit permutation the four cards
  are sorted by (rank index, suit index); the canonical form is the lexicographically smallest of the 24 sorted tuples;
  its text is the four card texts concatenated (for example `2c2d3c4h`). There are 16,432 classes.
* **Rank** of a class = SHA-256 of the text `<SPLIT_SEED>|<class text>` (decimal seed, UTF-8), compared as the
  hexadecimal digest. The first **134** classes are **T** (sealed), the next **67** are **V**, the remaining 16,231 are **Tr**.
  A tree is a (class, line) pair: about 402 trees in T, 201 in V, **603** evaluation trees.
* **Instance** of a class: the canonical four cards; the turn card is `canon[int(first 8 hex digits of
  sha256("<DRAW_SEED>|<class text>"), 16) % 4]`; the flop is the other three.
* **River anti-leak.** `class5` = canonical form of the unordered set of the five cards. A river item of V is discarded if
  its `class5` is reachable from a root of T (48 rivers per root); a river item of Tr is discarded if it is reachable from
  T or V. Discarded items are counted.
* **Flops are shared** between the sets: the claim is "turn and river boards never seen", not "flops never seen".
* **Training tiers** N = 1,000, 3,000, 10,000 trees of Tr, **nested** (the first N by ascending rank, rank =
  SHA-256 of `<SPLIT_SEED>|<class text>|<line>`).
* **`val-hands`** (the 2,000 hand keys of `data/weight-edit/splits/`) are split by SHA-256 of `<HAND_SEED>|<hand key>`:
  the 1,000 smallest = the **selection half**, the other 1,000 = the **veto half**.

## Ranges

`w_i(c)` = product, over every decision of player `i` (preflop and flop), of `P_ref(token played | prompt, combo c)`
(the reference model's softmax at T = 1, masked to the legal tokens and renormalised); combos blocked by the board get
weight 0; the weights are normalised, then pruned below `RANGE_FLOOR = 1e-3` times the maximum. **Derived from the
reference model, hence the target is not a global equilibrium.** The prompts use exactly the league format:
`" ".join(Engine.cpn_view(seat))` preceded by `[BOS]`, with the bucket tokens (`r_10x`, `b_7.5x`, `x`, `c`, `f`).

## Solver

**TexasSolver** (AGPL-3.0), commit pinned in `solver.toml` (SHA, date, licence) **before any generation** (the placeholder
`TBD-before-generation` is what this commit carries), built locally, **never redistributed or linked**; this repository holds only a JSON
adapter and the generation script. Target accuracy 0.5 % of the pot, at most `I_MAX = 200` iterations. A tree that has not
converged (above 1 % of the pot) is discarded and counted; more than 5 % of discarded trees: stop and report.

## Projection and items

Projection `project(node, combo) -> (legal, P)`: `f`, `x`, `c` map directly; a bet or raise maps through
`amount_to_token(kind, amount_bb, pot_bb, bb_stack)` (`amount_bb` is a **street total**, not an increment; `bb_stack` is the
street ceiling, 200 minus the chips committed before the street); the all-in maps to `a`; **probabilities of actions that project to the
same token are summed**; never a token `p`. `legal` = the engine's legal tokens (no `_*p`). A projected token outside
`legal`: the item is **discarded and counted** (more than 2 %: stop and report). Two tree paths with the same prompt: the
targets are merged, weighted by play probability, and counted (more than 1 % of the prompts: stop and report).

Items: per tree, **K = 48** (node, combo) pairs drawn **without replacement, proportionally to their play probability**
(probability of reaching the node under the equilibrium times the actor's normalised range weight); the candidates are listed in
ascending order of (node path text, combo text) and drawn by `numpy.random.default_rng(seed).choice(n, size=K, replace=False,
p=weights / weights.sum())` (successive draws, each proportional to the remaining weights; all candidates are kept if fewer than K
have a positive weight), with `seed = int(first 8 hex digits of sha256("<DRAW_SEED>|<tree id>"), 16)`, decimal `DRAW_SEED`,
tree id = `<class text>|<line>`. An item is `{id, cluster, tree, prompt, legal, P, category, pot_bb}`; the cluster is the
board class; the category is street {turn, river} x role {opens, facing a bet, facing a raise} x pot band {20-35, 35-55,
55-80} BB.

## Seeds

`SPLIT_SEED = 20270101`, `DRAW_SEED = 20270102`, `BOOT_SEED = 20270103`, `HAND_SEED = 20270104`,
`REPLAY_SEED = 20270105`; training seeds 0, 1, 2; league 20000-21999 (paired with `data/rule-bots`); duel 40000-41999.
At drafting every `seed` field of every journal under `data/` of the main branch was read: none lies in 40000-41999, the
range 20000-21999 occurs only in `data/rule-bots` (intended), and none of the five constants appears in an earlier
pre-registration.

## Metrics

All KL are measured at **T = 1**, `Q` = softmax over the legal tokens of the item, renormalised; where `P > 0` and `Q`
underflows, `Q` is floored at `1e-12` before the logarithm (documented, never silent).

* `KL = sum over P > 0 of P (ln P - ln Q)`; also TV, the mass outside the support of `P`, the **coarse KL** on the three
  classes {fold, check/call, bet/raise}, the **marginal base** `M` (mean target distribution of the items of Tr by
  category x signature of the legal tokens; a cell absent from Tr falls back to the mean target distribution of its category,
  then to the uniform distribution on `legal`) and its KL.
* Aggregate = mean over items; **bootstrap by cluster at one level**, 2,000 resamples. For the KL to the solver targets (C1, `R`,
  `R_marg`, coarse KL, KL of `M`) the cluster is the **board class** of the item; each cluster is reduced to an aggregate row
  (sum of the item KL, number of items); clusters are drawn with replacement and items are **never** resampled inside a drawn
  cluster; the resampled KL is the weighted ratio estimator (sum of the KL sums / sum of the item counts over the drawn
  clusters). Draw: `rng = numpy.random.default_rng(BOOT_SEED)`, `pick = rng.integers(0, k, size=(2000, k))` in a single call
  (row `b` is resample `b`, `k` = number of clusters, clusters in ascending order of cluster key); this is the one-level draw of
  `cluster_ratio_samples` in the `metrics` module of `pokerlm.weightedit`, of which only the seed convention (`BOOT_SEED`,
  `BOOT_SEED + 1`) is shared with the weight-editing experiment. `R*` of a resample = mean over the 3 seeds of `1 - KL*_theta /
  KL*_ref`, all KL computed on the same drawn clusters. `CV_V` and the MDE use the same per-cluster aggregates, without resampling.
  The guards use the same one-level procedure with their own rows and seeds (section Vetoes).
* **`R = 1 - KL_theta / KL_ref`** (primary); reported: **`R_marg = 1 - KL_theta / KL_M`**, the coarse KL of theta, of the
  reference and of `M`, TV, and a breakdown by category.

## Power and the minimum detectable effect

`MDE(C1) = (1.645 + 0.842) x (1 - r_min) x CV_V x sqrt(2) / sqrt(n_T)`, with `r_min = 0.30`, `n_T = 134` and `CV_V` =
standard deviation (ddof 1) over mean of the per-cluster mean KL of the reference over the clusters of V; numerically
the coefficient of `CV_V` is about 0.2127. **If `MDE > r_min / 2 = 0.15`, the verdict is `indeterminate` and everything
stops before any training**; the decision is the experimenter's. A non-committing estimate (`feasibility`) is printed
after the targets of V are generated; the official figure is the calibration on V.

## Loss, training and volumes

`L = mean over items KL(P || Q) + gamma x mean over replay sequences NLL + beta x mean over replay postflop positions
KL(pi_ref || pi_theta)`, with `gamma = 1`.

* Only `blocks.<l>.mlp.fc2.weight` learns; **every other tensor stays identical to the byte**. `pi_ref` is a frozen copy of
  the reference, always in `eval()`; the student runs in `train()` (dropout 0.1).
* **Replay and anchor use complete hands** of the training corpus: 20,000 hands of at most 256 tokens (`REPLAY_SEED`), no cut to
  64 tokens, **disjoint from `val-hands`**. The NLL covers every token; the anchor KL covers the **postflop positions**
  (input positions from the token `[FLOP]` included), full softmax at T = 1.
* Per step: 128 items + 64 replay sequences; AdamW, weight decay 0, gradient clip 1.0, warm-up 5 % of the steps, cosine
  decay to 10 %. Tier 1,000: 8 epochs = 3,000 steps; tier 3,000: 4 epochs = 4,500 steps; tier 10,000: 2 epochs = 7,500 steps.
* Device: GPU with deterministic algorithms if the step time justifies it (a limit, written), otherwise CPU; chosen on a
  20-step timing, recorded, changing no rule.

## Grid, selection and freeze

Grid on **V**, tier 1,000, seed 0, **selection half** of `val-hands`: `l in {0..5}` x `lr in {3e-4, 1e-3}` x
`beta in {0.5, 2}` = **24 configurations**. **Lexicographic selection** (the lesson of the 0.1.2 model): among the
configurations that pass every veto on V (point estimate, degradation below the margin), keep those whose V KL is within
**5 % (relative, bound included: KL at most 1.05 x the lowest)** of the lowest among them; take the one of **lowest G2**; ties: smallest `l`, then smallest learning
rate. A configuration whose training diverges (NaN) does not pass. No configuration passes: stop and report. The choice is written in `frozen.toml` (configuration, SHA-256 of this
pre-registration, of `calibration.toml`, of the manifest of the targets, the full grid table) and reused at the higher tiers.

## Calibration

On V, with the reference alone, **before any training**, written to `calibration.toml` with its provenance (SHA-256 of
this pre-registration, of the reference checkpoint, of the manifest of the targets): `KL_ref(V)`, `CV_V`, `MDE(C1)`, the
standard error of the reference for every guard, the margins and the G9 floor. Margin rule: `margin_g = max(floor_g,
2 x SE_ref_g)`, where `SE_ref` is the standard deviation (ddof 1) of the 2,000 resampled values of the reference value of the guard, under the one-level cluster bootstrap of the section Primary test and vetoes (for G1,
G2-corpus and G9, measured on the **veto half** of `val-hands`, the half used at the verdict). The floors
come from the calibration of the weight-editing experiment, which uses the same reference (SHA-256 of its
`calibration.toml`: `a190f2baa714f535963a90ebd22da2182bfea404182aeb79701873b0d7051bff`).

## Primary test and vetoes

**C1** (read once, at the highest tier reached): `R` = the mean over the 3 seeds of `1 - KL_theta(seed) / KL_ref` on **T**.
H0: `R <= r_min = 0.30`; one-sided; `p = (1 + #{R* <= r_min}) / (B + 1)`, `B = 2,000`. **Same-sign rule**: the sign of
`R(seed) - r_min` must be the same on the three seeds, otherwise `p = 1`; an exact zero counts as a negative sign (no gain). C1 is the single primary test (Holm over 1,
alpha 0.05).

**Vetoes** (one-sided non-inferiority; degradation `d_g` averaged over the 3 seeds and paired with the reference on the
same clusters; H0 `d_g >= margin_g`; `p = (1 + #{d_g* >= margin_g}) / (B + 1)`; **Holm at alpha 0.05 over the 5**; a veto is
raised when non-inferiority is not shown; no same-sign rule):

| veto | statistic | floor of the margin |
|---|---|---|
| G0 | mean `P_T(continue | legal)` on the contrast set C, T = 0.8; `d` = reference - arm | 0.05 |
| G0b | the same on C2 (facing a raise); `d` = reference - arm | 0.05 |
| G1 | negative log-likelihood per token on the veto half of `val-hands`; `d` = arm - reference | 0.02 |
| G2 | `(m_O + m_corpus) / 2`: KL(reference \|\| arm) on the items of O whose `family` field is not `FB-l` and on the first 64 tokens of the veto-half hands | 0.05 |
| **G9** | mean KL(reference \|\| arm) over the **postflop positions** of the veto half of `val-hands`, full softmax, T = 1 | `min(0.05, 0.25 x KL_ref(V))` |

**G9 floor rule.** `floor_G9 = min(0.05, 0.25 x KL_ref(V))` and `margin_G9 = max(floor_G9, 2 x SE_ref_G9)`. It is never laxer than
the G2 of the 0.1.2 model (cap 0.05) and stricter when the targeted gap is small. The fraction 0.25 is a **convention
fixed here, not a derived quantity**. For G2 and G9 the reference has KL 0 with itself, so `SE_ref = 0` and the margin is the floor.

**Bootstrap of the guards** (one level, exactly `cluster_ratio_samples` of the `metrics` module of `pokerlm.weightedit`, as used
by its `measure` module): one row per cluster `{value, weight}`, rows in ascending order of cluster key; guard value =
`sum(weight x value) / sum(weight)`; `rng = numpy.random.default_rng(seed)`, `pick = rng.integers(0, k, size=(2000, k))`, resampled
value = `sum(weight[pick] x value[pick]) / sum(weight[pick])` along each row of `pick`; `SE` = standard deviation (ddof 1) of the
2,000 resampled values. Rows: **G0, G0b, G2-O**: cluster = the item cluster, value = mean over the items of the cluster, weight =
number of items; **G1**: cluster = hand, value = NLL / tokens of the hand, weight = its tokens; **G2-corpus, G9**: cluster = hand,
value = sum of the KL over the hand positions / number of positions, weight = number of positions (a hand without a position is
dropped). Seeds: `BOOT_SEED` for G0, G0b, G1, G2-O and G9; `BOOT_SEED + 1` for G2-corpus. The reference and the three seeds
share the same `pick` within one statistic. G2: its two parts are resampled independently, the resampled G2 is the mean of the two
resampled part values and `SE = 0.5 x hypot(SE_O, SE_corpus)`.

**G2 computation** (as in the `measure` module of `pokerlm.weightedit`): temperature T = 1; softmax over the **full vocabulary** on both
parts (no legal mask, no renormalisation); `KL = sum over the tokens of reference probability > 0 of p_ref (ln p_ref - ln p_arm)`;
corpus part in float64 log-softmax without floor; items part from probabilities of a float32 softmax stored as float64, with the logarithms guarded against
underflow at 1e-300 (the numerical guard of that code). The `Q_floor` of Metrics applies **only** to the KL to the solver
targets, never to G2.

G1, G2-corpus and G9 use the **selection half** at the grid and the **veto half** at the verdict; G0, G0b and G2-O use their
whole sets at both (a written limit: they are not halved). The sets C, C2 and O are those of the weight-editing
experiment (SHA-256 in `preregistration.toml`).

**Monitored, never vetoes: G3 to G8.** G3, G4, G5 and G8 are defined as in the weight-editing pre-registration (SHA-256 in
`preregistration.toml`); its G6 (local league) and G7 (duel) are replaced by the secondary league and the duel below.

## Verdicts

| verdict | condition |
|---|---|
| `pass` | C1 significant AND `R > r_min` AND no veto raised (every veto non-inferior) |
| `gain_vetoed` | C1 significant AND `R > r_min` AND at least one veto raised |
| `below_threshold` | every other outcome after a read of T: NOT (C1 significant AND `R > r_min`), whatever the vetoes (raised vetoes are then reported, descriptive); also any training seed that failed (divergence, NaN) at the verdict tier, named in the report (precedent: weight-editing, a failed run counts as `pass = false`) |
| `indeterminate` | stop before any read of T, exactly two conditions: `MDE > r_min / 2`, or no configuration passes the vetoes on V |

Any **other** rule of this file that says stop or stop-and-report, at any moment and in particular after the freeze (node
collision share above 2 %, more than 5 % of trees not converged, more than 2 % of items outside `legal`, more than 1 % of
prompt collisions, raise-convention gap above 0.01 BB, resource stop), emits **no verdict**: the report names the stop.

**Priority**, first match wins: (1) a named stop other than the two `indeterminate` conditions (no verdict); (2) `indeterminate`; (3) a failed seed at the verdict tier
gives `below_threshold`; (4) NOT (C1 significant AND `R > r_min`) gives `below_threshold`; (5) C1 significant AND
`R > r_min` AND at least one veto raised gives `gain_vetoed`; (6) otherwise `pass`. Every combination of outcomes leads to
exactly one verdict or to one named stop.

The verdict is read on the **highest tier reached**, by a pure function (`decide`) whose output is `decision.json`; the
report is byte-identical when run twice. The lower tiers give a descriptive learning curve. Reported, descriptive: TV,
mass outside the support, coarse KL, `R_marg` and the KL of the marginal base, the breakdown by category.

## Secondary league and duel (never a success criterion)

For each training seed `k` in {0, 1, 2} and each adversary in {`tight-passive`, `tight-aggressive`, `maniac`,
`always-fold`, `random-legal`}:

```
POKER_EVAL_DIR=<eval checkout> OMP_NUM_THREADS=1 nice -n 10 python -m pokerlm league --play-witnesses \
  --witnesses <adversary> --seed-base 20000 --deals 2000 --checkpoint <work>/theta-s<k>.pt \
  --checkpoint-sha256 <sha256 of theta-s<k>.pt> --preregistration data/distill/PRE-REGISTERED.md \
  --preregistration-commit <commit of the tag distill-prereg> --temperature 0.8 \
  --out data/distill/league/s<k> --run-id distill-s<k>
```

then `python -m pokerlm league --verify-journals data/distill/league/s<k>` (0 KO). **Duel** theta against the reference:

```
python -m pokerlm.weightedit.duel --checkpoint-a <work>/theta-s<k>.pt --expect-sha256-a <sha256> \
  --checkpoint-b <reference checkpoint> \
  --expect-sha256-b 264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d --seed-base 40000 --deals 2000
```

The report is **paired by seed** with the reference journals of `data/rule-bots` (replayed on the same machine if the
environment fingerprint differs). **Conservative power** (pair-score standard deviation of the reference, correlation 0):
the minimum detectable difference runs from 51 to 219 BB/100 depending on the adversary, and the expected effect is below
it: the reading is descriptive (BB/100, bootstrap interval, "inconclusive gap", never "equal"). **The KL is measured at
T = 1, the league is played at T = 0.8.**

## Exploratory arms

Only **after** `decision.json` is committed, outside the test family, **point estimate only** (seed 0, highest tier),
labelled `exploratory` in the journal of reads: **D0** (`beta = 0`, `gamma = 0`), **D0'** (`beta = 0`), **D-all** (all
parameters trained, same loss, anchor kept: it tests the constraint "one weight matrix only"). The learning rate of every
arm (and the layer `l` of D0 and D0') are those of `frozen.toml`; `l` has no role in D-all. A read labelled `exploratory` is refused before `decision.json` is committed.

## Generation ceiling and execution bridle

* Volumes: tiers of 1,000 / 3,000 / 10,000 training trees + the 603 evaluation trees; a **bench of 20 trees** of Tr beyond the
  last tier comes first (seconds per tree p50 and p90, size of the JSON dump, peak RSS, peak disk, exploitability,
  iterations). **Ceiling: 36 wall-clock hours cumulated** over the whole experiment (target generation, calibration, grid, training). The run stops at the highest **complete**
  tier whose projection fits (projection = number of trees x p90 seconds per tree of the bench; p90 and p50 = `numpy.percentile` with its default linear method) **after reserving the hours of the 402 trees of T**; if 1,000 + 603 trees do not fit, stop.
  Resource stop: dump size x threads, or peak RSS x threads, above 15 GB: reduce the threads, else stop and report.
* Order: V first, then Tr by complete tier; **T is generated only after the freeze**. Generation is resumable (one file per
  tree, atomic write, a manifest of SHA-256 fingerprints).
* **Execution bridle (resources only, no scientific rule changes):** the generation bound of 14 solver threads (`threads_cap_contract` in `[generation]` of `preregistration.toml`) is not exceeded; the run
  uses **10 threads**, under `nice -n 10`. Local computation only: no key, no credit, no API; the only network access is the
  public clone of the solver.

## Seal guard, journal of reads, order of operations

* **T does not exist before `frozen.toml`.** `generate --tier te` and `evaluate --tier te` **refuse** unless
  `data/distill/frozen.toml` is tracked in `HEAD`, equals its `HEAD` version, and has `calibration.toml` among its ancestors in
  the history (the sealing-guard test, `tests/test_distill_guard`, to be written before the implementation, see the acceptance tests).
* **Journal of reads** `data/distill/t-reads.jsonl`: one line per read of T with the tier, the seed, the SHA-256 of
  `frozen.toml`, of this pre-registration and of the manifest of T, the command, and the label (`verdict` or `exploratory`).
* **Order:** calibration on V (reference alone), grid on V, `frozen.toml`, generation of T, one read of T per tier and seed,
  `decision.json`, exploratory arms, league and duel reports.
* **No setting, arm, guard or threshold is added, removed or reinterpreted after a read of T**; any deviation is logged.

## Amendment procedure

This pre-registration is **unchanged since the tag `distill-prereg`**; the final review checks that
`git diff distill-prereg -- data/distill/PRE-REGISTERED.md data/distill/preregistration.toml` is empty. Any necessary change goes
through `data/distill/AMENDMENT-<n>.md` (date, reason, state of the reads of T at that moment, effect), committed **before any
read of T**. An amendment written after a read of T can only be **reported**, never applied to the verdict.

## Limits written in advance

One narrow slice (turn and river, heads-up, 200 BB, pots of 20 to 80 BB); a sub-game equilibrium against ranges derived from the
reference 0.1.2 model, **target is not a global equilibrium**; flops shared between the sets; an abstraction of sizes; **KL is not
playing strength**, and the KL is measured at T = 1 while the league is played at T = 0.8; 2.7 M parameters and 3 seeds; one
matrix (`fc2`) only; G0, G0b and G2-O are not halved between selection and veto; the G9 floor fraction is a convention; the
league is under-powered; dependence on a pinned solver that is not redistributed.

## Non-publication

No raw solver output, no target, no dump and no trained weight is ever committed or published by this experiment; only
manifests of SHA-256 fingerprints, compact tables and reports are committed. Publishing anything (a version, an article,
weights) is a decision of the maintainer, outside the experiment; a proposal may be written, never executed. **A negative
result is published.**
