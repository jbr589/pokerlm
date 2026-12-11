# Results: distilling an equilibrium solver into pokerlm by training one weight matrix

Every figure below is followed by a bracketed command key; the keys are defined in the section "Commands" and the command lines
are given in the section "Reproduce". Figures come from files committed under `data/distill/`; the figures that depend on files
that are not committed (solver targets, checkpoints, bench journals) say so. This is an **imitation test of a solver**, not a
claim about playing strength.

## Verdict

**Verdict returned by the pre-registered decision function: `pass`** [K1]. On sealed turn and river boards, at the tier of 1,000
training trees only, the three students (one matrix, `blocks.3.mlp.fc2.weight`) reduce the KL to the solver's strategy by
**57.9 %** against the reference model 0.1.2: `R` = **0.5788**, 95 % cluster-bootstrap interval [0.5680, 0.5897], one-sided
p = 0.0005 (the floor of 2,000 resamples) against `r_min` = 0.30, the sign of `R(seed) - r_min` being the same on the three
seeds (0.5786, 0.5787, 0.5792) [K1]. None of the five vetoes (G0, G0b, G1, G2, G9) is raised: each is non-inferior at Holm
alpha = 0.05 over 5, adjusted p = 0.0025 [K1]. In words: **the pre-registered claim "C1 and no veto" holds on the imitation of the
solver; nothing more is claimed.**

What the verdict does not say, in the places the reader most needs it:

**(a) It is not evidence of better play.** The secondary league (5 rule-based opponents, 2,000 paired deals each) and the duels
against the reference show **no distinguishable difference**: every paired interval of the student contains 0, the largest
minimum detectable differences (55 to 298 BB/100 except against always-fold) are far above any plausible effect, and the escalation
rule of `AMENDMENT-3` is **not** met, so no larger tier is allowed [K6, K7]. The reading is "inconclusive gap", never "equal".

**(b) Most of the gain is a coarse base.** The marginal base `M` (the mean solver target of the training tier by category and by
legal-token signature, no model at all) already obtains a KL of 0.646 against 1.327 for the reference, **a reduction of
about 51 % on its own**; the student reaches 0.559 (58 %). The student's gain **beyond that base** is `R_marg` = **0.135** [K1].
The reference puts 15.0 % of its probability mass outside the support of the solver's strategy, `M` and the students about
4.0 % [K1]: a good part of `R` is the correction of a coarse bias of the reference, not knowledge of particular hands.

**(c) The gain is uneven.** By category (table below) `R` is 0.46 to 0.69 on openings and on the river facing a bet, 0.16 to 0.41 on
the turn facing a bet, and indistinguishable from zero facing a raise (`R` between -0.15 and +0.18 in the 4 cells, 104 items in all) [K2].

**(d) One tier.** The verdict is read at the tier of 1,000 trees, the only tier that fits the 36-hour ceiling (see
"Learning curve"). A result at 1,000 trees says nothing about more trees.

**The three hypotheses of the pre-registration, named and closed.** **HA (gain)**: `R` > `r_min` = 0.30 on T: supported, `R` = 0.5788, p = 0.0005 [K1].
**HB (no collateral damage)**: none of the five vetoes degrades beyond its margin: supported, no veto raised [K1]; the degradations themselves, which the
committed decision does not hold, were measured afterwards on the veto half of the validation hands and are in the section "Vetoes: degradations
measured after the decision" [K20]. **HC (exploratory, outside the verdict)**: "without the anchor the collateral damage appears" (arms D0 and D0'; D-all keeps the anchor and tests
the constraint "one matrix"). Closed on the same measures, **descriptive, measured after the decision, outside the family of tests, not a veto** [K20]: a point
estimate above a margin appears for **D0** only (no anchor and no replay): G1 +0.0261, 1.30 times its margin of 0.02 on each of its three seeds, and G9 at 0.86 of its margin;
**D0'** (no anchor, replay kept, one seed) stays within every margin (largest part 0.43, G1), although its G1 (+0.0085) and G9 (+0.0148) are 1.8 and 2.1 times the student's
(+0.0047, +0.0072). HC is therefore **observed for D0 and not observed for D0'** at the margins of the pre-registration; the measures do not say why (no test, one seed for D0',
and the arms also differ in `R`).

## Question

On a narrow slice of the game (turn and river, heads-up, 200 BB, pots of 20 to 80 BB), can the reference model (2,737,536
parameters) be brought closer to the strategy of an equilibrium solver by training **one weight matrix**, at an acceptable
price for the rest of its behaviour? A negative answer would have been published as it stands. The experiment was
pre-registered: `PRE-REGISTERED.md` and `preregistration.toml` (the TOML file rules), tag `distill-prereg`.

## Protocol

* **Universe**: root of every tree = the turn, three frozen preflop and flop lines (pots of 20, 35 and 60 BB at the root), window
  of 20 to 80 BB on the pot of the node; turn and river nodes both exist. One raise per street; bets {33, 67, 100 %} of the pot, raises
  {50, 100 %}, all-in [`preregistration.toml`].
* **Solver**: TexasSolver (AGPL-3.0), commit `02c8021ee1307c18aa1e76b772c6ae1451601bc6` (2026-11-06), built locally with a
  two-line patch (`AMENDMENT-1`: raise limit 4 to 2, and the silent drop of range weights `<= 0.005` removed), patch SHA-256
  `d065c81ee6a0797e0c7d433cb4b989be905c2f98064c0358ecab1a45fe954318`, binary SHA-256
  `0286e5cbd6528ff0ac507fe3550d2942a576cc96e4fd57f3294abb77648d2554` [K10; `solver.toml`]. Accuracy 0.5 % of the pot, at most 200
  iterations, 10 threads. **The solver is never redistributed or linked**; this repository holds only an adapter.
* **Sets**: T (sealed: 134 board classes, 402 trees, 19,056 items), V (67 classes, 201 trees, calibration and selection), Tr (the
  training reservoir, tiers of 1,000, 3,000 and 10,000 trees, nested). Disjoint by board class; Tr is filtered so that no tree shares
  its dealt **flop** with a tree of T or V (`AMENDMENT-3`); river items reachable from T or V are dropped (848 river items) [K11].
* **Items**: 48 (node, hand) pairs per tree, drawn proportionally to their play probability; 56,320 items for V and the tier [K11].
* **Student**: only `blocks.<l>.mlp.fc2.weight` learns, every other tensor identical to the byte; loss = KL to the targets +
  1 x replay NLL on whole corpus hands + beta x KL anchor to the frozen reference on postflop positions; 3,000 steps of 128 items + 64
  replay sequences, AdamW, GPU. **Grid** on V (tier 1,000, seed 0, selection half of the validation hands): layer 0-5 x lr
  {3e-4, 1e-3} x beta {0.5, 2} = 24 configurations, lexicographic selection (veto-passing, KL within 5 % of the best, lowest G2).
* **Test C1**: `R = 1 - KL_theta / KL_ref` on T, mean of three training seeds; H0 `R <= 0.30`; cluster bootstrap (the board class), 2,000
  resamples; **vetoes** G0, G0b, G1, G2, G9 by one-sided non-inferiority with Holm over 5. Monitored, never vetoes: G3, G4, G5, G8.
* **Secondary, never a criterion**: a league against five rule-based opponents (paired with `data/rule-bots`, seeds 20000-21999, T = 0.8),
  duels against the reference (seeds 40000-41999), and the decision bench `bench-hu-v1` (`AMENDMENT-4`).

## Ranges, and what they imply

The target of an item is the strategy of a **sub-game solution**: the solver receives the board, the pot and the **ranges of both
players derived from the reference model itself** (product of the model's probabilities of the actions played before the root, floor 1e-3 x
the maximum). The target is therefore the equilibrium of a spot **against opponents who play like the reference model plays**.
It is **not a global equilibrium (GTO)**. Two consequences. First, the reference's own errors upstream of the root (which hands it
raises preflop or bets on the flop) shape what the solver is asked; a student that matches the target matches a solution that is
only as good as those ranges. Second, "closer to the solver" is "closer to the best response structure against the reference's
ranges"; nothing here measures distance to a global equilibrium.

## Abstraction

Sizes map to the 16 bucket tokens of the model. On the exact tree of the three lines inside the window: **0 collision node** (0 of
1,398,106 window nodes), **0 item outside the legal tokens**, 0 prompt collision, raise-convention gap of the solver
1.4e-14 BB [K11]. The relative rounding error of a size to its bucket has median 8.7 %, 95th percentile 14.9 % and maximum 20.1 %
(3,057,250 sizes) [K11]. Ten trees of 1,201 did not converge (0.83 %, threshold 5 %) and were discarded and counted [K11]. All
thresholds of the feasibility gate were met [K11]. The sizes the model can name are coarse: a projected target is the solver's
strategy rounded to those buckets, and the student cannot say more than the buckets allow.

## Calibration and frozen configuration

Calibration on V with the reference alone, before any training [K13; `calibration.toml`, SHA-256 in "Hashes"]: KL of the reference on V
1.2944, `CV_V` = 0.2616, **minimum detectable effect of C1 = 0.0556** (the experiment stops as `indeterminate` above 0.15). Margins
`max(floor, 2 x SE_ref)`: G0 0.05, G0b 0.05, G1 0.02, G2 0.05, **G9 0.05** (floor `min(0.05, 0.25 x KL_ref(V))` = 0.05; the fraction
0.25 is a **convention**, not a derived quantity) [K13].

The grid (24 configurations, 36.8 minutes of training in total [K14]) let **all 24 pass the vetoes on V** (point estimate), so the
veto step did not discriminate; the selection was decided by the 5 % band on the V KL and then by the lowest G2. Frozen
(`frozen.toml`, SHA-256 in "Hashes"): **layer 3, lr 1e-3, beta 2.0**, tier 1,000. On V (selection half, seed 0) it has KL 0.5553
(R on V = 0.571), against the best 0.5299 of the grid, with degradations G0 -0.0002, G0b -0.0082, G1 +0.0047, G2 +0.0030, G9 +0.0076
[K15; `runs/grid.jsonl`]. Measured again on the veto half of the validation hands, as at the verdict, mean of the three seeds: G0 -0.0002, G0b -0.0073, G1 +0.0047, G2 +0.0028, G9 +0.0072 [K20],
so the grid values were not an artefact of the selection half.

## Learning curve

**There is none.** The tiers of 3,000 and 10,000 trees were projected at 50.3 and 148.0 hours of solver time, against a ceiling of 36
hours for both tranches (22.4 hours for the tier of 1,000) [K11; `tiers.json`]. The verdict was read at the tier of 1,000 trees alone,
and nothing in this experiment says what a larger volume of trees would do, to the KL or to the vetoes.

## C1 and the vetoes (read once, tier 1,000, three seeds) [K1]

| quantity | value |
|---|---|
| `R` (mean of 3 seeds) | 0.5788, 95 % interval [0.5680, 0.5897], p = 0.0005 (floor), `r_min` 0.30 |
| `R` by seed | 0.5786, 0.5787, 0.5792 |
| KL to the solver on T: reference / base `M` / students | 1.327 / 0.646 / 0.559, 0.559, 0.558 |
| `R_marg` = 1 - KL_theta / KL_M | **0.1354** |
| TV: reference / `M` / students | 0.431 / 0.423 / 0.362, 0.361, 0.360 |
| coarse KL (fold, check-call, bet-raise): reference / `M` / students | 0.428 / 0.456 / 0.374, 0.374, 0.374 |
| mass outside the support of the target: reference / `M` / students | 0.150 / 0.040 / 0.041, 0.040, 0.040 |

| veto | adjusted p (Holm over 5) | raised |
|---|---|---|
| G0 (continue on the contrast set C) | 0.0025 | no |
| G0b (continue facing a raise, C2) | 0.0025 | no |
| G1 (loss per token on the corpus, veto half) | 0.0025 | no |
| G2 (KL to the reference, out of family + corpus) | 0.0025 | no |
| G9 (KL to the reference on postflop positions, veto half) | 0.0025 | no |

Every p equals the floor 1/2,001, so the adjusted p is 5 x 0.0005. **The committed decision holds the p-values, not the degradations
at the verdict**; the degradations quoted in "Calibration and frozen configuration" are those measured on V at the grid. The degradations of the veto half
were measured afterwards, without reading T, in the next section. The vetoes G0, G0b and G2-O use their whole sets at both uses (a limit).

## Vetoes: degradations measured after the decision (descriptive, outside the family of tests, not a veto) [K20]

`python -m pokerlm.distill.descriptive vetoes` measures, with the code of the verdict (`GuardSuite.measure(model, "verdict")`, veto half of the validation hands; G0, G0b and the items part of
G2 on their whole sets), the point degradation of each veto for every checkpoint of the experiment against the reference (bigger = worse; G0 and G0b: reference minus model, G1: model minus reference,
G2 and G9: KL to the reference). It reads no T: no `campaign verdict`, no `campaign exploratory`, and neither `decision.json` nor `t-reads.jsonl` is touched. Output: `vetoes-descriptive.json`
(value, margin of `calibration.toml` and part of the margin used, per seed and mean). **These are point estimates measured after the decision: no test, no p-value, and they change nothing of the verdict.**

Students (the three seeds of the verdict), degradation and mean part of the margin:

| veto | margin | seed 0 | seed 1 | seed 2 | mean | mean / margin |
|---|---|---|---|---|---|---|
| G0 | 0.05 | -0.0002 | +0.0000 | -0.0004 | -0.0002 | 0.00 |
| G0b | 0.05 | -0.0082 | -0.0071 | -0.0066 | -0.0073 | -0.15 |
| G1 | 0.02 | +0.0048 | +0.0046 | +0.0046 | +0.0047 | +0.23 |
| G2 | 0.05 | +0.0029 | +0.0028 | +0.0028 | +0.0028 | +0.06 |
| G9 | 0.05 | +0.0071 | +0.0072 | +0.0072 | +0.0072 | +0.14 |

The largest degradation of the students is G1 at 0.23 of its margin; G0 is unchanged and G0b is negative (the sign of an improvement, not of damage). Controls and student, mean over the seeds of the arm
(degradation and, in brackets, part of the margin; D0' and D-all: seed 0 only):

| arm | G0 | G0b | G1 | G2 | G9 |
|---|---|---|---|---|---|
| student (3 seeds) | -0.0002 (0.00) | -0.0073 (-0.15) | +0.0047 (+0.23) | +0.0028 (+0.06) | +0.0072 (+0.14) |
| D0 (3 seeds) | +0.0016 (+0.03) | -0.0126 (-0.25) | **+0.0261 (+1.30)** | +0.0248 (+0.50) | +0.0431 (+0.86) |
| D0' | +0.0003 (+0.01) | -0.0111 (-0.22) | +0.0085 (+0.43) | +0.0050 (+0.10) | +0.0148 (+0.30) |
| D-all | +0.0017 (+0.03) | -0.0084 (-0.17) | +0.0055 (+0.28) | +0.0101 (+0.20) | +0.0083 (+0.17) |
| NS (3 seeds) | -0.0007 (-0.01) | -0.0008 (-0.02) | +0.0004 (+0.02) | +0.0007 (+0.01) | +0.0003 (+0.01) |

Only D0 has a point estimate above a margin (G1, on each of its three seeds: +0.0258, +0.0267, +0.0258, i.e. 1.29 to 1.34 times the margin). NS, which learns nothing from targets, moves no veto by more than 0.02 of its margin.

## Breakdown by category (T; `R` against the reference, `R_marg` against the base) [K2]

| street | role | pot band | items | KL ref | KL `M` | KL students | `R` | `R_marg` |
|---|---|---|---|---|---|---|---|---|
| river | facing a bet | 20-35 | 278 | 1.561 | 0.824 | 0.704 | 0.549 | 0.145 |
| river | facing a bet | 35-55 | 311 | 1.797 | 0.845 | 0.756 | 0.579 | 0.105 |
| river | facing a bet | 55-80 | 680 | 2.034 | 0.904 | 0.794 | 0.610 | 0.122 |
| river | facing a raise | 35-55 | 3 | 0.498 | 0.381 | 0.408 | 0.182 | -0.070 |
| river | facing a raise | 55-80 | 10 | 0.259 | 0.430 | 0.297 | -0.148 | 0.309 |
| river | opens | 20-35 | 1,437 | 1.526 | 0.867 | 0.689 | 0.549 | 0.205 |
| river | opens | 35-55 | 1,203 | 1.408 | 0.839 | 0.761 | 0.460 | 0.093 |
| river | opens | 55-80 | 2,568 | 1.904 | 0.751 | 0.726 | 0.619 | 0.034 |
| turn | facing a bet | 20-35 | 758 | 1.049 | 0.790 | 0.622 | 0.407 | 0.213 |
| turn | facing a bet | 35-55 | 895 | 0.782 | 0.756 | 0.638 | 0.184 | 0.156 |
| turn | facing a bet | 55-80 | 1,186 | 0.695 | 0.768 | 0.588 | 0.155 | 0.235 |
| turn | facing a raise | 35-55 | 42 | 0.563 | 0.561 | 0.587 | -0.044 | -0.048 |
| turn | facing a raise | 55-80 | 49 | 0.474 | 0.598 | 0.453 | 0.045 | 0.242 |
| turn | opens | 20-35 | 2,675 | 1.295 | 0.487 | 0.423 | 0.673 | 0.132 |
| turn | opens | 35-55 | 2,900 | 1.628 | 0.558 | 0.513 | 0.685 | 0.081 |
| turn | opens | 55-80 | 4,061 | 0.880 | 0.458 | 0.369 | 0.581 | 0.194 |

(KL students = mean of the three seeds. Cells "facing a raise" hold 3 to 49 items each: read them as noise.) `R_marg` is positive in 14 of 16 cells but below 0.25 everywhere except one thin cell.

## Monitored guards (never vetoes) [K3]

Measured after the commit of the decision, on the same checkpoints as the verdict. Bench of 52 situations (action type correct /
exact action correct, out of 52): reference 14 / 9, students 15 / 9 on the three seeds. Strength probe `rho`: reference 0.910, students
0.9185, 0.9198, 0.9200. Validity, constrained: 1.000 for the reference, 0.997 for the students; free: 0.836 for the reference,
0.836, 0.834, 0.836. Flush-blindness measure: `overall_verdict` = False, printed "NOT SATISFIED" (`pokerlm/bench/measure_anti_flush_blindness.py`, the line of the overall verdict), for the reference and the three students; this is a monitored reading, not a veto. **G8, fold probability of premium hands facing
a raise** (difference to the reference): band above 30 BB (`l`) -0.054, -0.044, -0.046; band 12 to 30 BB (`m`) -0.017, -0.015, -0.016; band up to 12 BB
(`s`) +0.0002, +0.0003, +0.0003: premium hands fold **less** in the bands `l` and `m` and are unchanged in `s`. The weight-edit experiment's G6 (league) and G7 (duel) are
replaced by the league and the duels below. The bench of 52 situations is out of distribution (mostly 6-max, 100 BB) and indicative only.

## Exploratory arms, after the decision, outside the family of tests and outside the verdict [K5]

Point estimates (D0', D-all: seed 0 only), `R` on T; "student minus control" with its interval under the cluster bootstrap of the verdict:

| arm | what it removes or changes | `R` | student minus arm, 95 % interval |
|---|---|---|---|
| D0 (3 seeds) | no replay, no anchor (gamma = 0, beta = 0) | 0.5855 | -0.0067 [-0.0074, -0.0060] |
| D0' | no anchor only (beta = 0) | 0.5836 | -0.0048 [-0.0052, -0.0043] |
| D-all | every parameter learns, same loss | 0.6946 | -0.1160 [-0.1278, -0.1039] |
| NS (3 seeds) | no solver targets (replay and anchor only) | 0.0036 | +0.5752 [+0.5648, +0.5856] |

Readings, none of them tested: NS shows that the gain comes from the **targets**, not from training `fc2` as such; D0 is marginally
**ahead** of the student on the imitation, so at the tier of 1,000 trees the replay and the anchor do not buy imitation and may cost a little
(on the vetoes, measured after the decision [K20], D0 exceeds the margin of G1 and uses 0.86 of that of G9, where the student uses 0.23 and 0.14, and D0' stays within every margin:
the measures show the difference, not its cause); D-all, which frees every parameter, is clearly better, so the
constraint "one matrix" has a visible price on the imitation (R 0.58 against 0.69), with every veto within its margin (largest part 0.28, G1). HC is closed in the section "Verdict".

**Novelty of the flop** (descriptive, added after external review, not pre-registered) [K4]. By construction no class of T shares
its dealt flop with the training tier (0 of 134), so the literal question is empty. By three-card sub-boards, 96 classes of T share
one with a training flop (13,584 items, `R` 0.5756 [0.5644, 0.5866]) and 38 do not (5,472 items, `R` 0.5866 [0.5613, 0.6112]): no sign that the gain
depends on the shared sub-boards.

## League and duel (secondary, descriptive; the KL is measured at T = 1, the league is played at T = 0.8) [K6, K7]

Paired by deal seed with the reference journals of `data/rule-bots` (mean of the three training seeds minus the reference, BB/100 from
the model's side; positive = the student does better), 2,000 deals per opponent, 0 aborted, interval 95 % by bootstrap over the deals.
`--verify-journals` replays every journal line: 0 KO on the 9 journal directories (student, D0 and NS, three seeds each) [K6]. Minimum detectable
difference by the formula of the pre-registration (standard deviation of the pair score of the reference, correlation 0, factor sqrt 2):

| opponent | student minus reference | 95 % interval | conservative MDE |
|---|---|---|---|
| tight-aggressive | +8.8 | [-22.4, +41.6] | 92.0 |
| maniac | +20.8 | [-37.9, +78.4] | 196.9 |
| tight-passive | +7.8 | [-12.8, +30.2] | 55.3 |
| random-legal | +54.1 | [-51.9, +155.5] | 298.4 |
| always-fold | -0.1 | [-0.28, +0.04] | 1.35 |

**Every interval contains 0: inconclusive gap, not "equal".** The escalation rule (an interval entirely above 0 against tight-aggressive
or maniac, and none entirely below 0) is **not met**; the next step the rule names is a study of the bet abstraction and of the state
coverage, not more trees. The pre-registration prints 51 to 219 BB/100 for the MDE; the first version of the command used the
standard deviation of one orientation's score (3.3 to 217.8); the figures above use the pair score as the formula says, and the printed range of the
pre-registration **understates** the MDE (`analysis.md`). The controls, same procedure: D0 against random-legal +272.4 [+133.6, +409.4] (the only interval entirely above 0 among the 15 arm-by-opponent intervals; the MDE is 298), against tight-passive -34.8 [-72.9, +2.9], tight-aggressive -10.6
[-55.3, +36.5], maniac +38.6 [-57.0, +137.0], always-fold -0.26 [-0.47, -0.09]; NS: all five intervals contain 0 (random-legal +11.5, tight-aggressive -2.0,
maniac -8.7, tight-passive -5.5, always-fold +0.04). The escalation rule is not met for any of the three arms.

**Duel against the reference** (2,000 pairs, seeds 40000-41999, T = 0.8; BB/100 of the model against the reference) [K7]: student seeds 0, 1, 2:
-2.6 [-19.3, +15.5], -8.9 [-27.3, +10.3], -1.3 [-18.6, +18.2]; D0: +5.4, +5.6, +3.3 (all intervals contain 0, about [-26, +38]); NS: -3.7, -5.7, -4.1 (all contain 0).

**Why the league cannot move much.** In the loss breakdown of the reference on development deals disjoint from the league (60000-61999)
[K12], the hands that reach the slice (turn with a pot of 20 to 80 BB) are 1.5 to 6.7 % of the hands against the four non-degenerate opponents and carry
12.5 to 35.1 % of the BB the reference loses (maniac 6.7 % / 27.7 %, random-legal 5.6 % / 12.5 %, tight-aggressive 1.6 % / 18.9 %, tight-passive
1.5 % / 35.1 %; against always-fold no hand reaches the slice). The turn and river contexts the reference meets in engine duels are covered at **1.0 %**
by the 91 contexts of V [`data/bench-hu-v1/diagnostics/coverage.json`].

## Bench HU v1 (`AMENDMENT-4`, secondary, outside the family of tests and outside the verdict sentence)

The bench is frozen at tag `bench-hu-v1` = `f665bbcf01fcf2b1e6efcd9a37d19cbf199b5fe9` (manifest SHA-256 `a8f76b831dc39f1d7a2d003364a8e34fed9e24ad5ec70e16f35354ff390cf8d7`).
Candidates: the three students, D0 and NS (three seeds each). Registry of reads: `bench-reads.jsonl`, 24 lines: 9 follow reads, 9 duels on the followed set, 3 test reads, 3 duels on the test lot [K16]. **No setting was changed after any read of the bench.**

**Followed set** (seeds 71000-79999, 9,000 pairs per cell, 18 reads on 2026-12-10: 9 candidates x {opponents, duel}). Paired gain against the reference
(BB/100, 95 % interval), mean of the three seeds of an arm (the paired-by-seed mean, as in the league) [K8]:

| arm | tight-aggressive (primary) | maniac (primary) | bluff-lo | bluff-hi |
|---|---|---|---|---|
| student | -12.5 [-26.3, +1.4] | +16.1 [-12.3, +44.9] | **-14.0 [-27.2, -0.8]** | +1.8 [-14.5, +17.9] |
| D0 | -12.1 [-34.5, +10.8] | **+72.7 [+26.1, +119.5]** | -9.6 [-31.1, +11.5] | +7.7 [-17.2, +32.4] |
| NS | **-8.6 [-16.8, -1.0]** | -6.4 [-19.8, +7.2] | **-7.6 [-15.4, -0.1]** | **-10.2 [-18.6, -1.9]** |

The two primary cells of the bench (tight-aggressive and maniac) are tested by Holm over 2; the student's intervals on both contain 0
(no rejection). The cell bluff-lo, which is outside the primary family, has an unadjusted interval that excludes 0 on the negative side for the student
(-14.0, upper bound -0.8; per seed -11.5 [-24.9, +2.3], -14.7 [-28.5, -1.3], -15.6 [-29.2, -2.1]): descriptive, one of four cells, no p-value, and every cell is
**under-powered by design** (`sizes.toml`: an interval containing 0 reads "no difference seen"). Duel of each student against the reference on the followed
seeds (9,000 pairs): +5.0 [-6.3, +16.7], +0.6 [-10.7, +11.9], +3.3 [-7.7, +14.3]; D0 +15.9 [-0.2, +32.4], +12.8, +9.9; NS +3.7, +1.8, +3.6 (all intervals contain 0).
**Reading**: the bench sees nothing that the league did not see, except that the control D0 (more imitation, no replay and no anchor) beats the
reference against the maniac while the student does not, and that training `fc2` without solver targets (NS) is a small loss against
three of four opponents. **Multiplicity**: the table holds 12 cells (3 arms by 4 opponents), none adjusted, and the intervals in bold are those that exclude 0 unadjusted; D0 against the maniac
(+72.7 [+26.1, +119.5]) is one of 12 and, like bluff-lo for the student, a descriptive observation that would not necessarily survive an adjustment, not a finding; D0 is a control, never a candidate of the verdict.

**Strata of the diagnostic lot D** (preflop, the big blind facing a small-blind raise to 40, 60 or 120 BB, every hand; the three strata `premium`, `middle`, `weak`;
change of the probability to continue against the reference, mean over the roots, 95 % cluster interval) [K9]: student seeds 0, 1, 2: `premium` +0.019
[-0.012, +0.062], +0.008 [-0.019, +0.041], +0.000 [-0.032, +0.034] (the flag `premium_regression` fires below -0.05: **not raised**); `middle` +0.080 [+0.065, +0.095],
+0.073 [+0.058, +0.086], +0.058 [+0.044, +0.071]; `weak` +0.006, +0.007, +0.005 (intervals above 0). The students continue **more** preflop in the middle stratum although no
preflop target was used and the anchor covers postflop positions only; D0 moves the same way more strongly (`middle` +0.17 to +0.18, `premium` +0.05 to +0.06), NS little (`middle` +0.02 to +0.03). Mean
probability of the oracle class over lot D: reference 0.734, students 0.769, 0.765, 0.759, D0 0.815, 0.809, 0.814, NS 0.750, 0.746, 0.748 (oracle = equity against a random hand: a
diagnostic of drift, not a measure of preflop skill).

**Coverage and stage 1 of the table.** The turn and river decisions of the reference in engine duels fall in the 91 contexts of V in **1.0 %** of cases (39 of 3,825
decisions; 7 of the 91 contexts are ever hit), 1.8 % facing a bet with a pot of 20 to 80 BB [`data/bench-hu-v1/diagnostics/coverage.json`]. Stage 0 of the decision table (before this
experiment) read `d` (encoding of the bet sizes: saturated) with a coverage branch `c` also triggered (`DECISION-STAGE0.md`). Stage 1 (`decide_stage1`) takes
qualitative labels of the fit whose thresholds the protocol does not write; taking a good fit on the training targets and on the reserved boards (R 0.58) and a null duel gain
(every interval contains 0), the function returns **branch `c`, steps `c`, `d`, `a`, no escalation required** [K17]; this is our reading of the labels, an interpretation and not a
protocol rule. It points where the escalation rule of `AMENDMENT-3` points: the next work is on the coverage and the encoding of sizes, not on more trees.

**Reserved test lot** (seeds 160000-169999, 10,000 pairs per cell, read **once per final candidate**: each of the three seeds of the student is a final candidate; this "per final candidate"
is our reading of `AMENDMENT-4` point 4, an interpretation; read on 2026-12-11, after the committed decision, after the grid and the freeze, nothing changed afterwards; registry lines of kind `test` and `duel`
with role `test` in `bench-reads.jsonl`, 6 lines [K16]). D0 and NS were **not** read on the test lot. The registry has no field "exploratory": the exploratory status is that of `AMENDMENT-4`
(outside the verdict). **The reference was not read on the test lot, so no paired gain per opponent exists there**: the table gives the student's own level (BB/100, 95 % interval), which is
not comparable with the followed set (other seeds, and the reserved opponent `overbet-polar` only exists in the test lot) [K19]:

| student seed | tight-aggressive | maniac | bluff-lo | bluff-hi | overbet-polar |
|---|---|---|---|---|---|
| 0 | -96.3 [-119.8, -73.5] | -238.3 [-281.8, -193.9] | -80.3 [-103.2, -57.8] | -99.4 [-124.2, -75.7] | -123.1 [-154.6, -92.0] |
| 1 | -94.8 [-117.8, -72.6] | -276.7 [-319.6, -233.5] | -79.0 [-101.1, -57.1] | -95.9 [-119.7, -72.4] | -127.9 [-159.7, -97.2] |
| 2 | -94.8 [-117.9, -72.2] | -265.0 [-307.4, -222.2] | -82.0 [-104.6, -59.9] | -99.9 [-124.2, -76.3] | -127.5 [-158.3, -96.7] |

The only paired quantity of the test lot is the **duel against the reference** (10,000 pairs, T = 0.8, BB/100 of the student): seed 0 **+11.8 [+0.9, +22.7]**, seed 1 +9.4 [-1.7, +20.4], seed 2 +10.8 [-0.1, +21.7] [K19].
Three point estimates of about +10 and one interval above 0 (by 0.9), the two others touching 0, no correction for three looks, the three reads sharing their seeds and their opponent. Read next to
the other duels of the same models (league seeds 40000-41999: -2.6, -8.9, -1.3; followed set: +5.0, +0.6, +3.3): the sign is not stable across the three seed ranges, and the spread between ranges is within what the width of the intervals (about +-11 to +-19 BB/100) allows. **This is consistent with a gain of a few BB/100 and with none; it is not evidence of a gain, it never entered the verdict, and nothing was tuned on it.**
The bench thus sees the same as the league: no distinguishable difference in play between the students and the reference.

## Amendments to the pre-registration

`PRE-REGISTERED.md` and `preregistration.toml` are unchanged since the tag (`git diff distill-prereg` is empty) [K10]. Four amendments, each dated and committed before the
first read of T: `AMENDMENT-1` (two local lines of the pinned solver build), `AMENDMENT-2` (the resource rule counts the memory of the process, not of every thread),
`AMENDMENT-3` (flop separation of the training set, the two controls D0 and NS promoted to three seeds, the paired transfer statistic and the escalation rule, the loss
breakdown on development deals), `AMENDMENT-4` (the decision bench, secondary). SHA-256 in "Hashes".

## Deviations and logged facts

1. `t-reads.jsonl` holds 11 lines: 3 `verdict` (one per seed, tier 1,000), then, after the commit of the decision, 8 `exploratory` (D0 x3, NS x3, D0', D-all), each with the SHA-256 of `frozen.toml`,
   of the pre-registration and of the manifest of T [K18]. No other read of T exists.
2. The league command first printed an MDE computed on the standard deviation of one orientation's score; it was corrected to the pair score as the pre-registration writes, on the run branch,
   with a judge that pins the law (see the league section). Nothing else of the verdict path was touched after a read of T.
3. The tables `descriptive`, `categories`, `bench`, `lotd` and `vetoes` were added after the reads of T, are descriptive, are read from committed files (or, for the bench and the vetoes, from compact pair files and
   checkpoints that are not committed), and have judges on hand-computed examples. They change no setting and no verdict. `vetoes` reads no T.
4. `decision.json` holds the p-values of the vetoes, not their degradations at the verdict. The degradations were measured afterwards, descriptively, by `descriptive vetoes` [K20] (`vetoes-descriptive.json`);
   `decision.json` itself is unchanged.
5. No arm, guard or threshold was added, removed or reinterpreted after a read of T. No checkpoint, solver output or target is in the repository.
6. `calibration.toml` was touched once after the grid had been computed: commit `2c48599` (2026-12-10 20:29:37 +01:00; the grid table is committed at 20:30:06 and the freeze at 20:30:27) adds a `[bench]` table (tag, manifest
   and reference follow-up fingerprints, `AMENDMENT-4`). No margin, MDE or other value changed (`git diff aa8bc30 2c48599 -- data/distill/calibration.toml` shows only that table), the table is read by neither the
   grid nor the verdict, and the commit precedes the freeze and every read of T. The SHA-256 of `calibration.toml` in "Hashes" is that of the file with the table.
7. `AMENDMENT-4` point 4 announces a registry label "exploratory" for the reads of the reserved test lot; the registry of the bench (`bench-reads.jsonl`) has no such field, and none was added
   after the reads. The exploratory status of those reads is carried by `AMENDMENT-4` and by this file, not by the registry.

## Limits

* **A narrow slice.** Turn and river only, heads-up, 200 BB, three frozen preflop and flop lines, pots of 20 to 80 BB. Nothing is said about preflop, other depths or other lines. The slice is
  met in 1.5 to 6.7 % of the hands against the opponents of the league and covers 1.0 % of the reference's turn and river contexts in engine duels.
* **The target is the equilibrium of a sub-game against ranges derived from the reference model 0.1.2.** It is **not a global equilibrium**: "closer to the solver" is not "closer to GTO".
* **Flops are shared between the evaluation trees and the training set only through three-card sub-boards.** The literal flop is separated by construction (`AMENDMENT-3`); V and T share 4 flops; 133 of the 134 classes of T
  share a three-card sub-board with another set.
* **Abstraction of the sizes**: the bets and raises the student can name are the 16 buckets; the median rounding error of a size is 8.7 % and the maximum 20.1 %; the solver's tree is a coarse tree (one raise per street).
* **KL is not playing strength; KL is measured at T = 1 and the league is played at T = 0.8.** Nothing in this experiment connects a lower KL to a better game.
* **2.7 million parameters, one model, three training seeds** (the seeds differ by under 0.001 in `R`: a coherence check more than an estimate of variance).
* **One matrix only** (`fc2` of layer 3, chosen on a grid of 24 on V): the exploratory arm that frees every parameter reaches 0.69; layers other than the frozen one are not tested at the verdict.
* **G0, G0b and G2-O are not split between selection and verdict** (the contrast sets and O are whole at both uses); G1, G2-corpus and G9 use the two halves of the validation hands.
* **The floor of G9 is a convention** (0.25 x KL_ref(V), capped at 0.05), not a derived quantity; all 24 grid configurations passed the vetoes on V, so the vetoes did not discriminate at selection.
* **The league is under-powered** (MDE of 55 to 298 BB/100 except against always-fold, against effects that are expected to be much smaller). It cannot show a loss of strength either.
* **Most of the gain is shared with a coarse base** (`R_marg` 0.135), and the cells facing a raise (104 items) are not improved.
* **One tier (1,000 trees)**: the verdict says nothing about 3,000 or 10,000 trees, whose solver time exceeded the ceiling.
* **Dependence on a pinned solver that is not redistributed.** The targets cannot be regenerated without building TexasSolver at the pinned commit with the two-line patch; the solver outputs, the targets and the trained weights are not published.
* **The degradations of the vetoes are point estimates measured after the decision** [K20] (students and controls alike, veto half of the validation hands): no test, no interval, and `decision.json` still holds only the p-values. The bench figures are descriptive and the bench is under-powered by design.
* **The reference's league journals come from another state of the code.** The journals of `data/rule-bots/` carry the `code_sha256` `c5b5bca5...` (state `150b435`), those of the students another one: `code_sha256` covers `pokerlm/league/*.py` and `pokerlm/llm/*.py`, and between `150b435`
  and the head of this branch only `pokerlm/league/report.py` changed in those directories (`git diff --stat 150b435 HEAD -- pokerlm/league pokerlm/llm`; a resampling made in bounded memory that gives "the same samples, to the bit"). The bots and the engine are the same, so the set of games is identical; the hash differs because a file of the hashed set changed.

## Hashes

SHA-256 of `PRE-REGISTERED.md` `0ca7990dfa55ec753d3b2223d42fe618749facf1710f7d2da60968e17bb6b8f7`; `preregistration.toml` `3c01043f05ebce5ba9f26721e6a2ff1d3133a3ba34562e3dce68b95966195ac1`
(tag `distill-prereg` = commit `35b74c76da0887073cc63effa7b08a407f0ece5c`); `calibration.toml` `688baf6aa39179a35da89b58698bc2c737a33cf12e78a7a7d38047be648a2e0f`; `frozen.toml`
`c5cef122f27719a584cfc1a071955ec7335a7ed6eb29febc649786fa495d23ed`; `targets-manifest.json` (V and the tier) `e4a2d1d0ef98ad343a6de7424d12dc6e64438e89f320d21953912aa3db63ac8b`; `te-manifest.json` (T)
`a5d87b860b04b5b325f99a29612beb72508cb28e2c14ffffda1c101cd510232d`; `decision.json` `1d12da5a1d27dd4cba388e150e9db344acb178fb7e0f05e2137a099a6f3ff51f`; `decision-report.md`
`01fef4d49c11d2f8eb07151797540f1e7c6c0f067a5f9d3b9d0c408cf21e8910`; `t-reads.jsonl` `4d421b514fa029787a5baeecbda950570b061662e61edb138bb02f5e9f9e255f`; `solver.toml`
`efd6ef513e9aa287f6059e9b14020ba8e42c517aed2a172d206d016c71e41b59`; `AMENDMENT-1` `69efc35101e6cca44a8906a9b7e35f502fa0b28dcb34a8abeab39e6cc94537db`, `-2` `03abd6d42614d5a53ab9ad3dbc93e7d3c23af8ae75cdb6615650b66899945e48`, `-3` `4a62c4e4a83d1a2d8b4d5e653ebffbfad89a76c68862ba2ef76033c0a34e0e3e`, `-4` `626c99bfa6f5692ef63d08aa0de4dd12340fc3d8ef5e07fd94a50e84f78041e2`; reference
checkpoint `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`; student checkpoints `07f39b26e58d86843ad39b8265e51c07e9766ce30094c7a6e054ab16dbe572b9`,
`2e3f62b04192389708d19f7bbb739d8b60737169f259173207b6f0410db209bf`, `6228d9a7ce425a5a6a0f68463937e9088359dece3eb9a4af1f8fffe8610ba1f9` (seeds 0, 1, 2; not published); solver commit
`02c8021ee1307c18aa1e76b772c6ae1451601bc6`, patch `d065c81ee6a0797e0c7d433cb4b989be905c2f98064c0358ecab1a45fe954318`, binary `0286e5cbd6528ff0ac507fe3550d2942a576cc96e4fd57f3294abb77648d2554`; bench tag
`bench-hu-v1` = `f665bbcf01fcf2b1e6efcd9a37d19cbf199b5fe9`, its manifest `a8f76b831dc39f1d7a2d003364a8e34fed9e24ad5ec70e16f35354ff390cf8d7` [K10]. The rendered report `decision-report.md` is identical in two
renderings.

## Compute

Wall-clock times come from the logs of the working directory (not committed) and from the run records [K14]. Solver generation by logged timestamps: V 1 h 55 min, training tier 11 h 15 min,
replacement of the trees excluded by `AMENDMENT-3` 1 h 17 min, T 4 h 29 min: **18.9 hours of generation**, plus the resource bench of 20 trees and the feasibility steps, within a ceiling of 36 hours for both tranches.
Training: grid 36.8 minutes (24 runs), final runs 12.8 minutes (three students 4.6 minutes, 92 seconds each, on GPU), verdict 1 minute 10 seconds, monitored guards about 13 minutes, league and duels about 21 minutes,
bench follow reads about 2 hours (declared 0.82 hours in `sizes.toml`), the read of the reserved test lot about 56 minutes of wall time for the three students (declared 0.36 hours in `sizes.toml`; measured with other jobs running on the machine). Size of `data/distill/` tracked in git at the commit `a90039f` (before the review-fix commit): **97.5 MB** (97,505,902 bytes), of which 87.4 MB (87,373,699 bytes) are league journals (`data/distill/league/`) and 9.7 MB (9,701,551 bytes) the journals of the loss breakdown (`data/distill/loss-dev/`); MB = 10^6 bytes, by `git ls-tree -r -l a90039f -- <path> | awk '{s+=$4} END{print s}'` for each of the three paths.

## Commands

* **K1** campaign verdict (writes `decision.json`, `decision-report.md`, `runs/verdict-rows.json`, appends `t-reads.jsonl`): `python -m pokerlm.distill campaign verdict --tier 1000 --work $WORK --ckpt $CKPT --corpus $CORPUS --repo .`
* **K2** `python -m pokerlm.distill.descriptive categories --repo . > data/distill/categories.json`
* **K3** `python -m pokerlm.distill.descriptive monitored --repo .` (summary in `monitored-summary.json`); the measures it summarises, `data/distill/monitored/<name>/measure.json` with `<name>` in `reference`, `theta-s0`, `theta-s1`, `theta-s2`, are produced by
  `python -m pokerlm.weightedit.measure --checkpoint <ckpt> --expect-sha256 <sha256 of the checkpoint> --reference-checkpoint $CKPT --guards G3,G4,G5,G8 --out data/distill/monitored/<name>`, with `<ckpt>` = `$CKPT` for `reference` and `$WORK/theta-s<k>.pt` for the students
  (the log of the original runs is empty, so the original argument line is not recorded; the line above was replayed on 2026-12-11 for the reference and for `theta-s0` and gave `measure.json` files byte-identical to the committed ones)
* **K4** `python -m pokerlm.distill.descriptive novelty --repo .` (`novelty.json`)
* **K5** `python -m pokerlm.distill campaign exploratory --arm {D0,D0prime,Dall,NS} --tier 1000 ...` (writes `runs/exploratory-<arm>.json`)
* **K6** `python -m pokerlm.distill campaign league-report --arm-dirs data/distill/league/<arm>-s0 data/distill/league/<arm>-s1 data/distill/league/<arm>-s2 --ref-dir data/rule-bots --out data/distill/league-report-<arm>.json`, with `<arm>` in `student`, `D0`, `NS`; journals replayed by `python -m pokerlm league --verify-journals data/distill/league/<arm>-s<k>`
* **K7** `python -m pokerlm.distill.descriptive duels --repo .` (`duels.json`; the duel files are `data/distill/duel/*.txt`, written by `python -m pokerlm.weightedit.duel`)
* **K8** `python -m pokerlm.distill.descriptive bench --role follow --runs $WORK/bench-follow --reference <bench journals dir> > data/distill/bench-follow.json` (the pair files of the reference are checked against `data/bench-hu-v1/reference/follow-journals.sha256`)
* **K9** `python -m pokerlm.distill.descriptive lotd --candidate <ckpt> --candidate-sha256 <sha> --reference $CKPT --reference-sha256 <sha>` for each checkpoint (`data/distill/lotd/<arm>-s<k>.json`)
* **K10** `sha256sum data/distill/{PRE-REGISTERED.md,preregistration.toml,calibration.toml,frozen.toml,targets-manifest.json,te-manifest.json,decision.json,decision-report.md,t-reads.jsonl,solver.toml,AMENDMENT-*.md} data/bench-hu-v1/manifest.json`; `git rev-parse distill-prereg^{commit} bench-hu-v1^{commit}`; `git diff distill-prereg -- data/distill/PRE-REGISTERED.md data/distill/preregistration.toml`
* **K11** `python -m pokerlm.distill stats` and `feasibility` (`stats.json`, `feasibility.json`, `tiers.json`)
* **K12** `python -m pokerlm.distill loss-breakdown` (`loss-breakdown.json`; journals of the development deals in `data/distill/loss-dev/`)
* **K13** `python -m pokerlm.distill campaign calibrate ...` (`calibration.toml`)
* **K14** run records `data/distill/runs/train-*.json` and `runs/grid.jsonl` (field `seconds`); `generation.log` of the working directory (not committed) for the solver times
* **K15** `python -m pokerlm.distill campaign grid --resume ...` (`runs/grid.jsonl`, `frozen.toml`)
* **K16** `python -m pokerlm.benchhu reads show --reads data/distill/bench-reads.jsonl`
* **K17** `python -c "from pokerlm.benchhu import decide; print(decide.decide_stage1({'train_fit': 'good', 'reserved_fit': 'good', 'duel_gain_null': True}, lock={}))"`
* **K18** `wc -l data/distill/t-reads.jsonl`; `grep -c '"label": "verdict"' data/distill/t-reads.jsonl`
* **K19** `python -m pokerlm.distill.descriptive bench --role test --runs $WORK/bench-test --reference <bench journals dir> > data/distill/bench-test.json`
* **K20** `python -m pokerlm.distill.descriptive vetoes --repo . --work $WORK --ckpt $CKPT --corpus $CORPUS > data/distill/vetoes-descriptive.json` (no read of T; `calibration.toml` gives the margins)

## Reproduce

No key and no network are needed, but **the solver must be built again from source**: `cmake` and a C++ compiler are required (g++ 13.3.0 and cmake 3.28.3 were used). With `CKPT` the reference checkpoint (SHA-256 above, checked by every command), `CORPUS` the
corpus directory built by `python -m pokerlm build-data --legacy-split`, `WORK` a scratch directory (targets and checkpoints, tens of gigabytes; the solver's dump of one tree is about 1 GB), and the environment of the repository tests:

```
# 1. build the solver again at the pinned commit with the two-line patch of AMENDMENT-1, then check the binary
git clone <the solver repository named in data/distill/solver.toml> && git checkout 02c8021ee1307c18aa1e76b772c6ae1451601bc6
# apply the two edits of AMENDMENT-1 (raise_limit 4 -> 2 ; skip range weights only when <= 0), build target console_solver (Release, -O3), sha256sum must equal 0286e5cb...
# 2. targets (about 19 hours of solver time at 10 threads for V, the tier of 1,000 trees and T), manifests, checks
python -m pokerlm.distill generate --tier v --resume --threads 10 --work $WORK --solver <binary> --ckpt $CKPT
python -m pokerlm.distill generate --tier tr --n 1000 --resume --threads 10 --work $WORK --solver <binary> --ckpt $CKPT
python -m pokerlm.distill manifest --tiers v tr ; python -m pokerlm.distill stats ; python -m pokerlm.distill feasibility
# 3. calibration, grid, freeze (the committed frozen.toml is checked), then T and the verdict
python -m pokerlm.distill campaign calibrate --work $WORK --ckpt $CKPT --corpus $CORPUS --repo .
python -m pokerlm.distill campaign grid --resume --work $WORK --ckpt $CKPT --corpus $CORPUS --repo .
python -m pokerlm.distill generate --tier te --resume --threads 10 --work $WORK --solver <binary> --ckpt $CKPT
python -m pokerlm.distill campaign train-final --arm student --tier 1000 --resume --work $WORK --ckpt $CKPT --corpus $CORPUS --repo .
python -m pokerlm.distill campaign verdict --tier 1000 --work $WORK --ckpt $CKPT --corpus $CORPUS --repo .
# 4. secondary: league, duels, bench (checkpoints in $WORK), tables
python -m pokerlm league --play-witnesses --witnesses <opponent> --seed-base 20000 --deals 2000 --checkpoint $WORK/theta-s<k>.pt --checkpoint-sha256 <sha> --preregistration data/distill/PRE-REGISTERED.md --preregistration-commit <distill-prereg commit> --temperature 0.8 --out data/distill/league/student-s<k> --run-id distill-s<k>
python -m pokerlm.distill.descriptive {categories,monitored,novelty,duels} --repo .
python -m pokerlm.distill.descriptive vetoes --repo . --work $WORK --ckpt $CKPT --corpus $CORPUS > data/distill/vetoes-descriptive.json
```

The seal of T refuses a read without a committed `frozen.toml` that postdates `calibration.toml` and logs every read in `t-reads.jsonl`; re-running the campaign appends its own lines, so compare the outputs, not the log. Training is deterministic for a given
device and seed; the GPU run used deterministic algorithms. The committed tables `categories.json`, `bench-follow.json`, `bench-test.json`, `vetoes-descriptive.json` and `lotd/*.json` are the printed output of the commands K2, K8, K19, K20 and K9.

## Publication proposal (written, not executed)

Nothing below has been done; each item is a decision of the maintainer. (1) **Release**: a version of pokerlm after 0.1.3 carrying `pokerlm/distill/` and `tests/test_distill_*`, with this file as the experiment's result. (2) **Exclusion**: the
`data/distill/**` exclusion of the publication manifest would be lifted for the files above (pre-registration, amendments, decision, tables) but kept, or replaced by a size cut, for `data/distill/league/` (87.4 MB of journals, of which `--verify-journals` is the proof of the replay) and
`data/distill/loss-dev/`. (3) **Article**: a short article that states the verdict sentence, the three cautions (base, evenness, one tier), the league as "inconclusive gap" and the limits above, **without** the sentence "the model plays better". (4) **Not published**: the
trained weights, the targets and every output of the solver (the solver is AGPL-3.0 and not redistributed; whether weights trained on its outputs may be published is a licence question to settle first), and the reference checkpoint stays as it is. (5) **Before any of this**: the
independent review of phase 5 (chronology, figures, immutability of the pre-registration) and a rendered read-through of this file.

## Erratum (0.1.5)

Change of prose made in release 0.1.5. No figure, interval, p-value, verdict, journal, `meta.json` or sealed file was
changed; the text above is left as it was written.

- **Code fingerprint.** The five `meta.json` files of `data/distill/loss-dev/` (not published, see the next item) record the `code_sha256`
  `c5b5bca5ac7f489b13bf93a176fe4f949640ebc57af5030cf96d2dfce28ad018`, the hash of the code of the tag `v0.1.4`
  (and `v0.1.3`). The current code prints `a7695756d4b648dbcf5c7365ae5f782c500a33c589f10c1208ebfc11266f5f1b`
  (recomputed for this release; pinned by `tests/test_paired_report.py::test_the_hashed_code_keeps_its_attestations`).
  The only change under the hash is `bootstrap_bb100_samples` in `pokerlm/league/report.py`, now drawn by batches from
  the same seeded generator to bound memory, with the same samples to the bit (`tests/test_league_bootstrap_batches.py`).
  The Limits item "The reference's league journals come from another state of the code" is read with this: the
  journals of `data/rule-bots/` and these `meta.json` files carry `c5b5bca5...`, the code now in the repository
  gives `a7695756...`, and the set of games is the same.
- **Journals not in the public repository.** The league journals (`data/distill/league/`) and the journals of the loss
  breakdown (`data/distill/loss-dev/`) are not published in the repository because of their size (the "Publication
  proposal" above). The `--verify-journals` replay of the league (K6) and the reading of `loss-dev/` therefore require
  regenerating these journals first; the rest of `data/distill/` is published.
- **Code of the benchmark after its freeze.** The section "Bench HU v1" says the benchmark is frozen at the tag
  `bench-hu-v1`. The code of `pokerlm/benchhu/` changed twice after that freeze, both times in `pokerlm/benchhu/paired.py`
  (the tag itself is not in the public history). First correction: the journals that the benchmark writes name the
  opponent bot as `model` and the candidate as `opponent`, while the league's pair-score function scores the `model`
  side, so a gain read back *from those journals* by `pair_map` had the sign of the opponent; `pair_map` now swaps the
  two seats of such lines first (`candidate_seats`), and the same seed gives the same score from a journal and from
  `pairs.tsv`. Second correction: the set of names recognised as an opponent covered the bots of the benchmark but not
  the free controls of the league, which are written the same way; it now covers them. The judge
  `tests/test_benchhu_paired_sign.py` pins both. These corrections touch only the reading of journals. The pair
  scores of the benchmark runs are written by `play_cell` in `pokerlm/benchhu/run.py` (direct seat 1 plus mirror seat 0, the
  candidate's score), a function neither correction changed, and the tables `bench-follow.json` and `bench-test.json`
  are read from those `pairs.tsv` files, not from journals.
  The reads of the three students, D0 and NS in this report (`bench-reads.jsonl`, followed set and test lot) were made
  with the corrected code: the run records of those reads (kept outside the repository) carry the code fingerprint
  `cc6217793497b7b138705c73eb1a949aa253417844b3cfaf9f139bc8680eeb75`, which is what
  `python -c "from pokerlm.benchhu import run; print(run.code_sha256())"` prints on this release. Only the four
  follow-up cells of the reference (`data/bench-hu-v1/reference/follow-journals.sha256`) were played before the
  corrections, with an earlier fingerprint; their `pairs.tsv` come from the same unchanged function.
  Consequence for the replay printed in `data/bench-hu-v1/FREEZE.md` (`python -m pokerlm.benchhu freeze --dry-run | cmp -
  data/bench-hu-v1/manifest.json`): it is silent only on the tree of the freeze. On this release it reports a
  difference, because `pokerlm/benchhu/paired.py` has another hash and the judge `tests/test_benchhu_paired_sign.py` is
  an entry the manifest does not list. `FREEZE.md` and `manifest.json` are sealed and were left as they are.
- **Known weaknesses of the frozen command lines (release review).** A review of the code of `pokerlm/distill/` and
  `pokerlm/benchhu/` made for this release found the weaknesses below. The code is the code that produced the published
  readings and was not changed in this release. Each item says what the command does not keep, then what the published files and the recomputations show.
  None of them touched a published reading, verdict or figure; no figure of this report was changed.
  - *Distillation, reads of T.* `campaign verdict` journals the read of T for a seed as soon as the logits come back,
    before the decision exists, so a failure in between leaves a read that cannot be repeated (the module says "every
    step is resumable"). The ad hoc `evaluate --tier te` defaults to the label `verdict` and journals one read for all
    the checkpoints it scores, so it could use up a verdict read. Published: `t-reads.jsonl` holds 11 rows, every one
    written by a `campaign` command; the 3 `verdict` rows are one per seed (0, 1, 2) at the tier of 1,000 trees, and no
    row comes from `evaluate`. `decision.json` lists no failed seed.
  - *Distillation, inputs of the verdict.* `campaign verdict` does not compare `calibration.toml` and
    `preregistration.toml` with the SHA-256 that `frozen.toml` records, does not check that T holds all its trees, and
    takes the tier from `--tier` (default 1,000) rather than from `frozen.toml`; `train-final` does not check the
    training trees against `targets-manifest.json`; `generate`, `bench` and `feasibility` do not check the SHA-256 of
    the reference checkpoint (only the `campaign` steps do). Published, or checked by the author where the text says so:
    the SHA-256 of both files in "Hashes" equal the values of `frozen.toml`; `te-manifest.json` lists the 402 trees of T;
    `frozen.toml` says tier 1,000, every `runs/train-*.json` records tier 1,000 and 3,000 steps, and the training
    directory holds exactly the 1,000 trees that `targets-manifest.json` lists for that tier (fingerprints recomputed).
    Checked by the author on files that are not published, so that a clone cannot redo it: the digest that the three
    `verdict` rows of `t-reads.jsonl` record (`manifest_sha256`) equals the one recomputed from the 402 tree files of T
    that were read (19,056 items, 134 board classes). That digest is not built like the `digest` of
    `te-manifest.json` (the rows hash `key|fingerprint` lines over the full 64-hex fingerprints; the manifest hashes the
    same lines prefixed by `te|`, also over the full fingerprints, while its listing of trees keeps only 16-hex
    prefixes, so its digest cannot be recomputed from the published file either), so the two values are not
    compared. Also checked by the author, on run records that are not published: the reference checkpoint that the
    generation and benchmark scripts loaded has the SHA-256 `264d9a1c...` of "Hashes" (a clone cannot show which
    checkpoint a script loaded; the duel rows of `bench-reads.jsonl` do record that SHA-256 for the reference).
  - *Distillation, minor.* The files of a campaign are written without an atomic rename, and `descriptive categories`
    fails when a seed has no checkpoint. Published: every JSON, TOML and JSONL file under `data/distill/` parses, and
    `decision.json` holds the three seeds and no failed one. A review comment that `GuardSuite` cannot run
    because `splits/val-hands-select.txt` and `splits/val-hands-veto.txt` are missing is **not confirmed**: both files
    are committed, and `tests/test_distill_guards.py` pins them to `splits.val_hands_halves` applied to
    `data/weight-edit/splits/val-hands.txt` (no command writes them; they are recomputed by that function).
  - *Benchmark, seal and reads.* The seal that guards the reserved test lot checks that the tag `bench-hu-v1` is an
    ancestor of `HEAD`, not that the frozen files are unchanged. `run --resume` skips the one-read guard, `duel --role
    test` is not counted as a read, the run folder name ignores `--spare` and `--extended`, and `--extended` without
    `--bots` plays every opponent. A rerun without `--resume`, or a crash between the two lines of a pair, can leave a
    repeated key in a journal. Published: `bench-reads.jsonl` holds 3 `test` reads (one per student checkpoint) and 3
    `duel` rows of role `test` (the same checkpoints against the reference), all on seeds 160000-169999, and no
    declassification, spare-lot or extension read. The run records of the test cells and of the follow-up
    cells of the three students, D0 and NS (kept outside the repository) all carry one fingerprint of
    `pokerlm/benchhu/`, which this release prints (the four follow-up cells of the reference were played earlier, with
    an earlier fingerprint, as the item "Code of the benchmark after its freeze" says); against
    `manifest.json`, the only frozen entry that differs is `code/paired.py`, the correction already listed above. Each
    test cell holds 10,000 pairs once, with no repeated key and no torn line, in every journal read (test, follow-up,
    pilot).
  - *Benchmark, duels and sizes.* `duel_pairs` does not refuse an aborted deal (a deal aborted by an over-long prefix
    scores 0.0 for its orientation). The `pilot` command records the temperature 0.8 and no dose for all four of its
    duels in the registry of versions, including the proxy at temperature 0.9, which was played at 0.9. The pilot
    registry is not in the repository: `bench-reads.jsonl` has no pilot row, and its rows record 0.8, the temperature
    played. A resumed `play_cell` keeps the first `started_at`, and the duel pace behind the hours estimate of
    `sizes.toml` is read from file modification times. Published: replaying the 12 duels of `bench-reads.jsonl` and the
    four pilot duels from their checkpoints gave no aborted deal and reproduced every pair score of their run
    folders (kept outside the repository); no pilot cell spans a pause between sessions; the sample sizes of `sizes.toml` come
    from the pair differences and the caps, not from the hours estimate. The readers `situations` and `duelfig` fail on
    a torn journal line; no journal holds one.
  - *Variants of the same kind, not listed above.* The review found further weaknesses of the same nature: the
    `--resume` key of `grid` and `train-final` leaves out the tier; `verify_manifest` lets things through when the
    manifest of a tier is missing; `evaluate` loads `--ckpt` without checking its SHA-256, and `evaluate --tier te` can
    be rerun under another `--seed` or `--n`; the `replay.json` cache is not validated; the extension check of
    `--resume` ignores the lot; `play_cell` reuses a journal without checking the checkpoint; a spare read after a
    declassification would merge into the `pairs.tsv` of the old lot. None of them touched a published read. The
    public files settle part of this: a single tier (1,000) everywhere, a committed manifest for every tier
    (`targets-manifest.json`, `te-manifest.json`), no `evaluate` row in `t-reads.jsonl`, and no spare, declassification
    or extension row in `bench-reads.jsonl`. The rest (the checkpoint that `evaluate` loaded, the `replay.json` cache
    and the reuse of a journal by `play_cell`) rests on the author's private checks of the run records.
