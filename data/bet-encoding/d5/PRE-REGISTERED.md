# D5 pre-registration: the strategic cost of a bet-size collision

Status: written BEFORE any tree of the population is solved. The machine twin `preregistration.toml` decides after the tag
`betenc-d5-prereg`; this document is its prose. If they disagree, the twin wins. This document contains no result figure: every
figure of the population is printed by `python -m pokerlm.betenc d5 population` on committed files.

## 1. Question, scope, verdict sentence

**Question.** At identical tokenised context (same tokens, hence the same ranges derived from the reference model), do two raw
amounts of the same tier call for equilibrium responses whose difference *has a value*? D1 measured how often amounts collide;
D5 measures what a collision costs.

**Measured.** Turn and river facing a first bet (stratum S2), pot 20-80 BB, on the learned corpus.

**Not measured.** Preflop (S1, S4, including the worst case `r_200x`); flop; decisions facing a *raise*; pots outside 20-80 BB;
decisions with no adverse bet whose earlier tokens collide.

**Floor on the range side.** The two members of a pair share one token line, so their ranges are identical by construction: `K`
is a floor with respect to ranges (A and B differ only by the raw bet).

**Learned corpus, not engine games.** The cost is the one of the corpus the model learns from, not of the games of the engine
(S3: excess 0.0).

**Scope.** Declared by `smoke.json` before the tag: **`turn+river`** (the solver accepted the five-card river root and all five
smoke checks pass on both streets). The possible values stay `turn+river`, `river-only`, `turn-only`: `river-only` or `turn-only` can
still come from the evaluator validation of the pilot (a street whose evaluator is not validated drops out).

**A `no-go` closes the tranche 2 for S2 only.** Whether to open a preflop measurement is a decision taken at the closing of D5.

## 2. Population and unit

- The population is RECOMPUTED on the corpus validation file (the only corpus file read; the test split is never opened) by
  `benchhu.collide.collect(rows)` then `summarize(collected, "S2")`. `D1-acpc.json` is an aggregate (three examples per stratum, no
  list of groups) and is not a source of groups; it is only the target of the parity check (decisions, groups, touched groups,
  groups with a mask difference, `coll_info`, corpus lines).
- Denominator: the distinct deals `(match without fwd/rev, hand_id)` over ALL rows, parsed or not. Each deal appears twice (one seat
  per line) and D1 deduplicates decisions on (match, deal, index), so the table counts `f_tot = touched / deals x 100` decisions per
  100 deals.
- Unit: PER PLAYER. `f_joueur = f_tot / 2`; per street `f_rue = touched decisions of the street / (2 x deals) x 100`. `K` is in
  BB/100 per player. `tau = 5.0` BB/100 (a convention, never recalibrated).
- Tree root: the start of the street of the decision: pot = `Decision.pot`, stack behind = `Decision.tapis` plus the bet actually
  paid (capped as `collide._walk` caps it), bet = `Decision.amount`, bettor = the seat other than the `actor` field of the decision.

## 3. Survey plan

The weights `n_g` (members of a touched group) are very unequal, hence four strata, {certainty, sampled} x {turn, river}:

- **certainty**: the `CERTAINTY_GROUPS = 40` biggest touched groups (ties by increasing group id), whatever their street. The
  groups are a CENSUS; per street `r`, `m_g = max(M_G_MIN, max(1, round(M_cert,r x n_g / sum n_g)))` random pairs per group, the sum running over
  the census groups OF THE STREET `r` only (as the code does), `M_cert,r` fixed by `sizes.toml`, **`M_G_MIN = 2`** (a group of one pair has no
  bootstrap variance at all);
- **sampled**: the other groups, a random sample without replacement by hash rank (`D5_GROUP_SEED`), `n_S,street` groups (fixed by
  `sizes.toml`, capped at the `N_S,street` of the stratum), ONE pair per group; a sampled group left with no couple once the couples of the
  pilot are excluded (a group of two members whose only couple was drawn at the pilot) is REPLACED by the next group of the hash rank, until
  `n_S` groups hold a pair.

## 4. The random pair, the identical pair, the extreme pair

For pair `k` of salvo `salt` (`main`, `pilot`) of group `g`, rank the decisions of the group by
`sha256(f"{D5_PAIR_SEED}|{salt}|{g}|{k}|{key}")` ascending; A and B are the first two (a draw without replacement, A before B).

If `repr(A.raw) == repr(B.raw)` the pair costs 0 with NO tree (`identical = true`) and COUNTS in the mean.

**Refused pairs and failed trees (counted, never silently dropped).** A pair whose tokenised history the engine refuses leaves the estimator and
is COUNTED: `discarded_share` = mass of the refused pairs / mass of the main read, the mass of a pair being its estimator weight (`n_g` over the
entries of its census group; `n_g N_S,r` over the sampled groups with an entry for a sampled group). A tree the solver cannot deliver (timeout of
the ceiling, crash, no dump, unreadable dump, a dump the evaluator cannot walk) is NOT replayed: its pair (or witness) is written to the results as
failed with its cause, its hours are booked, and it leaves the estimator; `failed_share` = the larger of (mass of the failed pairs / mass of the
pairs sent to the solver, main read) and (failed / sent among the unweighted items of the pilot and the witnesses). Above `DISCARDED_MAX_SHARE =
0.05` or `FAILED_MAX_SHARE = 0.05` the verdict is `indeterminate` with the dedicated cause `discarded-share` / `failed-trees`. A census group whose
pairs are ALL refused or failed does not vanish: its whole `n_g` is counted in the discarded (or failed) mass and leaves `T_r`, so the estimator
is taken on the rest of the population, never with a zero imputed (which would lean toward `no-go`). A convention that does not hold on a solved
tree (the raw bet off by more than `AMOUNT_TOLERANCE_BB`, the responder's all-in not held by exactly one RAISE equal to the stack) is not a counted
failure: it STOPS the run.

The pair of widest spread (argmax of `s(A,B) = max(|d cote| / 0.02, |d stack| / 20 BB, 1 if the legal masks differ)`; ties by
`(A.amount, repr(A.raw), A.key, B.amount, repr(B.raw), B.key)`) is DESCRIPTIVE only and never in the verdict (D1 declares "touched" at
the level of the group, so the extreme pair weighted by `n_g` would overstate the cost): `EXTREME_GROUPS = 12` groups run LAST and only if the projected hours stay within the cap (otherwise skipped, and said). **Selector**: per
street, ALL the touched groups of the street of the population recomputed on `val.jsonl` (census and sampled alike) are ranked by
`sha256(f"{D5_EXTREME_SEED}|extreme|{gid}")` ascending (ties by increasing `gid`) and the first 6 of each street are kept. Its hours are NOT in
the hours the verdict compares with the cap (the run itself still stops at the cap); its trees, failures and validity never enter the verdict. A tree of the
extreme run that breaks a convention of the paired trees (`ConventionStop`) is recorded as a failed extreme pair (`failure` begins `convention-stop:`),
`extreme.json` says `partial` with the reason and the outputs are written: a STOP of the extreme run never invalidates the verdict.

## 5. Boards

One board per pair, the same for A and B.

- **Turn**: a four-card class of `splits.all_classes()` minus T (134 classes), V (67) and the 29 reserved roots of the bench
  `roots-manifest.json`; the instance is `splits.instance(class)`. `tier_trees(10000)` is NOT excluded (the tranche 2 trains on no
  target of the solver). Draw: the class minimising `sha256(f"{D5_BOARD_SEED}|{pair_id}|{class}")`.
- **River**: a four-card eligible class plus a card whose five-card class is outside `splits.reachable_class5(T u V u roots)`.
  Draw: the class minimising `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}")` among the classes that have at least one admissible card;
  then the card minimising `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}|{card}")` among the admissible cards.

**Seeds** (new; `git grep` on every ref found only 20270101-20270108 before): `D5_BOARD_SEED = 20270109`, `D5_RIVER_SEED =
20270110`, `D5_GROUP_SEED = 20270111`, `D5_BOOT_SEED = 20270112`, `D5_WITNESS_SEED = 20270113`, `D5_PAIR_SEED = 20270114`,
`D5_EXTREME_SEED = 20270115`. 20270116-20270119 are reserved to amendments. Partition: D5 owns 20270109-20270119, the tranche 2
owns 20270120-20270129.

## 6. Paired trees

- Solver, binary (SHA-256 checked), `ACCURACY_PCT = 0.5`, `I_MAX = 200`, `NON_CONVERGED_PCT = 1.0`, `PRINT_INTERVAL = 10`: those of T1,
  unchanged. Amounts are in hundredths of a BB.
- **Raw bet forced**: `set_bet_sizes <bettor>,<street>,bet,<p>` with `p = 100 x bet_centibb / pot_centibb` as a float printed with
  `:.9g` (the solver reads it with `stof`), never a rounded percentage and never the bucket of the grid. The amount of the solved
  tree is checked on the REAL amounts within `AMOUNT_TOLERANCE_BB = 0.02`. A bet at or above the stack leaves the bettor the all-in
  only and the responder no raise line.
- **Responder**: fold / call / raise {50 %, 100 %} / all-in, one raise per street. The solver adds the all-in to every bet, so the
  responder NEVER has the `allin` flag on the decision street: its all-in is an explicit raise of size
  `100 x (stack - bet) / (pot + 2 x bet)` (centi-BB), written once and omitted when the 100 % raise already reaches the stack.
- **Later streets of a turn tree**: the sizes of T1 (bet 33/67/100, raise 50/100, donk 33/67/100, all-in), `donk` included.
- **River root**: a five-card board; the earlier streets come from the token line.
- **Order of the configuration**: the decision-street lines in the order `oop` then `ip`; `set_dump_rounds` 2 (turn) / 1 (river).
- **Ranges**: `ranges.range_weights` over the TOKENISED line up to the decision, the check of a bettor-second's opponent included;
  IDENTICAL byte for byte for A and B, never derived from the raw amounts.

## 7. Smoke (before the tag)

Two synthetic trees outside the population, which measure nothing of D5: (S-turn) board `Ks 7d 2c 9h`, pot 40 BB, stack 80 BB,
uniform ranges, the responder OOP checks, the bettor IP (second to act) bets the raw 13.37 BB (33.425 % of the pot); (S-river) the
same tree plus `Tc`. Ceiling: 600 s per tree. Checks: the raw bet within 0.02 BB on the real amounts, the river root readable, the
responder's explicit all-in present exactly once, the bettor second, the exploitability logged. `smoke.json` is committed BEFORE the
tag. NO fallback variant: a failure other than a refused river root is a STOP with a report; a refused river root declares
`scope = turn-only` here and in the verdict sentence, before the tag.

A third synthetic tree, recorded in `smoke.json` under `explicit_allin` before the tag, exercises the branch the first two do not: the turn tree
with a stack of 120 BB (pot 40, bet 13.37: pot after the call 66.74, remaining 106.63), where the 100 % raise does not reach the stack, so the
responder's explicit all-in line is WRITTEN; its dump holds exactly one RAISE equal to the stack. The same assertion runs on every tree of the
run whose bet is below the stack (zero or two such raises is a STOP).

A fourth synthetic tree, recorded in `smoke.json` under `stack_below_both_raises` before the tag, exercises the regime where BOTH raises of the
responder reach the stack: the turn tree with a stack of 44 BB (pot 40, bet 13.37: pot after the call 66.74, remaining 30.63, under half of it), a frequent
case (small stacks, strong witnesses). The configuration is unchanged (the responder's line stays `50,100`, no explicit all-in is written) and the solver
merges the two raises that reach the stack: the dump holds exactly ONE `RAISE` equal to the stack (observed: one). That is the written behaviour; on a
tree of the population, zero or two such raises remains a STOP, so no STOP after the tag opens a degree of freedom.

## 8. Evaluator (no patch of the solver)

The dump holds no expected value: the evaluator recomputes the values of the solved profile.

For a decision node `t`: `R_t(h)` is the OWN reach of the responder with hand `h` (range weight times its own earlier action
probabilities, e.g. its check), `r_t(o)` the reach of the bettor with `o`, `compat(h, o)` no common card, `Z_t = sum_h sum_o R_t(h)
r_t(o) compat(h, o)`. Then

`Q_t(a | h) = (1 / Z_t) sum_o r_t(o) compat(h, o) u_t(a, h, o)`,

`u` the net gain in BB from the node under the SOLVED profile (the strategies of both players of the dump, not a best response),
`Q(fold) = 0`, `w_t(h) = R_t(h)`. So `sum_h w_t(h) Q_t(a | h)` is the expected gain in BB per REACHED decision of playing `a` with the
whole range, `C` is in BB per touched decision, and in percent of the pot before the bet as `C / mean(pot_A, pot_B)`. The river cards
of a turn node (44 to 48) are averaged over the unblocked cards.

**Chance convention of a turn node.** The GAME divides the sum over the river cards by `52 - |board| - 4` (44 on a turn). The SOLVER divides
by `possible_deals = 52 - |board| - 2` (46 on a turn, whatever the hands: `PCfrSolver.cpp` lines 229 and 328, `BestResponse.cpp` 118 and 170,
`GameTree.cpp` 97 and 418): the profile it resolves is an equilibrium of THAT game, in which every river value is scaled by 44/46 against the
values that end on the turn. The validity of the evaluator and every `Q` of the verdict (`C_floor`, `C_cross`, the witnesses, hence `K`) are
computed in the SOLVER game (divisor 46, the thresholds 0.25 and 1 % unchanged); the `Q` of the real game (divisor 44) are kept as `Q_game` in the
compact record, descriptive. A river root has no chance node: both agree there. The gap between the recomputed and the logged exploitability
on a synthetic turn tree, in the two conventions, is printed by the versioned test `test_turn_chance_convention`
(`tests/test_betenc_d5_review_fixes.py`, with `POKERLM_BETENC_SOLVER` set; also written in `preregistration.toml`, `[smoke].chance_convention_gap`). Printed
by that command on the synthetic smoke trees (pot 40, stack 80, uniform ranges), the exploitability recomputed minus the one logged, in percent of
the pot: **turn** (logged 0.428311 %): divisor 44 **+0.089994**, divisor 46 **+0.000006**; **river** (no chance node, logged 0.250362 %): divisor 44
and divisor 46 both **-0.000005**. The solver game (46) agrees with the log to 6e-6, the real game (44) is 0.09 of the pot away: this is why the verdict
reads the solver game.

Showdowns come from `eval7_c.eval7_c` (class 1 is best) or `equity.eval7` (largest is best), in batches, judged against
`table.showdown.determine_winner` on at least 200 pairs (the trap of the reversed sense).

**Validity witness.** The exploitability is recomputed, `(BR_0 + BR_1) / 2 / root pot x 100` (zero-sum convention: each player starts
with half of the pot committed) in the SOLVER game, and compared with the logged one on the trees stopped by the accuracy, that is whose last
logged exploitability is at most `ACCURACY_PCT` (the solver loop leaves at the first checkpoint, every `PRINT_INTERVAL` iterations from 10 to 190,
whose exploitability is at most the accuracy; a tree that ran to `I_MAX` always logs iteration 190 ABOVE the accuracy, can lag by up to 9
iterations from its dump and is reported apart; the iteration number is never used): gap at most 0.25 % of the pot AND value at most 1 %;
otherwise STOP and `indeterminate`. Validated on one street only: `scope = river-only` or `turn-only`, and `K` then sums the validated streets
only (the frequency of the other street is set to 0).

## 9. Metrics per pair

Actions are matched by PROJECTED TOKEN (`projection.token_of`). Two actions of one tree on the same token: `Q(token)` is the mean of
their `Q` weighted by the equilibrium strategy of the hand (uniform if all zero), `pi(token)` the sum. A token present in one tree
only is outside the common term and counted apart.

- **`C_floor` (primary)** = `sum_h [ 1/2 max_a w_A(h) Q_A(a|h) + 1/2 max_a w_B(h) Q_B(a|h) - max_a 1/2 (w_A(h) Q_A(a|h) + w_B(h)
  Q_B(a|h)) ]` over the common tokens: exactly what an encoding that separates A and B recovers AT THIS NODE. Biased upward under noise
  (max of noisy quantities), bounded by the null witness.
- **`C_cross` (reported, never in the verdict)** = `1/2 [ L_A(pi_B) + L_B(pi_A) ]`, `L_t(pi) = sum_h w_t(h) [ max_a Q_t(a|h) - sum_a
  pi(a|h) Q_t(a|h) ]`, `pi` restricted to the common tokens and renormalised. Expected (to epsilon): `C_cross >= 2 C_floor`; a clear
  violation on data means the evaluator is suspect.
- **Toy 1** (`w = 1`, one hand, pot 1, `Q_A = (0.2; 0)`, `Q_B = (0; 0.2)`, the policies are the pure best responses): `C_floor = 0.1`, `C_cross = 0.2`. **Toy 2** (`w_A != w_B`): hands h1, h2, actions a1,
  a2; `Q_A`: h1 (1; 0), h2 (0; 1); `Q_B`: h1 (0; 1), h2 (1; 0); `w_A = (0.8; 0.2)`, `w_B = (0.2; 0.8)`: `C_floor = 0.2`,
  `C_cross = 1.0`; ignoring the weights would give `C_floor = 1.0`.
- **Policy gap** (secondary, descriptive): Jensen-Shannon (nats) between `pi_A` and `pi_B`, fine and coarse (fold / check-call /
  bet-raise). It can be large at null value (indifferent hands): never a criterion.
- **`share_removed_by_x2`**: the share of `K_floor` carried by the pairs that the exact table E1 separates. E1 (the table x2: one
  level inserted between neighbours of `BB_BUCKETS`, geometric mean rounded to two significant figures, 31 levels, old grid included) is
  2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.5, 5, 6.1, 7.5, 8.7, 10, 12, 15, 17, 20, 24, 30, 35, 40, 49, 60, 69, 80, 98, 120, 150,
  200. `collide.REFINED_TABLE` is NOT E1 (it is not rounded); the snapping (relative distance, a tie to the lower level, `a` from 1.5 x
  the largest) is rewritten and judged equal to `Decision.context_refined` when given `REFINED_TABLE`; the gap between the two
  tables is reported; `decision.json` carries the exact E1 table.

## 10. Witnesses (the lesson of the bench F7)

Three doses on group roots drawn by `D5_WITNESS_SEED`, `WITNESS_PER_DOSE = 12` per dose (the first 6 are those of the pilot, reused):
**null** (A against A+: the same tree, bet +1 %, at least +0.01 BB, same tokens), **intermediate** (bets at 33 % and 50 % of the pot,
token index gap 1), **strong** (33 % and 100 %, gap at least 2).

- Confidence interval: percentile bootstrap over the pairs of the witness, 2000 resamples, seed `D5_WITNESS_SEED`.
- `nu` = the MEAN of `C_floor` on the nulls (the bias of the max on an estimator that is a mean, not a p95 of 20 values). The null
  is CONFORMING when `(upper bound of the CI of nu) x f_joueur <= tau / 4`. `K` is NOT corrected by `nu`.
- The strong witness is ALIVE when the lower bound of the CI of its MEDIAN is at least `W_FORT = 0.605` BB (fixed, independent of
  `tau`).
- Monotonicity: `median(null) < median(intermediate) < median(strong)`, strict.
- A mute or non-monotone instrument gives `indeterminate`, never `no-go`.
- **Stop at the pilot**: if the 6 pilot nulls give `nu_pilot x f_joueur > tau / 4`, the verdict is `indeterminate` (cause
  `pilot-noise`) BEFORE the main read.

## 11. Estimator, interval, sizes

Per street `r`: `C_r = (1 / T_r) [ sum_{g in certainty_r} n_g cbar_g + (N_S,r / n_S,r) sum_{g in sampled_r} n_g c_g ]`, `cbar_g` the
mean of the `m_g` pair costs of the group (an identical pair is a 0), `N_S,r` the number of groups of the sampled stratum, `T_r`
exact. `K = sum_r f_rue[r] C_r` in BB/100 per player; `K_floor` primary, `K_cross` reported (same estimator).

`K` sums the VALIDATED streets only: the frequency of a street whose evaluator is not validated is set to 0. `K` is not corrected for the bias of
the maximum (at most `tau / 4` through `nu`): a `go` means `K_floor >= tau` up to that bias.

95 % interval: a stratified bootstrap (`benchhu.lots.percentile_interval`, 2000 resamples, seed `D5_BOOT_SEED`): PAIRS are resampled
inside a census group, GROUPS inside the sampled stratum, the certainty groups NEVER. Inside a census group of `m >= 2` pairs the bootstrap draws
`m - 1` pairs with replacement, not `m`: the mean of `m` draws carries `(m - 1) / m` of the unbiased variance `s^2 / m` (and none at `m = 1`),
the mean of `m - 1` draws carries exactly `s^2 / m`, the standard error the sizing assumes. It is the variance-restoring correction by
`sqrt(m / (m - 1))` of the resampled deviations, obtained without leaving the range of the pair costs.

**A census group with a single usable pair (rule completed before the tag).** A census group has at least two pairs, but some may be refused
or failed; a group left with EXACTLY ONE usable pair (identical pairs are usable zeros) would have a bootstrap variance of zero. Its variance is
imputed by the POOLED within-group variance of its street: in every replicate its cost is the observed cost of its single pair plus ONE deviation
drawn with replacement from the pool of the deviations `c - cbar` of the census groups of the same street that have at least two usable pairs (each
deviation scaled by `sqrt(m / (m - 1))`, so the pool carries the unbiased within-group variance), the result **not clipped** (no clip to `[0, c_max]`:
the deviations have mean zero, so the mean of the replicates is the observed cost; a clip would bias that mean upward whenever the observed cost is
near 0, which is frequent, toward `go`; a replicate may be negative). No such group on the street: the pool
of both streets. None anywhere: nothing to borrow, the interval does not exist (`K` is written `null`, cause `missing-input`), never a silent zero variance.

Pilot: `PILOT_PAIRS_PER_CELL = 8` pairs per stratum (32) and 6 witnesses per dose, EXCLUDED from the main read (their (pair, board)
couples are removed from the main draw). The sd per stratum is MAJORED (upper bound of the 95 % chi-square interval). A pure rule
(`sizing`) takes the smallest `M_cert`, `n_S,street` such that `MDE = (z(0.975) + z(0.80)) x SE(K) <= tau / 2` under the cap; if none
exists the run stops `indeterminate` (the cap is NEVER raised). The time per tree used for the capacity INCLUDES the evaluator and
the dump reading, measured at the pilot.

## 12. Decision

`decide_d5` is a pure function of `K_floor` (and the preconditions); `K_cross` never changes the verdict.

1. A missing precondition gives `indeterminate` with its causes in the fixed order: `missing-input`, `evaluator-not-validated`,
   `unconverged-share` (share above 0.05), `failed-trees` (share above 0.05), `discarded-share` (share above 0.05), `pilot-noise`, `mde`
   (above `tau / 2`), `null-nonconforming`, `strong-mute`, `monotonicity`, `hours-cap` (hours at or above 6.0, the hours of the descriptive
   extreme run excluded), `invalid-interval`. **Fail-closed**: every numeric precondition is written `not (x <= bound)`, so a NaN never
   passes; a numeric input that is missing, NaN or infinite is `missing-input`; an interval that is not two finite numbers `low <= high` is
   `invalid-interval`; the pilot stop, the null conformity, the strong witness and the monotonicity are false on a NaN.
2. **`go`**: the lower bound of the 95 % interval of `K_floor` is at least `tau`.
3. **`no-go`**: the upper bound of the 95 % interval of `K_floor` is below `tau`, `scope = turn+river`, witnesses conforming (the floor
   cost of a common response bounds what a finer encoding recovers at this node).
4. Otherwise `indeterminate`.

Only `go` opens the tranche 2 (a `river-only` or `turn-only` `go` opens it with the scope written: `K` on one street is a lower
bound). Noise above `tau / 2` gives `indeterminate`, with no raise of precision or cap.

Resolution (printed by `d5 population`): the solver tolerance `ACCURACY_PCT` of the pot x pot x `f_joueur`, at pots 20, 35, 50, 80 BB.
It is a bound of tolerance per tree, not a measured error: the real noise is `nu` plus the MDE of the pilot.

Descriptive breakdown of `K_floor` (no threshold): the share carried by the pairs where differ (i) the stack behind (at least 20 BB),
(ii) the odds (at least 0.02), (iii) the legal mask; and `share_removed_by_x2` in [0, 1].

## 13. Budget and contention

- Cap: 6 wall-clock hours of solver for ALL of it (smoke, pilot, witnesses, main read, extreme); ledger `WORKD/ledger.jsonl` and
  `hours.json`; separate from the 36 h of T1 and T2. The capacity per tree (about 60 s all included) is a hypothesis replaced by the
  measure of the pilot.
- At most 10 threads, 4 while a distillation runs; `nice -n 10`; ONE tree at a time; at least 12 GB of RAM available BEFORE EACH batch;
  the evaluator caps BLAS and OpenMP (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) at the threads it was given.
- Contention guard: `pgrep -af '^[^ ]*python[^ ]* -m pokerlm\.distill|^[^ ]*console_solver'` (anchored on the start of the command
  line; an unanchored pattern matches the calling shell and the session).
- **Work directory**: the variable `POKERLM_BETENC_WORK` (default `~/.local/share/pokerlm-betenc` through `expanduser`) holds the
  resolved trees, the compact per-tree records (`nodes/`), the logs and the ledger. Nothing of it is committed.

## 14. Chronology and the rule after reading (RC10)

Pre-registration + judges + instruments + `smoke.json`, blind review, tag `betenc-d5-prereg` (before any tree of the population,
the pilot included; only the synthetic smoke precedes it), pilot, `sizes.toml`, main read, `decision.json`, results, review, tag
`betenc-d5-v1`.

**No constant, rule or threshold changes after the tag `betenc-d5-prereg`.** A needed change goes through
`data/bet-encoding/d5/AMENDMENT-<n>` (date, reason, state of the readings), committed BEFORE the main read. A defect found AFTER the
main read: the PRE-CORRECTION verdict stands; the correction is reported beside it (two verdicts written in the results) or the run
STOPS for a decision of the owner; never a silent application, never a re-read to obtain another verdict.

## 15. Verdict sentences (written in advance)

Scope line, common to the three sentences: "Scope declared by the smoke before the tag: turn+river."

- **go**: "On turn and river facing a first bet (pot 20-80 BB, learned corpus), with identical ranges, the lower bound of the 95 %
  interval of `K_floor` is at least `tau`: two raw amounts of the same tier call for equilibrium responses whose difference is worth at
  least that much per player, up to the bias `nu` of the maximum (at most `tau / 4`; `K_floor` is not corrected for it), on the scope
  written here. `K_floor` is a floor on the range side and, measured on one street only, a
  lower bound. The tranche 2 is opened for that scope."
- **no-go**: "On turn and river facing a first bet (pot 20-80 BB, learned corpus), the upper bound of the 95 % interval of `K_floor` is
  below `tau`, with conforming witnesses: what an encoding that separated the colliding amounts could recover at those nodes is below
  the threshold (`K_floor` is not corrected for the bias `nu` of the maximum, at most `tau / 4`, which can only overstate it). This closes the tranche 2 for S2 only; preflop, flop, decisions facing a raise and other pots were not measured."
- **indeterminate**: "The measurement does not decide, for the causes listed. This is NOT a finding that the colliding amounts do not
  matter and NOT a finding that they do: the interval of `K_floor` straddles `tau`, or a precondition (instrument validity, noise,
  convergence, budget) was not met."

## 16. Non-publication and interface

No raw output of the solver, no dump, no resolved tree, no weight in git: only numeric summaries per pair and fingerprints. Compact
records live outside the repository. Hands are never published. The sealed set T is never read (no `frozen.toml`, no
`calibration.toml`, no test split). A negative or inconclusive result is publishable as it stands; no threshold is recalibrated after
reading.

The interface to the tranche 2 is in git: `decision.json` (verdict, scope, `K_floor` and `K_cross` with their intervals, `tau`,
`f_joueur`, `nu`, the witnesses, the breakdown, `share_removed_by_x2` and the exact E1 table, population, strata, unconverged share,
hours, causes, the SHA-256 of this pre-registration, the SHA of the tag, of the code, of the solver binary and of the reference
checkpoint), `pairs.json` (per pair: group, raw histories of A and B in BB WITHOUT cards, board, class, estimator weight, stratum,
`identical`, projected tokens) and `nodes-manifest.json` (the SHA-256 of the compact record of each tree).

`pairs.json` is `{"version": 1, "pairs": [...]}`, sorted by pair id, one entry per pair of the main read and of the descriptive extreme run, with `id`,
`role`, `status` (`ok` / `failed` / `discarded`, a pair that failed or was refused has `null` costs), `cost_floor`, `cost_cross` besides the keys above;
the `weight` is the mass of the pair (`n_g / k` in a census group of `k` entries, `n_g N_S,r / n_S,r` in the sampled stratum, 0 for an extreme pair). The pairs of the
pilot are not listed (no estimator weight); every tree (pilot, witnesses, main, extreme) is in `nodes-manifest.json`, keyed `<pair id>|A` / `|B`.
`hours.json` gives the ledger by role, the hours of the verdict (the extreme run left out) and the status of the extreme run. The three are written by
`d5 main` and `d5 decide`, reproducible to the byte (`d5 report --check`). A value of `decision.json` that is not finite is `null`, its cause is in `nonfinite`.

## 17. Conventions pinned by the judges (rules of measurement not spelled elsewhere)

- The pot of the responder's explicit all-in is the pot after the call (`pot + 2 x bet`); the raise line is omitted when
  `pot_after_call >= remaining`.
- The raise and bet lines of the decision street are written in the order `oop` then `ip`; the bettor has no raise line and the
  responder no bet line; rounding: `:.9g`.
- The river card of a river board: the card minimising `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}|{card}")` among the admissible
  cards; the class itself is drawn by `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}")` (section 5).
- `Group.gid` is the rank of the group in `Measure.groups`; the population keeps only the touched groups.
- The exploitability is zero-sum: each player starts with half of the pot committed.
- A smoke check that cannot be evaluated because the root is unreadable is recorded as not evaluated (not as passed).
- The `Q` of the verdict are those of the solver game (chance divisor 46 on a turn); the `Q` of the real game (44) are `Q_game`, descriptive.

## 18. Rules completed by the implementation (written BEFORE the tag; nothing is added after it)

- **Stack rule of a capped bet (closes the open point of the survey phase).** `collide.Decision` has no stack field. When the bet is capped
  by the stack (`tapis = 0`, the "different mask" case) the amount really paid is not `Decision.amount`. With the call price
  `cote = p / (pot + 2 p)` (`p` = the bet paid, `pot` = the pot before the bet, `Decision.pot`), the bet paid is
  `p = cote x pot / (1 - 2 cote)`, rounded to the hundredth, and the stack behind at the root of the street is `tapis + p`. When `tapis > 0`
  the bet is not capped and `p = Decision.amount`. The rule is checked against `collide._walk` on capped and uncapped bets
  (the `test_betenc_d5_stack` test module). The solver bet of such a tree is the all-in of the bettor.
- **Ranges are taken on the token line BEFORE the faced bet** (the bettor's bet is the solver's choice): the last token of the context is dropped.
- **Pilot draw.** Per street, the 8 biggest census groups (one pair each) and the first 8 groups of the sampled stratum by hash rank
  (`D5_GROUP_SEED`, one pair each); the main draw skips the unordered couples already drawn at the pilot.
- **Witness roots.** The group roots ranked by `sha256(f"{D5_WITNESS_SEED}|{dose}|{gid}")`; the root is the member with the smallest key; null
  bets `(bet paid, null_partner(bet paid))`, intermediate `(0.33, 0.50)` and strong `(0.33, 1.00)` of the pot; a root whose dose gap is wrong, or
  whose bet reaches the stack, is replaced by the next group.
- **Sizes (pure rule `sizing.choose`).** Candidates `M_cert in {40, 60, ..., 400}` (the same for both streets, never fewer than `M_G_MIN = 2` pairs
  per census group) and `n_S in {10, 20, ..., 160}` per street, capped at `N_S`;
  `SE(K)^2 = sum_r f_r^2 [ sum_census n_g^2 sd_c^2 / m_g + N_S^2 sd_s^2 / n_S ] / T_r^2` with `sd_c` / `sd_s` the majored pilot sds (the sd of
  the pair costs of the census groups; the sd of `n_g c_g` over the sampled groups); the capacity is `CAPACITY_MARGIN = 0.8` times the hours left after the 36 remaining
  witness trees, over the measured time per tree, two trees per NON-IDENTICAL pair; the identical share is not read off the pilot (its 32 pairs are the
  biggest census groups and the first sampled ones): each candidate counts the expected non-identical pairs of the survey plan itself (exact, per
  stratum: `sum m_g (1 - p_g) + n_S (1 - mean p_g)`, `p_g` = probability that two members drawn without replacement share a raw history); no
  candidate: `sizes.toml` says `stop` and the verdict is `indeterminate`.
- **Evaluator validity per street.** Every tree stopped by the accuracy (last logged exploitability at most `ACCURACY_PCT`) has
  `|recomputed - logged| <= EXPLOITABILITY_GAP_MAX_PCT` and a recomputed value `<= EXPLOITABILITY_VALUE_MAX_PCT`; a street with no such tree is not
  validated; the scope is `turn+river` when both streets are validated, `river-only` / `turn-only` when one is, no scope otherwise (STOP).
  The unconverged share counts the trees whose logged exploitability exceeds `NON_CONVERGED_PCT` (or is missing).
- **Commands** (all resumable: a rerun skips the results already written; `DONE` markers `pilot.DONE`, `main.DONE` in the work directory):
  `python -m pokerlm.betenc d5 pilot|main --solver <console solver> --ckpt <checkpoint> --threads N --nice 10` with `POKERLM_BETENC_WORK` and
  `POKERLM_CORPUS_DIR` set; at most 10 threads, at most 4 (refused above) while a distillation runs; the RAM is checked before every tree.
- **Order of `d5 main`.** The 18 remaining witnesses (6 per dose) FIRST, then the main read, then the descriptive extreme run, then the documents: if the
  cap falls, it is main pairs that are missing, never witnesses (`main.DONE` holds `done` or `cap`; the extreme run is skipped on `cap`).
- **Extreme run.** The 12 groups of `extreme_plan` (role `extreme`) are played LAST, only if `used hours + 2 x pairs left x measured seconds per tree
  <= HOURS_CAP` (seconds per tree of the main pairs, else of the pilot pairs); otherwise it is skipped and the status says why (`extreme.json`,
  `hours.json`). It never enters the verdict and its hours are not those of the verdict.
- **Reserved roots.** Before any tree of the population the run STOPS (exit 4) unless `data/bench-hu-v1/roots-manifest.json` carries
  `classes_sha256 = 4929af7808859834053f626d0702dc9230a03f161abae8b911a7d4c5d5102ba1` AND the classes it holds hash to it.
- **A truncated main read is never decided.** When `sizes.toml` carries a plan, `d5 decide` reads `main.DONE`: it must say `done` AND every planned pair of the
  main read (the sizes' main plan, the pilot couples excluded) must have a result; otherwise `K_floor` and `K_cross` are `null` (cause `missing-input`,
  named in `decision.nonfinite`), never a verdict on the groups that happen to have a result (a STOP of exit 4 or a crash leaves a partial
  `results.jsonl`). `main.DONE` = `cap` stays the cause `hours-cap`. A pilot with no usable null witness (`nu_pilot` null) is `missing-input`, not
  `pilot-noise`; a pilot with no measured time per tree has a capacity of 0 pairs (`sizes.toml` says `stop`, cause `mde`), never an exception.
- **A run that ends before its main read is a verdict.** `d5 decide` on a pilot that stopped (`pilot-noise`), on `sizes.toml` saying `stop` (cause `mde`)
  or on no usable main pair writes `decision.json` through `decide_d5`: `K_floor` and `K_cross` are `null` (cause `missing-input`), `stop` names the
  reason, never an exception.
