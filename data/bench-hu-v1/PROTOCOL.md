# Heads-up decision benchmark (v1) of PokerLM: protocol

Written on 2026-12-09, before any measurement. This document and `protocol.toml` are the written protocol for
everything that depends on no development data (BC1-BC6 and BC9-BC12). The diagnostics of BC7, the decision table of
BC8 and the two doses of the fold-more witness were added by a later commit (BC7, BC8 and the witness below), before the
tag `bench-hu-protocol`.
`python -m pokerlm.benchhu verify --protocol` compares `protocol.toml` with the constants of the code.

## BC1. Question and roles

Three distinct questions, three families of metrics, never aggregated:

1. imitation fidelity: the gap between the policy of a model and the target of the solver (no value loss in BB: the
   targets carry no EV, which is left to a later version);
2. costly decisions: a lot of diagnostic situations;
3. duel loss: the paired gain in BB/100.

The benchmark is secondary and exploratory with respect to the verdict of the distillation campaign: its verdict, its
vetoes, its Holm step and its escalation rule are unchanged.

## BC2. Seed ranges

| Role / lot | Seeds (inclusive) | Use |
|---|---|---|
| pilot | 70000-70999 | sizing, witnesses, controls of the harness |
| follow-up | 71000-79999 | reads at every checkpoint; N per cell set by the pilot (at most 9000), increasing prefix `71000 + i` |
| reserved test | 160000-169999 | one read per final candidate (N at most 10000) |
| spare | 170000-179999 | takes over when the reserved test is declassified |
| follow-up extension | 200000-329999 | primary cells of the final candidates only |
| test extension | 400000-529999 | primary cells of the final candidates only |

None overlaps another or a range already spent (1-3249, 20000-21999, 40000-41999, 50000-51999, 60000-61999,
100000-119999, 130000-149999, 20270101-20270105). New constants: `BENCH_BOOT = 20270106`, `BENCH_HASH = 20270107`,
`BENCH_DRAW = 20270108`.

`--role {pilot,follow,test}` refuses a seed outside its range. `test` refuses without the seal (the local tag
`bench-hu-v1`, an ancestor of `HEAD`) and refuses a second read of the same candidate. Attribution: the follow-up is the
reads at each checkpoint (cells against the opponents and duels between versions, the same prefix `71000 + i` for all
cells); the pilot is sizing, witnesses and controls of the harness; the test is one read per final candidate (all cells,
including the final duel against the reference and the reserved profile). Control (a) is replayed on `70000-70019`
before every run outside the test.

## BC3. Statistic

For a candidate `c`, the reference `r` (same checkpoint, temperature 0.8), an opponent `a` and a seed `s`:
`d(s) = pair_c(s) - pair_r(s)` with `pair = duplicate_pair_net_bb` (direct + mirror). The gain is `50 * mean(d)` BB/100.
The interval, p, SE and MDE are `pokerlm.league.report.compute_stat(d, alpha=...)`, called as is; seeds without both
orientations are excluded and counted.

Primary family, written before any measurement: the paired difference of the candidate against `tight-aggressive` and
`maniac` (two comparisons), Holm-2 by `holm_adjust`, `alpha = 0.05` (the MDE is computed at `alpha = 0.025`, the first
Holm step). Everything else is descriptive (bluff-lo, bluff-hi, the reserved profile, the duels between versions, the
strata of `D`, the lot `G`, `S`) and carries no p-value read as a test. Fidelity: `delta_root = KL_ref - KL_cand` per
root, cluster bootstrap through `weightedit.metrics.cluster_ratio_samples`, seed `BENCH_BOOT`.

## BC4. Sizing on the pilot

`delta_util = 20` BB/100. `n_required = ceil(((z(1 - alpha/2) + z(0.80)) * 50 * sd_d / delta_util)^2)` with
`alpha = 0.025`, about `59.4 * sd_d^2`. `sd_d` is the standard deviation of the pair differences `d(s)`, per cell, and
the maximum over the proxy candidates (null, T = 0.7, T = 0.9, fold-more at both doses): a proxy close to the reference
has a high pair correlation and underestimates `sd_d`. `n = min(cap, n_required)`, floor 500, cap 9000 at the follow-up
and 10000 at the test. Above the cap the cell is declared under-powered with the MDE reached,
`(z(1 - alpha/2) + z(0.80)) * 50 * sd_d / sqrt(n)`, never raised silently. The MDE expected against `maniac` is
announced: the follow-up sees large effects, not small ones.

The cap is lifted for the primary cells (`tight-aggressive`, `maniac`) of the final candidates only: `n = n_required`
(seeds `200000 + i` at the follow-up, `400000 + i` at the test, at most 130000 each), within the hour ceiling of BC11;
above `130000` or the ceiling, `n` is the maximum that holds and the cell is declared under-powered with the MDE reached.
Roots: the same rule on the ratio `KL_cand / KL_ref` per class (bootstrap by class), `alpha = 0.025` (two-sided, as for
the cells; `roots_alpha` in `protocol.toml`), power 0.80, target relative MDE at most 0.15, ceiling 60 classes. `sizes.toml` records `n` per primary cell.

## BC5. Lots

`R` (representative): the decisions of the hero reached by the reference on follow-up and test seeds against the
opponents; the unit is the deal (both orientations in the same cluster). `D` (diagnostic, built by enumeration):
preflop contrasts facing a raise above 30 BB in total, postflop contrasts, sensitivity to the suits; the unit is the root
(history x hand class). The strata are `premium` = {AA, KK, QQ, AKs, AKo} (34 combos), `weak` (classes below the median
of the equity against a random hand), `middle` (the rest); the three partition the 1326 combos. Reading rule of `D`:
hard non-inferiority on `premium` alone (`delta_continue = P_cand(continue) - P_ref(continue)` per root, bootstrap
interval per root, flag `premium_regression` when the lower 95 percent bound is below -0.05); `middle` and `weak` are
descriptive only. `S` (solver): V (201 trees, follow-up) and the reserved roots (test); the unit is the board class, the
three lines of a tree share a cluster. `G` (regression, never aggregated nor selecting): `bench_easy`, the `weightedit`
probes, the league seeds 20000-21999. Aggregating two lots raises.

## BC6. Opponents

Outside `PROFILES`, instances of `pokerlm.exploit.bots.ExploitBotAgent(name, params, index)` built in `benchhu/bots.py`.
The base is `tight-aggressive`: `open 0.30, continue 0.15, reraise 0.08, sb_raise 0.30, value 0.62, value_raise 0.62,
call_margin 0.00, bet_pot_fraction 0.66, raise_multiple 3.0, mc_samples 1000`.

- `bluff-lo`: the base with `bluff 0.00`, stream index 6.
- `bluff-hi`: the base with `bluff 0.30`, stream index 7 (only the bluff frequency changes).
- reserved profile `overbet-polar` (another family: very large sizings, polarised value and bluffs), index 8, played
  once, at the test: `open 0.50, continue 0.28, reraise 0.12, sb_raise 0.50, value 0.58, value_raise 0.72,
  call_margin -0.03, bluff 0.18, bet_pot_fraction 1.50, raise_multiple 4.0, mc_samples 1000`.

The parameters are in `protocol.toml`; their fingerprint is `bots_params_sha256`.

## BC7. D1, collisions of bet sizes (completed before the tag `bench-hu-protocol`)

A collision group is a set of at least two decisions whose raw histories differ and whose tokenised context WITHOUT the
cards is identical (same seat to act, same bucketed action sequence per street). The hole cards of the members are free to
differ: a condition "same cards" would measure the rarity of a hand, not the loss of information. Attributes per group,
measured on the raw histories: `d_cote` (spread of the odds `to_call / (pot after the raise + to_call)`), `d_tapis`
(spread of the stack left behind the aggressor, BB) and `d_masque` (the members whose legal mask differs: a raise to the
whole stack leaves no raise to the opponent). Worst case written in advance: `r_200x`, the bucket [150.1, 300[ (a raise to
160 leaves 40 BB, a raise to 200 leaves 0; `a` only from 300). A decision is touched (`coll_info`) when its group shows
`d_cote >= 0.02`, or `d_tapis >= 20` BB, or a non-empty `d_masque`. The base is the same flags recomputed with a table
refined x2 (a geometric mean inserted between two consecutive tokens of `BB_BUCKETS`, a table local to
`pokerlm/benchhu/collide.py`) on the same decisions; `excess = share(current table) - share(refined table)`.

Strata, never mixed: S1 = ACPC preflop facing a raise above 30 BB in total (`val.jsonl`, raw amounts before
`closest_bucket`); S2 = ACPC turn or river facing a bet `b_*`, pot before the bet from 20 to 80 BB; S3 = the decisions of
the reference in engine duels (measured in the phase of the pilot); S4 = the worst case `r_200x` within S1 and S3.
Denominators: `val.jsonl` holds two perspectives per hand and fwd / rev copies of the same deal, so decisions are
deduplicated on (match, deal, decision index) and the duplication factor (lines / unique decisions) is reported; when the
fwd and the rev copies of a deal hold different raw histories at the same index (the two bots swap seats) both stay as
decisions and the count is reported. The cluster of every bootstrap is the deal (seed `BENCH_BOOT`). Per stratum the
report gives decisions, groups, share, share on the refined base, excess with its interval, the mask differences, three
examples side by side and the coverage (share of the decisions of S2 whose context without cards is one of the contexts of
the solver set V). The strategic cost of a collision stays unknown in v1 and is said so: V holds one pot per context and no
collision node, so it cannot give the policy gap between two members (D5, paired solved trees, is outside v1). `d` is a
decision about the loss of information, never about a loss of value.

D2: the loss of the next token split between the hero, the adversary and the rest (hole cards, board cards, street tags,
results), per street, on the 2 000 hands of `data/weight-edit/splits/val-hands.txt` (development); who acts is decided by
the state of the game, never by the token. D3 (replacing a decision by the solver's) is specified and NOT executed in v1; it
locks the branch "bigger model". D4: fold / call / raise rates per bot on comparable situations, the identity of the bot
read in the source logs, with the counts per bot.

## BC8. The decision table of stage 0 (thresholds written before the tag `bench-hu-protocol`)

`decision-table.toml` holds the a priori thresholds (written before any diagnostic was computed) and the thresholds
retained after the ex-ante liveness rule; `liveness.json` holds the values of the development strata (S1, S2, the coverage
by category of S2, the p90 rounding excess per line of V, the hero share of the loss by street) and the status of each
branch. `pokerlm.benchhu.decide` is the pure function: `d` (excess `>= tau_d` and lower bound of the interval `> 0` on at
least one of S1, S2, S3), `c` (coverage `< tau_c`, or p90 rounding excess over a log-uniform grid `>= tau_r`; the criterion
"p90 > 0.10" is retired: it fires by construction), `obj` (hero share of the loss `< tau_obj` on one street), `proceed`
otherwise; a missing input is `indeterminate`, never a default; priority `d > c > obj`. A branch is alive when one
development stratum triggers it and another does not; otherwise the threshold moves to the round value (1, 2 or 5 times a
power of ten) nearest to it in `(min, max]` of the strata, unless that value is below the noise floor 0.01, in which case
the branch is declared saturated or mute on the development data (said at the head of the stage-0 decision). Stage 1
(after the follow-up reads of the second campaign) keeps the bigger model locked until D3 is executed and D1, D2, D4 are
done. The values retained are in `protocol.toml` `[thresholds]`.

The reference grid of `c` is a log-uniform grid of 16 sizes from 2 to 200 BB on which the rounding error `|a - v| / a`
(the metric of the targets of V) is evaluated over 200 001 log-uniform amounts, deterministic, no draw. The amounts of V
are not stored (only their rounding errors), which is why the grid is evaluated on a sweep and not on the sizes of V.

Lot `D` (preflop part, used to fix the doses): the big blind facing a small-blind raise to `R` BB, for every combo of the
1 326; follow-up histories `R` in {40, 60, 120}, test histories `R` in {31, 80, 200} (all above 30 BB, different tokens).

## BC9. Audit of the sources

Samples only. Per source: license of the precise version, provenance, duplicate, unit of separation, visibility of the
private cards on hands ended by a fold (F1), decision in {`integrate`, `reserve-for-test`, `duplicate`, `to-clarify`}.
Cap: at most 5 MB of sample per source and 100 MB of transfer in total, never a full archive. A source reserved for the
test never serves tuning first. Integration (retraining) is outside v1. The schema is checked by
`pokerlm.benchhu.inventory.validate_sources_audit`: a value outside the closed vocabulary falls back to `to-clarify`
with a WARN; no external content enters the repository.

## BC10. Duels between versions of the model

Standard follow-up measure. The instrument is `pokerlm/weightedit/duel.py` (`duel_agents`, duplicate pairs); `benchhu/duels.py`
calls it and applies `compute_stat` to its `pair_scores`: the gain of version n+1 against version n in BB/100, paired by
deal. The registry of the versions compared is `bench-reads.jsonl` (lines of kind `duel`: SHA-256 of both checkpoints,
temperatures, draw offsets, seeds and N, role, date), listed by `python -m pokerlm.benchhu versions`.

`play_deal` calls `reset_for_deal(seed)` on every seat with the deal seed, and `PokerLMAgent` seeds its draw with that
seed. Two controls of version n against itself are mandatory. (a) The same draw seed on both seats: both orientations
replay the same game, so the pair is exactly `0.0` for any temperature (the draw stream is identical seat by seat;
bit-identical weights, one compute thread); a control of the harness, not a statistic: the action logs of the two
orientations must be identical and every pair `== 0.0`; if the engine's `net_bb` are not antisymmetric to the bit, that is
reported and the tolerance `1e-9` applies, never an interval. (b) Different draw seeds: `DrawOffsetAgent` (a subclass of
`PokerLMAgent`, `seed ^ offset`, `offset = 0` identical to `PokerLMAgent`), judged by the aggregated acceptance rule of
BC12; its standard error is the noise floor that sizes the follow-up duels. Ranges: (a) 70000-70019; (b) 70000-70999;
follow-up duels `71000 + i`, `i < N_duel <= 9000`; test: one read of the final candidate against the reference on
`160000 + i`, in the same sealed read as the cells.

## BC11. Hour ceiling of the benchmark

Separate from the 36 hours of the distillation campaign. Declared in `sizes.toml` after the pilot:
`H = measured pilot + reference on the follow-up + follow-up reads (about 9 candidates announced) + extended primary reads +
reserved roots (`hours.wall_hours.reserved_roots` of `sizes.toml`: classes x 3 trees x 50.3 s) + diagnostics + 25 percent margin`, rounded up to the hour. An overflow stops the benchmark
(partial states labelled `exploratory`, reported as they are) and never conditions the verdict of the distillation
campaign. Reduction before stopping: the cells declared under-powered first, floor 2000 pairs, never the protocol.

## BC12. Witnesses

- Null: the reference with another draw stream (`DrawOffsetAgent`). Acceptance is aggregated, not "the interval contains
  0" per cell (about 5 percent spurious failure per cell): over the `k` cells of the null witness (against each opponent,
  plus duel (b)), accept if for every cell `|gain_i| <= z(1 - 0.01 / (2k)) * SE_i` (a family at the 1 percent level,
  Bonferroni, `SE` from `compute_stat`) and the pooled mean is compatible with 0 at the 1 percent level.
  *This is the tagged rule, superseded by Amendment 1 for reads after 2026-12-10* (`duels.accept_null`, unchanged in the
  code; its verdict on the pilot, refused, is kept and reported).
  **Amendment 1 (2026-12-10, `AMENDMENT-1.md`).** The `k` cells play the same seeds and are not independent samples; the
  pooled mean is the z of the per-seed mean of the cells, by `compute_stat`, on the seeds present in every cell (a seed
  missing from a cell is excluded and counted). The condition per cell and the thresholds (`z(1 - 0.01 / (2k))` per cell,
  `z(1 - 0.01 / 2) = 2.576` pooled) are unchanged (`duels.accept_null_paired`).
- T = 0.7 and T = 0.9: the noise floor of the differences.
- Fold-more: the reference plus a logit bias on `f` facing a preflop raise above 30 BB in total, two doses
  `delta1 < delta2` fixed before the tag by a written rule (bisection on the lot `D`, tolerance 0.05, never on the pilot,
  the follow-up or the test): `delta1` brings the mean `P(fold)` of the `middle` stratum of the reference (0.44 on the
  follow-up histories of `D`) to about 0.50, `delta2` to about 0.85 (the example targets of the contract were written on the
  `weak` stratum, whose reference value is 0.93, above both targets: the bisection cannot reach them there). Expected: `D` raises `premium_regression` at `delta2`; the gain against `maniac` and
  `tight-aggressive` is reported as measured (up, down or undecided: it is a result).
