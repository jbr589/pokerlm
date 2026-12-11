# D5 results: the strategic cost of a bet-amount collision (turn and river facing a first bet)

Pre-registration: tag `betenc-d5-prereg` (`97d1599e8467860d90a40214c8f17ea04d82dae4`), `PRE-REGISTERED.md` and `preregistration.toml`
(unchanged since the tag: `git diff betenc-d5-prereg -- data/bet-encoding/d5/PRE-REGISTERED.md data/bet-encoding/d5/preregistration.toml`
is empty). No threshold, rule or constant was changed after the tag, and none after the main read.

## Verdict

**`indeterminate`**, cause: **`strong-mute`**, scope `turn+river`.

Scope declared by the smoke before the tag: turn+river (the solver accepted the five-card river root; all five smoke checks pass on both streets).

The pre-written verdict sentence, verbatim from `preregistration.toml [verdict_sentences].indeterminate`:

> INDETERMINATE. The measurement does not decide, for the causes listed. This is NOT a finding that the colliding amounts do not matter and NOT a finding that they do:
> the interval of K_floor straddles TAU, or a precondition (instrument validity, noise, convergence, budget) was not met.

Here the precondition that was not met is the strong witness. The interval of `K_floor` does not straddle `TAU` (see "What the cause says" below);
the verdict rule sends the run to `indeterminate` because the instrument is declared "mute" on its strong dose, not because the interval is ambiguous.

Command: `python -m pokerlm.betenc d5 decide --threads 4 --meta <meta.json>`, where `meta.json` carries the fields `prereg_sha256`, `tag_sha`,
`code_sha`, `solver_sha256`, `ckpt_sha256` that `decision.json` echoes back (`prereg_sha256` = SHA-256 of `preregistration.toml`;
`code_sha` = `91d88e267cdac6b8cc942fc909a65b0259d4fc92`, the commit of the instrument that produced the results; the reporting code added after it does not enter `decide`, and `d5 decide` replayed at the head of
the branch, with the same `meta.json`, gives a `decision.json` identical to the byte). Run twice more under different
hash seeds: byte-identical `decision.json` (SHA-256 `3a66dc7e13c43d0c038694bb7f942f05ead02748d1a6ba77a0820ded147349fb`).
The work directory is `$POKERLM_BETENC_WORK` (not in the repository); its `results.jsonl` has SHA-256
`3bfce213422770ef70231967ba9c3f18721b2c669aa4082c237bea0366e5a6ba`.

## Scope (what this measures, and what it does not)

- **Measured**: turn and river, facing a first bet (stratum S2), pots 20-80 BB, on the learned corpus (`val.jsonl`), with ranges derived from the
  tokens of the reference model.
- **Not measured**: preflop (S1, S4, including the worst case `r_200x`), flop, decisions facing a raise, pots outside 20-80 BB, decisions with no
  adverse bet whose earlier tokens collide.
- `K` is a **floor on the range side**: A and B share the same ranges by construction (they are derived from the tokens), so A and B differ only
  by the raw bet. Any cost carried by the ranges themselves is outside this measure.
- Nothing in this document opens or closes preflop work: that is a decision of the owner at the close of D5.

## What the cause says, and what it does not say

- `strong-mute`: the strong witness (the same root solved at bets of 33 % and 100 % of the pot, token-index gap >= 2) must show a median cost whose
  95 % lower bound is at least `W_FORT` = 0.605 BB per reached decision (pre-registered, fixed, independent of `TAU`).
  Observed (12 roots): median 0.0846 BB, 95 % CI [0.0464, 0.1105] BB, maximum 0.1771 BB; none of the 12 reaches 0.605 BB.
  The six pilot strong witnesses (0.012 to 0.112 BB) had already shown it before the main read.
- It says: on this metric (`C_floor`, a one-node floor on the range side), even a gross collision (33 % against 100 % of the pot) is worth about
  seven times less than the pre-registered level at which the instrument is considered able to see a real cost. By the written rule the instrument
  cannot certify an absence of cost, so the rule returns `indeterminate` and never `no-go`.
- It does **not** say that collisions are harmless, and it does not say that they are costly. `W_FORT` was fixed before any tree of the
  population and was not recalibrated after reading (RC10). Whether a different witness design or level deserves a new pre-registered measurement
  is a decision for the owner, not something this reading can settle.
- What the figures below show, descriptively and outside the verdict rule: the 95 % interval of `K_floor` lies entirely below `TAU` = 5.0
  BB/100 per player, by a factor above 600 on its upper bound. This is **not** a `no-go`: a `no-go` additionally requires conforming witnesses
  (rule `decide_d5`, DC8), which are not given. `K_floor` is not corrected for the bias `nu` of the maximum; the point estimate is of the same order
  as that bias (see the table).

## Figures

Units: `K` in BB/100 per player; `C` and witness costs in BB per reached decision; `TAU` = 5.0 BB/100; `f_joueur` = 1.65229 touched decisions
per 100 deals per player. Source key: **D** = `decision.json`, **R** = `report.json`, **P** = `pilot/pilot-report.json`, **S** = `sizes.toml`,
**H** = `hours.json`, **N** = `nodes-manifest.json`, **A** = `pairs.json`, **POP** = `population.json`.

| Figure | Value | Source and command |
|---|---|---|
| `K_floor`, turn + river, 95 % CI | 0.00572 [0.00324, 0.00823] | D `K_floor`; `d5 decide` |
| `K_floor`, turn, 95 % CI | 0.00234 [0.00131, 0.00350] | R `K.K_floor.turn`; `d5 report --detail` |
| `K_floor`, river, 95 % CI | 0.00338 [0.00123, 0.00575] | R `K.K_floor.river`; `d5 report --detail` |
| `K_cross` (reported, never in the verdict), turn + river | 0.14903 [0.07808, 0.23906] | D `K_cross`; `d5 decide` |
| `K_cross`, turn / river | 0.02277 [0.01447, 0.03300] / 0.12625 [0.05621, 0.21522] | R `K.K_cross.*`; `d5 report --detail` |
| `C_floor` per decision, turn / river (BB) | 0.00242 / 0.00492 | R `K.K_floor.*.C_r_bb_per_decision` |
| `nu` (mean of the 12 null witnesses), 95 % CI (BB) | 0.002562 [0.001063, 0.004376] | D `nu`, `witnesses.nu_ci` |
| `nu x f_joueur` (BB/100), upper CI bound, against `TAU / 4` = 1.25 | 0.00723 (point 0.00423) | R `witnesses.nu_times_f_joueur_ci_high` |
| Witness medians, null < intermediate < strong (BB) | 0.001886 < 0.015087 < 0.084650 (strictly monotone) | D `witnesses.medians`, `witnesses.monotone` |
| Strong witness median, 95 % CI, against `W_FORT` = 0.605 | [0.04637, 0.11053] | R `witnesses.strong_median_ci` |
| Witnesses per dose | 12 null, 12 intermediate, 12 strong (6 pilot + 6 main each) | R `witnesses.doses.*.n` |
| `share_removed_by_x2` (table E1, 31 levels), weighted `cost_floor x n_g` over the resolved pairs (**not** the share of `K_floor`, see the note below) | 0.9867 | D `share_removed_by_x2`, `e1_table` |
| Same share under the non-rounded `collide.REFINED_TABLE` (not E1), same `cost_floor x n_g` weighting | 0.9822 | R `x2.REFINED_TABLE` |
| Share removed by x2 weighted by the estimator mass (`cost_floor x mass`, the contribution of a pair to `K_floor`): table E1 / `collide.REFINED_TABLE` | 0.9830 / 0.9498 | R `x2.by_estimator_mass.E1`, `.REFINED_TABLE`; `d5 report --detail` |
| Breakdown weighted `cost_floor x n_g` (**not** the breakdown of `K_floor`): stack difference >= 20 BB / pot-odds difference >= 0.02 / mask | 0.0000 / 0.6809 / 0.0030 | D `breakdown` |
| Breakdown of `K_floor` weighted by the estimator mass: stack difference >= 20 BB / pot-odds difference >= 0.02 / mask | 0.0000 / 0.6424 / 0.0737 | R `x2.by_estimator_mass.breakdown`; `d5 report --detail` |
| Population against D1 | 32 874 decisions, 660 groups, 236 touched, 13 with a different mask, 5 926 touched decisions, 179 327 deals: all equal to `D1-acpc.json` | R `population.realised`; `d5 population` (POP `parity`) |
| Main pairs drawn / identical / discarded / failed / solved | 122 / 74 / 0 / 0 / 48 | R `pairs`; `d5 report --detail` |
| Identical pairs, share by count / by estimator weight / expected by the population | 0.607 / 0.616 / 0.552 | R `pairs.identical_share_*`, POP `identical_pair_share` |
| Groups and pairs by cell (census turn / census river / sampled turn / sampled river) | 22 / 18 / 10 / 10 groups; 55 / 47 / 10 / 10 pairs | R `pairs.cells` |
| Convergence | 218 trees, 0 unconverged; 0 failed; largest recomputed exploitability 0.51 % of the pot (limit 1 %) | D `unconverged_share`, `failed_share`; R `convergence` |
| Recomputed against logged exploitability, main trees (limit 0.25 % of the pot) | largest gap 0.00003 % | R `convergence.main` |
| Raw bet held on the resolved tree (limit 0.02 BB) | largest gap 0.0 BB over the 218 trees | R `convergence.all.max_amount_gap_bb` |
| Evaluator validation (pilot): turn 36 trees, river 26 trees, 0 stopped at `I_MAX` | valid on both streets | `pilot/evaluator-validation.json` |
| Pilot noise `nu_pilot x f_joueur` (BB/100) | 0.00346 (bound 1.25) | P `noise` |
| Planned MDE (BB/100) | 0.00836 (bound `TAU / 2` = 2.5) | S `mde` |
| Hours (cap 6 h), verdict hours / all roles | 0.527 / 0.579 (main 0.273, pilot 0.170, witness 0.073, extreme 0.052, smoke 0.011) | H, D `hours` |
| Seconds per tree, main read, turn / river | 13.7 / 3.1 | R `seconds_per_tree` |
| Policy gap (Jensen-Shannon, nats, 48 solved main pairs), fine: mean / median / max | 0.0131 / 0.0047 / 0.1246 | R `policy_gap_nats.fine` |
| Policy gap, coarse (fold / check-call / bet-raise): mean / median / max | 0.0049 / 0.0005 / 0.1246 | R `policy_gap_nats.coarse` |
| Floor cost per solved pair, mean / median / max (BB) | 0.0110 / 0.0036 / 0.0738 | R `main_pairs_with_cost` |
| Same, as a share of the pot, mean / median / max | 0.0301 % / 0.0111 % / 0.2237 % | R `main_pairs_with_cost.pct_of_pot` |
| Descriptive extreme run (12 groups, 6 per street; never in the verdict) | played; mean 0.0303 BB, maximum 0.1211 BB (group 363, turn, pot 60 BB, 0.20 % of the pot; its `C_cross` is 2.47 BB) | D `extreme`, R `extreme` |

Property checks: `K_cross` >= 2 `K_floor` holds (0.149 against 0.0114). The policy gap is descriptive only (a large gap at a null value cost is
a set of indifferent hands, never a criterion); it is far from the reference KL on the validation split (1.2965 [1.2186, 1.3833]).

**Labelling defect found at the review (descriptive, no effect on the verdict).** `decision.json` carries `breakdown` and `share_removed_by_x2`,
which `build_decision` weights by `cost_floor x n_g` over the resolved pairs. That is **not** the share of `K_floor`: the estimator weights a pair
of a census group by `n_g / m` (`m` entries in the group) and a pair of a sampled group by `n_g N_S / n_S`
(`run.masses`), so a group with several pairs is counted several times at full `n_g` by the `decision.json` figures. The `decision.json` figures are
kept exactly as written (the verdict before the correction stands, RC10; `decision.json` is unchanged, no tree was resolved again); the shares
weighted by the estimator mass are printed beside them, by `python -m pokerlm.betenc d5 report --detail` into `report.json` (`x2.by_estimator_mass`):

| Weighting | Table E1 | Table `collide.REFINED_TABLE` | Stack >= 20 BB | Pot odds >= 0.02 | Mask |
|---|---|---|---|---|---|
| `cost_floor x n_g` (`decision.json`, not the share of `K_floor`) | 0.9867 | 0.9822 | 0.0000 | 0.6809 | 0.0030 |
| `cost_floor x mass` (the share of `K_floor`) | 0.9830 | 0.9498 | 0.0000 | 0.6424 | 0.0737 |

The conclusion of the descriptive reading does not change (the table E1 separates almost all the cost-carrying pairs; the stack difference carries
none; the mask share moves from 0.003 to 0.074, still far below the pot-odds share).

Commands (all run in the worktree of the branch, with `POKERLM_BETENC_WORK`, `POKERLM_CORPUS_DIR` set and the interpreter of the project):

```
python -m pokerlm.betenc d5 population                      # population.json (parity with D1-acpc.json)
python -m pokerlm.betenc d5 decide --threads 4 --meta meta.json      # decision.json (byte-identical on repetition)
python -m pokerlm.betenc d5 report --detail --check --threads 4      # report.json; regenerates pairs.json, nodes-manifest.json, hours.json and refuses any drift
```

`report.json` is byte-reproducible (three runs under three hash seeds). Its figures are computed from `results.jsonl` and the compact records of
the work directory (outside git, 218 records, SHA-256 per record in `nodes-manifest.json`, each one re-checked against the files); `pairs.json`
(raw histories in BB, no cards), `nodes-manifest.json` and `hours.json` are regenerated from that directory and compared by `--check`.

## Course of the run

- Pilot (session 4.A): 32 pairs and 18 witnesses; evaluator validated on both streets; `sizes.toml` committed (`91d88e2`) **before** the main read.
- After the pilot, the six strong witnesses showed `W_FORT` out of reach (0.012 to 0.112 BB against 0.605 BB); the main read was suspended (gate B), and the
  owner chose to read it without amendment on 2026-12-11.
- Instrument correction before any reading: `017777a` (ranges loaded on the real path), no rule changed.
- Main read launched on 2026-12-11 at 02:08, interrupted at 02:29 by a system update restart, resumed from 07:21 to 07:28 (`results.jsonl` is resumable,
  one tree at a time). The tree `487|main|0|A` had been solved before the interruption and was solved again on resume: its two ledger entries
  (0.0045 h each) are both counted in the hours, `results.jsonl` holds a single result for the pair, and its record in `nodes-manifest.json`
  matches the file on disk. No other tree was affected.
- The 12 descriptive extreme pairs were played last, as the written rule allows (projected hours 0.59 h, far below the cap); they are excluded
  from the verdict hours.
- After the main read, only reporting code was added (`pokerlm/betenc/d5/report.py`, the `--detail` option of `d5 report`) and the Jensen-Shannon
  sum was made independent of the string hash seed (`sorted` in `metrics.jsd`, which only the descriptive policy gap uses). `decision.json` was
  regenerated before and after: byte-identical. No instrument defect was found after the main read, so there is a single verdict, not two.

## Limits

- **Target**: the cost is that of the equilibrium of the solved subgame at the decision node, not of global game-theoretic optimal play; the
  later streets of a turn tree use the bet sizes of the first tranche (`donk` included).
- **Bias of the maximum**: `C_floor` is a maximum of noisy quantities, hence biased upward under noise; `nu` bounds that bias (the null witness)
  but `K` is not corrected for it. Here the point estimate of `K_floor` (0.0057) is only 1.35 times `nu x f_joueur` (0.0042): most of the measured
  floor is compatible with the instrument's own noise.
- **Corpus is not the engine**: the population is the set of decisions of the learned corpus; the cost for the games the engine itself plays can
  differ (stratum S3 shows no collision, excess 0.0).
- **Solver resolution**: the solver stops at 0.5 % of the pot of exploitability, i.e. 0.165 to 0.661 BB/100 per player of tolerance on a single
  tree for pots of 20 to 80 BB (`population.json`, `resolution_bb_per_100`). It is a per-tree tolerance bound, not a measured error; the measured
  noise is `nu`. The measured costs are far below that tolerance, which is why the witnesses, not the tolerance, carry the precision argument,
  and why the strong witness being mute matters.
- **Sampling**: the estimator is stratified (40 census groups, 20 sampled groups; 48 solved pairs out of 122 drawn, the others being identical
  raw histories that cost 0 by construction). The per-street intervals in `report.json` are single-street bootstraps, not a decomposition of the
  joint interval.
- **Chance convention**: `Q` and the validation use the solver's game (chance divisor 46 on a turn); `Q_game` (44) is kept descriptively in the
  compact records.
- **One tree stopped at `I_MAX`**: the null witness `656|witness|null` (turn) is the only one of the 218 trees that did not stop by the accuracy
  (`accuracy` false; `report.json` `convergence.witness.stopped_by_accuracy` = 35 of 36 witness trees). Its recomputed exploitability is
  0.5102 % of the pot against 0.5125 % logged, below the 1 % convergence limit: it is counted as converged (`unconverged` false), and it is the
  tree of the largest recomputed exploitability (0.51 %). The 96 main trees all stopped by the accuracy.
- **`pairs.json` and the pilot**: `pairs.json` lists the 122 main pairs and the 12 extreme pairs, not the 32 pilot pairs, by design (`run_outputs` of
  `preregistration.toml`: "the pairs of the pilot are not listed, every tree (pilot, witnesses, main, extreme) is in `nodes-manifest.json`"). The
  trees of the pilot pairs that were solved are in `nodes-manifest.json` (26 trees of role `pilot`); nothing was added to `pairs.json`.
- **No raw solver output** is in git: only numeric summaries per pair and fingerprints.
