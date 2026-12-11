# Amendment 3: flop separation, cheap controls, paired transfer, breakdown of the reference losses

Date: 2026-12-09.

This file is written under the amendment procedure of `PRE-REGISTERED` (date, reason, state of the reads of T,
effect). `PRE-REGISTERED` (the document) and `preregistration.toml` are not modified; they stay as tagged
`distill-prereg`, as amended by `AMENDMENT-1` and `AMENDMENT-2`.

## State of the reads of T at this date

**None.** T has not been generated and `frozen.toml` does not exist. The targets of V (201 trees) are generated;
the generation of the training tier of 1,000 trees of Tr is in progress. **No target has been read**: no KL, no
training, no calibration. The only figures known are the resource figures of `bench.json` and the counts below,
which are computed from the split functions alone (board classes, no target).

## Reason

An external review of the approach, by a model of another family on the public data only, made four requests
before any larger tier: (1) separate the validation trees from the training trees by root and by board family,
suit permutations included, and record the measured overlap; (2) a cheaper control under the same compute ceiling,
the fine-tuning of one matrix on the same targets; (3) a transfer test in BB/100 paired by seed with the reference,
against `tight-aggressive` and `maniac`, reported as the interval of the **paired difference**, not as two level
intervals; a better imitation without transfer does not justify more trees; (4) before interpreting, a breakdown
of the BB lost by the reference by street, raise size and spot frequency, to know what the distillation has to fix.
The maintainer decided the four points on 2026-12-09 (the recommended option for each).

Measured on 2026-12-09 from the split functions (a throwaway count, reproduced by `stats`, see Effect 1): **no**
four-card board class is shared between T, V and the 1,000 trees of Tr (the root separation of the
pre-registration holds); but about 8 % of the classes of the tier share the dealt **flop** of a tree of T and about
5 % the dealt flop of a tree of V (the written limit "flops are shared"), and 4 classes of V share the flop of
a tree of T.

## Change

### 1. Flop separation of Tr (applied)

* **Flop of a class** = the three cards of its instance other than the turn card (section Splits), canonised as an
  unordered three-card set up to the 24 suit permutations (the same canonisation as `class4`, on three cards).
* **Filter:** a tree of Tr is **excluded** when the flop of its class equals the flop of a class of T or of V.
  Excluded trees are counted, never generated for training, and never used for anything else.
* **Tiers** become the first N trees **of the filtered Tr**, by the same ascending rank; they stay nested. Trees of
  the tier of 1,000 already generated and now excluded are left out of the manifest (their files are deleted
  from `WORK`, never committed); the replacements are the next ranks of the filtered Tr, generated with `--resume`.
  Their hours count in the 36-hour ceiling (projection about 1.2 h at the bench p90).
* **V is not filtered** against T: it is generated and serves calibration and selection, never the claim; its
  classes that share a flop with T are counted and reported (a written limit).
* **Overlap record**, written by `stats` to `stats.json`, block `overlap`: classes shared between each pair of T,
  V and the tier (**STOP if any is positive**); flops shared between the tier and T or V after the filter
  (**STOP if any is positive**); flops shared between V and T (reported); classes of each set that share any
  three-card sub-board with another set (reported, not filtered: about 69 % of Tr, a separation by every sub-board
  does not fit in the ceiling); the river items discarded by the anti-leak rule (already counted).
* The claim becomes: "turn and river boards never seen, and **flops of the evaluation trees never seen in
  training**"; sub-boards of three cards other than the dealt flop are shared (a written limit).

### 2. Two cheap controls (exploratory)

Both train `blocks.<l>.mlp.fc2.weight` only, with the layer `l`, the learning rate and `beta` of `frozen.toml`, the
same schedule and **the same number of steps** as the student at the tier, on **3 seeds** (0, 1, 2):

* **D0** (as pre-registered: `beta = 0`, `gamma = 0`): plain fine-tuning of one matrix on the same solver items,
  without replay or anchor. It is promoted from one seed to three.
* **NS** (no solver): `L = gamma x replay NLL + beta x anchor KL`, the item term removed; the same replay and anchor
  data as the student. It tells whether a gain comes from the solver targets or from training `fc2` at all.

**Compute ceiling:** the declared ceiling is the training FLOPs of the student at the tier (forward and backward
token counts of items, replay and anchor, counted by the training loop). With the same steps, each control uses
**at most** that ceiling; its count is reported next to the student's.

Reads: after `decision.json` is committed, labelled `exploratory` in `t-reads.jsonl`, one read of T per control
and seed. Reported: `R` of each control (mean over its 3 seeds), and the difference `R_student - R_control` with
its interval under the one-level cluster bootstrap of the pre-registration (same `pick` for the student and the
controls, `BOOT_SEED`); league and duel of each control as in point 3. **They are never part of the verdict.**
The exploratory arms D0' and D-all stay as pre-registered (point estimate, seed 0).

### 3. Paired transfer and the escalation rule

* **Reported statistic** (league): for each adversary and each deal seed `d` in 20000-21999, the pair score
  `50 x (direct + mirror)` of the arm minus the pair score of the reference journal of `data/rule-bots` on the same
  seed; the arm score of a deal is the mean over the 3 training seeds. Mean over the 2,000 deals, 95 % percentile
  interval by bootstrap over deals (2,000 resamples, `numpy.random.default_rng(BOOT_SEED + 2)`). `tight-aggressive`
  and `maniac` are reported first; the other three adversaries follow. **Never two level intervals side by side as
  the comparison.** The duel (seeds 40000-41999) is already a paired difference against the reference; its
  interval is reported as such.
* **Escalation rule** (binding on any tier above 1,000 and on any further generation of trees, in this experiment or
  a follow-up): allowed only if the paired interval of the student lies **entirely above 0** against
  `tight-aggressive` or `maniac` **and no** adversary has a paired interval entirely below 0. Otherwise the next
  step is a study of the **bet abstraction** and of the **state coverage** (share of the league decisions that
  fall in the distilled slice, mapping error of the bet sizes), not more trees.
* The verdict (C1 and vetoes) is **unchanged**; the league stays secondary and its power is as declared.

### 4. Breakdown of the reference losses (descriptive, in the feasibility gate of T1)

Computed after the targets of the tier are generated, before any training, by a versioned command (no target,
no T), on a **development range of deals disjoint from the league**: the reference checkpoint is replayed against
each of the five rule bots on the seeds **60000-61999** (2,000 deals, both orientations, temperature 0.8, the
league command with `--seed-base 60000`, journals under `data/distill/loss-dev/`, `--verify-journals` 0 KO). At
drafting no journal under `data/` of the main branch uses a seed in 60000-69999, and the ranges of this experiment
(league 20000-21999, duel 40000-41999) and of the exploitation experiment (50000-51999, from 100000, from 130000)
do not meet it. The league seeds 20000-21999 are **never** used for the breakdown, so the final paired measurement
stays independent of it.

Each journal hand is replayed from its seed, orientation and actions with the engine; per hand: the net BB of the
reference seat, the **last street reached** (preflop, flop, turn, river, showdown), the **largest bet or raise
faced** by the reference (its bucket token, or none), and **in-slice** = the hand reached the turn with a pot at the
start of the turn in `[20, 80]` BB. Written to `data/distill/loss-breakdown.json`: per adversary, per cell (street,
size faced), the share of hands, the sum and mean of the net BB, and the share of the total BB lost; and the share
of the BB lost by in-slice hands. It **changes no setting and stops nothing**: no choice of the grid, of the
selection or of the controls may depend on it; RESULTS interprets it, and it may only inform the study named by
the escalation rule (point 3).

## Effect

* Splits: Tr is filtered as in point 1; T, V, the ranks and the river anti-leak are unchanged.
* Feasibility gate of T1: `stats.json` gains the block `overlap` and its two STOP conditions;
  `loss-breakdown.json` is added, computed on the development deals 60000-61999.
* T2: the controls D0 (3 seeds) and NS (3 seeds), their reads, leagues and duels; the paired statistic and the
  escalation rule in the report.
* Nothing else changes: tree, ranges, solver precision, projection, items, metrics, loss of the student, grid,
  selection, C1, vetoes and verdicts are as pre-registered (and as amended by `AMENDMENT-1` and `AMENDMENT-2`).
