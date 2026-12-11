# Analysis notes of the distillation experiment (tranche 2)

Working notes written before `RESULTS.md`. Every figure is printed by a versioned command listed in `RESULTS.md`
(section "Commands"). Nothing here changes the verdict, which `decide` returned alone in `decision.json`.

## 1. Chain of custody checked before the verdict

| check | result |
|---|---|
| pre-registration unchanged | `git diff distill-prereg -- data/distill/PRE-REGISTERED.md data/distill/preregistration.toml` is empty; four dated amendments (`AMENDMENT-1` to `-4`), each committed before the first read of T |
| `calibration.toml` precedes the grid and the freeze | commit `aa8bc30` (2026-12-10 19:38 +01:00) is an ancestor of the freeze commit `c108321` (20:30 +01:00); `require_frozen` re-checks it at every read of T. **Touched once afterwards**: commit `2c48599` (20:29:37, after the grid had been computed, before the freeze and any read of T) added the `[bench]` table of `AMENDMENT-4` (bench tag and fingerprints); margins, MDE and every other value are unchanged (`git diff aa8bc30 2c48599 -- data/distill/calibration.toml` shows that table only) |
| `frozen.toml` precedes T | the generation log of T starts 2026-12-10 19:40:17Z and ends 2026-12-11 00:09:44Z, i.e. after the commit `c108321` (19:30:27Z) |
| manifest of T | `te-manifest.json`, 402 trees; a rescan with `python -m pokerlm.distill manifest --tiers te` gives an identical document |
| checkpoints | the SHA-256 of the three student checkpoints equals the `sha256` of `runs/train-student-s<k>.json`, committed (`d05f704`) before the first read of T |
| reads of T | `t-reads.jsonl`: 3 lines `verdict` (tier 1000, seeds 0, 1, 2), then, after the commit of `decision.json` (`353832c`), 8 lines `exploratory` (D0 x3, NS x3, D0' x1, D-all x1; commit `0369ad5`) |
| order in `git log` | grid and freeze (20:30) < manifest of T (01:10) < runs (01:11) < decision (01:13) < exploratory reads (01:16) < league, duels and tables (01:30) |

## 2. Where the figures need a caution

* **One tier only.** The tiers 3,000 and 10,000 were projected at about 50.3 h and 148.0 h of solver time
  (`feasibility.json`, `tier_hours`), beyond the 36 h ceiling. There is no learning curve over tiers, and a result at
  the tier 1,000 says nothing about a larger volume of trees.
* **The base is most of the gain.** The marginal base `M` (mean target by category and legal-token signature, built
  from the training tier alone) already obtains a KL of 0.646 against 1.327 for the reference, i.e. a reduction of
  about 51 % on its own (the student: 0.559, a reduction of 58 %). The student's gain beyond that base is `R_marg = 0.135`. The
  reference puts 15.0 % of its mass outside the support of the solver, `M` and the student about 4.0 %: part of `R` is
  the correction of a coarse bias of the reference, not knowledge of particular hands.
* **The gain concentrates** on openings and on the river facing a bet (R 0.46 to 0.69), is smaller on the turn facing a
  bet (0.16 to 0.41), and is indistinguishable from zero facing a raise (104 items: 3 + 10 + 42 + 49; R between -0.15 and +0.18 in the four cells).
* **Controls.** NS (no solver targets, same replay and anchor): R = 0.004, so the gain comes from the targets and not
  from training `fc2` as such. D0 (no replay, no anchor): R = 0.5855, slightly above the student (student minus D0 =
  -0.0067, interval [-0.0074, -0.0060]): at the tier 1,000 the replay and the anchor cost nothing measurable on the
  imitation and are not what makes the student reach 0.58. D-all (every parameter): R = 0.6946, clearly better
  (student minus D-all = -0.116): the constraint "one matrix" has a price on the imitation.
* **The three hypotheses, named.** HA (gain, `R` > 0.30): supported, `R` = 0.5788. HB (no veto degrades beyond its margin):
  supported, none raised. HC (exploratory: without the anchor the collateral damage appears, arms D0 and D0'): closed on
  `vetoes-descriptive.json` (command K20 of `RESULTS.md`), **descriptive, measured after the decision, outside the family
  of tests, not a veto; no T read**. The point estimate of a veto exceeds its margin for D0 only (G1 +0.0261 = 1.30 x the margin 0.02, on each of
  three seeds; G9 at 0.86 of its margin); D0' (no anchor, replay kept; one seed) stays within every margin (largest part 0.43, G1)
  with G1 and G9 1.8 and 2.1 times the student's; D-all, which keeps the anchor, is within every margin (largest part 0.28);
  the students use at most 0.23 of a margin (G1). So HC is observed for D0 and not for D0'; the measures do not say why
  (no test, one seed for D0', arms that also differ in `R`). The wording of the first version of `RESULTS.md` that the replay and the anchor "buy the
  vetoes" is withdrawn: it was not measured when it was written, and the contrast above is all the measures show.
* **Flop novelty is by construction.** The filter of `AMENDMENT-3` removes any training class whose dealt flop equals
  the flop of a class of T or V, so the literal split is degenerate (0 shared of 134 classes). By three-card
  sub-boards: 96 classes share one with a training flop (13,584 items, R 0.5756 [0.5644, 0.5866]), 38 do not (5,472 items,
  R 0.5866 [0.5613, 0.6112]). Descriptive, added after external review, not pre-registered.
* **The league measures something else than the KL** (T = 0.8, whole hands). In the loss breakdown of the reference
  (deals 60000-61999) the hands that reach the slice are 1.5 to 6.7 % of the hands against the four non-degenerate bots
  and carry 12.5 to 35.1 % of the BB lost; the turn and river contexts of the reference in engine duels are covered at
  1.0 % by the 91 contexts of V (`data/bench-hu-v1/diagnostics/coverage.json`). A slice this narrow cannot move the result of
  whole hands much.

## 3. Gap with the pre-registered league MDE

The pre-registration writes 51 to 219 BB/100. Its formula (standard deviation of the pair score of the reference,
correlation 0, factor sqrt 2) gives, on the 2,000 deals, always-fold 1.35, tight-passive 55.3, tight-aggressive 92.0,
maniac 196.9 and random-legal 298.4 BB/100. The first version of the campaign command used the standard deviation of one
orientation's score and printed 3.3, 41.4, 67.6, 149.9 and 217.8; it was corrected on the run branch (`sd_pair_reference`
in the report, with a judge that pins the law and fails on the earlier computation). The pre-registration text is not
rewritten; the figures it prints for this quantity understate the minimum detectable difference.

## 4. What the verdict sentence may and may not say

It may say that the student reproduces the solver's strategy on unseen turn and river boards (never-seen flops of the
evaluation trees, sub-boards shared) much better than the reference does, and that the five vetoes are not raised
(`pass`, R = 0.579). It may not say that the student plays better: the league and the duels show no distinguishable
difference, the escalation rule of `AMENDMENT-3` is not met, and the ranges given to the solver are derived from the
reference model 0.1.2, so the target is the equilibrium of a sub-game against those ranges, not a global GTO
strategy. It may not extend to a larger volume of trees, to other layers than the frozen one, or to other models.

## 5. The decision bench (AMENDMENT-4), outside the verdict

Followed set (seeds 71000-79999, 9,000 pairs per cell, reference read earlier) and reserved test (10,000 pairs per
cell). The test lot is read once per final candidate (each student seed), labelled exploratory in `bench-reads.jsonl`;
nothing was changed after a read. The test lot was read for the three students (the reference and the controls were not read on it), so its only paired quantity is the duel against the reference: +11.8 [+0.9, +22.7], +9.4 [-1.7, +20.4], +10.8 [-0.1, +21.7] BB/100, against -2.6, -8.9, -1.3 in the league seeds and +5.0, +0.6, +3.3 on the followed set: consistent with a few BB/100 and with none, never a verdict input. The lot D and the tables are descriptive; see `RESULTS.md`, section "Bench HU v1".
