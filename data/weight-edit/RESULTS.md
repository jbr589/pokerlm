# Results: editing the weights of pokerlm against targeted fine-tuning

Every figure below is followed by a bracketed command key; the keys are defined in the section "Commands", and the
command lines are given in the section "Reproduce". Figures come from files committed under `data/weight-edit/`.

## Verdict

**Verdict returned by the pre-registered decision function: `E_wins`** [K2, K3]. In the rule written before any run, `E_wins`
means: *the edit passes and fine-tuning does not* (the first branch of the rule; the second branch, the edit significantly ahead when both pass, does not apply since C3 is negative). It does **not** mean "the edit beats fine-tuning on the target"
(note `E_wins_note` of the pre-registration). On the target, fine-tuning is far ahead of the edit: mean gain in target score
**0.898 for fine-tuning against 0.430 for the edit**, paired difference C3 = **-0.468** (adjusted p = 0.0015, in favour of
fine-tuning) [K2]. Fine-tuning does not pass only because two of its hard vetoes are raised: the loss on the validation
corpus degrades by 0.0207 nats per token against a margin of 0.0200, and the KL to the reference degrades by 0.0429
against a margin of 0.0500 with non-inferiority not shown (adjusted p = 0.175) [K2]. The edit passes: gain 0.430 over
the threshold of 0.20 (adjusted p = 0.0015), none of its four vetoes is raised [K2].

What the verdict does not say, in the three places the reader most needs it (these are commitments of the experiment, not
afterthoughts):

**(a) Seen and unseen clusters.** 79.7% of the clusters of the target family in E also appear in the reservoir T, and the
gain was split by whether the cluster of an item of E is in the training draw of the seed [K4]. Mean over the three seeds,
gain on items whose cluster is **seen** / **unseen**: edit **0.451 / 0.409** (gap +0.041; per seed +0.078, +0.042, +0.005, each
95% cluster-bootstrap interval of the gap contains 0); fine-tuning **0.977 / 0.811** (gap +0.166; per seed +0.158, +0.171,
+0.169, each interval excludes 0) [K4]. A large gap reads as memorisation of the training clusters, not as correction of the
rule: the edit shows none, fine-tuning shows a clear one, yet fine-tuning still gains 0.81 on unseen clusters. (The
split is descriptive: the clusters of T that were not drawn count as unseen; no test was run on it.)

**(b) Over-folding, by band and strength.** The probability of folding a **premium** hand facing a raise does **not** rise
for the edit in any band [K4], mean difference to the reference over the three seeds: band above 30 BB -0.009 (reference
0.151), band 12 to 30 BB -0.001 (0.030), band up to 12 BB 0.000 (0.002). For fine-tuning it falls in the band above 30 BB
(-0.106) and in the band 12 to 30 BB (-0.019), and rises by +0.003 in the lowest band [K4]. The fold probability of **weak** hands facing more than 30 BB rises by
+0.412 for the edit (reference 0.136) and +0.863 for fine-tuning [K4]. Facing a raise, the contrast G0b **by band**
(`continue` probability on items that must continue; reference 0.828 in band l, 0.978 in m, 0.999 in s): edit 0.832 /
0.979 / 0.999, fine-tuning 0.944 / 1.000 / 0.993 (means over seeds) [K4]. The band l has **9 items in 9 clusters**: it can
only detect a near-total collapse (a drop of 0.30 to 0.39 is detected with 80% power [`calibration.toml`, section `g0b_power`]) and
nothing of that size happened. A favourable verdict is not to be quoted if the fold of premium hands rose; it did not.
The cells "other" of band l (neither premium nor weak) are not a criterion of the pre-registration but are the largest untargeted movement: fold probability +0.09 to +0.10 for the edit and +0.05 to +0.12 for fine-tuning (`analysis.md`, table of G8). Full table in `analysis.md`.

**(c) The meaning of `E_wins` here.** Fine-tuning was set aside by **vetoes**, not by being out-gained. Its raw gains on
the target items of E: 0.8976, 0.8978, 0.8979 for seeds 0, 1, 2, mean 0.898, versus 0.4347, 0.4293, 0.4256 for the edit
(mean 0.430) [K4, K2]. The veto on G1 is a **narrow miss on a demanding test**: on the validation set V, used to select the
configuration, fine-tuning passed with a degradation of 0.0191 against a margin of 0.02 by point estimate; on E the
verdict requires non-inferiority to be **shown**, and the point estimate is 0.0207, on the wrong side of the margin [K2;
`arms/grid-F.csv`]. **Those two numbers are not a replication on new hands.** G1 is measured on the 2,000 hands of
`splits/val-hands.txt`, and G2 on those same hands plus the out-of-family items of the set O [`preregistration.toml`,
section `[guards]`]; the grid that chose each arm's configuration read the same hands and the same set (`load_grid_sets`
in `pokerlm/weightedit/arms.py`; `val_hands` in `pokerlm/weightedit/measure.py`). The 0.0191 of the selection and the
0.0207 of the verdict therefore differ by the training draw (seed 0 for the selection, three seeds for the verdict), not
by fresh evaluation data, and the vetoes G1 and G2 are not an independent validation of the configuration the grid
selected: the grid was tuned on them. The selection itself was close to arbitrary: on V three of the six F configurations passed the vetoes (grid indices 1, 3, 5; target scores 0.9997, 0.9999, 1.0000; G1 degradations 0.0049, 0.0079, 0.0191; G2 0.0154, 0.0224, 0.0317) and the rule, which maximises a saturated target score, picked the one with the largest collateral damage (index 5, by 0.0001 of score). Had index 1 been frozen, the verdict could well have been different; no such run was made, and none may be made now. A verdict of `E_wins` therefore answers "does the edit pass where fine-tuning does not", not
"which method corrects the defect better": on the second question the answer in this experiment is fine-tuning.

## Question

On one measured preflop defect of a 2.7 million parameter poker model (it does not fold hands priced out of the
pot against a large raise), does a **direct edit of one weight matrix** correct the defect better than fine-tuning at the
**same compute and data budget**, and at what price for the rest of the behaviour? A negative answer is a result
and is published. The experiment was pre-registered: `PRE-REGISTERED.md` and `preregistration.toml` (the TOML file rules).

## Protocol

* **One defect**: heads-up, 200 BB, **preflop** decisions of real hands of the held-out test corpus; family FB-l = the hero
  faces a raise of more than 30 BB with a weak hand, label `fold`. Chosen by a mechanical rule on a census set (error mass
  0.920 [0.858; 0.966]) [`census.md`].
* **Oracle**: equity of the hand against a **random** hand, with a conservative margin. **It is not a solver.** The label
  `fold` is given only when the hand is priced out even against a random hand, the raiser's real range being stronger.
* **Sets**, disjoint by hand and prompt: S (census), T (training reservoir), V (selection), **E (sealed test: 1199 items,
  257 target items in 133 clusters)**, C and C2 (contrast), O (out of family) [`splits/MANIFEST.txt`, `splits/MANIFEST2.txt`].
* **Arms**: (E) edit of the single matrix `fc2` of one block (located by activation patching; closed-form update with a
  rank bound, every other tensor identical to the bit); (F) fine-tuning of all parameters with the same loss, same items,
  same order. Three seeds = three disjoint draws of 160 items (120 target, 20 SB openings, 20 facing-a-raise `continue`).
* **Budget**: a common cap in measured FLOPs, `B_run` = 2.418e12 per seed and `B_grid` = 1.451e13 for a grid of six
  configurations per arm played once on V (seed-0 draw) [`preregistration.toml`, `calibration.toml`].
* **Rule** (cluster-level hierarchical bootstrap, 2000 resamples): three primaries with Holm (C1 gain of E above
  delta = 0.20, C2 the same for F, C3 = E - F paired); eight non-inferiority vetoes with Holm (G0, G0b, G1, G2 for each arm).
  The monitored guards (bench, strength probe, validity, league, duel, over-folding G8) never veto.

## Amendment of the pre-registration (before any arm code, before any read of E)

The first version of `preregistration.toml` (SHA-256 `180384ec4e2789821011bb7f764ce6c6fa7df55d27139f163b7c0b21e8e860a9`)
could not stop an arm that folds against **every** large raise, aces included: its contrast held SB openings only. It was
**amended on 2026-12-07**, after the harness was written and before any code of an arm existed and before any model output
on E was computed. Changes: a facing-a-raise `continue` contrast (family FC, built with a stronger bound on the raiser's range,
q = 0.05, margin 0.05), a new hard veto G0b (so Holm runs over 8 tests instead of 6), a validation sample drawn over all
120 matches instead of the first 2000 hands, and a stratified over-folding monitor. SHA-256 of `preregistration.toml`
**before** the amendment `180384ec4e2789821011bb7f764ce6c6fa7df55d27139f163b7c0b21e8e860a9`, **after**
`baeb71a78e362ac22b502a6c76d73782f1d75c22c48aaad6f7804944bfa71bf3` [K7]; `E.jsonl` is unchanged
(`ac6a392e17bc7bd4e31cad63c1568b61ac81ff6d3f07971f9707a7061b94c5e8`) [K7]. The text and its limits are in the Amendment section of
`PRE-REGISTERED.md`.

## Frozen configuration and arms

`arms/frozen.toml`, SHA-256 `7c220688f5ad2e95eeff292d80e96acefb7ca59b55da839c46a29278772fd093` [K7], written for both arms in
one command **before** any pass over E. Selection on V (grid of six, once, seed-0 draw; point-estimate vetoes; a choice of
the judge, not dictated by the TOML file, and a limit):

| arm | configuration | selected on V | target score on V (reference 0.105) |
|---|---|---|---|
| E | rank 32, lam 0.1 on layer l* = 0 | grid index 3 | 0.502 |
| F | learning rate 1e-3, corpus replay 0.5 | grid index 5 | 1.000 |

[`arms/grid-E.csv`, `arms/grid-F.csv`]. Locator: restoration of the target score by patching layer 0 is 0.827 against a
baseline of 0.098 [`arms/grid-E.json`].

## Budget and consumption

| | E | F | cap |
|---|---|---|---|
| FLOPs per seed (mean of 3) | 1.104e12 | 1.457e12 | 2.418e12 |
| wall time per seed (mean of 3) | 12.2 s | 29.0 s | |
| grid FLOPs | 1.173e12 | 6.429e12 | 1.451e13 |

[K2 for the per-seed means; `arms/grid-E.json`, `arms/grid-F.json` for the grids; `runs/*/meta.json` per run]. The ratio F / E
is 1.32, below the pre-registered threshold of 3: the variant "fine-tuning at the consumption of the edit" was **not** run.
"Equal budget" is a **ceiling**, not an equal spend, and it leaves aside what a person spends choosing a matrix to edit.

## Matrix: gains on the target items of E (257 items, 133 clusters; reference mean score 0.1021)

| seed | edit (E) | fine-tuning (F) |
|---|---|---|
| 0 | +0.4347 | +0.8976 |
| 1 | +0.4293 | +0.8978 |
| 2 | +0.4256 | +0.8979 |
| mean | +0.4299 | +0.8978 |

[K4]; temperature 1 gives +0.4224 and +0.8914 [K4].

## Primaries (Holm over 3, alpha = 0.05)

| test | estimate | p | adjusted p | significant |
|---|---|---|---|---|
| C1 gain of E | 0.4299 | 0.0005 | 0.0015 | yes |
| C2 gain of F | 0.8978 | 0.0005 | 0.0015 | yes |
| C3 E minus F | -0.4679 | 0.0010 | 0.0015 | yes |

Minimum detectable difference of C3 (80% power): **0.0574** [K2]. The smallest p reachable with 2000 resamples is
0.0005, so these p values are at the floor of the resolution.

## Vetoes (non-inferiority, Holm over 8)

| arm | guard | degradation | margin | adjusted p | raised |
|---|---|---|---|---|---|
| E | G0 | -0.0006 | 0.05 | 0.0040 | no |
| E | G0b | -0.0005 | 0.05 | 0.0040 | no |
| E | G1 | 0.0001 | 0.02 | 0.0040 | no |
| E | G2 | 0.0000 | 0.05 | 0.0040 | no |
| F | G0 | -0.0237 | 0.05 | 0.0040 | no |
| F | G0b | -0.0112 | 0.05 | 0.0040 | no |
| F | G1 | 0.0207 | 0.02 | 0.8196 | **raised** |
| F | G2 | 0.0429 | 0.05 | 0.1749 | **raised** |

[K2]. Margins are `max(floor, 2 x SE)` and all equal the floor (`calibration.toml`). The degradation of G0 and G0b is
reference minus arm, so a negative value is an improvement.

## Monitored guards (never vetoes) [K4]

| | reference | E (3 seeds) | F (3 seeds) |
|---|---|---|---|
| bench of 52 situations, action type / exact | 14 / 9 | 14 / 9 each | 9, 11, 11 / 7, 8, 8 |
| strength probe rho | 0.910 | 0.911, 0.911, 0.911 | 0.825, 0.847, 0.772 |
| free validity | 0.836 | 0.838, 0.837, 0.838 | 0.815, 0.841, 0.812 |
| constrained validity | 1.000 | 1.000 each | 0.998, 0.998, 0.993 |
| league vs always-fold, BB/100 | +70.6 | +70.7, +70.6, +70.6 | +72.2, +73.3, +74.5 |
| league vs random-legal, BB/100 | -137.1 | -168.2, -154.6, -146.0 | -429.7, -201.2, -169.1 |
| duel arm vs reference, BB/100 | 0 | +1.3, -0.7, -1.8 | -34.5, -24.6, +10.2 |

The flush-blindness measure stays "no" for every run. The bench of 52 is **out of distribution** (mostly 6-max, 100 BB) and
indicative only. The league journals, kept outside the repository, replay clean: 3000 lines, 0 KO for the reference and for each
of the six runs [K5]; their SHA-256 are in `league-journals.sha256`.

## Exploratory, after the verdict, outside the family of tests and outside the verdict [K6]

Point estimates only, frozen configuration of F, three seeds, `exploratory.json`. Mean over the seeds of the gain on the target
items of E / of the degradation of G1 (nats per token) / of G2:

| variant | gain | G1 | G2 | fold of premium hands, band above 30 BB |
|---|---|---|---|---|
| F2: fine-tuning of the single `fc2` of layer 0 | +0.895 | +0.0048 | +0.0057 | -0.107 |
| F2 update cut to rank 32 | +0.895 | +0.0048 | +0.0057 | -0.107 |
| F2 on the neighbouring layer (1) | +0.892 | +0.0034 | +0.0040 | -0.087 |

(reference G1 1.2513, so degradation = value - 1.2513; computed from `exploratory.json`.) Two readings, neither tested:
fine-tuning one matrix gets the same target gain as full fine-tuning with a fraction of the collateral damage, so the
veto on F in the verdict reflects full-parameter fine-tuning **with the configuration the rule selected**, not fine-tuning in general;
and the located layer is not special for fine-tuning (the neighbouring layer does as well). The variant "fine-tuning at the
consumption of the edit" was not run (ratio 1.32 < 3). The reads of E of these variants are logged in `e-reads.jsonl`
(lines 8 to 16, all labelled `exploratory`).

## Deviations and logged facts

1. `e-reads.jsonl` holds **7 lines for the campaign** (one per arm and seed, 6, and one for the reference) [K8, at the commit of
   the runs], each with the SHA-256 of `frozen.toml`; the SHA-256 of `preregistration.toml` is bound by `frozen.toml`
   (`[provenance]`) and written in each `meta.json`, not in the log line itself. Nine more lines (8 to 16) are the exploratory reads.
2. `decide` is a pure function without command line: the table builder and the supplements are the new module `analyze.py`
   (written after the reads of E; `decide.py`, `report.py`, `campaign.py` and `arms.py` are byte-identical to the merged
   version). The contrast columns of the item table are unused by the rule and are set to 0.
3. Per-arm consumption in the report is the mean over the three seeds.
4. The reference measured again in the campaign (`runs/reference`) has `measure.json`, `guard-rows.csv`, `duel-pairs.csv` and `league-pairs.csv` identical to those measured before any arm code (`reference/`); `items.csv` has no counterpart there (E was not read).
5. No arm, guard or rule was added, removed or reinterpreted after a read of E.
6. The edited weights are not published and no checkpoint is in the repository.

## Limits

* **One defect**, one position type: preflop, heads-up, 200 BB. Nothing is said about postflop, other stack depths or other defects.
* The **oracle is the equity against a random hand**, with a conservative margin: **not a solver**; its bound for the raiser
  (q = 0.05 of the contrast) is a hypothesis, not a measurement.
* **2.7 million parameters**, one model, one training recipe; **three seeds** (three disjoint draws of 160 items from a reservoir
  of 390 target items: the draws are small and the seeds are a coherence check more than an estimate of variance).
* The bench of **52 situations is out of distribution**.
* **"Equal budget"** is a FLOPs ceiling; it leaves aside the human cost of choosing the layer, rank and regularisation, the
  grid (the edit's grid costs 1.17e12, fine-tuning's 6.43e12), and the cost of the covariance statistics.
* **Selection on V** is by point estimate against the margin, a choice of the test-writing judge, not dictated by the TOML file:
  it let fine-tuning through at 0.0191 against 0.02, which the verdict on E then rejected, and among three admissible F configurations with saturated target scores it kept the most damaging one (see (c)). The verdict depends on that choice.
* `analyze.py` and `exploratory.py` have no unit test (replayed byte for byte by the review instead); `analyze.py` hashes the bytes of `E.jsonl` for the report without reading its content.
* **C2 (facing-a-raise contrast) is disjoint from the others by prompt, not strictly by hand** (884 hands had a prompt deduplicated
  elsewhere) and G0b in band l has 9 items.
* 79.7% of the E clusters are also in T; see (a).
* The mutation "bootstrap of the guards without resampling" is **not covered by any judge** (review of phase 4).
* The weights of any edited model are not published.

### Limits, point by point (added in 0.1.4)

Each item below restates a limit that a reader could miss; every figure quoted is in this file or in a file it cites.

* **The vetoes are not an independent validation.** The 2,000 hands of `splits/val-hands.txt` (G1) and those hands plus the
  set O (G2) were read by the grid that chose each arm's configuration, and are read again by the verdict. The 0.0191 of the
  selection and the 0.0207 of the verdict are not a replication on new hands (see (c)).
* **0.898 against 0.430 is a comparison at a common ceiling, not at an equal spend.** The cap is 2.418e12 FLOPs per seed;
  the arms used 1.104e12 (edit) and 1.457e12 (fine-tuning), a ratio of 1.32. Each arm is one frozen configuration, so the
  figures compare two configurations, not the two methods at their best; the exploratory variants above show that
  fine-tuning has other configurations with much less collateral damage.
* **The configuration of fine-tuning was chosen among three near ties.** Indices 1, 3 and 5 all passed the vetoes on V with
  target scores 0.9997, 0.9999 and 1.0000; index 5 was frozen, and the verdict depends on that choice (see (c)).
* **The KL veto is raised without a measured excess.** The G2 degradation of fine-tuning, 0.0429, is below its margin of
  0.0500; the veto is raised because non-inferiority is not shown (adjusted p = 0.1749). The set-aside of fine-tuning rests
  on a test that fails to show non-inferiority, not on a margin that was measured as exceeded.
* **Three seeds are three draws from one reservoir.** Each seed draws 160 items from the same reservoir of 390 target items
  of T, so the three runs are not independent samples of the training data and their spread is a coherence check.
* **Most of the sealed target clusters were already seen in training.** 79.7% of the target clusters of E are also in T
  (see (a)); the set C2 is disjoint from the others by prompt, not by hand.
* **The "continue" guard has little data in its most exposed band.** The band l of G0b has 9 items in 9 clusters (see (b)),
  so it can only detect a near-total collapse.
* **The oracle is an equity against a random hand.** It is not a solver, and a `fold` label is given only when the hand is
  priced out even against a random hand. It does not price the raiser's conditional bluffs nor the value of the decisions
  that follow.
* **The p-values and the MDE are approximations.** The p-values are counts of bootstrap replications (2,000 resamples, a
  floor of 0.0005); the MDE of C3, 0.0574, is nominal at 80% power and is not a bound on the real effect. The intervals are
  per quantity. The only paired comparison is edit against fine-tuning on the same clusters; nothing is paired to another
  checkpoint.
* **The published duels of the modified weights leave out the two aggressive rule sets.** The league and duel guards above
  are played against `always-fold`, `random-legal` and the reference checkpoint; `tight-aggressive` and the maniac
  (`data/rule-bots`) were played only against the reference checkpoint, and the edited and fine-tuned weights are not
  published, so nobody can replay them.

## Hashes

SHA-256 of `preregistration.toml`: before the amendment `180384ec4e2789821011bb7f764ce6c6fa7df55d27139f163b7c0b21e8e860a9`, after
`baeb71a78e362ac22b502a6c76d73782f1d75c22c48aaad6f7804944bfa71bf3`; of `splits/E.jsonl`
`ac6a392e17bc7bd4e31cad63c1568b61ac81ff6d3f07971f9707a7061b94c5e8`; of `arms/frozen.toml`
`7c220688f5ad2e95eeff292d80e96acefb7ca59b55da839c46a29278772fd093`; of the reference checkpoint
`264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`; of the rendered report (`decision-report.md`)
`3568acbd491e38ab11a08a3731289aa384beab11ed6b50613309c93bd677b320` (two renderings, identical) [K3].

## Commands

* **K1** campaign: `python -m pokerlm.weightedit.campaign run --checkpoint $CKPT --workdir $ARMS/campaign --jobs 14`
* **K2** `python -m pokerlm.weightedit.analyze decide` (writes `decision.json`, `report-meta.json`, `decision-report.md`)
* **K3** `python pokerlm/weightedit/report.py --decision data/weight-edit/decision.json --meta data/weight-edit/report-meta.json | sha256sum`, run twice
* **K4** `python -m pokerlm.weightedit.analyze supplement` (writes `supplement.json`)
* **K5** `python -m pokerlm league --verify-journals $ARMS/campaign/runs/<run>/league`, for `reference`, `E-0..2`, `F-0..2`
* **K6** `python -m pokerlm.weightedit.exploratory --checkpoint $CKPT --workdir $ARMS/campaign`
* **K7** `sha256sum data/weight-edit/preregistration.toml data/weight-edit/splits/E.jsonl data/weight-edit/arms/frozen.toml`
* **K8** `head -7 data/weight-edit/e-reads.jsonl | wc -l`

## Reproduce

No key and no network are needed. From the repository root, with `CKPT` the reference checkpoint (SHA-256 above, checked by every
command), `ARMS` a scratch directory for checkpoints and league journals, and the environment of the repository tests
(`POKERLM_CORPUS_DIR` = the corpus directory, `POKER_EVAL_DIR` = the C evaluator, `OMP_NUM_THREADS=1`).
`<corpus dir>` must be built with `python -m pokerlm build-data --legacy-split`: `corpus_val_sha256` and
`corpus_test_sha256` in `preregistration.toml` are pinned to that split, and every command checks them. The default split
of `build-data` (grouped by match) gives other files and the campaign refuses to start on them.

```
export POKERLM_REFERENCE_CKPT=$CKPT POKERLM_CORPUS_DIR=<corpus dir> POKER_EVAL_DIR=<evaluator dir> OMP_NUM_THREADS=1
python -m pokerlm.weightedit.campaign run --checkpoint $CKPT --workdir $ARMS/campaign --jobs 14   # about 20 minutes
python -m pokerlm.weightedit.analyze decide
python -m pokerlm.weightedit.analyze supplement
python -m pokerlm.weightedit.exploratory --checkpoint $CKPT --workdir $ARMS/campaign
```

The campaign refuses to run unless `arms/frozen.toml` holds both arms and was written from the committed pre-registration and
calibration files. Training is deterministic (two runs give identical checkpoints under the same file name). Re-running the
campaign into a fresh `data/weight-edit/runs/` appends nothing to `e-reads.jsonl` that the committed one does not already hold
in kind: each rerun adds its own lines, so compare the outputs, not the log.

## Erratum (0.1.4)

Changes of prose made in release 0.1.4 after an external review. No figure, interval, p-value, verdict or file of the
experiment was changed, and `E_wins` stands.

- **Verdict (c).** Sentences added in the paragraph on the veto G1: the 0.0191 of the selection and the 0.0207 of the
  verdict are not a replication on new hands, and the vetoes G1 and G2 are not an independent validation, because the
  grid read the same 2,000 validation hands and the same set O. The sentence of the Verdict itself is unchanged.
- **Limits.** A sub-section "Limits, point by point" added (ten items, after the list of limits, which is unchanged). Its
  items 8 and 9 are the oracle, which does not price the raiser's conditional bluffs, and the p-values and the MDE, which
  are approximations.
- **Reproduce.** `<corpus dir>` must be built with `python -m pokerlm build-data --legacy-split`, because
  `corpus_val_sha256` and `corpus_test_sha256` are pinned to that split.
