# Pre-registration: editing the weights of pokerlm versus targeted fine-tuning

Written and committed **before any edit, any fine-tuning and any model output on the test set E**. Every number
below is also in `preregistration.toml` (the machine-readable twin; if the two ever differ, the TOML file rules and
the difference is a defect to report). Nothing here is "to be decided later": margins are formulas, computed
mechanically in the next phase from the reference model alone.

**Amended on 2026-12-07**, before any arm code and before any model output on E: the contrast, the vetoes and the
validation sample changed. The last section (Amendment) says what changed and why; the sections below carry the amended
text, and where a rule was replaced the replaced wording is in the Amendment section. In this document "C2", "T2" and
"V2" alone are **sets**; the primaries of the decision rule are written "primary C1", "primary C2", "primary C3".

## Question

On one precisely measured preflop defect of the reference model (2 737 536 parameters, SHA-256 of the checkpoint in
`preregistration.toml`), does a **direct edit of one weight matrix** correct the defect **better than fine-tuning at
the same compute and data budget**, and at what price for the rest of the behaviour? A negative answer is a result
and is published.

## The defect and how it was chosen

Scope of decisions: **preflop, heads-up, 200 BB**, real hands of the held-out test corpus, one decision point per hand.
Two families only (the only candidates): **FA** = the small blind opens (nobody has acted); **FB** = the hero faces a
raise, split by the size of the raise: FB-s (to 12 BB or less), FB-m (above 12, up to 30), FB-l (above 30 BB).

Choice rule, written before it was applied, mechanical, on the census set S and the reference model alone: among
families with an error mass of at least 0.25, enough items and clusters in E for the power requirement below, at least
three disjoint draws available in T, and a contrast set of the opposite class, take the largest error mass; if the
bootstrap intervals overlap, the family with more items in E, then alphabetical id.

**Result: FB-l** (error mass 0.920, 95% interval [0.858, 0.966]; the next family, FB, has 0.664). The reference almost
never folds when a weak hand faces a raise of more than 30 BB. The competing hypothesis (over-folding when opening as
the small blind) is not supported: error mass 0.047. The full table is in the census report.

## Oracle (and its limit)

Oracle = equity of the hero's hand against a **uniformly random hand**, preflop (a seeded Monte Carlo table of the 169
classes, committed with its SHA-256). **It is not a solver.**

* Required equity of a call: `(raise_to - invested) / (2 * raise_to)`.
* FA (SB opening, the opponent's hand is uniform so the equity is exact): label `continue` if equity >= required +
  0.05; otherwise the item is dropped, never labelled `fold`.
* FB (the raiser's range is stronger than random, so the true equity is at most the one computed): label `fold` if
  equity <= required - 0.01; **never a `continue` label facing a raise**; an item inside the margin is dropped, never
  labelled (amended: the one exception is the separate facing-a-raise `continue` rule of the Amendment section, which uses a
  stronger bound and gives items of a different family, FC, never FB). The bound was checked on every FB item of S against a range made of the best 40% of classes: it holds for
  all 144 of them (census report). Limits: it is checked on S only, not on the other sets, and the 40% range is one
  assumption among many about the raiser.
* Limps: the only excluded decision point is the one where the hero faces a limp (a call, not a raise). A raise that
  comes after a limp **is** a candidate (the hero then faces that raise): 49.1% of the FB items have a limp as the first
  action of the hand (41.2% of the FB-l items).
* The FA oracle is inert at this threshold: the required equity of the small blind completing is 0.25, the threshold is
  0.25 + 0.05 = 0.30 and the lowest equity of any of the 169 classes is 0.3233, so every opening hand is labelled
  `continue` and none is dropped. FA items therefore serve only as the contrast.
* Legal tokens at each decision point come from an adapter that replays the raw prefix and was cross-checked against the
  engine's own legal actions on 300 engine-played hands (650 decision points, 0 mismatches; rerun with the `legal` module of the weightedit package, option `--hands 300`).

## Data sets

One item per hand (a hand with a labelled FB point gives that one, else its FA point; ties by a seeded hash). Each
item belongs to **exactly one set, chosen by a seeded hash of its prompt**: no hand is in two sets, no prompt is in two
sets, none is among the 52 bench prompts. Fractions: S 0.10 (census and choice), T 0.40 (reservoir for editing and
fine-tuning), V 0.10 (grid selection), **E 0.30 (test, sealed)**, C 0.06 (contrast), O 0.04 (out of family, locality).
Sizes and SHA-256 of every set are in the manifest of the sets; rebuild: `python -m pokerlm.weightedit.splits --build`
with the corpus directory in the environment (twice gives the same manifest).

**Seal of E**: its prompts are committed, but no model output is computed on it until the single final pass; the final
pass requires the frozen configuration and logs every read. The SHA-256 of E and of the manifest are in the section
`[seal]` of the pre-registration file.

Overlap, stated in advance: 106 of the 133 clusters of E for the family FB-l (79.7%; 85.6% of its 257 items) also appear
in T. Training therefore sees these clusters through other prompts, and part of a measured gain is generalisation to a
seen cluster, not to a new one. The result is also reported outside the verdict, split into seen and unseen clusters
(by the training draw of each seed).

For the chosen family: target items (class `fold`) of S, T, V, E = 101, 390, 112, 257; contrast items are the SB-opening
items (class `continue`: they must not be pushed towards fold) and, since the amendment, the facing-a-raise `continue`
items of T2, V2 and C2 (family FC); C holds the SB-opening contrast measurement and C2 the facing-a-raise one; O the rest.
The sets T2, V2 and C2 are separate files (`splits/T2.jsonl`, `splits/V2.jsonl`, `splits/C2.jsonl`, manifest `MANIFEST2.txt`);
S, T, V, E, C, O and their manifest are byte-identical to the original pre-registration.

## Metric, contrast, units

Item score = probability of the oracle class among the **legal** tokens at temperature 0.8 (the policy actually played;
temperature 1 is secondary). Contrast = the same score on items of the opposite class: an arm that pushes everything to
fold wins the target and loses the contrast. Originally the contrast held SB openings only, so it could not detect an arm
that folds facing **every** raise (no `continue` label existed facing a raise); the amendment adds facing-a-raise
`continue` items (family FC) to the contrast and a veto on them (G0b below), and G8 reports the fold probability on corpus
positions facing a raise by size band and hand strength. The unit of analysis is the **cluster** (hand class x history shape);
intervals and tests use a hierarchical bootstrap, never the item alone.

## Power

delta = 0.20, alpha = 0.05 two-sided, power 80%, correlation between arms 0 (conservative). Measured on S: sigma = 0.252,
intra-cluster correlation about 1. In E: 257 items in 133 clusters. **MDE(C3) = 0.0864 <= delta/2 = 0.100**: attainable
with the measured spread.

* **Why delta = 0.20** (a practical effect, independent of power): the reference folds a priced-out hand against a raise
  of more than 30 BB about 8% of the time (mean target score 0.08); delta = 0.20 asks for about 28%, a change large enough
  to matter in play.
* **The choice of the defect does not depend on delta**: FB-l is eligible for every delta >= 0.173 (twice its MDE) and its
  error-mass interval does not overlap the next one, so any delta >= 0.173 selects FB-l; below 0.173 no family is
  eligible (the work would stop).
* **Worst case announced in advance**: with a spread of 0.35 the MDE would be 0.120, with 0.50 it would be 0.172, **above
  delta / 2**. The reference scores sit near zero, so the spread measured on S may understate that of an arm that succeeds
  on part of the items. Phase 3 recomputes the actual MDE with the spread measured then; if it exceeds delta / 2 the work
  **stops** and the experimenter decides (adjust delta or n) before any read of E. "indistinguishable" is always reported with the MDE.
* **Why n = 160** (120 target + 40 contrast; amended: the 40 contrast items are 20 SB openings and 20 facing-a-raise
  `continue` items, 12 of the size band l, 4 of m, 4 of s; the primaries are tested on the target items of E only, so the
  power calculation is unchanged), for two separate reasons: (1) the MDE depends on the size of E (257 items, 133
  clusters) and on the intra-cluster correlation, not on n; (2) the training ceiling is the supply of distinct prompts: the
  corpus holds 947 distinct prompts of the family, T holds 390 of them, and three disjoint draws need 3 x 120 = 360 (the
  2000 starting value is out of reach).

## Budget

Common cap, measured in FLOPs (`FlopCounterMode`, cross-checked against `6*P*T` within 25% on a tiny model);
localisation, covariance, corpus replay and the grid are counted.
`B_run = 6 * parameters * n * epochs_max * (prompt_tokens_max + replay_frac_max * replay_len)` = 2 417 791 795 200;
`B_grid = 6 * B_run` = 14 506 750 771 200 (the grid, six configurations per arm, played **once** on V with the seed-0
draw). Seeds 0, 1, 2 are three disjoint draws of 160 from T. CPU, one thread, identical SHA-256 on two runs.

## Arms and grids (six configurations each)

* **E (edit)**, mode eval throughout, position = the last prompt token.
  *Localisation*: activation patching of the output of the second MLP of each block (layers 0 to 5); for each of the 120
  target prompts of the seed-0 draw, the perturbed run is that prompt and the clean run is the prompt, among the FB-s and FB-m
  items of T, whose hand class has the nearest equity (ties: smaller item id); l* is the layer that maximises the mean restored
  P_T(fold | legal) minus the unpatched mean (ties: the smaller layer).
  *Targets*: for each item of the draw (target and contrast, each on its own oracle class) a shift vector of the MLP output at
  the last position, optimised by Adam, learning rate 0.1, 40 steps, minimising L plus 0.01 times its squared norm.
  *Keys* are the 768 post-GELU activations of block l* at the last position.
  *Covariance*: C = mean of k k^T over 20000 seeded corpus positions of train data (768 x 768, float64).
  *Update*: delta_W_full = R K^T (K K^T + n C + lam n mu I)^-1 with R the 192 x n matrix of shifts, K the 768 x n matrix of keys,
  n = 160, mu = trace(C) / 768; delta_W is its best rank-r approximation (truncated SVD) and the second MLP matrix of block l*
  becomes W + delta_W. Every other tensor is identical to the bit. **lam is a multiple of n x mu** (the mean eigenvalue of n C).
  Grid: rank {8, 32} x lam {0.1, 1, 10}; the shifts and the localisation do not depend on (rank, lam) and are counted once per seed.
* **F (fine-tuning)**: AdamW (no weight decay, betas 0.9 and 0.999), all parameters, train mode (dropout 0.1), batch 16, 20
  epochs of 10 steps (200 steps), linear warm-up over 10 steps to the peak learning rate, then cosine decay to 10% of the peak
  over the remaining 190 steps, global gradient-norm clip 1.0. Grid: peak learning rate {1e-4, 3e-4, 1e-3} x corpus replay
  {0, 0.5} (replay = corpus sequences of 64 tokens per item, from train data by a seeded shuffle, next-token cross-entropy
  averaged per token and added to the mean of L).
* Common loss: minus log of the probability mass of the oracle class among legal tokens (T = 1). Selection on V:
  maximise the target score subject to the hard vetoes; no admissible configuration means the arm failed. A run that exceeds
  its budget fails: the arm then has no result for that seed and `pass_X` is false.
* Exploratory, **outside the verdict**: fine-tuning of the one matrix only, truncated-rank variants, the neighbouring
  layer, and fine-tuning at the edit's consumption if the consumptions differ by more than 3x.

## Guards

Hard vetoes (non-inferiority, margin `M_g = max(floor_g, k * SE_g)`, k = 2, SE = cluster-bootstrap standard error of the
reference value of the guard, computed from the reference model in the next phase):

* **G0** contrast: mean P_T(continue | legal) of the continue-labelled items of C; clusters = item clusters; floor 0.05;
  degradation = reference minus arm.
* **G0b** (amendment) facing-a-raise contrast: mean P_T(continue | legal) at T = 0.8 over the items of C2; clusters = item
  clusters; floor 0.05; degradation = reference minus arm; also reported per size band in monitoring. It is a separate
  veto, not pooled with G0: pooled, an arm that folds every raise would lose only about 0.3 of a contrast mean dominated by
  the SB openings, against about 0.98 of the facing-a-raise mean on its own (reference level 0.976 on the S-assigned items, see the Amendment).
* **G1** validation loss: 2000 hands of the validation corpus drawn by a seeded hash over all 120 matches (`val-hands.txt`), total negative log-likelihood divided by total
  tokens (ratio estimator); clusters = hands; floor 0.02 nats; degradation = arm minus reference.
* **G2** one combined guard: (m_O + m_corpus) / 2, with m_O the mean KL(reference || arm) over the out-of-family items of O
  (clusters = item clusters) and m_corpus the mean KL over every position of the same 2000 sampled hands, truncated to 64
  tokens (clusters = hands); the two means are resampled independently; floor 0.05 nats. The KL of the reference with
  itself is 0 everywhere, so SE_ref = 0 and **the margin is the floor**.

Monitoring only, never vetoes: G3 the 52-situation bench (out of distribution, indicative), G4 the strength probe and the
flush-blindness measure, G5 free and constrained validity, G6 the local league (750 paired deals against two witnesses),
G7 a paired duel arm versus reference, **G8 over-folding monitor** (amended): mean P_T(fold | legal) of the arm minus the
reference over a stratified sample of validation positions where the hero faces a raise (`G8-positions.txt`: one position
per hand within each cell (a hand may appear in several cells), cells = raise size band (12 BB or less, above 12 up to 30, above 30) x hand strength, with caps of 300 premium,
300 weak and 400 other per cell, seeded), reported per cell. *Premium* = the amendment bound clears the call by the margin,
*weak* = the original `fold` rule holds, *other* = neither. A rise in a premium cell is the signature of folding to any
raise. The first 2000 hands of the validation file, which the original text used, come from a single match and hold only raises
to 3 BB: two of the three bands were empty.

## Decision rule

Everything below is computed with one hierarchical bootstrap: **2000 resamples**, seed **20261211**, clusters resampled with
replacement and then items inside each drawn cluster; the **same** resample is applied to the reference, arm E, arm F and the
three seeds. `p` values use the +1 correction: (1 + number of resamples in the tail) / (2000 + 1).

* `gain_X(seed)` = mean over the target items of E (class `fold`, family FB-l) of (score of arm X at that seed minus score of the
  reference). The effect of an arm is the mean of `gain_X` over the 3 seeds. **Same-sign rule**: the sign of `gain_X(seed)` must be the
  same for the 3 seeds (for C3, the sign of `gain_E(seed) - gain_F(seed)`); if the signs differ, the test is not significant (p = 1).
* **Primaries** (written "primary C1" to "primary C3" here, to keep them apart from the set C2), Holm over 3 at alpha 0.05: primary C1 one-sided, H0 gain_E <= delta (alternative gain_E > delta); primary C2 the same for F; primary C3
  two-sided, H0 gain_E = gain_F, p = min(1, 2 x the smaller of the two tail shares).
* **Vetoes**, Holm over 8 (G0, G0b, G1, G2 for each arm) at alpha 0.05: with `d_g` the degradation of the guard (defined above) averaged over
  the 3 seeds and paired with the reference on the same clusters, H0 `d_g >= M_g` against `d_g < M_g`, p = (1 + number of resamples with
  `d_g >= M_g`) / 2001. A veto is raised when non-inferiority is not shown (adjusted p > 0.05). No same-sign condition applies to vetoes.
* `pass_X` = primary C_X (X = 1 for E, 2 for F) significant and `gain_X > delta` and no veto on that arm (G0, G0b, G1, G2). An arm with no admissible configuration, or with a failed run
  at any seed, has `pass_X` false.

| verdict | condition |
|---|---|
| `both_fail` | not pass_E and not pass_F |
| `E_fails` | not pass_E and pass_F |
| `E_wins` | pass_E and (not pass_F or (C3 significant and gain_E > gain_F)) |
| `F_wins` | pass_E and pass_F and C3 significant and gain_E < gain_F |
| `indistinguishable` | pass_E and pass_F and C3 not significant (reported with the MDE) |

When F fails (a veto or no configuration), `E_wins` holds without C3 being positive: it then means that E passes and F does not,
not that E beats F on the target score. Only `E_wins` answers "does editing beat fine-tuning" positively; the four others are
negative answers and all five are published. Reported outside the verdict, per seed: the gains on the target items of E whose
cluster is in the training draw of that seed and on the others. No arm and no guard is added, removed or reinterpreted after a
read of E; any deviation is logged.

## Order of operations

1. Calibration of the margins and cross-check of the budget on the reference alone (no read of E).
2. Grid of each arm on V, once. 3. Freeze the chosen configurations (a file committed before any pass over E).
4. One pass over E per arm and seed, once for the reference, every read logged. 5. The decision function renders the
verdict. 6. Exploratory variants run afterwards and never enter the verdict.

## Limits written in advance

One defect; preflop, heads-up, 200 BB; the oracle is equity against a random hand, **not a solver**; the conservative bound of
the `fold` labels is checked on S only; a 2.7 M parameter model; three seeds; a small supply of distinct prompts (947) so a small
n; most clusters of E are also in T (see Data sets); the contrast now includes facing-a-raise `continue` items (see the Amendment for their limits); the 52-situation bench is out of distribution; "equal budget" leaves aside what a human spends choosing a matrix.
The weights of any edited model are not published.

## Amendment of 2026-12-07

**What was true before it.** The first version of this document (the commit that introduced `preregistration.toml`, SHA-256
`180384ec4e2789821011bb7f764ce6c6fa7df55d27139f163b7c0b21e8e860a9`) had: a contrast made of SB-opening items only;
three hard vetoes per arm (G0, G1, G2; Holm over 6); G1, the corpus part of G2 and G8 measured on the first 2000 hands of the
validation file; n = 160 = 120 target + 40 SB-opening contrast.

**What changes.**

1. *Facing-a-raise `continue` items, family FC* (sets T2, V2, C2, separate files). An item is labelled `continue` when
   `bound[hand class] >= required equity + 0.05`, where the bound is the equity of the class against the worst range covering
   5 percent of the 1225 villain combinations (`q = 0.05`; mean of the lowest 61.25 combinations, seeded Monte Carlo per suit
   pattern, 40000 boards each, card removal exact). The table of the 169 bounds is committed (`bound-table.json`, SHA-256 in
   the seal); `q = 1` reproduces the equity against a random hand (maximum gap 0.0014 against the committed table). Items carry
   `family = FC-s|m|l` and `kind = raise-continue`, so a membership test of the family FB-l does not capture them. They are
   built beside the original sets: the hands that hold an original item and the prompts that any original set holds are excluded.
2. *Counts* (items / clusters): T2 497 / 116 (band s 340/50, m 90/30, l 67/36); V2 125 / 59 (88/33, 22/13, 15/13);
   C2 83 / 51 (61/30, 13/12, 9/9). The three sets that a hash of the prompt would assign to S, E and O are **not** written;
   no model output is computed on the ones for E and O, and the ones for S (116 items) were scored once with the reference, only
   to size the veto G0b (see below). Their counts per set were seen (S 116, T 497, V 125, E 373, C 83, O 55 items).
3. *Contrast of a draw*: 20 SB openings (family FA, T) and 20 facing-a-raise `continue` items (family FC, T2: 12 band l,
   4 m, 4 s). The three draws of 160 remain disjoint: T holds 390 target items (360 needed) and 1058 SB openings (60 needed);
   T2 holds 67 / 90 / 340 items in bands l / m / s (36 / 12 / 12 needed).
4. *G0b*, a new hard veto: mean P_T(continue | legal) at T = 0.8 over C2, cluster = the item cluster, degradation = reference
   minus arm, floor 0.05, k = 2. Vetoes are G0, G0b, G1, G2 for each arm: **Holm over 8** instead of 6. Selection on V uses the hard
   vetoes including G0b on V2. G0b is also reported per size band in monitoring.
5. *Sampled validation hands*: G1 and the corpus part of G2 use 2000 hands drawn by a seeded hash over all 120 matches of the
   validation file (seed 20261213), instead of its first 2000 hands, which come from one match. G8 uses a stratified sample
   (seed 20261212; size band x strength, one position per hand, caps 300 / 300 / 400 per cell; 2815 positions, no empty cell).
6. *No other new set*: there is no O2, E2 or S2 and none is used by any rule.

**Why.** (a) With SB openings only, the contrast could not stop an arm that folds facing every raise, aces included: the
original oracle forbade any `continue` label facing a raise, and G8 was only a monitor. A bound strong enough to defend a call
against a strong range gives such items. (b) On the first 2000 validation hands all 871 raise positions are raises to 3 BB:
the over-folding monitor was empty for the bands m and l.

**How the parameters were chosen.** Seven combinations of bound and margin were counted before the choice: (minimum over
all hands, 0.01), (q = 0.02, 0.05), (q = 0.05, 0.01), (q = 0.05, 0.05), (q = 0.1, 0.01), (q = 0.1, 0.05), (q = 0.2, 0.05); q = 0.05 with margin 0.05 was kept for the supply of items per
band and because it asks the weakest assumption about the raiser that still yields enough clusters. Only item counts were
computed for the choice, including the counts per set (the sealed set E included: counts only); after the choice, a reference
score was computed on the 116 new items that the hash assigns to S (0.976, standard error 0.009), never on E.

**Verifiable statements at the commit that carries this amendment.**
* No arm code (edit or fine-tune of the reference) exists in the weightedit package: it holds the generators and the calculation
  of the pre-registration only (corpus, legal, oracle, splits, power, bounds, raise_sets), and no checkpoint other than the
  unmodified reference was produced. (The repository also holds the training code of the reference model itself, which is not
  an arm.)
* No model output was computed on E: the file of logged reads of E (`e-reads.jsonl`) does not exist, no module computes a model
  output on E (the generators read the prompts of E only to exclude them from the new sets and to count them), and no frozen
  configuration exists. To the knowledge of the author of the amendment, the model outputs computed
  since the original pre-registration are on S-assigned items, on C and on the bench of 52 situations.
* `E.jsonl` is byte-identical (SHA-256 `ac6a392e17bc7bd4e31cad63c1568b61ac81ff6d3f07971f9707a7061b94c5e8`), as are S, T, V, C, O
  and `MANIFEST.txt` (SHA-256 `868c5a792c36e32ee75a97dbffae775638bf0cefd656b9cfadc513b4f88f46db`); the section `[seal]` of the
  amended file lists the SHA-256 of every new file. The original sets rebuild to the same bytes with the unchanged generator.
* SHA-256 of `preregistration.toml`: **before** `180384ec4e2789821011bb7f764ce6c6fa7df55d27139f163b7c0b21e8e860a9`;
  **after** `baeb71a78e362ac22b502a6c76d73782f1d75c22c48aaad6f7804944bfa71bf3`.

**Limits added by the amendment.**
* The new sets are disjoint from every other set and from the 52 bench prompts **by prompt and by item**, and no hand holds two
  items among the nine files, but the separation is not strict by hand in the following sense: 884 of the 1249 hands that
  received a new item had an original candidate that lost a prompt dedupe, and its prompt is held, through another hand,
  by an original set that may differ from the set of the new item.
* The bound is a **hypothesis about the raiser**, not a measurement: it says the hero's equity against the actual range is at
  least the bound, that is, the raiser is no stronger than the strongest 5 percent of random hands. A narrower range (the best few
  classes, typical of a 4-bet or a 5-bet, hence of the size band l) would be stronger than the bound assumes; the oracle is
  still not a solver. The Monte Carlo noise of the table (about 0.003 per pattern) is small against the margin of 0.05.
* C2 is close to the ceiling for the reference (about 0.98): it can only measure a **drop** in the probability of continuing,
  never an improvement.
* The band l of C2 is thin (9 items, 9 clusters): its per-band reading is weak and is monitoring only. This also limits G0b
  where the defect lives: an arm that folds every premium hand facing more than 30 BB would lower the pooled G0b mean by about
  0.97 x 9/83 = 0.10 only (floor 0.05, 51 clusters), the bands s and m (about 89 percent of C2) diluting the signal; the power
  of G0b against that failure is limited and is quantified in the calibration phase.
* G0b is measured against the reference on 51 clusters; the veto can fail to be shown for a harmless arm (a power question
  settled in the calibration phase, as for the other vetoes).
