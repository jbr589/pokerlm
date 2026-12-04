# DECISION-conversion — which route carries the anti-flush-blindness training signal

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests).

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files there are versioned) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` commands of step 3 of `VERDICT.md` (the timestamps cited here will then be different; the measurements of this document are not rewritten).

- **Step**: conversion decision (anti-flush-blindness study).
- **Date**: 2026-08-08.
- **Status**: **settled**. The conversion, the training and the measurements that follow are **applicable** (see § 10 "Next steps").
- **Pre-test delivered**: `pokerlm/flushcorpus/auxsignal.py` + `tests/test_flushcorpus_auxsignal.py`
  (19 tests) — see § 9.

## 0. The decision in three sentences

1. The flush corpus (`data/token-maxing/flush-corpus.jsonl`, **capped at 5,000 situations**
   by deduplication saturation — measured when the corpus was extended) is **requalified as an
   evaluation set for perception** — it produces **no** training line
   (route (d), § 4).
2. The training signal comes **from elsewhere**, as route (d) allows: a
   **supervised auxiliary objective on suit taxonomy** (route (c), "auxiliary head"
   variant) computed **mechanically** on the 5,760,000 **real** ACPC lines of
   `data/train.jsonl` — a label per street (`none` / `backdoor` / `flush_draw` /
   `flush_made`) coming from `pokerlm.flushcorpus.label.color_taxonomy` (pure suit
   counting, the ground-truth function of the flush corpus — never an LLM), attached to the position of the
   last board token of each street.
3. The training text stays **byte for byte** that of `data/train.jsonl` (no invented
   hand, no invented action, no new token, `VOCAB_SIZE` intact at 152);
   only an `aux` field is added to the JSONL lines, and an auxiliary loss (λ = 1.0, fixed here,
   never touched again) is added to the LM loss during the retraining of the "treated" arm.

## 1. The figures that constrain everything

Everything was measured on this repository on 2026-08-08 (commands: `wc -l`, `grep -c`, artefacts of
`checkpoints/pokerlm-reference.summary.json`), never assumed.

| Quantity | Value |
|---|---|
| Lines of `data/train.jsonl` | 5,760,000 |
| Target tokens per line (measured, `summary.json`) | 21.10 |
| Total mass of the corpus in target tokens | ≈ 121.55 M |
| Reference run: steps × batch | 88,850 × 32 = 2,843,200 line draws |
| Tokens seen by the run | 59,966,536 (≈ 49.4% of the corpus mass) |
| Expected draws **per line** of the corpus | ≈ 0.49 |
| Lines with `[FLOP]` (grep) | 3,472,192 (60.3%) |
| Lines with `[TURN]` (grep) | 2,360,874 (41.0%) |
| Lines with `[RIVER]` (grep) | 1,694,460 (29.4%) |
| **End-of-street positions (candidates for the aux label)** | **7,527,526** = 6.19% of target tokens |
| Flush corpus — **ceiling measured when the corpus was extended** | **5,000 situations** (10% novelty on the last slice, stop at saturation; $0.0869 cumulated — **structural** ceiling, not a budget one) |
| Flush corpus at 5,000 situations, as a % of lines | **0.087%** (≈ 0.087% of the tokens seen at natural weight) |

Flop textures (analytical, to be cross-checked against `flush-corpus --stats`, which measures the same
thing on the flush corpus): P(rainbow) = 39.8%, P(two-tone) = 55.1%, P(monotone) = 5.2%.
Of the 3,472,192 flops in train, the corpus therefore contains ≈ 1.91 M two-tone flops and
≈ 180,000 monotone flops; the reference run drew ≈ 49% of them, i.e. **≈ 940,000 two-tone flops
and ≈ 89,000 monotone flops actually seen** — for a flush interaction measured
at **+0.0005**, a true zero (`docs/8-what-it-sees-of-the-board.md` §6-§7).

**Real** flushes already seen with their true outcome: 604,785 verifiable showdowns in
train (× 2 lines), and P(flush over 7 cards) ≈ 3.0% → **≈ 37,000 lines where the hero
holds a real flush, with its authentic `[WIN]`/`[LOSE]`**. That is ≈ **7.4 times** the
entire flush corpus (capped at 5,000) — already in train, already seen, and the model learned
nothing from it.

## 2. The cost of oversampling — and what it costs

The starting hypothesis reasoned on 20,000 situations; the corpus extension **measured the real
ceiling**: the corpus saturates by deduplication at **5,000 situations** (last slice: 500
new out of 5,000 requested, 10% novelty, far below the stop threshold of 40%;
adding money does not produce more diversity). The costing below is therefore
done on 5,000 — the oversampling factor is **4× larger** than the starting
hypothesis, on a corpus 4× smaller. If 5,000 lines coming from the corpus are concatenated
(routes (a) or (b)):

| Target as a % of tokens seen | Line-equivalents to inject | Draws over the 5,000 | Views per line (vs 0.49 natural) |
|---|---|---|---|
| 0.087% (natural weight) | 5,000 | ≈ 2,500 | 0.49 (×1) — undetectable by construction |
| 5% (floor threshold of detectability) | ≈ 303,000 (**×60.6 copies**) | ≈ 142,000 | ≈ 28.4 (**×57.6**) |
| 10% (robust target against an installed zero) | ≈ 640,000 (**×128 copies**) | ≈ 284,000 | ≈ 56.9 (**×115**) |

The 5% threshold is a **necessary, not sufficient** floor: below it, the signal stays
marginal among dominant gradients (rank, street grammar); above it, nothing
changes the **nature** of the channel (see § 3). What the factor costs:

- **Near-certain memorisation.** 5,000 lines × ~21 tokens ≈ **105,000 tokens of unique
  content** for 2,737,536 parameters (≈ **26 parameters per unique token**). At 28-57
  exposures per line against 0.49 for the rest of the corpus, the solution that minimises the
  loss on these lines is **rote memorisation**, not a suit-counting circuit.
- **And memorisation does not count.** The probe (`pokerlm/postflop.py`) queries
  **constructed** card combinations, absent from the repeated set: a model that memorised
  the 20,000 lines answers there exactly as before. The pre-registered criterion
  therefore **cannot** be satisfied by this mechanism — oversampling pays its cost
  in overfitting without buying a single point of measurement.

## 3. Named answer to the objection "the model has already seen flushes"

The objection (hard fact no. 3): the ACPC corpus already contains two-tone and monotone boards
in large numbers, the model learned nothing from them — "more of the same" is
the least plausible hypothesis. **It is correct, and it is quantified above**:
≈ 940,000 two-tone flops, ≈ 89,000 monotone flops, ≈ 37,000 real flushes at showdown,
seen by the reference run — flush interaction: +0.0005, a true zero.

What the objection establishes precisely: the problem is **not exposure** (flush data
is abundant), it is **the objective**. With next-token prediction on a complete hand, the suit
influences the target only through an **indirect** channel: flush → hand strength → bot
decision → next token. This channel is diluted (a handful of action tokens per line), noisy
(the bots also bet their pairs, bluff, etc.) and competes with cheaper shortcuts
(rank explains far more of the variance of actions). Building a "count the
suits over 7 cards" circuit costs a lot of capacity for a marginal loss gain: the
gradient never paid for this circuit, at any exposure frequency — that is the meaning of the true
zero of chapter 8.

**Why the chosen route escapes the objection**: it does not add more of the same, it
**changes the objective on these positions**. At the end of each street, a supervised
target asks for **exactly** the missing computation — "how many cards of the same
suit among the cards seen?" — and nothing else can reduce this loss: the auxiliary head
is **linear**, it cannot count by itself, so the separability of the 4
classes must exist in the hidden state of the trunk. The channel becomes **direct** (cards →
class), **dense** (7,527,526 positions, 6.19% of target tokens — ≈ 3.7 M gradient updates per run, ≈ **71 times** the token mass of the flush corpus concatenated at natural weight) and
**without repetition** (each position is seen ~0.49 times, like the rest of the corpus: zero
oversampling, zero possible memorisation — the label varies with the cards of
each real hand).

The **ceiling measured when the corpus was extended** (5,000 situations, saturation by deduplication)
reinforces this architecture instead of weakening it: the chosen route is **structurally
independent of the size of the flush corpus** — its training signal grows with the
5,760,000 real hands, not with the 5,000 generated situations. The same ceiling, applied
to routes (a)/(b), brings their repetition factor to ×58-×115 (§ 2): it kills them a
second time.

What the objection retains against the chosen route, and which we accept: supervision installs
**perception**, not necessarily **behaviour** (see § 8, risk no. 1). That is
precisely what the pre-registered criterion will measure, and what the diagnostic
instrument `aux-eval` (§ 7.4) will make it possible to tell apart at verdict time.

## 4. The routes weighed

- **(a) Oversample real ACPC hands with a suit texture** — rejected. It is
  literally "more of the same": the same lines, the same indirect channel, already
  seen ≈ a million times (§ 1). The table in § 2 quantifies the cost (×14-29 of relative
  exposure, memorisation) for an unchanged learning mechanism. On top of that comes a
  distortion of the learned policy: over-representing flush spots warps the
  distribution of actions everywhere else.
- **(b) Synthesise CPN lines from the corpus situations** — rejected. It combines
  the defects of (a) (scale: 5,000 lines = 0.087%, § 2; indirect channel unchanged) with
  a flaw of its own: **inventing the decision** (hard fact no. 1). There is no generator of
  synthetic hands in the pipeline; a hand-written action policy ("bet if
  flush") would become the learned behavioural truth — and its regular signature makes
  memorisation even easier. Even perfectly executed, it would add only
  **one seventh** of the ≈ 37,000 real flushes already seen without effect — and the saturation
  ceiling measured when the corpus was extended forbids generating more.
- **(c) Supervised suit-category signal** — **retained**, in its only variant that
  breaks nothing: the **auxiliary head**. The "new token in the stream" variant
  is rejected: any new token changes `VOCAB_SIZE` (152, pinned in `docs/1-…` and
  `docs/9-…`, fences `python -m pokerlm tokens`), breaks the shape of the embeddings of the
  reference checkpoint `checkpoints/pokerlm-reference.pt`, hence the comparability
  before/after; and a class token inserted in the lines would pollute the CPN grammar
  that five chapters re-measure. Repurposing dead tokens (`suited`, `offsuit`,
  `paired`) would avoid the vocabulary change but not the pollution of the stream. The
  auxiliary head has none of these costs: vocabulary intact, stream intact, head ignored by
  all existing probes.
- **(d) Requalify the corpus as an evaluation set** — **retained for the corpus**, with
  route (c) as the replacement training signal (the problem statement explicitly provides for
  "the training signal coming from elsewhere"). The flush corpus is more
  valuable in evaluation than in training: its balanced distribution by street × target
  (imposed by `coverage_batches()`, impossible under natural deals where
  `flush_made` on the flop weighs 0.2%) and its ground-truth labels (C evaluator + pure counting)
  make it exactly the perception test set that the verdict will need
  to interpret the behavioural verdict.

## 5. What the route does to the "no actions" problem (hard fact no. 1)

It **dissolves** it instead of working around it: no action is ever invented, because
no line is ever synthesised. The training token stream of the treated arm
is **byte-for-byte identical** to `data/train.jsonl` (invariant I1, § 7.3); the
auxiliary supervision attaches to positions of this real stream, and its label is
a deterministic function of the cards of the line itself. The model learns no decision
that does not come from the ACPC bots.

## 6. Hard constraints — checked one by one

- **Vocabulary**: `pokerlm/lang/vocab.py` **untouched**, `VOCAB_SIZE` stays 152. The
  fences `python -m pokerlm tokens` (`docs/1-the-language.md`) stay true. The shape of the embeddings of the
  reference checkpoint is preserved; the auxiliary head is an **optional, separate** module
  (`ModelConfig.aux_classes = 0` by default → parameter count of the default model
  unchanged, `tests/test_model.py::test_parameter_count` intact).
- **Write prohibitions**: `data/{train,val,test}.jsonl` are never opened for
  writing (the converter reads train.jsonl and writes **elsewhere**); `runs/**`,
  `pokerlm/{table,ui}/**`, `pokerlm/validity.py` untouched. The md5 sums of `docs/0-…` §7
  stay true (invariant I2).
- **Leakage impossible by construction**: the route adds **no new text** — the
  multiset of the `text` fields of the augmented corpus is exactly that of `data/train.jsonl`
  (invariant I1). `train.py::check_no_leak` compares texts: same texts → same
  guarantees as the reference run. The aux labels are functions of the cards of the
  line: nothing from `val.jsonl` enters anywhere.
- **Path of the augmented corpus**: `data/anti-flush-blindness/train-aux.jsonl` — **outside
  `data/token-maxing/**`**. Checked on 2026-08-08:
  `git check-ignore -v data/anti-flush-blindness/train-aux.jsonl` →
  `".gitignore:10:*.jsonl"` — the file (~1.5-1.7 GB expected) is **not versionable**,
  the exception `!data/token-maxing/**/*.jsonl` does not apply here. The conversion pastes
  this proof back into its report.
- **check-docs**: no file of `docs/` is modified; the fences that pin
  `pytest` outputs are `tests/test_data.py` (`docs/0-the-data.md`), `tests/test_train.py` (`docs/5-training.md`) and
  `tests/test_validity.py` (`docs/6-generation.md`, two fences + a total of "47 tests" in a table) —
  **no new test goes into these three files**; every test of the decision and of the conversion lives in **new** files (`tests/test_flushcorpus_auxsignal.py`, then
  `tests/test_train_aux.py`, `tests/test_model_aux.py`). The training runs
  go into `runs-anti-flush-blindness/` (never `runs/`), in accordance with the protocol.

## 7. Exact specification for the conversion

The conversion implements **this, as is**. If a point is infeasible, it stops and
escalates — it does not re-decide.

### 7.1 Files concerned

`pokerlm/flushcorpus/auxsignal.py` (extension of the module delivered with the decision),
`pokerlm/flushcorpus/auxeval.py` (new), `pokerlm/model.py`, `pokerlm/train.py`,
`pokerlm/__main__.py` (subcommands `aux-data`, `aux-eval`),
`tests/test_train_aux.py` + `tests/test_model_aux.py` (**new** files; extension of
`tests/test_flushcorpus_auxsignal.py` allowed), `data/anti-flush-blindness/REPORT-augmented-corpus.md`.
These paths do not appear in the protocol's read-only list; the three test files
pinned by fences (§ 6) are **forbidden to add to**.

### 7.2 Converter — `python -m pokerlm aux-data`

- **Input**: `data/train.jsonl` (read-only). **Output**:
  `data/anti-flush-blindness/train-aux.jsonl`.
- **Transformation**: for each line, in order, `build_aux_row()`
  (`pokerlm/flushcorpus/auxsignal.py`, delivered): all the original fields preserved
  (`text` byte for byte, `src`, `hand_id`, `seat`) + `aux` field =
  `{street: class}` for the streets present, computed by
  `street_taxonomies()`/`color_taxonomy()`. Line without a board → `aux: {}` (legitimate,
  silent). Malformed line → `aux: {}` + **WARN** counted and reported at the end of the run —
  never cast, never deleted (the count and order of the lines are an invariant).
- **Streaming** (line by line, never all in memory), **deterministic** (no timestamp,
  no randomness), hence **idempotent**.

### 7.3 Testable invariants (real assertions in the conversion tests)

- **I1 — stream identity**: 5,760,000 lines in the output, order preserved, and the sha256 of the
  concatenation of the `text` fields of the output equals that of the input (streaming computation).
- **I2 — integrity of the protected files**: `md5sum data/{train,val,test}.jsonl` identical before and
  after (to the values of `docs/0-the-data.md` §7).
- **I3 — mechanical validity**: `validate_aux_row()` = 0 errors on a systematic
  sample (1 line out of 1,000, i.e. 5,760 lines): closed vocabulary, prefix-closed
  streets, **monotone severity**, token/position alignment, 0 `[UNK]`.
- **I4 — exact volume**: total labelled positions = **7,527,526** (FLOP 3,472,192,
  TURN 2,360,874, RIVER 1,694,460). Provenance: **count actually executed on the
  complete file** — `grep -c '\[FLOP\]' data/train.jsonl` (likewise `[TURN]`, `[RIVER]`),
  never an extrapolation from a sample; re-executed identically just before the commit of
  this decision (same three counts, sum 7,527,526, over 5,760,000 lines). A tag
  appears at most once per line, hence one position per tag present. The conversion
  **first recounts with the same command** (the corpus might have changed under it), then
  checks that its converter lands exactly on these counts — a malformed line
  would lower the labelled count (expected: 0). Any discrepancy ⇒ **stop and escalate**.
- **I5 — idempotence**: two executions → files identical to the byte (sha256).
- **I6 — non-versionability**: `git check-ignore -v data/anti-flush-blindness/train-aux.jsonl`
  returns the `*.jsonl` rule; output pasted into the report; the file is never staged.
- **I7 — error case**: a fabricated malformed line goes through the converter with
  `aux: {}` + WARN (dedicated test).
- **% of tokens seen** (report): 7,527,526 / 121,553,280 = **6.19%** of target tokens
  carry direct supervision; ≈ 3.72 M supervised positions per run (49.4% of
  draw). A discrepancy of more than an order of magnitude ⇒ stop and escalate.

### 7.4 Model and training

- **`pokerlm/model.py`**: `ModelConfig` gains `aux_classes: int = 0` (default 0 → no
  change for everything existing; old checkpoints, whose config does not carry the
  field, load through the dataclass default). If `aux_classes > 0`:
  `self.aux_head = nn.Linear(dim, aux_classes)`. `forward(inputs, targets=None,
  aux_targets=None, aux_weight=0.0)` — backward-compatible; if `aux_targets` is provided and the
  head is present: `loss = loss_lm + aux_weight * F.cross_entropy(aux_logits, aux_targets,
  ignore_index=-100)`. The head is **never** consulted by `next_token_probs`/the probe.
- **`pokerlm/train.py`**:
  - `load_split()` reads the optional `aux` field (absent → `None`). **Automatic
    activation**: if at least one line of the loaded train carries `aux`, the auxiliary signal
    is active (explicit message printed at startup, with the count of positions); otherwise
    training strictly identical to the existing one. No flag needed: the **treated** arm
    is `--train-path data/anti-flush-blindness/train-aux.jsonl`, the **control** is
    `--train-path data/train.jsonl`, exactly as the reproduction recipe (`VERDICT.md`) writes them.
  - Tokenisation: for each line with `aux`, positions computed by
    `analyze_cpn()` (delivered module — **post-`preprocess`** positions, `[BOS]` offset,
    verified aligned by the tests) → list `[(pos, AUX_CLASS_TO_ID[class])]` per hand.
  - Batch: variant of `make_batch` (new function — `pokerlm/ablation.py` is not
    modified) that additionally fills `aux_targets[B, W]` with `IGNORE_INDEX` everywhere except
    `aux_targets[row, pos] = class` (the layout `inputs = hand[:-1]` makes every position
    `pos ≤ len(hand) − 2` usable — guaranteed by `validate_aux_row`).
  - **`AUX_LOSS_WEIGHT = 1.0`**: module constant, documented, **fixed here and never
    touched again afterwards** (no post-hoc tuning — same discipline as the pre-registered
    criterion). Selection of `best.pt`: **unchanged**, on the **LM** val loss alone
    (`val.jsonl` carries no aux; comparability with the reference 1.2402/1.2506 is
    preserved: same texts, same steps — `estimate_steps` returns 88,850 —, same metric).
  - `metrics.csv` of the new runs: `aux_loss` column in addition (empty if inactive);
    `summary.json`: fields `aux_active`, `aux_positions_total`, `aux_loss_final`. The
    artefacts of `checkpoints/pokerlm-reference.*` are not touched — the `awk` fences stay
    true.
- **Smoke test** (`tests/test_train_aux.py`): a CPU mini-run (`--fast` pattern, ~200
  lines, a few steps) on a small fabricated aux file: the aux loss **goes down**, the
  same run on a file without an `aux` field activates nothing, and the checkpoint produced
  reloads (`load_model`) and answers `next_token_probs` as before.

### 7.5 Diagnostic instrument — `python -m pokerlm aux-eval` (outside the criterion)

`aux-eval --checkpoint <ckpt> --corpus data/token-maxing/flush-corpus.jsonl`: for each
situation (lines other than `_summary`), builds the CPN prefix following the conventions of chapter 8 —
`[NLH] [CASH] [200BB] [HU] [HERO] BB <h1> <h2> [PREFLOP] c c [FLOP] b1 b2 b3`, extended
with `x x [TURN] b4` then `x x [RIVER] b5` depending on the street — reads the argmax of the **auxiliary
head** at the position of the last board card, and compares it with the `taxonomy` field
of the situation (ground truth already set by `label.py`). Reports overall accuracy, per class,
and a confusion matrix. Pure, no network, CPU is enough. On a checkpoint without a head
(`aux_classes = 0`, e.g. the reference), the command **refuses with a clear message**.

**Role**: to tell apart at verdict time the two possible failure modes ("perception never
installed" vs "perception installed but not wired to behaviour"). It is **not**
a success criterion: the criterion of the study remains exclusively that of
`PRE-REGISTERED-CRITERION.md`, which is not modified.

### 7.6 Training (reminder)

Treated: `python -m pokerlm train --train-path data/anti-flush-blindness/train-aux.jsonl
--val-path data/val.jsonl --out-dir runs-anti-flush-blindness --seed 0 --device cuda`.
Control: identical with `--train-path data/train.jsonl`. Nothing else. Expected number of steps:
88,850 in both arms (same texts). The n_params of the treated arm exceeds that of the
control by `(dim + 1) × 4` (the head) — to be recorded in the report; the parameters of the LM path
are identical.

## 8. Residual risks — accepted, not hidden

1. **Perception ≠ behaviour.** Supervision forces the trunk to make the 4 classes
   linearly separable at the end of each street; the wiring of this representation
   to the action logits remains the responsibility of the LM gradient, on the natural correlation
   (the bots bet their flushes). The mechanistic hypothesis of the route: the model never
   built the detector because the indirect channel did not pay for the cost of the circuit — with the
   detector offered, the wiring alone is a much smaller learning problem, of the
   same order as the rank→aggression wiring it has already achieved (+0.0845). If this
   hypothesis is false, the pre-registered criterion will return a quantified negative verdict — a
   result foreseen by the study — and `aux-eval` will say which of the two stages broke.
2. **Multitask interference.** λ = 1.0 may shift the LM val loss (reference: 1.2402
   sampled / 1.2506 complete). Measured at training time, compared with the control; no re-tuning.
3. **One seed per arm** — a limit already recorded by the protocol (limit (a) of the verdict).

## 9. The local pre-test (delivered with this decision)

- **Location**: `pokerlm/flushcorpus/auxsignal.py` — chosen over `pokerlm/bench/` for two
  reasons: (1) the converter reuses these functions **as its core**
  (`analyze_cpn`, `street_taxonomies`, `build_aux_row`, `validate_aux_row` — not
  throwaway code); (2) `pokerlm/bench/` carries the pre-registered measurement harness, which must not
  be modified — collision avoided.
- **Tests**: `tests/test_flushcorpus_auxsignal.py`, 19 tests, expectations computed by hand
  (including the verified trap: the sizings `r 3 x`/`b 2.5 x` merge at pre-processing and
  shift the positions — alignment is checked on the sequence actually tokenised).
- **Command executed** (no network, no GPU, `data/train.jsonl` read-only):

```
$ python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl
lines read (train.jsonl, read-only)   : 300
lines with at least one aux label     : 208
lines without board (empty aux, legit): 92
construction warnings (malformed)     : 0
mechanical validation errors          : 0

positions labelled per street:
  FLOP   208
  TURN   134
  RIVER  100

breakdown street/class:
  FLOP/backdoor          65
  FLOP/flush_draw        13
  FLOP/none              130
  RIVER/backdoor         58
  RIVER/flush_draw       20
  RIVER/flush_made       7
  RIVER/none             15
  TURN/backdoor          58
  TURN/flush_draw        23
  TURN/flush_made        1
  TURN/none              52

verdict: ALL LINES ARE WELL FORMED
```

300 lines ≥ 200 required, all well formed: tokens of the existing vocabulary (0 `[UNK]`),
valid CPN structure, labels re-derived and positions aligned on the tokenised
sequence. The breakdown confirms § 1 in passing: `flush_made` on the flop is
**not to be found** under natural deals (0/208 here, ≈ 0.2% expected) — which is exactly
why the flush corpus, balanced by construction, is worth more in evaluation than in
training.

- **Excerpt of 5 lines produced** (the `text` field is the real ACPC line, intact):

```json
{"aux": {"FLOP": "none", "RIVER": "none", "TURN": "none"}, "hand_id": "1", "seat": 0, "src": "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.Tartanian3.Tartanian3RM.match22fwd.phhs", "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah 5d [PREFLOP] c c [FLOP] 5h 2s 2c x b 2 x c [TURN] 8d x x [RIVER] 8c x x [SHOWDOWN] [WIN]"}
{"aux": {"FLOP": "none", "RIVER": "none", "TURN": "none"}, "hand_id": "1", "seat": 1, "src": "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.Tartanian3.Tartanian3RM.match22fwd.phhs", "text": "[NLH] [CASH] [200BB] [HU] [HERO] SB 4d Jh [PREFLOP] c c [FLOP] 5h 2s 2c x b 2 x c [TURN] 8d x x [RIVER] 8c x x [SHOWDOWN] [LOSE]"}
{"aux": {"FLOP": "none", "RIVER": "backdoor", "TURN": "backdoor"}, "hand_id": "2", "seat": 0, "src": "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.Tartanian3.Tartanian3RM.match22fwd.phhs", "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB Qs Jc [PREFLOP] c c [FLOP] 2h 4s 7c x x [TURN] 3c x x [RIVER] 7d x x [SHOWDOWN] [LOSE]"}
{"aux": {"FLOP": "none", "RIVER": "none", "TURN": "none"}, "hand_id": "2", "seat": 1, "src": "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.Tartanian3.Tartanian3RM.match22fwd.phhs", "text": "[NLH] [CASH] [200BB] [HU] [HERO] SB Th Ks [PREFLOP] c c [FLOP] 2h 4s 7c x x [TURN] 3c x x [RIVER] 7d x x [SHOWDOWN] [WIN]"}
{"aux": {"FLOP": "backdoor"}, "hand_id": "4", "seat": 0, "src": "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.Tartanian3.Tartanian3RM.match22fwd.phhs", "text": "[NLH] [CASH] [200BB] [HU] [HERO] BB 8s Ts [PREFLOP] c c [FLOP] 9d 6s 3h x b 2 x f [SHOWDOWN] [LOSE]"}
```

## 10. Next steps

The ceiling of the corpus extension (5,000 situations, structural saturation) was built into this
costing: it definitively condemns any route where the flush corpus would be the
**training signal** (§ 2: ×58-×115 of relative exposure just to be detectable), but
it does not affect the chosen route, whose signal grows with the 5,760,000 real hands. In the
role of **perception evaluation**, 5,000 situations balanced by street × target
are amply sufficient (≈ 556 per coverage cell, tight CIs on a per-class accuracy).

**The conversion, the training and the measurements are applicable** — the specification of § 7 can be implemented
as is, touching only the files listed in § 7.1 (neither `pokerlm/model.py` nor
`pokerlm/train.py` appears in the protocol's read-only list), without touching the vocabulary, the docs, the protected
splits or `runs/**`. The acceptance criteria remain **unchanged**;
the flush corpus now plays the role of perception evaluation set (`aux-eval`,
diagnostic outside the criterion), and the success criterion of the study remains exclusively the
pre-registered behavioural criterion, control included. A negative verdict on this
criterion, with a perception measurably installed by `aux-eval`, would be a
first-rate publishable result: it would locate the flush blindness in the **perception→decision
wiring**, not in the perception.
