# REPORT-augmented-corpus — conversion of the auxiliary flush signal

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests). In the console excerpts only the labels are translated, to those of the English command-line output; every figure is the recorded one.

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files are versioned there) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` of step 3 of `VERDICT.md` (the timestamps cited here will then differ; the measurements in this document are not rewritten).

- **Step**: corpus conversion (flush-blindness study).
- **Date**: 2026-08-08.
- **Implements**: `data/anti-flush-blindness/DECISION-conversion.md` § 7, as it stands.
- **Status**: augmented corpus produced, all invariants I1-I7 verified.

## 1. Exact command to regenerate the corpus

```
$ python -m pokerlm.flushcorpus.auxsignal --full
```

Default paths (module `pokerlm/flushcorpus/auxsignal.py`): input
`data/train.jsonl` (**read-only**), output
`data/anti-flush-blindness/train-aux.jsonl`. Explicit equivalent:

```
$ python -m pokerlm.flushcorpus.auxsignal --full \
    --train-path data/train.jsonl \
    --out data/anti-flush-blindness/train-aux.jsonl \
    --validate-stride 1000
```

Measured duration: **1 min 35 s** (quiet machine, CPU only, no GPU, no
network). Deterministic: two runs produce the same file byte for byte
(invariant I5, proved on a fixture by `tests/test_train_aux.py`, and verified
implicitly here by re-running the recount of § 3 in
`tests/test_train_aux.py::TestI4ReferenceCountsCitedByTheDecision::test_convert_full_on_the_real_file_lands_exactly_on_i4`,
which replays `convert_full()` on the real file in a temporary directory
and lands on the same counts).

## 2. Output of the command (actual run)

```
lines read (train.jsonl, read-only)   : 5760000
lines with at least one aux label     : 3472192
lines without board (empty aux, legit): 2287808
warnings (malformed lines, kept)      : 0

positions labelled per street:
  FLOP   3472192
  TURN   2360874
  RIVER  1694460
  TOTAL  7527526

sha256(text) input  : 46d5efc3d21f5dfe22564859a902f3967316885c0d64208a1957660db0614339
sha256(text) output : 46d5efc3d21f5dfe22564859a902f3967316885c0d64208a1957660db0614339
stream identity (I1): OK
output written to   : data/anti-flush-blindness/train-aux.jsonl

mechanical validation: 5760 lines checked (1/1000), 0 error(s)

verdict: OK
```

File produced: `data/anti-flush-blindness/train-aux.jsonl`, **1,630,682,857
bytes** (≈ 1.52 GiB — within the 1.5-1.7 GB range announced by the
decision), **5,760,000** lines (`wc -l`, equal to `EXPECTED_TRAIN_LINES`).

## 3. Invariant I4 — exact volume, recounted twice

Recount run **before** the conversion, with the same command as the
sizing in the conversion decision (`grep -c`, never an extrapolation from a sample):

```
$ grep -c '\[FLOP\]'  data/train.jsonl   → 3472192
$ grep -c '\[TURN\]'  data/train.jsonl   → 2360874
$ grep -c '\[RIVER\]' data/train.jsonl   → 1694460
$ python3 -c "print(3472192+2360874+1694460)"   → 7527526
```

Counts **identical** to those hardened by `DECISION-conversion.md` § 1 and
§ 7.3 (I4 = 7,527,526 = FLOP 3,472,192 + TURN 2,360,874 + RIVER 1,694,460).
No difference: no stop, no escalation needed.

Second recount, **by the converter itself** (`convert_full()`, output of
§ 2 above, and replayed a third time in `tests/test_train_aux.py`
on a temporary directory so as never to depend on the output already
produced): `positions_by_street = {FLOP: 3472192, TURN: 2360874, RIVER:
1694460}`, total 7,527,526 — **exactly** identical to the two `grep`
recounts, no malformed line (0 warnings over the 5,760,000 real
lines).

## 4. % of tokens seen, compared with the decision's sizing

- Total mass of the corpus in target tokens (measured during the conversion decision,
  `checkpoints/pokerlm-reference.summary.json`): 121,553,280 (5,760,000 lines ×
  21.10 target tokens/line).
- Labelled positions (I4): 7,527,526.
- **% of tokens seen**: 7,527,526 / 121,553,280 = **6.19%**.

**Comparison with the sizing of `DECISION-conversion.md`**: the decision
announced exactly 7,527,526 positions and 6.19% (§ 1, § 7.3) — the count
measured here on the real converter **coincides exactly** with the
decision's sizing, a zero difference. Far below the "one order of
magnitude" threshold that would have required a stop and an escalation.

## 5. Invariant I2 — integrity of the three protected files

```
$ md5sum data/train.jsonl data/val.jsonl data/test.jsonl   # BEFORE the conversion
03c75d800294b191a606ee1e864e2948  data/train.jsonl
df63660c5afb5d41282ae09c9134a2ac  data/val.jsonl
4e5cbe43ec0a7a3eb94cb06f8869a3bd  data/test.jsonl

$ python -m pokerlm.flushcorpus.auxsignal --full   # the conversion itself

$ md5sum data/train.jsonl data/val.jsonl data/test.jsonl   # AFTER the conversion
03c75d800294b191a606ee1e864e2948  data/train.jsonl
df63660c5afb5d41282ae09c9134a2ac  data/val.jsonl
4e5cbe43ec0a7a3eb94cb06f8869a3bd  data/test.jsonl
```

**Identical to the byte, before and after**, and identical to the values pasted
in `docs/0-the-data.md` § 7. `data/train.jsonl` is never opened for
writing by the converter (`convert_full()` opens it only in read
mode, `open(..., "r"/default)`); `data/val.jsonl` and `data/test.jsonl` are
not even referenced by this module.

## 6. Invariant I6 — the augmented corpus cannot be versioned

```
$ git check-ignore -v data/anti-flush-blindness/train-aux.jsonl
.gitignore:10:*.jsonl	data/anti-flush-blindness/train-aux.jsonl
```

The `*.jsonl` rule of `.gitignore` catches the path; the exception
`!data/token-maxing/**/*.jsonl` does not apply (the path is not under
`data/token-maxing/`). The file (~1.52 GB) has **never** been, and never will be,
added to a commit.

## 7. Invariants I1, I3, I5, I7 — proofs

- **I1 (stream identity)**: sha256 of the concatenation of the `text` fields,
  computed in streaming during the conversion, input = output (§ 2). Reconfirmed
  independently on a fixture by `tests/test_train_aux.py::TestConvertFull::
  test_i1_byte_for_byte_identity_of_the_text_field` (re-reading the output
  file, line-by-line comparison with the input file).
- **I3 (mechanical validity, systematic sample)**: `validate_sample()`
  on `train-aux.jsonl`, 1 line in 1000 → **5,760 lines checked, 0
  errors** (§ 2). Function tested on a fixture by
  `tests/test_train_aux.py::TestValidateSample`.
- **I5 (idempotence, to the byte)**:
  `tests/test_train_aux.py::TestConvertFull::
  test_i5_idempotence_two_runs_same_file_byte_for_byte` — two
  runs of `convert_full()` on the same fixture produce files
  identical in sha256 and to the byte (`Path.read_bytes()`). The converter
  writes no timestamp and no randomness anywhere, so this fixture guarantee
  carries over to the real file.
- **I7 (error case)**:
  `tests/test_train_aux.py::TestConvertFull::
  test_i7_error_case_malformed_line_discarded_with_warn_never_silent_cast`
  — a fabricated line (flop truncated to 2 cards) goes through the converter
  with `aux: {}` and an explicit warning (counted, never silent),
  the line is **never deleted** and the run is never interrupted.

## 8. No train/val leak, on the produced corpus

`pokerlm/train.py::check_no_leak` compares `train_texts`/`train_srcs` with
`val_texts`/`val_srcs` and raises an `assert` on any overlap. Replayed here
with `load_split()` on `data/anti-flush-blindness/train-aux.jsonl` (the
**produced** corpus, not just `data/train.jsonl`) against `data/val.jsonl`:

- `tests/test_train_aux.py::TestNoLeakOnTheProducedCorpus::
  test_check_no_leak_does_not_raise_on_train_aux_vs_val` — `check_no_leak()`
  does not raise, and the textual intersection `set(train_texts) &
  set(val_texts)` is explicitly checked to be empty.

This follows directly from invariant I1: the `text` field of the augmented
corpus is, by construction, the exact multiset of `data/train.jsonl` —
no new text exists, so the guarantees already established by
`pokerlm/data/build.py::build()` (see `docs/0-the-data.md` § 6) hold
unchanged.

## 9. Scope touched by this step

- `pokerlm/flushcorpus/auxsignal.py` — extension: `convert_full()`,
  `validate_sample()`, `sha256_file()`, `format_conversion()`,
  `ConversionStats`, constants `DEFAULT_TRAIN_AUX_PATH` /
  `EXPECTED_POSITION_COUNTS` / `EXPECTED_POSITIONS_TOTAL` /
  `EXPECTED_TRAIN_LINES`, and the `--full` CLI mode. The core delivered by the
  conversion decision (`analyze_cpn`, `street_taxonomies`, `build_aux_row`,
  `validate_aux_row`) is **reused as it stands**, unmodified.
- `pokerlm/model.py` — `ModelConfig.aux_classes` (default 0), optional
  `PokerGPT.aux_head`, `forward(..., aux_targets=None, aux_weight=0.0)`,
  `PokerGPT.aux_logits()` (separate method, pure inference). Detail § 11.1.
- `pokerlm/train.py` — `AUX_LOSS_WEIGHT`, `load_aux_field()`,
  `build_aux_targets()`, `make_batch_aux()` (new, `ablation.py` not
  modified), wiring in `train()`/`run()` (automatic activation, `aux_loss`
  column, `aux_active`/`aux_positions_total`/`aux_loss_final` fields of the
  summary). Detail § 11.2.
- `pokerlm/flushcorpus/auxeval.py` (new) — diagnostic instrument
  `aux-eval`, **outside the criterion**. Detail § 11.3.
- `pokerlm/__main__.py` — subcommands `aux-data` and `aux-eval`. Detail
  § 11.3.
- `tests/test_train_aux.py` (new, then extended) — 25 tests: exact counts
  on a hand-computed fixture, line order/count preserved, stream identity
  (I1), non-writing of the source file (I2), idempotence to the byte (I5),
  error case (I7), systematic sample (I3), I4 constants + recounts on the real
  file (skipped if absent), non-versionability (I6), no leak on the produced
  corpus, plus (widened scope) `load_aux_field`/`build_aux_targets`/`make_batch_aux`
  and 2 `run()` integration tests treated/control (skipped if the produced
  corpus is absent).
- `tests/test_model_aux.py` (new) — 12 tests: default unchanged (2,737,536
  parameters, no head), a checkpoint without the head loads, exact parameter
  delta, combination of the losses, explicit error without a head,
  checkpoint round trip.
- `data/anti-flush-blindness/REPORT-augmented-corpus.md` (this file).

`data/{train,val,test}.jsonl`, `runs/**`, `pokerlm/table/**`,
`pokerlm/ui/**`, `pokerlm/validity.py`: untouched (§ 5, § 6 above, and
§ 11 below for the explicit check of `pokerlm ui --help`).

**Scope correction (same day)**: the first draft of this report
excluded `pokerlm/model.py`, `pokerlm/train.py` and the `aux-data`/`aux-eval`
subcommands of `pokerlm/__main__.py`, relying on a
scope narrower than the complete specification § 7.1 of the
decision. That scope was corrected: without the model/training
wiring, training would have produced a "treated" arm
strictly identical to the control (`aux` field read and ignored) — a
plumbing failure disguised as a scientific verdict. § 11 documents what was
added to close this gap.

## 10. What training needs to know

- **Exact path of the augmented corpus**: `data/anti-flush-blindness/train-aux.jsonl`
  (unversioned — to be regenerated locally before any training that
  depends on it).
- **Command that regenerates it**: `python -m pokerlm aux-data` (equivalent:
  `python -m pokerlm.flushcorpus.auxsignal --full`), ~1 min 35 s, CPU only,
  deterministic.
- In addition to the original fields (`text`, `src`, `hand_id`,
  `seat`), the file carries an `aux: {street: class}` field for the 3,472,192 lines that have
  at least one board; `aux: {}` for the 2,287,808 lines without a board (preflop
  folds, legitimate).
- **Treated command** (§ 7.6 of the decision, now executable as
  it stands):
  ```
  python -m pokerlm train --train-path data/anti-flush-blindness/train-aux.jsonl \
      --val-path data/val.jsonl --out-dir runs-anti-flush-blindness --seed 0 --device cuda
  ```
  Automatically activates the auxiliary signal (presence of the `aux` field),
  builds a model with 2,738,304 parameters (2,737,536 + 768 for the head),
  trains with `aux_weight=AUX_LOSS_WEIGHT=1.0`.
- **Control command** — strictly identical, only `--train-path`
  changes:
  ```
  python -m pokerlm train --train-path data/train.jsonl \
      --val-path data/val.jsonl --out-dir runs-anti-flush-blindness --seed 0 --device cuda
  ```
  Activates nothing (no `aux` field in `data/train.jsonl`), model with
  2,737,536 parameters — unchanged.
- Selection of `best.pt`: **LM-only** val loss in both arms
  (`val.jsonl` never carries an `aux` field), comparable to the reference
  1.2402/1.2506. `metrics.csv` gains an `aux_loss` column (empty on the
  control side); `summary.json` gains `aux_active`, `aux_positions_total`,
  `aux_loss_final`.
- Diagnostic outside the criterion, once a treated checkpoint is obtained:
  `python -m pokerlm aux-eval --checkpoint runs-anti-flush-blindness/<timestamp>/best.pt`
  (default corpus: `data/token-maxing/flush-corpus.jsonl`).

## 11. Model/training wiring (widened scope, § 7.4-7.5 of the decision)

### 11.1 `pokerlm/model.py`

- `ModelConfig.aux_classes: int = 0` — default unchanged. `PokerGPT.aux_head`
  is `None` as long as `aux_classes == 0`: **no additional parameter**.
  Measured: `build_model(seed=0).num_params() == 2_737_536` (identical to
  before this step). With `aux_classes=4` (the number of classes of
  `AUX_CLASSES`): exactly `+768` parameters — `dim(192) × aux_classes(4)`,
  since `ModelConfig.bias=False` by default (not the approximate formula
  `(dim+1)×4` of a `Linear` with bias).
- `forward(tokens, targets=None, aux_targets=None, aux_weight=0.0,
  return_internals=False)`: backward-compatible — `aux_targets=None` (default)
  changes nothing. Supplied to a model without a head, raises `ValueError` (never
  a signal silently ignored). Supplied to a model with a head, combines
  `loss = loss_lm + aux_weight * F.cross_entropy(aux_logits, aux_targets,
  ignore_index=-100)` and stashes the **unweighted** auxiliary loss on
  `model.last_aux_loss` (for the `aux_loss` column of `metrics.csv`, without
  widening the return arity of `forward()`).
- `PokerGPT.aux_logits(tokens)`: method **separate** from `forward()`, for
  the pure inference of `aux-eval` — never invoked by `next_token_probs` nor
  by any existing probe (`postflop.py`, `sample.py`), which never call
  this method and keep using `forward()` without
  `aux_targets`, exactly as before this step.

**Watchpoint 1 (default n_params)**: `docs/4-the-block.md` runs
`python -m pokerlm.ablation` in a ```` ```console ```` block — `python -m
pokerlm check-docs` (§ 12 below) is green again, **0 divergences**
after this change: the default gained no parameter.

**Watchpoint 2 (checkpoints without the head still load)**:
```
$ python3 -c "
from pokerlm.model import load_model
m = load_model('checkpoints/pokerlm-reference.pt', device='cpu')
print('aux_classes=', m.config.aux_classes, 'n_params=', m.num_params())
"
aux_classes= 0 n_params= 2737536
```
The serialised payload of this checkpoint does not carry the `aux_classes` key —
`ModelConfig(**config)` falls back to the default through the **absence** of the key
(`tests/test_model_aux.py::TestCheckpointWithoutAuxHeadLoadable`, 2 tests, one of
which explicitly checks the absence of the key in the serialised payload,
not just the result after the fact). `docs/2-embeddings.md`,
`docs/3-attention.md`, `docs/4-the-block.md`, `docs/6-generation.md`,
`docs/8-what-it-sees-of-the-board.md`, `docs/9-playing-against-the-model.md`
reload this checkpoint in their ```` ```console ```` fences — all
are green again (§ 12).

### 11.2 `pokerlm/train.py`

- `load_aux_field(path, max_lines)`: re-reads the split and keeps only the
  optional `aux` field (aligned with `load_split()` on the same file and
  the same bound).
- `build_aux_targets(texts, aux_fields)`: positions **recomputed** by
  `pokerlm.flushcorpus.auxsignal.analyze_cpn()` (never read from a stored
  value), classes read from the `aux` field.
- `make_batch_aux()`: **new** variant of `make_batch()` — `ablation.py`
  is not modified — which additionally fills `aux_targets[B, W]` (`IGNORE_INDEX`
  everywhere except at supervised positions).
- `run()`: automatic detection ("Detecting the auxiliary signal (`aux`) ..."
  printed at start-up), model construction with `aux_classes=4` if
  active, `train()` loop that switches to `make_batch_aux()` /
  `forward(..., aux_targets=..., aux_weight=AUX_LOSS_WEIGHT)`. `best.pt`
  remains selected on `sampled_evaluate()`/`full_evaluate()`, which
  never call `aux_targets` — **LM-only val loss**, in both
  arms (watchpoint 3).
- `AUX_LOSS_WEIGHT = 1.0` — module constant, fixed once.

**Watchpoint 5 (automatic activation)**: verified by an actual `--fast` run
on both arms, outside `runs/` (`--out-dir /tmp/...`, never
committed):
  - `--train-path data/anti-flush-blindness/train-aux.jsonl` → "auxiliary
    signal ACTIVE: 2,714 labelled positions over 2,000 loaded hands",
    `n_params=2,738,304`, `aux_loss` column filled in, `best.pt` reloads
    with `aux_classes=4`.
  - `--train-path data/train.jsonl` (control, **unchanged** command) →
    "no `aux` field detected — training unchanged", `n_params=2,737,536`,
    `aux_loss` column present but **empty** on all
    lines, `best.pt` reloads with `aux_classes=0`.

Both runs are replayed by `tests/test_train_aux.py::
TestRunIntegrationOnTheProducedCorpus` (2 tests, skipped if the produced corpus
or `data/val.jsonl` are absent locally).

### 11.3 `pokerlm/__main__.py` + `pokerlm/flushcorpus/auxeval.py`

- Subcommands `aux-data` (wrapper of `convert_full`/`validate_sample`,
  §§ 1-8 above, now reachable through `python -m pokerlm aux-data`
  in addition to the direct CLI of the module) and `aux-eval` (§ 7.5 of the decision,
  **outside the criterion** — decides between the verdicts "perception never installed"
  and "perception installed but not wired"). `aux-eval` builds the
  CPN prefix of chapter 8 (`[NLH] [CASH] [200BB] [HU] [HERO] BB <h1> <h2>
  [PREFLOP] c c [FLOP] b1 b2 b3`, extended according to the street), reads the argmax of
  `PokerGPT.aux_logits()` at the end-of-street position (recomputed by
  `analyze_cpn`), compares it with `taxonomy` (truth already set by
  `color_taxonomy`, never an LLM). Refuses with a clear message on a
  checkpoint without a head (`aux_classes=0`, e.g. the reference).

**Watchpoint 4 (`ui` parser untouched)**: `docs/9-playing-against-the-model.md`
pastes `python -m pokerlm ui --help` byte for byte. Verified explicitly
before concluding, not assumed:
```
$ python -m pokerlm ui --help
usage: pokerlm ui [-h] [--port PORT] [--host HOST] [--seed SEED]
                  [--model-seed MODEL_SEED] [--temperature TEMPERATURE]
                  [--checkpoint CHECKPOINT] [--device DEVICE]
                  [--hero-seat {0,1}] [--allow-untrained] [--no-open]
                  [--spectator] [--self-check] [--duel] [--hands HANDS]
...
```
Identical to before this change (no option added, no text modified)
— confirmed by `python -m pokerlm check-docs` (§ 12), which replays this fence
and compares it byte for byte.

## 12. Gate (widened scope)

```
$ pytest tests/
587 passed, 1 warning in 178.75s (0:02:58)

$ python -m pokerlm check-docs
TOTAL: 10 file(s), 80 command(s) verified, 0 divergences
check-docs: OK
```

Two distinct commands, in the foreground, limited to 10 minutes each,
quiet system (no heavy task in parallel) — the `COMMAND_TIMEOUT_S=180`
per-command trap of `check-docs` was not encountered.
