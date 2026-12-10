# Chapter 5 — Honest training

A training script can suffer from two flaws, both silent — no error, just a
number that lies:

1. an eval loop that draws its batches with `next(loader)` from the **same
   infinite training generator**. The "val_loss" that selects
   `best.pt` is then in fact a training loss measured on freshly shuffled
   batches — `val.jsonl` exists on disk (built
   by `pokerlm/data/build.py`) and is **never opened**.
2. being **under-trained by a factor of ~13**: 5,800 steps × 32 sequences ×
   ~22 tokens ≈ 4M tokens seen, for a model of 2,737,536 parameters that
   needs ~54.75M (rule of thumb ~20 tokens/parameter). A hard-coded constant
   such as `max_steps=6000` is disconnected from the real length of the
   corpus sequences.

This chapter explains what `pokerlm/train.py` measures to avoid both flaws,
why they would make any final verdict invalid, and what the real run says.

## 1. What a loss is, and what "going down" means

At each position, the model predicts a probability distribution over the
152 tokens of the vocabulary. The **loss** is the cross-entropy between that
distribution and the token actually observed — concretely, `-log(p(correct
token))`, averaged over all the target tokens of a batch. A low loss
means that the model assigned a high probability to the token that
actually occurred.

Two reference points, both in **nats** (natural logarithm — the same unit as
PyTorch's `F.cross_entropy`):

- **`ln(152) ≈ 5.02`** — total ignorance: a model that draws a token at
  random, uniformly, over the 152 of the vocabulary. It is almost exactly the
  loss of the first step of this run, `5.0045` (see §6): a freshly
  initialised model does not know anything yet.
- **`0`** — perfect prediction, never reached (the next token
  is never totally determined: two different hands can
  legitimately continue differently).

"Going down" means that the model concentrates more and more of its probability
mass on the token that is actually going to appear — that is, it
learns a **structure** (after `[PREFLOP]`, such an action is more likely
than another; after `[SHOWDOWN]`, `[WIN]` or `[LOSE]` are the only
plausible continuations). A loss that does not go down, or that stays close to
`ln(vocab_size)`, signals a model that has learned nothing — which is exactly the
diagnosis made by `tests/test_model.py::test_initial_loss_close_to_uniform`
on an untrained model.

## 2. Why a separate val loss is non-negotiable

The first flaw is not a detail: a "val_loss"
measured on the training generator itself can **only** go down
together with the train loss, since it is the same data distribution.
Selecting `best.pt` on that number amounts to selecting on the train
loss — no protection at all against pure memorisation.

`pokerlm/train.py` therefore loads `data/train.jsonl` and `data/val.jsonl` as
**two distinct iterators**, right from `load_split()`, and checks at start-up
two guarantees before the first line of training code
(`check_no_leak()`):

- **structural**: no source file (`src`) shared between train and val;
- **textual**: no val line whose exact text already appears in
  train.

`pokerlm/data/build.py` already guarantees both when building
the corpus. Re-checking them here is not redundant: a silent
regression at this precise spot — a wrong file path,
a split regenerated differently — would invalidate the whole verdict of the project
without any test noticing, since the symptom would be an
**abnormally low** val loss, wrongly read as good news.
`tests/test_train.py` checks that `check_no_leak()` does trigger when
it is deliberately given two splits that overlap — in both
directions (structural and textual) — and that it raises nothing when they are
disjoint.

The loop then reuses the input/target convention + masking already
established by `pokerlm/ablation.py::make_batch` (a one-token shift, padding
with `[PAD]` in the input and `IGNORE_INDEX = -100` in the target) rather than inventing
another: the two modules thus agree on what "seeing a
token" means, which matters for the honest count of tokens seen (§5).

## 3. The unigram baseline

A low val loss in absolute terms proves nothing by itself: a comparison
threshold is needed. `unigram_baseline()` computes the cross-entropy of a
model that ignores all order and always predicts the same thing — the
**marginal frequency** of the target tokens observed in train — evaluated
on the real targets of val. This is the threshold a model must get
below to prove that it has learned the **structure** of the game and not
just the frequencies of the tokens (e.g. "there are many `x` in this
corpus" without knowing where).

Laplace smoothing (+1 per vocabulary token, over the 152) prevents a
token never seen as a target on the train side — and yet present in the targets of
val — from producing a zero probability, hence a `log(0)`: the value would have been
`-inf`, a classic trap of this computation.

## 4. Reading this val loss correctly

Chapter 0 measured **47.1%** textual collision on the full corpus
(`docs/0-the-data.md` §6): two distinct hands often produce the
same short CPN sequence once the amounts are snapped into buckets. The
anti-leak filter of `build.py` therefore removes from `val.jsonl`/`test.jsonl` every
line whose text already appears in `train.jsonl` — on the corpus this chapter
trains on (the original split by file, built again with `--legacy-split`, see
`docs/0-the-data.md` §5), that is **352,055
lines** removed from val (48.9% of its 720,000 lines before filtering) and
**378,844** from test (52.6%). That split lets `val` share deals with `train`
(`data/acpc-overlap/`): the val loss reported below was measured on it.

What *remains* in `val.jsonl` is therefore, by construction, the **rarest**
part of its original distribution: everything that resembled a sequence
already seen in train — hence more frequent, "easier" — has been
removed from it. Two consequences, to keep in mind when reading the curves of §6:

1. the val loss is structurally **above** the train loss, without this
   being overfitting — it is the expected mechanical consequence of the
   filtering, not an alarm signal;
2. the comparison that counts is the **model's val loss against the unigram
   baseline computed on this same filtered split** (§3): it is the only one that
   puts both terms on the same corpus, with the same bias.

## 5. The number of tokens seen matters as much as the number of parameters

A model has a certain capacity (2,737,536 parameters here), but that
capacity does not fill itself: each parameter needs to see
enough examples for its gradient to converge towards something other than
noise. The rule of thumb adopted here (in the spirit of the "Chinchilla"
scaling laws) is **~20 tokens seen per parameter** — for this model, ~54.75
million tokens. A run that saw ~4 million would be a factor of ~13
below: whatever the quality of its architecture, it would
statistically not have the material to learn much beyond the most
frequent patterns.

`estimate_steps()` computes the number of steps from the **real** average length
of the tokenised sequences of the loaded train set — never a hard-coded
constant. On the full run: **21.10 target tokens per hand** on
average (measured over the 5,760,000 hands of the legacy-split `train.jsonl` this
run used, not estimated on a sample), for a target of 60,000,000 tokens:

```
88,850 steps × 32 sequences/step × 21.10 tokens/sequence ≈ 60,000,258 expected tokens
```

The count actually logged during training (`tokens_seen`, the
sum of the unmasked targets at each step — not an a priori estimate)
is **59,966,536 tokens**, 0.06% off the target and comfortably above the
success threshold that was set (≥ 50M).

## 6. The real curves

The full run lasted **88,850 steps**, logged in
`checkpoints/pokerlm-reference.metrics.csv` (one line per step, columns `train_loss`
and `val_loss` — the latter empty outside the evaluation steps, every 200
steps). An initial descent, then a plateau:

```console requires=checkpoints/pokerlm-reference.metrics.csv
$ python3 -c "
import csv
rows = list(csv.DictReader(open('checkpoints/pokerlm-reference.metrics.csv')))
def smooth(i, w=500):
    lo = max(0, i - w + 1)
    return sum(float(rows[j]['train_loss']) for j in range(lo, i + 1)) / (i - lo + 1)
last_val = None
val_at = []
for r in rows:
    if r['val_loss']:
        last_val = float(r['val_loss'])
    val_at.append(last_val)
marks = [0, 199, 499, 999, 1999, 4999] + list(range(9999, len(rows), 10000)) + [len(rows) - 1]
print(f\"{'step':>7}  {'train (smooth)':>15}  {'val (last)':>15}\")
for i in marks:
    v = val_at[i]
    print(f\"{int(rows[i]['step']):>7}  {smooth(i):>15.4f}  {(f'{v:.4f}' if v else '—'):>15}\")
"
   step   train (smooth)       val (last)
      1           5.0045                —
    200           2.7406           1.7809
    500           1.8850           1.4154
   1000           1.2070           1.3165
   2000           1.1650           1.2922
   5000           1.1442           1.2767
  10000           1.1376           1.2726
  20000           1.1293           1.2745
  30000           1.1297           1.2688
  40000           1.1286           1.2541
  50000           1.1253           1.2594
  60000           1.1227           1.2521
  70000           1.1185           1.2484
  80000           1.1212           1.2506
  88850           1.1198           1.2448
```

The first 1,000 steps cover most of the descent (`5.00 → 1.21`)
— this is where the model learns the basic grammar (the order of the tags,
which actions follow which streets). The remaining ~87,000 steps still gain,
but little: `1.21 → 1.12` in train, `1.32 → 1.24` in val. Zooming in on
this second part (from step 1000, tighter vertical scale) makes
the plateau readable:

```console requires=checkpoints/pokerlm-reference.metrics.csv
$ python3 -c "
import csv
rows = list(csv.DictReader(open('checkpoints/pokerlm-reference.metrics.csv')))
def smooth(i, w=500):
    lo = max(0, i - w + 1)
    return sum(float(rows[j]['train_loss']) for j in range(lo, i + 1)) / (i - lo + 1)
last_val = None
val_at = []
for r in rows:
    if r['val_loss']:
        last_val = float(r['val_loss'])
    val_at.append(last_val)
first = next(v for v in val_at if v is not None)
val_at = [v or first for v in val_at]
n = len(rows); start = 1000; width = 60; height = 14
idxs = [start + round(c * (n - 1 - start) / (width - 1)) for c in range(width)]
tr = [smooth(i) for i in idxs]; va = [val_at[i] for i in idxs]
lo, hi = min(tr + va), max(tr + va); span = max(hi - lo, 1e-9)
grid = [[' '] * width for _ in range(height)]
for ch, s in (('#', tr), ('o', va)):
    for c, v in enumerate(s):
        grid[round((hi - v) / span * (height - 1))][c] = ch
for r in range(height):
    lab = f'{hi:>5.3f}' if r == 0 else (f'{lo:>5.3f}' if r == height - 1 else ' ' * 5)
    print(lab + ' |' + ''.join(grid[r]))
print(' ' * 5 + ' +' + '-' * width)
print(' ' * 7 + f'step {start}' + ' ' * (width - 20) + f'step {n}')
print('legend : # train (smoothed/500 steps), o val (latest known measurement)')
"
1.317 |o                                                           
      |                                                            
      | ooo  o                                                     
      |    oo ooooo oooo ooo ooo  o    o o                         
      |            o    o   o   oo oooo o oooooooooooo oooo  o o o 
      |                                               o    oo o o o
      |                                                            
      |#                                                           
      |                                                            
      |                                                            
      |                                                            
      | ####                                                       
      |     ####################### ##  ## # #                     
1.116 |                            #  ##  # # #####################
      +------------------------------------------------------------
       step 1000                                        step 88850
legend : # train (smoothed/500 steps), o val (latest known measurement)
```

Two flat, almost parallel bands, the val (`o`) consistently
above the train (`#`) by about **0.13-0.15 nat** throughout — this is
the structural gap described in §4, not a drift. Neither of the two
goes back up: that is precisely what distinguishes this plateau from overfitting
(§7).

## 7. What overfitting looks like — and why this is not it

Overfitting shows on one precise curve: the
train loss keeps going down while the val loss starts to **rise** again
— the model memorises details specific to its training examples (noise
included) instead of learning a rule that generalises, and this memorisation
costs it on data it has never seen. The signature is a
**gap that widens** over the course of training, not a constant gap.

This is not what §6 shows: the val loss never rises again, the gap
with the train stays roughly constant (0.13-0.15 nat) from step 1000 to step
88,850. Two reasons, specific to this corpus, are added to this, which would make
real overfitting even more visible if it occurred: `best.pt` is
selected on the **real** val loss (§2), so a model that started to
overfit would immediately stop being saved as the best; and the val
used here is, by construction (§4), the rarest and hardest part of
its distribution — a model that memorised the train without
generalising would collapse on it particularly fast, since none of these
sequences is available to memorise.

## 8. An aside: the periodic GC pauses

While monitoring `step_ms` during the run, 23 steps out of 88,850 (0.026%) took
~900-1080 ms instead of the usual ~7-8 ms, spaced about 4,100 steps apart in a
quasi-regular way:

```console requires=checkpoints/pokerlm-reference.metrics.csv
$ awk -F',' 'NR>1 && $4+0>100 {c++} END{print c+0, "steps out of 88850 with step_ms > 100"}' checkpoints/pokerlm-reference.metrics.csv
23 steps out of 88850 with step_ms > 100
$ awk -F',' 'NR>2 {tot++} NR>2 && $4+0<=20 {c++} END{print c"/"tot, "steps <= 20 ms/step (excluding step 1, CUDA warmup)"}' checkpoints/pokerlm-reference.metrics.csv
88827/88849 steps <= 20 ms/step (excluding step 1, CUDA warmup)
```

This is **not** a switch to CPU (the safeguard in `pokerlm/train.py`
watches for precisely that and triggered only once, at one of these steps): the
regularity of the spacing and the immediate return to ~7-8 ms/step right after
point rather to a pause of Python's cyclic garbage collector,
triggered periodically by the size of the object graph that
`train_hands` — a Python list of 5.76 million sub-lists — represents
for the generational collector. The total cost (23 × ~1 s ≈ 23 s out of 740 s,
~3%) is negligible; it is documented here for the sake of transparency, not
because it changes anything about the verdict.

## 9. Commands actually run

The full training run (`python -m pokerlm train`, default seed `0`,
device `cuda` resolved automatically) ran once, in the foreground,
~14 minutes by the clock (loading + tokenising the full corpus in
~65 s, then 88,850 steps in 739.9 s, then the full final evaluation):
deliberately **not replayed** in a fence — a 15-minute command
is not a good candidate for a gate that must stay instantaneous. The
commands below, for their part, only re-read the artefacts already produced
in `checkpoints/pokerlm-reference.metrics.csv` and `checkpoints/pokerlm-reference.summary.json` — instantaneous and reproducible identically.

The two numbers that make the verdict, as written by the run in
`summary.json`:

```console requires=checkpoints/pokerlm-reference.summary.json
$ cat checkpoints/pokerlm-reference.summary.json
{
  "n_params": 2737536,
  "steps": 88850,
  "start_step": 0,
  "tokens_seen": 59966536,
  "elapsed_s": 739.9007530212402,
  "device": "cuda",
  "best_val_loss_sampled": 1.24018492102623,
  "out_dir": "runs/reference",
  "avg_tokens_per_hand": 21.103073263888888,
  "baseline_unigram_nats": 3.911619080293326,
  "final_val_loss": 1.2506255128957198,
  "beats_baseline": true
}
```

`final_val_loss` (1.2506) is the full, deterministic pass over the whole of
the loaded `val.jsonl` (`full_evaluate()`, weighted by the real number of
target tokens) — it is this number, not `best_val_loss_sampled` (the
sampled average that drives selection during training, over
draws with replacement), that must be quoted as the final val loss of the model.

The quick smoke test (`--fast`, 50 steps on a bounded subset of the corpus)
and the two anti-leak guarantees can be checked in a few seconds:

```console requires=data/train.jsonl
$ pytest tests/test_train.py -v
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.1.0, pluggy-1.6.0 -- .../bin/python
cachedir: .pytest_cache
rootdir: ...
configfile: pyproject.toml
plugins: anyio-4.14.2
collecting ... collected 4 items

tests/test_train.py::test_check_no_leak_raises_nothing_without_overlap PASSED [ 25%]
tests/test_train.py::test_check_no_leak_detects_structural_overlap PASSED [ 50%]
tests/test_train.py::test_check_no_leak_detects_textual_overlap PASSED   [ 75%]
tests/test_train.py::test_fast_run_writes_metrics_csv_and_reloadable_checkpoint PASSED [100%]

============================== 4 passed in 3.13s ===============================
```

(The total duration varies slightly from one run to the next depending on the load
on the machine; the number of tests and their outcome, for their part, do not vary.)

## Summary

| Point | Finding |
|---|---|
| Flaw no. 1 | val_loss measured on the training generator itself — `val.jsonl` never opened |
| Flaw no. 2 | ~4M tokens seen for a model that needs ~54.75M (factor ~13 under-trained) |
| Fix no. 1 | two distinct iterators (`load_split` on `train.jsonl`/`val.jsonl`) + `check_no_leak()` (structural + textual) re-checked at start-up |
| Fix no. 2 | `estimate_steps()` computes the number of steps from the real average length of the sequences (21.10 target tokens/hand measured), never a hard-coded constant |
| Parameters | 2,737,536 |
| Steps run | 88,850 |
| Tokens seen | 59,966,536 (target ≥ 50M, aimed at 60M) |
| Training time | 739.9 s (~12.3 min) ; ~14 min by the clock with loading/tokenisation/final eval |
| Device | `cuda` (RTX 3060) — confirmed by the sustained throughput (99.97% of steps ≤ 20 ms/step) |
| Final val loss (full pass) | **1.2506** nats |
| Unigram baseline (same split) | **3.9116** nats |
| Verdict | The model **beats** the unigram baseline (1.25 ≪ 3.91 — perplexity ~3.5 against ~50) |
| Overfitting | No sign — constant train/val gap (~0.14 nat), not growing |
| Artefacts | `checkpoints/pokerlm-reference.{pt,metrics.csv,summary.json}` — the weights (`.pt`, exported by `python -m pokerlm export-weights`) serve chapters 6, 7 and 8 |
