# Training report — control and treated (anti-flush-blindness, suits)

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests). In the console excerpts only the labels are translated, to those of the English command-line output; every figure is the recorded one.

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files are versioned there) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` of step 3 of `VERDICT.md` (the timestamps cited here will then differ; the measurements in this document are not rewritten).

Two GPU trainings (RTX 3060, `--device cuda`), same seed, same
sizing, outside `runs/` (in `runs-anti-flush-blindness/` so as not to
poison `eval.find_latest_checkpoint()` = `sorted(runs/*/best.pt)[-1]`, on which
chapters 2, 3, 4, 6 and 9 of `check-docs` depend).

## Exact commands

**Treated** (corpus augmented with the auxiliary suit signal):

```
python -m pokerlm train \
  --train-path data/anti-flush-blindness/train-aux.jsonl \
  --val-path data/val.jsonl \
  --out-dir runs-anti-flush-blindness \
  --seed 0 --device cuda
```

**Control** (original corpus, read-only, same seed/steps/hyperparameters):

```
python -m pokerlm train \
  --train-path data/train.jsonl \
  --val-path data/val.jsonl \
  --out-dir runs-anti-flush-blindness \
  --seed 0 --device cuda
```

Both runs were launched detached (`setsid nohup bash -c 'cd … && … ' &`),
sequentially (a single GPU, never in parallel), with a liveness probe on the
log (step counter / appearance of `summary.json`) — never `pgrep`.

## Comparability check (verified before the second run)

`estimate_steps()` (`pokerlm/train.py`) sizes the steps from the **actual**
mean length of the tokenised sequences of the loaded train set. Before launching
the control, a line-by-line comparison of the 5,760,000 lines of
`data/train.jsonl` and `data/anti-flush-blindness/train-aux.jsonl`: the `text`
and `hand_id` fields are **identical word for word** on all 5,760,000 lines
(only an `aux` field is added). The sizing could therefore not
diverge — confirmed after the fact by the two `summary.json` files:
`avg_tokens_per_hand = 21.103073263888888` and `steps = 88850` on both
arms, identically. No forced `--steps` was needed.

## Results — complete `summary.json` files

The `out_dir` values inside the recorded `summary.json` files read `runs-anti-daltonisme/<timestamp>`: this is the directory name used when the runs were recorded, which no longer exists under that name (the directory is now `runs-anti-flush-blindness/`). Recorded data are never rewritten, so these values are reproduced verbatim.

**Treated** — `runs-anti-flush-blindness/20260808-052220/summary.json`:

```json
{
  "n_params": 2738304,
  "steps": 88850,
  "start_step": 0,
  "tokens_seen": 59966536,
  "elapsed_s": 825.7504043579102,
  "device": "cuda",
  "best_val_loss_sampled": 1.2505961179733276,
  "out_dir": "runs-anti-daltonisme/20260808-052220",
  "aux_active": true,
  "aux_positions_total": 7527526,
  "aux_loss_final": 0.00012093318946426734,
  "avg_tokens_per_hand": 21.103073263888888,
  "baseline_unigram_nats": 3.911619080293326,
  "final_val_loss": 1.2590646876223828,
  "beats_baseline": true
}
```

**Control** — `runs-anti-flush-blindness/20260808-053905/summary.json`:

```json
{
  "n_params": 2737536,
  "steps": 88850,
  "start_step": 0,
  "tokens_seen": 59966536,
  "elapsed_s": 773.2538242340088,
  "device": "cuda",
  "best_val_loss_sampled": 1.24018492102623,
  "out_dir": "runs-anti-daltonisme/20260808-053905",
  "aux_active": false,
  "aux_positions_total": 0,
  "aux_loss_final": null,
  "avg_tokens_per_hand": 21.103073263888888,
  "baseline_unigram_nats": 3.911619080293326,
  "final_val_loss": 1.2506255128957198,
  "beats_baseline": true
}
```

**Reference** — `checkpoints/pokerlm-reference.summary.json` (reminder, not replayed,
file unchanged): `best_val_loss_sampled = 1.24018492102623`,
`n_params = 2737536`, `steps = 88850`, `avg_tokens_per_hand =
21.103073263888888`.

`n_params` of the treated = 2,738,304 = 2,737,536 (trunk) + 768 (auxiliary head),
consistent with the corpus conversion.

## Comparison of the three val losses (`best_val_loss_sampled`)

| Arm | best_val_loss_sampled | Δ vs reference |
|---|---|---|
| Reference (`checkpoints/pokerlm-reference.pt`) | 1.24018492102623 | — |
| Control (`runs-anti-flush-blindness/20260808-053905`) | 1.24018492102623 | **0** (identical to 15 decimals) |
| Treated (`runs-anti-flush-blindness/20260808-052220`) | 1.2505961179733276 | **+0.0104 nats** (≈ +0.8%) |

## Integrity evidence

- `git status --short runs/ data/`: empty for these paths throughout
  the training (`runs-anti-flush-blindness/` is a new directory, outside the protected
  paths, `runs/` and `data/{train,val,test}.jsonl` appear in
  no diff).
- `md5sum data/train.jsonl data/val.jsonl data/test.jsonl`:
  `03c75d800294b191a606ee1e864e2948`, `df63660c5afb5d41282ae09c9134a2ac`,
  `4e5cbe43ec0a7a3eb94cb06f8869a3bd` — identical to the record of the conversion
  (before/after conversion of the augmented corpus).
- The reference run (`checkpoints/pokerlm-reference.*`) was not modified.
- Log of the control: ``no `aux` field detected — training unchanged`` (same
  message as the `--fast` verification run of the conversion on
  `data/train.jsonl`).

## Reading of the results

**1. The control reproduces the reference to the digit — retraining
is deterministic, for fixed (seed, data, steps).** `best_val_loss_sampled`
of the control (`1.24018492102623`) and of the reference (`1.24018492102623`) are
identical to fifteen decimals, as are `avg_tokens_per_hand`, `steps` and
`n_params`. It is not merely that "the control does not move much": it
reproduces the reference to the bit. **Direct consequence: any
treated − control difference is therefore attributable to the auxiliary
objective alone, never to retraining variance** — it is the cleanest control
that could be obtained for this study.

Restatement of the "single seed per arm" limit of the study, to be taken up
as it stands in the verdict: **it no longer concerns retraining variance
(measured as zero, evidence above), but only the variability of the effect from one seed to another — we know that the observed
difference does come from the auxiliary, we do not know how its size would vary with
another seed.**

**2. `aux_loss_final = 0.00012093318946426734` — the auxiliary task is
learned almost perfectly.** The trunk **can** encode the suit category,
and it did. This is a major fact: it shifts the question from "can the model
perceive suits?" (answer: yes, trivially, when asked
directly through the auxiliary head) to "does this perception
serve its decision?" — a question that only the postflop probe after retraining will settle. This
report does not prejudge that verdict.

**3. LM cost of the auxiliary objective, measured and not assumed: +0.0104 nats**
of `best_val_loss_sampled` (1.250596 for the treated against 1.240185 for the
control — control comparison, not reference, since it is the control that
isolates the effect of the auxiliary from retraining variance), i.e.
about +0.8% — the capacity consumed by the auxiliary head (768
additional parameters) on the language-modelling objective.

## Checkpoints for the measurements after retraining

- **Treated**: `runs-anti-flush-blindness/20260808-052220/best.pt`
- **Control**: `runs-anti-flush-blindness/20260808-053905/best.pt`
- **Reference**: `checkpoints/pokerlm-reference.pt`

The `.pt` files are never committed (`*.pt` ignored by `.gitignore`); the
`summary.json` files above, reproduced in full, stand in for them in the git
history.
