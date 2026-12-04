# Pre-registered criterion — the anti-flush-blindness loop

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files there are versioned) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` commands of step 3 of `VERDICT.md` (the timestamps cited here will then be different; the measurements of this document are not rewritten).

> Criterion of the anti-flush-blindness study, frozen **before** any retraining.
> Committed **before** the training (control and treated) runs —
> the order of the commits, in the private development history, is the proof
> that the threshold precedes the result. The public history is a single
> squashed commit: this order cannot be verified from this repository.

## The criterion

So that the final verdict is not retro-adjusted, the threshold is frozen
**before** the result is seen. The treatment (retraining with the augmented
corpus) is declared **effective** if and only if the three conditions
hold **together**, on both preflop contexts `limp` **and** `raise`:

### Condition (1) — suit ceases to be a true zero

On the monotone FLUSH grid (`suit_grid(prob_fn, context, monotone=True)`,
board made), **the 4 diagonal cells** go in the same direction
relative to the off-diagonal mean (`row_means`/`col_means` of `suit_grid()`
give the row and column effects — this is exactly the instrument that
`docs/8-what-it-sees-of-the-board.md` §7 uses to disqualify the current
measurement — 2 to 3 diagonal cells out of 4 above the off-diagonal mean,
one below: "Two to three out of four is called noise — not a weak
signal"), **and** the magnitude of the interaction exceeds the largest gap
between row or column effects (the per-suit token bias — measured as
~10× larger than the interaction on the reference).

**Exact command**:

```
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint <CHECKPOINT>
```

(FLUSH + STRAIGHT sections, `limp` and `raise` contexts, threshold value
applied mechanically by `pokerlm/bench/measure_anti_flush_blindness.py::check_condition_1`,
printed in the "Condition (1) — context …" block of the output, verdict
`SATISFIED` / `NOT SATISFIED`.)

**Threshold value**: no fixed numerical value — a **structural** condition
(sign consistency of the 4 diagonals **and** magnitude of the interaction
strictly greater than the larger of the two row/column gaps).

### Condition (2) — an order of magnitude gained

Made flush interaction **per equity point** (monotone FLUSH interaction
divided by the equity gap that the design brings into play,
`suit_grid_equity_gap(True, …)`) **≥ 0.0068** — an order of magnitude
above the **+0.0008** measured on the reference checkpoint
(`docs/8-what-it-sees-of-the-board.md` §5), i.e. a straight/flush ratio
**≤ 10×** against **≥ 85×** today.

**Exact command**:

```
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint <CHECKPOINT>
```

(same command as for condition (1) — the harness computes both
conditions in a single call; the value "made flush interaction / equity
point" and the `SATISFIED`/`NOT SATISFIED` verdict of condition (2)
appear in the same output block, per context.)

**Threshold value**: `EQUITY_POINT_THRESHOLD = 0.0068`
(`pokerlm/bench/measure_anti_flush_blindness.py`).

### Condition (3) — the control does not move

The model retrained **without** augmentation (same seed, same steps, same
non-augmented corpus — the training "control") does **not** satisfy
conditions (1) and (2) above. Without this control, one would attribute to the
data what is only retraining variance.

**Exact command**: **two calls** of the same command as (1)/(2), one
per checkpoint, compared:

```
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint runs-anti-flush-blindness/<TREATED>/best.pt
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint runs-anti-flush-blindness/<CONTROL>/best.pt
```

**Threshold value**: the `OVERALL VERDICT` (conditions 1 and 2 combined,
two contexts) of the **control** checkpoint must come out `NOT SATISFIED`,
while that of the **treated** checkpoint comes out `SATISFIED`, for condition (3) —
and therefore the complete criterion — to be met.

## A negative verdict is a result, not a failure of the study

If the treatment does not satisfy the three conditions together — including
if **no** condition is satisfied, or if the control moves as much as the
treated model — it is a **negative or partial verdict**, to be published **as it
stands**, quantified, in `VERDICT.md`. The token-maxing module and this study declare this
explicitly in their respective objectives: the
deliverable is not "PokerLM finally sees flushes", it is a **settled,
publishable verdict** on the question "does a targeted data pass
fix a measured representation gap?". A "no, measured" answer serves this
objective exactly as much as a "yes, measured" answer.

## Accepted limit, to be published whatever happens

A single seed per arm (treated, control): the control observes **one point**,
it does not estimate the retraining variance. `VERDICT.md` must
write this limit explicitly and quantify the follow-up (several seeds per
arm, ~12 min of GPU each) — no conclusion is stated as if the
retraining variance were known.
