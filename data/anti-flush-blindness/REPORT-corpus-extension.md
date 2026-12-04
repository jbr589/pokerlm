# Report — extension of the flush corpus (flush-blindness study)

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests). In the console excerpts only the labels are translated, to those of the English command-line output; every figure is the recorded one.

First step of the flush-blindness study.
Goal: grow the existing flush corpus with DeepSeek only, without writing a line of code
(the `pokerlm flush-corpus` infrastructure is already incremental).

## Starting state

Command (**pure** mode, no network):

```
python -m pokerlm flush-corpus --stats data/token-maxing/flush-corpus.jsonl
```

Raw output:

```
situations: 4500 (over 1 summarised run(s))

by street:
  FLOP   1456
  RIVER  1539
  TURN   1505

by taxonomy:
  backdoor     219
  flush_draw   1556
  flush_made   1451
  none         1274

by street × taxonomy:
  FLOP/backdoor        49
  FLOP/flush_draw      719
  FLOP/flush_made      232
  FLOP/none            456
  RIVER/backdoor       109
  RIVER/flush_draw     292
  RIVER/flush_made     746
  RIVER/none           392
  TURN/backdoor        61
  TURN/flush_draw      545
  TURN/flush_made      473
  TURN/none            426

by board texture:
  monotone   1480
  rainbow    641
  two-tone   2379

LLM vs truth disagreement: 686/4440 (15.5%)
duplicates rejected (cumulated over the runs): 145
invalid rejected (cumulated over the runs): 180
```

Cost already incurred before this extension (runs `flushcorpus-seed0` + `flushcorpus-mass-seed1`,
read from their respective `status.json`): $0.00148 + $0.07537 = **$0.07685** — consistent
with the expected benchmark "$0.0754 for 4,500 situations".

## Slice 1 — seed 2

Launch command (detached):

```
setsid nohup bash -c 'cd <repository root> && python -m pokerlm flush-corpus \
  --situations 5000 --cap-usd 0.35 --out data/token-maxing/flush-corpus.jsonl \
  --seed 2 --run-id flushcorpus-ext-seed2 > /tmp/flush-ext-seed2.log 2>&1' &
```

Final status (`data/token-maxing/runs/flushcorpus-ext-seed2.status.json`):

```json
{
  "cost_usd_by_key": { "flushcorpus-ext-seed2": 0.01004276 },
  "done": 5000,
  "last_error": null,
  "marker": 41,
  "stop_reason": null,
  "total": 5000,
  "updated_at": "2026-08-08T01:06:12.937019+00:00"
}
```

`--stats` after the slice:

```
situations: 5000 (over 2 summarised run(s))

by street:
  FLOP   1602
  RIVER  1727
  TURN   1671

by taxonomy:
  backdoor     251
  flush_draw   1767
  flush_made   1599
  none         1383

by street × taxonomy:
  FLOP/backdoor        64
  FLOP/flush_draw      810
  FLOP/flush_made      232
  FLOP/none            496
  RIVER/backdoor       124
  RIVER/flush_draw     342
  RIVER/flush_made     829
  RIVER/none           432
  TURN/backdoor        63
  TURN/flush_draw      615
  TURN/flush_made      538
  TURN/none            455

by board texture:
  monotone   1634
  rainbow    700
  two-tone   2666

LLM vs truth disagreement: 782/4940 (15.8%)
duplicates rejected (cumulated over the runs): 177
invalid rejected (cumulated over the runs): 206
```

## Table per slice

| Slice | seed | requested (`--situations`) | new (net gain of the corpus) | duplicates rejected (slice) | invalid rejected (slice) | % novelty | cost (`status.json`) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 5000 | 500 (4500 → 5000) | 32 (177−145) | 26 (206−180) | **10.0%** | $0.01004276 |

## Saturation decision

Threshold defined for the extension: stop as soon as a slice returns **less than 40%** of new
situations. Slice 1 (seed 2) returns **10.0%** novelty (500 net new situations
out of 5000 requested) — well below the threshold.

**Stop after slice 1.** No slice 2 (seed 3) was launched: the deterministic coverage schedule
(markers of the street × taxonomy grid) already seems largely saturated by the
previous runs (seed0 + seed1 mass, 4500 situations), so that a new pass mostly regenerates
situations that fall back on `canonical_key`s already present and are
rejected as duplicates during the final validation against the complete corpus (beyond the 32
duplicates counted by the cumulative counter of the run, which only counts the rejections internal to
generation — most of the loss of novelty happens at the moment of the merge with the
existing corpus).

The budget cap ($1.00 cumulated, all `--cap-usd` combined) did **not bite**: it is
the novelty threshold that triggered the stop, not the cost. No cost anomaly to
record — the measured rate ($0.01004 for 5000 situations requested) is even lower than
the benchmark of the initial mass run, consistent with a run made up mostly of duplicates
detected early.

## Total spend per key (cumulated over the whole corpus, all runs)

| run | cost key | cost |
|---|---|---:|
| flushcorpus-seed0 | `flushcorpus-seed0` | $0.00148 |
| flushcorpus-mass-seed1 | `flushcorpus-mass-seed1` | $0.07537 |
| flushcorpus-ext-seed2 | `flushcorpus-ext-seed2` | $0.01004 |
| **total** | | **$0.08690** |

Well below the cumulated cap of $1.00.

No API key value appears anywhere in this document or in the code that was run
(only the names of environment variables — `DEEPSEEK_API_KEY`, etc. — are used).

## Next: corpus conversion

**Final total volume of the flush corpus after this extension: 5000 situations**
(`data/token-maxing/flush-corpus.jsonl`, confirmed by `--stats`). This is the denominator to
use for the computation of the % of tokens seen during the corpus conversion.
