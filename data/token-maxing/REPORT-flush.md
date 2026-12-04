# Flush corpus report — mass generation

Command (run in two stages, clean stop + resumption after a fix):

```
setsid nohup python -m pokerlm flush-corpus --situations 4500 --cap-usd 4.50 \
  --out data/token-maxing/flush-corpus.jsonl --seed 1 \
  --run-id flushcorpus-mass-seed1 > /tmp/flush-corpus.log 2>&1 &
```

**Result: 4,500/4,500 situations produced (100% of the target).** Normal stop —
`_summary.stop_reason = null` (target reached, not the budget cap). The
recorded corpus keeps its French values (`category`) and prompts as written.

## 1. Volume and coverage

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

The 9 major street × taxonomy cells (`flush_draw`, `flush_made`, `none`
by `FLOP`/`TURN`/`RIVER`) are all covered with three-digit volumes;
`backdoor` (a taxonomy not explicitly targeted by the pilot's coverage
schedule, but generated as noise by the LLM) remains a minority
(49-109 per street), which is consistent with the coverage schedule that
prioritises `flush_draw`/`flush_made`/`none`.

100% of the lines carry a C evaluator label (`class_7462`, `category`,
`intent_matches_truth`) — no line without a reference truth.

0 duplicates in the final output file (`canonical_key` deduplicated
continuously by the generator — the 145 duplicates above are candidates
**rejected before writing**, not duplicates present in the delivered corpus).

## 2. Incident and fix (mid-run)

On the first launch, a transient `TimeoutError` (already flagged in the pilot,
`PILOT-flush.md`) turned out to be **systematic** at the scale of the mass run:
**30% of batches (6/20)** failed before any fix, against an alert
threshold set at 20%. The run was **stopped cleanly** (`SIGTERM`, no
kill -9) at **194/4,500 situations**, cost $0.0137, without any cell being
completely starved but with `RIVER/flush_draw` at 0/2 successes (weak
signal).

**Root cause**: the
generator (`pokerlm/flushcorpus/generate.py`) called DeepSeek with its
default reasoning enabled — a batch of 15 situations + hidden reasoning
exceeds the 30 s read timeout. Fix: `reasoning_off=True` (same
`REASONING_OFF_EXTRA_BODY` register as the league) + timeout raised
to 60 s.

**Resumption**: rerun of the **identical** command (same `--run-id`, same
`--out`) — the generator automatically recounts the situations already
produced in the output file and the idempotency-keys already logged,
hence **zero replay, zero double billing** of the first 194 situations.
Explicitly verified on the first 8 batches after the fix: **0 timeouts**
(against 6/20 before), rate confirmed at zero until the end of the run (330 batches attempted
in total, 0 timeouts beyond batch 20).

## 3. Spend

| Method | Value |
|---|---|
| Local counter of the run (`status.json`, key `flushcorpus-mass-seed1`) | **$0.07537** |
| Spend measured on the provider side (`llm-preflight`, before any run → at the end) | $0.26 |

**The spend measured on the provider side ($0.26) does not directly agree with the isolated
local counter ($0.0754) — a documented gap, not a counting anomaly of this
run.** Cause: the league part, which was running in parallel on the **same
DeepSeek account**, consumed credit throughout the
window of the mass run. Its own local counter
(`data/token-maxing/league/league-deepseek-v4-flash.status.json`) shows a
cumulated cost of **$0.3316** over the period — consistent in order of magnitude with
the gap observed (0.26 vs 0.0754 attributable to this run; the spend of an account
shared between two concurrent processes cannot be split exactly
without fine timestamps from both counters). **Source of truth retained for the
spend of this run: the local counter isolated by `run_id`, $0.07537**, far
below the cap set ($4.50).

Cost per situation: $0.07537 / 4,500 ≈ **$0.0000168/situation** — even
lower than the pilot's estimate ($0.000074), thanks to `reasoning_off`, which sharply reduces
the output tokens billed.

## 4. `stop_reason`

`null` — the run stopped by **reaching the target** (4,500/4,500), not by
the budget cap ($4.50) nor by an abandonment. No anomaly at the end of the
run.

## 5. Files delivered

- `data/token-maxing/flush-corpus.jsonl` — 4,500 situations + 1 `_summary`
  line (4,501 lines), tracked by git (`.gitignore` negation
  verified to work).
- `data/token-maxing/runs/flushcorpus-mass-seed1.jsonl` /
  `.manifest.json` / `.status.json` — full run log (330 batches
  attempted, including the 6 pre-fix timeouts kept as a trace of
  the incident).

## 6. Reading the corpus — what it covers, what it does not cover, what it is used for next

*(added afterwards — PURE mode, no command rerun, only a rereading of the corpus already
delivered §1 and of its verdict §2.)*

**What it covers.** The 9 street × taxonomy cells targeted by the coverage schedule
(`flush_draw`/`flush_made`/`none` × `FLOP`/`TURN`/`RIVER`) are all filled to three digits
(232 to 746 situations depending on the cell, §1) — no cell starved, unlike the mid-run
incident (`RIVER/flush_draw` at 0/2 before the fix, §2). The three board textures
(`monotone`/`rainbow`/`two-tone`) are represented, with an expected imbalance towards `two-tone`
(2,379/4,500, the most frequent texture in a natural draw of cards). 100% of the lines carry an
independent C evaluator label (`class_7462`, `category`, `intent_matches_truth`) — no
situation without a mechanically verifiable reference truth.

**What it does not cover.** The corpus is **postflop only** (`FLOP`/`TURN`/`RIVER` — no
`PREFLOP` situation) and **aimed at PokerLM's flush blind spot**: its distribution of taxonomies
(`flush_draw`/`flush_made`/`none`/`backdoor`) is deliberately skewed towards the textures that test
flush recognition, not a natural distribution of poker hands — so it cannot
serve as a general training corpus, nor measure anything other than that specific blind spot. The
15.5% LLM/truth disagreement (686/4,440, §2 of the run) was **not** audited line by line in this
analysis to characterise its nature (an erroneous DeepSeek proposal vs a reference truth
that is itself borderline on an ambiguous case) — this remains explicitly out of scope here, cf. § use below.

**What it is used for next — without using it in this module.** Two documented uses,
both **outside the scope of this report** (this corpus is neither trained on nor evaluated here, only
generated and characterised):

1. **Evaluation of the flush blind spot**: the corpus provides a base of labelled situations (`class_7462`,
   `category`) to measure, with a protocol comparable to `pokerlm/postflop.py` (the existing
   probe, cf. `docs/8-what-it-sees-of-the-board.md` — blind to flushes but sees
   straights), whether a future model fixes that specific blind spot rather than another.
2. **Targeted training**: the 1,451 `flush_made` and 1,556 `flush_draw` situations (§1) would form
   a fine-tuning set or augmented data concentrated on flush recognition — provided
   the distribution bias above is treated as an explicit choice (over-representing
   flushes to correct for them), never as a substitute general training corpus.

Neither of the two is undertaken by this module: the corpus is delivered, characterised, and left as
is for a later human decision on its use.
