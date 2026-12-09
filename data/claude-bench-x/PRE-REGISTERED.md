# Pre-registration: exploratory extension of the Claude bench

Written on 2026-12-07, **before any pair of this extension was played** and before any dollar of it was spent.
The SHA-256 of this file and of `campaign.toml` are recorded in the merge commit that adds them.

## Status: exploratory, decided after reading the results

The original campaign (`data/claude-bench/`, its `RESULTS.md` of 2026-12-07) measured `claude-opus-4-8` against
PokerLM at +3.40 BB/100 [-55.37, +61.23] over 750 duplicate pairs (comparison C1, minimum detectable difference
about 83 BB/100). **This extension was decided after those intervals had been read**, to narrow that interval.
It is therefore exploratory by construction:

- The original campaign is **not extended and not rewritten**. Its configuration, journals, ledger, report and
  its four pre-registered comparisons C1 to C4 (Holm-corrected together) stay exactly as published. They are
  **not corrected again** for this extension, and none of their conclusions is revised by it.
- **No figure of this extension is a primary result.** The `[analysis]` table of `campaign.toml` lists `C1` only
  because the configuration loader requires a non-empty list; the row the report prints under its fixed
  "Primary comparisons" heading is, by this pre-registration, exploratory.
- No result of this extension may be described as "confirming" or "significant" in the sense of the original
  pre-registration.

## Design (fixed here, never extended)

- **One cell**: `claude-opus-4-8` against PokerLM. No other model, no other opponent.
- **Seeds 1750 to 3249** (1,500 duplicate pairs, 3,000 hands), disjoint from the original campaign (1000 to 1749)
  and from its pilot (1000 to 1009). The sample size is fixed now and is not extended after reading the result.
- **Same everything else** as the original cell: checkpoint SHA-256
  `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`, frozen prompt `league-v1` (SHA-256 of the
  system prompt `ef0388fb17f84a8a4c1cff2b1ce8262ab475d7d867e69ade21c9ece82923c9fd`), PokerLM temperature 0.8, no
  thinking, no effort level and no temperature sent, `max_tokens` 16, call timeout 60 s with 3 client retries,
  circuit breaker after 5 consecutive aborted pairs, prices of 2026-12-07.
- **Play**: four fragments of 375 pairs with disjoint seeds, run concurrently (run ids `claude-bench-x-a` to
  `claude-bench-x-d`: seeds 1750-2124, 2125-2499, 2500-2874, 2875-3249), on a ledger of their own.
- **Spend**: reservation of 0.07 USD per pair (taken over from the original pilot), cell cap 45 USD, campaign
  cap (`--budget-usd`) 45 USD. Projected cost: about 40 USD (19.95 USD for 750 pairs in the original cell).
- **Stops**: a cell that stops on `cap_usd`, `deadline` or `provider_error` is a legitimate result over the
  prefix of seeds it played; the seeds not played are reported, never filled in. A pair aborted by the provider
  may be replayed with `--resume` (the last line of a key is its state, as in the original campaign); every
  seed whose last line is `aborted` is excluded and counted.

## Analysis (fixed here)

Both analyses use the code of the original campaign unchanged: pair score, last line per key, exclusion of
`aborted` seeds, bootstrap over pairs with 10,000 resamples and the fixed seed 20261008, 95 % intervals,
two-sided bootstrap p, minimum detectable difference at alpha 0.05 with 80 % power from the observed standard
error. They are printed by `exploratory_analysis.py` in this directory, and the first is cross-checked against
`python3 -m pokerlm league --report data/claude-bench-x --matrix --config data/claude-bench-x/campaign.toml`.

1. **The extension cell alone** (X1): BB/100 of `claude-opus-4-8` against PokerLM over the seeds of this
   extension, with its interval, p, SE and MDE.
2. **Exploratory aggregate** (X2): the same statistic over the pair scores of the original cell (seeds 1000 to
   1749) and of this extension pooled, i.e. up to 2,250 pairs. Pooling is valid only if the seeds are disjoint
   and both cells used the same checkpoint and prompt (the script checks the `meta.json` of every fragment and
   refuses otherwise).

Nothing else is analysed. No correction for multiplicity is applied, and neither X1 nor X2 is added to the
Holm family of the original campaign. Wording: "conclusive" only if the interval excludes 0, otherwise
"inconclusive gap", never "equal".

### Expected precision (projection, written before the run)

The width of the interval falls roughly as the square root of the number of pairs. With the standard error of the
original cell (29.61 BB/100 over 750 pairs), the projected values are: X1 (1,500 pairs) SE about 21, half-width
about 41, MDE about 59; X2 (2,250 pairs) SE about 17, half-width about 34, MDE about 48. If the true value is near
the observed +3.40, the most likely outcome is an inconclusive gap. This is a projection, not a result.

## Reporting

A section "Exploratory extension" is appended to `data/claude-bench/RESULTS.md`; every figure in it is printed
by a command of this repository, and the real cost comes from the journals and the ledger of this extension
(copied here at closure). The earlier sections of `RESULTS.md` are not modified.
