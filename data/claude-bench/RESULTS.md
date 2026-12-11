# Results: Claude models against PokerLM

This file reports one measurement, taken on 2026-12-07: two Claude models play heads-up no-limit hold'em
against the reference PokerLM checkpoint and against two free reference opponents, on duplicated deals.
Every figure below is printed by a command of this repository (listed under "Reproduce"); nothing in this file
comes from anywhere else, except the two items named in "Not reproducible from this repository".

The measurement is an **exploitation bench against a weak opponent**, not a ranking of poker strength: PokerLM
is a small model that scores 14/52 on its own bench of 52 handwritten situations (see the chapters under `docs/`).
Read the limits at the end before quoting a number.

## Summary

- Against PokerLM, neither model is distinguishable from break-even: `claude-haiku-4-5` -26.83 BB/100
  [-79.70, +27.07] and `claude-opus-4-8` +3.40 BB/100 [-55.37, +61.23], over 750 duplicate pairs (1,500 hands) each.
  The gap detected with 80 % power is about 83 BB/100 for Opus vs break-even and about 104 for the gap between
  the two models (see "Minimum detectable difference"):
  "inconclusive" here means the data cannot tell, not that the players are equal.
- Of the four pre-registered comparisons, one is significant after the Holm correction: PokerLM beats an agent
  that always folds by +70.60 BB/100 [+69.30, +71.80] (C4). The other three are not (Holm column).
- Against an agent that always folds, both Claude models win (+55.50 and +65.40 BB/100), but they do not reach
  the +75 BB/100 that is the most any player can win there: they sometimes fold their first decision.
  `claude-haiku-4-5` folds it 26.0 % of the time, `claude-opus-4-8` 12.8 %.
- Both models answered in the required format in every call (0 off-format, 0 fallback, 0 aborted pair,
  0 rate-limit response). `claude-opus-4-8` never wrote reasoning into its visible answer.

## Protocol

- **Unit and pairing.** The unit is the duplicate pair: the same deal (the same `seed`) is played twice, the
  seats swapped (`direct`, then `mirror`). The cards are balanced between the two players, so pairing **reduces the
  variance** of the score; it does not remove it, because the same deal can end as a small pot in one orientation and as
  an all-in in the other. The pair score of a
  player is its net big blinds in `direct` (seat 0) plus its net big blinds in `mirror` (seat 1).
  `BB/100 = 100 * sum of pair scores / (2 * pairs)`.
- **Seeds and sample size.** 750 pairs per cell, seeds 1000 to 1749, **identical for every cell**. The sample
  size and the seeds were fixed before any result was read, and were not extended afterwards. Each cell was played
  in two fragments with different run ids and disjoint seeds (`claude-bench-a`: 1000 to 1374,
  `claude-bench-b`: 1375 to 1749); the report merges the fragments of a cell by (player, opponent). The pilot started at
  the same `seed_base` 1000, so its first deals are not new (see "Limits").
- **Players.** "Small" is `claude-haiku-4-5` and "large" is `claude-opus-4-8`. The small model is also the model
  of the earlier league measurement under `data/token-maxing/` (same id, same prompt, same seeds), so its cell
  doubles as an anchor (see "August line and anchor").
- **Opponents.** PokerLM (the reference checkpoint, SHA-256 `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`,
  sampled at temperature 0.8; every `meta.json` of a PokerLM cell records this SHA-256, and a run refuses to start
  when the file does not match it), `always-fold` (folds whenever it acts) and `random-legal` (a uniformly random
  legal action, seeded by the deal and the orientation). The free opponents are played locally.
- **PokerLM row.** The game is zero-sum: the PokerLM row of the matrix is the exact opposite of the rows of the
  free opponents against PokerLM (`always-fold` and `random-legal` were played against PokerLM, once, on the same
  seeds). PokerLM itself never called a remote API.
- **Prompt.** The frozen French league prompt of `pokerlm/league/prompt.py`, already public since 0.1.0
  (SHA-256 `ef0388fb17f84a8a4c1cff2b1ce8262ab475d7d867e69ade21c9ece82923c9fd`, recorded in every `meta.json`),
  with the same format-reminder retry as the earlier league. One prompt, never tuned.
- **Model settings.** No thinking, no effort level and no temperature are sent: each model runs on its own API
  defaults. The API temperature default is 1.0 and is recorded in `campaign.toml`, not sent. The default effort of
  each id, read in the vendor documentation, is recorded there too (`claude-haiku-4-5`: none, the parameter is
  rejected by this model; `claude-opus-4-8`: high). `max_tokens` is 16, the call timeout 60 s with 3 client retries.
- **Output handling.** The answer must be one token of the engine's legal list. An illegal answer is counted
  (`off_format`), triggers one retry with the format reminder, and if that fails is replaced by a repair rule
  (`fallback`: check, else call, else fold). It is never corrected silently: the counts are in the tables.
- **Ids and prices.** The API returns `claude-haiku-4-5-20251001` for the alias `claude-haiku-4-5` and
  `claude-opus-4-8` for `claude-opus-4-8` (recorded call by call in the journals). Prices, in USD per million
  tokens (input / output), read on the vendor pricing page and model table on 2026-12-07 and recorded in
  `campaign.toml` with their date: `claude-haiku-4-5` 1 / 5, `claude-opus-4-8` 5 / 25.
- **Statistics, pre-registered in `campaign.toml` (`[analysis]`) before any campaign result was read.** Bootstrap over pairs, 10,000
  resamples, fixed seed 20261008, 95 % intervals. Comparisons between cells are paired on the seeds both cells
  scored, after excluding every seed that has an `aborted` line in either cell (the exclusion count is printed; it
  is 0 everywhere). The p-value is the two-sided bootstrap p-value on the same draws (its floor is 2/10,001 =
  0.0002). Four primary comparisons, corrected together with Holm at alpha 0.05; every other comparison is
  labelled "exploratory" and is not corrected:
  - C1: the large model against PokerLM, net BB/100 different from 0.
  - C2: large minus small, each against PokerLM.
  - C3: the large model against PokerLM minus the same model against `always-fold`.
  - C4: PokerLM minus `always-fold`, head to head.
- **Minimum detectable difference (MDE).** `(z(1 - alpha/2) + z(0.80)) * SE`, with the standard error observed on
  the pair differences of each comparison: the smallest difference this sample would detect with 80 % power.
  A smaller gap can easily go unnoticed, and the absence of a significant result does not prove equality.

## The matrix

Net BB/100 of the row player against the column opponent, with the 95 % bootstrap interval
(`--report data/claude-bench --matrix`, section "Net BB/100"):

| Player | vs pokerlm | vs always-fold | vs random-legal |
|---|---|---|---|
| claude-haiku-4-5 (small) | -26.83 [-79.70, +27.07] | 55.50 [+53.20, +57.90] | 984.27 [+637.69, +1325.83] |
| claude-opus-4-8 (large) | 3.40 [-55.37, +61.23] | 65.40 [+63.50, +67.10] | 266.80 [+100.30, +439.94] |
| always-fold | -70.60 [-71.80, -69.30] | n/a | n/a |
| random-legal | 137.10 [-115.03, +387.13] | n/a | n/a |
| pokerlm | n/a | 70.60 [+69.30, +71.80] | -137.10 [-387.13, +115.03] |

The cells, with the counts that qualify each figure (same command, section "Cells"):

| Player | Opponent | Pairs | Hands | BB/100 | 95% CI | Verdict vs 0 | Off-format | Fallback | Aborted lines | Aborted seeds | Unscored seeds | Cost USD | Duration min |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| claude-haiku-4-5 | pokerlm | 750 | 1500 | -26.83 | [-79.70, +27.07] | inconclusive gap | 0.0% | 0.0% | 0 | 0 | 0 | 3.5693 | 36.2 |
| claude-haiku-4-5 | always-fold | 750 | 1500 | 55.50 | [+53.20, +57.90] | conclusive | 0.0% | 0.0% | 0 | 0 | 0 | 0.7015 | 6.7 |
| claude-haiku-4-5 | random-legal | 750 | 1500 | 984.27 | [+637.69, +1325.83] | conclusive | 0.0% | 0.0% | 0 | 0 | 0 | 2.3137 | 26.3 |
| claude-opus-4-8 | pokerlm | 750 | 1500 | 3.40 | [-55.37, +61.23] | inconclusive gap | 0.0% | 0.0% | 0 | 0 | 0 | 19.9481 | 62.6 |
| claude-opus-4-8 | always-fold | 750 | 1500 | 65.40 | [+63.50, +67.10] | conclusive | 0.0% | 0.0% | 0 | 0 | 0 | 4.1700 | 12.7 |
| claude-opus-4-8 | random-legal | 750 | 1500 | 266.80 | [+100.30, +439.94] | conclusive | 0.0% | 0.0% | 0 | 0 | 0 | 13.9005 | 48.2 |
| always-fold | pokerlm | 750 | 1500 | -70.60 | [-71.80, -69.30] | conclusive | n/a | n/a | 0 | 0 | 0 | 0.0000 | n/a |
| random-legal | pokerlm | 750 | 1500 | 137.10 | [-115.03, +387.13] | inconclusive gap | n/a | n/a | 0 | 0 | 0 | 0.0000 | n/a |
| pokerlm | always-fold | 750 | 1500 | 70.60 | [+69.30, +71.80] | conclusive | n/a | n/a | 0 | 0 | 0 | 0.0000 | n/a |
| pokerlm | random-legal | 750 | 1500 | -137.10 | [-387.13, +115.03] | inconclusive gap | n/a | n/a | 0 | 0 | 0 | 0.0000 | n/a |

All `random-legal` cells are exploratory: their "conclusive" verdict vs 0 is not a primary result.

How to read the columns:

- "Duration min" is the **sum of the latencies of the calls** of the cell, in minutes. It is not a wall-clock
  duration: the cells ran concurrently, in two fragments each.
- "Verdict vs 0" is the single-cell verdict of the interval (the interval excludes 0 or not), without any
  multiplicity correction. The conclusions of the pre-registered comparisons are read on the Holm column below,
  never on this one.
- "inconclusive gap" means that the interval contains 0 (or, in a comparison, that the interval of the
  difference does). It does **not** mean "equal": it means this sample cannot tell.
- "Cost USD" is computed from the tokens recorded in each journal line and the prices above.
- "Aborted" counts the pairs the provider interrupted: none.

## Primary comparisons (pre-registered, Holm-corrected together)

`--report data/claude-bench --matrix`, section "Primary comparisons". All four use 750 paired seeds, 0 excluded,
0 not common to both cells.

| Id | Comparison | Diff BB/100 | 95% CI | p | Holm p | Significant after Holm (alpha 0.05) | SE | MDE |
|---|---|---:|---|---:|---:|---|---:|---:|
| C1 | claude-opus-4-8 vs pokerlm, different from 0 | +3.40 | [-55.37, +61.23] | 0.9061 | 0.9061 | no | 29.61 | 82.96 |
| C2 | claude-opus-4-8 minus claude-haiku-4-5, each vs pokerlm | +30.23 | [-44.07, +102.67] | 0.4034 | 0.8067 | no | 37.10 | 103.95 |
| C3 | claude-opus-4-8 vs pokerlm minus claude-opus-4-8 vs always-fold | -62.00 | [-120.67, -4.37] | 0.0350 | 0.1050 | no | 29.60 | 82.93 |
| C4 | pokerlm minus always-fold, head to head | +70.60 | [+69.30, +71.80] | 0.0002 | 0.0008 | yes | 0.64 | 1.80 |

What can be concluded, and what cannot:

- **C1, C2: no evidence of a difference.** The large model's result against PokerLM is not distinguishable from 0,
  and the large model is not distinguishable from the small one. Both gaps are smaller than the MDE of their
  comparison (83 and 104 BB/100), so a real gap of that order could be present and missed.
- **C3: not significant after correction.** Its unadjusted interval excludes 0 (the raw report prints
  "conclusive" for it), but the Holm-adjusted p-value is 0.1050, above 0.05. The point estimate says the large
  model did worse against PokerLM than against `always-fold`; the data do not support asserting it once four
  comparisons are corrected together.
- **C4: significant, and almost trivial.** PokerLM beats an opponent that folds every hand by +70.60 BB/100. Its MDE
  is 1.80 BB/100 because the always-fold opponent leaves almost no variance.

## Exploratory comparisons (no multiplicity correction)

| Id | Comparison | Diff BB/100 | 95% CI | p | SE | MDE |
|---|---|---:|---|---:|---:|---:|
| E1 | claude-opus-4-8 minus claude-haiku-4-5, each vs always-fold | +9.90 | [+7.70, +12.10] | 0.0002 | 1.13 | 3.17 |
| E2 | claude-opus-4-8 minus claude-haiku-4-5, each vs random-legal | -717.47 | [-1066.78, -366.90] | 0.0002 | 176.46 | 494.37 |
| E3 | claude-haiku-4-5 vs pokerlm minus claude-haiku-4-5 vs always-fold | -82.33 | [-135.27, -28.20] | 0.0036 | 27.14 | 76.04 |
| E4 | pokerlm vs random-legal, different from 0 | -137.10 | [-387.13, +115.03] | 0.2874 | 127.34 | 356.76 |

These four are descriptive: none was pre-registered as a primary, and no correction is applied. E2 compares two
cells whose own intervals are very wide (the random opponent makes the pair scores swing widely), so read it as
"the small model scored more against `random-legal` in this sample", not as a statement about skill.

## What the always-fold cells show

Against `always-fold`, the Claude model has exactly one decision per deal: its first action as the small blind
(as the big blind, the opponent folds before the model acts). A pair therefore scores either 1.5 big blinds (the
opponent folds: 1.0 won as the small blind, 0.5 as the big blind) or 0.0 (the model folded its own first decision), and
`BB/100 = 50 * mean pair score` caps at 75. The counts (`descriptive_counts.py`):

| Model | First action: fold | call | raise | Pair scores 0.0 / 1.5 | BB/100 |
|---|---:|---:|---:|---|---:|
| claude-haiku-4-5 | 195 (26.0 %) | 321 | 234 | 195 / 555 | 55.50 |
| claude-opus-4-8 | 96 (12.8 %) | 81 | 573 | 96 / 654 | 65.40 |
| pokerlm (+70.60 BB/100) | n/a | n/a | n/a | n/a | 70.60 |

The whole gap between each Claude model and the +75 ceiling is explained by those folds: the models do not know
who they are playing, and fold hands that an always-fold opponent could never punish. This is a fact about the
protocol (the prompt does not tell the model its opponent), not a flaw of the opponent.

## Pilot, and the medium size that was dropped

Before the campaign, a pilot of 10 pairs per cell (`data/claude-bench/pilot/`, 0.602881 USD) tried a third model,
`claude-sonnet-4-6` (the medium size), alongside the two above. It was **dropped after the pilot**, with its data
kept. Without thinking, it wrote its analysis into the visible answer ("Let me analyze this hand: ...") and the
answer was cut at `max_tokens`:

- 89 calls: 49 `ok`, 22 `off_format`, 18 `fallback` (`--report data/claude-bench/pilot --matrix`: 44.9 %
  off-format, 20.2 % fallback, i.e. (22 off-format + 18 fallback) / 89 calls and 18 / 89), 40 calls ending with
  the stop reason `max_tokens` (`descriptive_counts.py`).
  37 of those 40 begin with "Let me analyze this".
- 18 decisions were played by the repair rule, not by the model, and 22 retries were spent; mean output 9.94 tokens
  per call, against 4.41 (`claude-haiku-4-5`) and 3.57 (`claude-opus-4-8`), against PokerLM, in the same pilot.

None of the four primary comparisons uses the medium size, so dropping it left C1 to C4 intact (large =
`claude-opus-4-8`, small = `claude-haiku-4-5`, as in the pre-registration).

The pilot also had a go/no-go threshold written beforehand: at most 3 output tokens per call. It was exceeded by
both models kept (4.41 and 3.57 in the pilot; 4.37 to 4.95 and 3.85 to 5.43 per cell in the campaign), with 0 %
off-format and `end_turn` on every call. The threshold was judged **badly calibrated** (a legal token such as
`r_3x` takes several tokens) and the excess was accepted by the author; it is reported here rather than hidden.

## `claude-opus-4-8` and visible reasoning

With thinking off, the concern was that a large model would write reasoning in its visible answer, as the medium
size did. Over its 7,364 campaign calls `claude-opus-4-8` did not: every call stopped on `end_turn`, 0 were
off-format, and the longest raw answer is 6 characters (`raw_text` is stored verbatim, up to 200 characters,
so nothing was truncated). The same holds for `claude-haiku-4-5` over 7,546 calls. Command:
`descriptive_counts.py`, per-cell lines.

## August line and anchor

The earlier league measurement under `data/token-maxing/` played `claude-haiku-4-5` against PokerLM with the same
prompt, seeds and checkpoint. Its line (`--report data/token-maxing/league`, legacy ranking) is -34.43 BB/100
[-91.00, +22.70]; this campaign's cell is -26.83 [-79.70, +27.07]. The two intervals overlap almost entirely: the
difference is compatible with the sampling noise of an API model at temperature 1.0, no evidence of drift.

The August free controls were played again for this campaign with the code of the campaign: the 1,500 keys of
`always-fold` and the 1,500 of `random-legal` are all present in both and **0 differ** (`descriptive_counts.py
--august`). The August line (`always-fold` -70.60 [-71.80, -69.30], `random-legal` +137.10) is therefore
reproduced exactly, and the anchor cell is comparable to August.

## Spend

45.206013 USD in total: 44.603132 USD for the campaign and 0.602881 USD for the pilot (the "all cells" journal-cost
lines of `descriptive_counts.py` on `data/claude-bench` and on `data/claude-bench/pilot`). The sum of the journals'
costs equals the sum of the `settle` lines of the ledger (`descriptive_counts.py --ledger`: 45.206013 USD; the
ledger also holds the pilot, hence its per-cell totals are slightly higher than the "Cost USD" column).
Every `meta.json` reports `rate_limit_429 = 0`, `error_calls = 0`, `aborted_lines = 0`, `stop_reason = completed`.
Per call, `claude-haiku-4-5` took a median of 0.54 to 0.55 s and `claude-opus-4-8` 1.04 to 1.06 s (`latency_p50_s`
in the `meta.json` of the PokerLM cells).

## Limits

- **A weak opponent.** PokerLM is weak (14/52 on its own bench), so this bench measures how well a player exploits
  a weak, predictable opponent, not strength at poker. `always-fold` and `random-legal` are weaker still.
  C1 and C2 being inconclusive is a statement about this sample size, not a claim that the models play equally.
- **One prompt, one configuration, one run.** One frozen French prompt, no thinking, no effort or temperature set,
  `max_tokens = 16`, one campaign of 750 pairs per cell. Another prompt, a thinking setting or a newer model
  generation (not measured here: those models think by default) could give other numbers. A rerun on a real
  API will not reproduce these lines to the byte (see "Reproduce").
- **Two sizes.** The medium size was dropped (see above); nothing is said about it beyond the pilot.
- **Sample size.** The MDE of each comparison (83 BB/100 for C1 and C3, 104 for C2) is the gap detected with 80 %
  power; a smaller gap can easily go unnoticed, and the absence of a significant result does not prove equality. The campaign is not extended after reading the intervals.
- **Aborted seeds.** The protocol excludes from the paired comparisons every seed with an `aborted` line and
  counts them; none occurred. No pair was replayed after a cut. With a real model a replayed pair would not be
  identical to the original (the API is not deterministic).
- **The PokerLM row is derived.** It is the opposite of the free-opponent rows against PokerLM, not a separate
  play-through: the two are the same hands.
- **The pilot's output-token threshold** was exceeded and accepted (see above).
- **What the intervals, p-values and MDE are.** The 95 % intervals are individual, one per cell, by bootstrap over
  pairs. A p-value is a count of bootstrap replications on the other side of 0 (an approximation, with a floor of
  2/10,001 here), not an exact test. The MDE is nominal, at 80 % power, computed from the observed standard error: it is
  not a bound on the real effect. C1 to C4 are already paired contrasts on the seeds shared by the two cells; there is
  no paired difference to another PokerLM checkpoint, because only one was played. Non-inferiority is not tested: an
  "inconclusive gap" is never to be read as "equal".
- **Not all seeds are new.** The pilot (`data/claude-bench/pilot/`, 10 pairs per cell, `seed_base` 1000 in its
  `meta.json` files) starts at the same `seed_base` as the campaign (1000): its 10 deals, seeds 1000 to 1009, are the
  first 10 of the 750 deals of every campaign cell. They were played again with new calls, so the answers are not the
  same, but the deals are, and the pilot was read before the campaign: the statement that the seeds and the sample size
  were fixed before any result was read concerns the campaign, not these 10 deals. The August anchor (`claude-haiku-4-5`
  in `data/token-maxing/league`) used the same seeds 1000 to 1749 by design, so it shares every deal with that cell and is
  not an independent sample. The exploratory extension uses seeds 1750 to 3249, which appear in neither the pilot, the
  campaign nor the August league; but it was decided after the campaign results were read, so it is exploratory (see its
  section) and not a confirmation.
- **Not reproducible from this repository**: (1) the balance of the provider console, which the author read after
  the campaign (45.21 USD consumed, equal to the ledger to the cent); (2) the vendor pricing page, quoted by date
  in `campaign.toml`, which changes.

## Reproduce

From the root of the repository, with the package installed. The first three commands read the committed
journals only: no key, no network, no checkpoint, no `torch` import.

```sh
# The matrix and the pre-registered comparisons (twice: the two outputs are byte-identical).
python3 -m pokerlm league --report data/claude-bench --matrix --config data/claude-bench/campaign.toml

# Replay every journal line on the engine from its logged actions (no agent, no API, no checkpoint).
python3 -m pokerlm league --verify-journals data/claude-bench
python3 -m pokerlm league --verify-journals data/claude-bench/pilot

# Descriptive counts, ledger total and the comparison with the August free controls.
python3 data/claude-bench/descriptive_counts.py data/claude-bench \
    --ledger data/claude-bench/ledger.jsonl --august data/token-maxing/league

# The pilot, including the dropped medium size.
python3 -m pokerlm league --report data/claude-bench/pilot --matrix --config data/claude-bench/campaign.toml
python3 data/claude-bench/descriptive_counts.py data/claude-bench/pilot
```

Counts printed by `--verify-journals` on this data: `data/claude-bench`: **12,000 OK, 0 KO**, 0 aborted lines,
0 skipped for missing actions, 9,080 "skipped, not a deal line" (the lines of `ledger.jsonl`, which sits in the
directory: expected); `data/claude-bench/pilot`: **80 OK, 0 KO**, 0 skipped. Read the OK/KO counters, not only the
exit status.

The checkpoint is not needed to read these results. To check it, `sha256sum` of `pokerlm-reference.pt` must give the
value in `campaign.toml` (`checkpoint_sha256`). The `code_sha256` recorded in the `meta.json` files
(`f73ae2d6bdb267d8d499dee853414bd74fc17972555125cdf5bcaf5d3a15b426`, in every `meta.json` of `data/claude-bench`, of its
`pilot/` and of `data/claude-bench-x`) is the hash of the code of the **version that produced the journals**, not of the
current release. It is the value that `python3 -c "from pokerlm.league.campaign import code_sha256; print(code_sha256())"`
prints on the tags `v0.1.1` and `v0.1.2`, where `pokerlm/league/` and `pokerlm/llm/` are byte-identical. The tag
`v0.1.0` has no `campaign.py`; the same rule (the `*.py` files of `league/` then `llm/`, in name order) gives
`30d97ac8d5fcc99e0c96e56d1cad2ae1300eb05bfcfcdf3b3f69e3da524fe306` on its files. The current code and the tag `v0.1.3`,
which added `pokerlm/league/rulebots.py`, give `c5b5bca5ac7f489b13bf93a176fe4f949640ebc57af5030cf96d2dfce28ad018`, the
value recorded by `data/rule-bots`. The `meta.json` files of `data/claude-bench` record `package_version` 0.1.0 and
those of `data/claude-bench-x` 0.1.2: the version string of the working tree when each was played, not a tag.

To play a cell again (this calls a paid API with **your own** key; the full campaign cost about 45 USD at the prices
above, and the answers of a real model are not deterministic, so a new run will not match these lines):

```sh
export ANTHROPIC_API_KEY=...    # your own key
python3 -m pokerlm league --config data/claude-bench/campaign.toml \
    --models claude-opus-4-8 --opponent pokerlm \
    --checkpoint checkpoints/pokerlm-reference.pt \
    --seed-base 1000 --deals 375 --budget-usd 60 \
    --ledger my-ledger.jsonl --out data/claude-bench --run-id claude-bench-a
```

`--budget-usd` is a cumulative cap shared through the ledger (a run refuses a pair whose reserved cost would pass
it), `--estimate` prints the worst-case cost of the campaign without any call, and `--stop-at <ISO-8601>` stops
between two pairs. The campaign configuration and every prompt and price it used are in `campaign.toml`.

## Exploratory extension (decided after reading the results above)

**Not a primary result.** After the intervals above had been read, one more cell was played to narrow the interval
of C1: `claude-opus-4-8` against PokerLM, 1,500 new duplicate pairs on seeds 1750 to 3249 (disjoint from the
seeds 1000 to 1749 above), with the same checkpoint, prompt, settings and prices. It lives in its own directory,
`data/claude-bench-x/`, with its own configuration and ledger. Its design and analysis were fixed in
`data/claude-bench-x/PRE-REGISTERED.md` and merged before any of its pairs was played. The campaign above was
neither extended nor rewritten. C1 to C4 keep the values and the Holm correction printed above, and are not
corrected again. Nothing in this section changes their conclusions.

Two analyses were registered, both with the statistics used above (bootstrap over pairs, 10,000 resamples, fixed
seed 20261008, 95 % intervals, no multiplicity correction). Command: `exploratory_analysis.py` (see "Reproduce"
below), which first checks that the seeds are disjoint and that every `meta.json` of both cells records the same
checkpoint, prompt, `max_tokens` and PokerLM temperature:

| Id | Analysis | Pairs | BB/100 | 95% CI | p | SE | MDE | Verdict vs 0 |
|---|---|---:|---:|---|---:|---:|---:|---|
| C1 (above, unchanged) | original cell alone, seeds 1000-1749 | 750 | +3.40 | [-55.37, +61.23] | 0.9061 | 29.61 | 82.96 | inconclusive gap |
| X1 | extension cell alone, seeds 1750-3249 | 1500 | +42.28 | [+1.93, +84.63] | 0.0406 | 21.38 | 59.90 | conclusive |
| X2 | exploratory aggregate, both cells pooled | 2250 | +29.32 | [-4.40, +63.08] | 0.0884 | 17.34 | 48.58 | inconclusive gap |

How to read it:

- **X1 alone** has an interval that excludes 0, but only just (lower bound +1.93, unadjusted p 0.0406). The
  extension was decided after the first result was known. Read alone, X1 is a second sample, not a confirmation.
- **X2, the pooled 2,250 pairs**, is the best estimate this data gives: +29.32 BB/100, with an interval that still
  contains 0. With all the data, `claude-opus-4-8` against PokerLM is **not distinguishable from break-even**. A
  real edge below about 49 BB/100 (the MDE of X2) could easily go unnoticed.
- The intervals of C1 and X1 overlap widely, from +1.93 to +61.23. No test of their difference was registered,
  and none is reported.
- `--report data/claude-bench-x --matrix` prints X1's row under its fixed "Primary comparisons" heading, with a
  Holm column (the configuration loader requires a non-empty `primary` list). By pre-registration that row is
  exploratory. The Holm label there is mechanical and is not a primary conclusion.

Quality and spend of the extension: 7,332 calls, all `ok`, all ending on `end_turn`, 0 off-format, 0 retries,
0 fallback, 0 aborted line, 0 rate-limit response, 0 error call. Every call returned the model id
`claude-opus-4-8`, and the longest raw answer was 6 characters (`descriptive_counts.py` on
`data/claude-bench-x`). The four fragments (run ids `claude-bench-x-a` to `-d`, 375 pairs each) ran concurrently
and all ended `completed`. **Real cost: 39.250785 USD**. It is the same in the journals, in the four `meta.json` and in
the `settle` lines of the extension's ledger (1,500 pairs settled, 0 open reservation). The sum of the call
latencies is 76.5 min. This spend is in addition to the 45.206013 USD of the pilot and campaign (see "Spend").
It is recorded in its own ledger, `data/claude-bench-x/ledger.jsonl`.

Reproduce (journals only: no key, no network, no checkpoint):

```sh
python3 data/claude-bench-x/exploratory_analysis.py \
    --original data/claude-bench --extension data/claude-bench-x \
    --ledger data/claude-bench-x/ledger.jsonl
python3 -m pokerlm league --report data/claude-bench-x --matrix --config data/claude-bench-x/campaign.toml
python3 -m pokerlm league --verify-journals data/claude-bench-x
python3 data/claude-bench/descriptive_counts.py data/claude-bench-x --ledger data/claude-bench-x/ledger.jsonl
```

`--verify-journals data/claude-bench-x` prints **3,000 OK, 0 KO**, 0 aborted lines, 0 skipped for missing
actions, and 3,000 "skipped, not a deal line" (the lines of `ledger.jsonl`, which sits in the directory: expected).

## Erratum (0.1.4)

Changes of prose made in release 0.1.4 after an external review. No figure, interval, p-value, verdict, journal or
`meta.json` was changed.

- **Pairing and variance.** "Protocol", "Unit and pairing" said that the luck of the cards "cancels" inside the pair.
  It now says that pairing reduces the variance: the cards are balanced between the two players, but the same deal can
  end as a small pot in one orientation and as an all-in in the other. The older wording survives in three docstrings
  that are not edited, because the code they sit in is frozen in this release (an edit under `pokerlm/league/` or
  `pokerlm/llm/` would change `code_sha256`): `pokerlm/league/match.py` ("The variance of the cards cancels out within
  the pair"), `pokerlm/league/report.py` ("cancels the variance of the cards within the pair") and
  `pokerlm/weightedit/duel.py` ("so luck of the cards cancels out"). Read them as "reduces the variance".
- **Seeds.** "Protocol", "Seeds and sample size" now says that the pilot started at the same `seed_base` as the
  campaign.
- **Limits.** Two limits added: "What the intervals, p-values and MDE are" and "Not all seeds are new" (the 10 pilot
  deals, the August anchor, the exploratory extension).
- **Code fingerprint.** "Reproduce": the old text said that the `code_sha256` of the `meta.json` files is the one
  printed for "the code of this release" and that the bump to 0.1.1 does not change it. That was wrong for the current
  release: `pokerlm/league/rulebots.py`, added in 0.1.3, changes it. The value `f73ae2d6...` is the code of the
  version that produced the journals, found on the tags `v0.1.1` and `v0.1.2`; the current code gives `c5b5bca5...`.
  The paragraph now says so, with the value of each tag.

## Erratum (0.1.5)

Change of prose made in release 0.1.5. No figure, interval, p-value, verdict, journal or `meta.json` was changed; the
text above is left as it was written.

- **Code fingerprint.** "Reproduce" and the 0.1.4 erratum say that the current code gives `c5b5bca5...`
  (`c5b5bca5ac7f489b13bf93a176fe4f949640ebc57af5030cf96d2dfce28ad018`). That is the value of the tags `v0.1.3` and
  `v0.1.4`, and of the journals of `data/rule-bots`; it is no longer the value of the current code, which prints
  `a7695756d4b648dbcf5c7365ae5f782c500a33c589f10c1208ebfc11266f5f1b` (recomputed for this release; pinned by
  `tests/test_paired_report.py::test_the_hashed_code_keeps_its_attestations`). The only change under the hash is
  `bootstrap_bb100_samples` in `pokerlm/league/report.py`, now drawn by batches from the same seeded generator to
  bound memory, with the same samples to the bit (`tests/test_league_bootstrap_batches.py`). The value recorded in the
  `meta.json` files of this directory, `f73ae2d6...`, is unchanged and still the one of the tags `v0.1.1` and `v0.1.2`.
