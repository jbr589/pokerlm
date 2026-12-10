# League report — multi-model ranking (“token-maxing” module)

> This report is produced by a
> **PURE** mode — `python -m pokerlm league --report data/token-maxing/league` (`pokerlm/league/report.py`)
> reads only the JSONL logs already committed under `data/token-maxing/league/`: no network, no
> `torch`, no model loaded. Replayable to the byte, years after the run (§4). The recorded logs are
> reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests).

## 1. What this ranking measures — and what it does not

**PokerLM is a weak opponent.** Its own bench of 52 hand-written situations
(`pokerlm/bench/bench_easy.py`) ranks it at **14/52**, BELOW the “always fold”
baseline (16/52) — cf. `docs/7-what-it-learned.md` §3 and `README.md`. This ranking therefore does
**not** measure “who plays poker best”: it measures **“who best exploits a
weak, predictable opponent, in 200 BB heads-up, on a duplicate-deal protocol”**. A
high score here says nothing about a model's strength against a competent opponent — it is an
exploitation bench, not a tournament.

That is also why the **free controls** (`always-fold`, `random-legal`) appear in the
ranking, on the same footing as the 8 paid models: a model that does not beat `always-fold`
**conclusively** (disjoint 95% CIs, never on the point estimate alone) has to show — and that is
precisely what we observe here (§3).

## 2. Method

- **Statistical unit: the duplicate pair**, never the isolated hand. `pokerlm.league.match` plays
  each deal (`seed`) twice, seat roles swapped (`direct`/`mirror`) — the cards are balanced
  between the two players, so pairing **reduces the variance** of the score without removing it (the same deal
  can end as a small pot in one orientation and as an all-in in the other). The score of a pair for a model is
  `net_bb(direct, seat 0) + net_bb(mirror, seat 1)`.
- **`BB/100` = `100 × sum(net_bb of the pairs) / N hands`** (`N hands = 2 × N pairs`).
- **95% confidence interval by non-parametric bootstrap** over the pair scores —
  10,000 draws with replacement, **fixed seed** (`pokerlm.league.report.BOOTSTRAP_SEED = 20261008`):
  two calls of `--report` on the same logs return an output identical to the byte (proved
  in §4).
- **Honesty of the ranking**: when the 95% CIs of two neighbouring models (ranking sorted by
  descending `BB/100`) overlap, the report writes **“inconclusive gap”** — it never
  separates two models on the point estimate alone.
- **The real cost** never comes from the JSONL (every line there carries `cost_usd: 0.0` — spend
  tracking goes through `BudgetTracker`, outside the pure game protocol, cf. `pokerlm/league/run.py`):
  it is read from `<run_id>.status.json` (`cost_usd_by_key`), the only source of truth.
- **N per model differs, and this is documented, not hidden** (§3): 6 of the 8 LLM models played
  all of the 750 pairs requested; `moonshotai/kimi-k2.5` stopped by itself on its
  spend cap (29/750, the pilot's “conditional GO”); `openai/gpt-oss-120b` was cut
  by an operational choice after 150/750 (cf. `data/token-maxing/RUN-league.md` §1 for the full
  detail of the `stop_reason` values). The two local controls (`always-fold`, `random-legal`) played the
  750 pairs requested, on the SAME seeds (1000-1749) as the network run — zero network, zero cost
  (gap filled by `pokerlm/league/run.py::_run_witnesses`).

## 3. Ranking

Produced by `python -m pokerlm league --report data/token-maxing/league` (output pasted as
is — reproducible, cf. §4):

| Model | N pairs | N hands | BB/100 | 95% CI | Off-format | Fallback | Aborted | Actual cost | Cost/100 hands |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| z-ai/glm-4.7-flash | 750 | 1500 | 271.20 | [+100.77, +432.40] | 2.1% | 0.1% | 0 | 0.1579 $ | 0.0105 $ |
| deepseek-v4-flash | 750 | 1500 | 191.63 | [+102.90, +285.27] | 0.2% | 0.0% | 0 | 0.3511 $ | 0.0234 $ |
| moonshotai/kimi-k2.5 | 29 | 58 | 149.14 | [-267.26, +766.40] | 27.6% | 15.5% | 0 | 1.0219 $ | 1.7620 $ |
| random-legal (control) | 750 | 1500 | 137.10 | [-115.03, +387.13] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |
| openai/gpt-oss-120b | 150 | 300 | 129.50 | [-47.50, +338.85] | 24.3% | 10.0% | 0 | 0.0933 $ | 0.0311 $ |
| mistralai/mistral-small-3.2-24b-instruct | 750 | 1500 | 59.43 | [-63.84, +184.27] | 0.4% | 0.0% | 5 | 0.1605 $ | 0.0107 $ |
| google/gemini-3-flash-preview | 750 | 1500 | 58.07 | [+8.03, +113.67] | 0.1% | 0.0% | 0 | 1.3276 $ | 0.0885 $ |
| qwen/qwen3.7-flash | 750 | 1500 | 27.33 | [-96.64, +152.07] | 0.1% | 0.0% | 2 | 0.0636 $ | 0.0042 $ |
| claude-haiku-4-5 | 750 | 1500 | -34.43 | [-91.00, +22.70] | 0.0% | 0.0% | 0 | 3.2280 $ | 0.2152 $ |
| always-fold (control) | 750 | 1500 | -70.60 | [-71.80, -69.30] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |

**Neighbour comparisons** (ranking sorted by descending `BB/100`, each line compares two
adjacent models): **all nine comparisons are “inconclusive gap”** — the 95% CIs
overlap from one end of the ranking to the other. Only immediate neighbours are compared
directly; the gap between the first (`z-ai/glm-4.7-flash`, +271 BB/100) and the last
(`always-fold`, -70.6 BB/100) is never asserted to be conclusive by transitivity — only the chain of
neighbour comparisons counts.

**Honest reading**: at the point estimate, `claude-haiku-4-5` (-34.43 BB/100) does **worse**
than `always-fold` (-70.60 BB/100) — it loses less, but does not beat the control that always
folds. Conversely, `random-legal` (+137.10 BB/100) outperforms at the point estimate
most of the paid models, `moonshotai/kimi-k2.5` and `openai/gpt-oss-120b` included. **None
of these gaps is statistically conclusive** (95% CIs overlapping along the whole chain): the
correct reading is not “chance beats the models” but “the current sample (29 to 750
pairs depending on the model) does not allow any of these gaps to be settled with confidence” — this is
exactly what the methodological honesty of §2 requires us to say, rather than ranking on the
point estimate alone.

## 4. Proof of reproducibility

```
$ python -m pokerlm league --report data/token-maxing/league > /tmp/report-a.txt
$ python -m pokerlm league --report data/token-maxing/league > /tmp/report-b.txt
$ diff /tmp/report-a.txt /tmp/report-b.txt
(empty diff)
```

Two consecutive runs of the `--report` mode, at different moments, return an output
**identical to the byte** — the bootstrap seed (`BOOTSTRAP_SEED`) is a constant of the module,
never derived from the clock or from the read order of the file system (the logs are
grouped by the `model` field of each line, never by `glob()` order, and the models are
sorted before the computation).

## 5. Real spend per key

The costs per model (“Actual cost” column of the §3 table) come from
`<run_id>.status.json::cost_usd_by_key`, never from the JSONL — the detail of the real spend per API
key (spend measured on the provider side, gaps explained) is in `data/token-maxing/RUN-league.md` §2,
not duplicated here. Summary: **~$5.36 in total over the 8 LLM models** (dominated by
`claude-haiku-4-5`, $3.228, and `moonshotai/kimi-k2.5`, $1.022); the two local controls
(`always-fold`, `random-legal`) cost **$0.00** — 1,500 pairs each played locally, zero
network calls (cf. `pokerlm/league/run.py::_run_witnesses`).

## 6. Limits

- **PokerLM is a weak opponent** (§1) — this ranking generalises to no other poker situation
  than “200 BB heads-up against this precise model, on seeds 1000-1749”.
- **N differs sharply depending on the model** (29 to 750 pairs) — the 95% CIs reflect it directly:
  `moonshotai/kimi-k2.5` (29 pairs) has a CI wider than 1,000 BB/100, almost uninterpretable
  on its own, whereas the models at 750 pairs have CIs two to three times tighter.
- **The off-format/fallback rate is not neutral on the sample**: `openai/gpt-oss-120b`
  (24.3% of deals off-format) and `moonshotai/kimi-k2.5` (27.6%) rest significantly on
  the documented fallback (`x -> c -> f`, cf. `pokerlm/league/agents.py`) rather than on a real
  decision of the model — their `BB/100` partly measures the quality of the fallback, not only that of the
  model.
- **No multiple-significance test** (correction for multiple comparisons) is applied
  to the nine neighbour comparisons of §3 — each is an isolated 95% test, not a
  familywise adjustment. At constant N, more pairs would tighten the CIs and could bring out
  conclusive gaps that are not yet so here.
- **What the intervals are, and what the report does not compute.** The 95% intervals are individual, one per row, by
  bootstrap over pairs. "Inconclusive gap" is decided by the overlap of two individual intervals, a rule of thumb, not a
  test of the difference between the two rows: no paired difference, no p-value and no minimum detectable difference is
  computed in this report (the later campaigns, `data/claude-bench/RESULTS.md` and `data/rule-bots/RESULTS.md`, print a
  p-value that is a count of bootstrap replications, an approximation, and a nominal MDE at 80% power, which is not a
  bound on the real effect). There is no paired difference to another PokerLM checkpoint either, because only one was
  played, and non-inferiority is not tested: an "inconclusive gap" is never to be read as "equal".

## Erratum (0.1.4)

Changes of prose made in release 0.1.4 after an external review. No figure, interval, ranking or verdict was changed.

- **Pairing and variance.** "Method", first item, said that the card variance "cancels out" within the pair. It now
  says that pairing reduces the variance without removing it. The older wording survives in three docstrings that are
  not edited, because the code they sit in is frozen in this release (an edit under `pokerlm/league/` or
  `pokerlm/llm/` would change `code_sha256`): `pokerlm/league/match.py` ("The variance of the cards cancels out within
  the pair"), `pokerlm/league/report.py` ("cancels the variance of the cards within the pair") and
  `pokerlm/weightedit/duel.py` ("so luck of the cards cancels out"). Read them as "reduces the variance".
- **Limits.** One item added: "What the intervals are, and what the report does not compute" (individual intervals,
  the overlap rule, no paired difference, no p-value, no minimum detectable difference, no non-inferiority).
