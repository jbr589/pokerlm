# League measurement — after retraining

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests).

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files there are versioned) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` commands of step 3 of `VERDICT.md` (the timestamps cited here will then be different; the measurements of this document are not rewritten).

This document measures what retraining with a suit auxiliary objective
changes **at the table**, against three checkpoints with identical seed and steps
(88,850 steps):

- **reference**: `checkpoints/pokerlm-reference.pt` (absolutely read-only)
- **control**: `runs-anti-flush-blindness/20260808-053905/best.pt` (no `aux`)
- **treated**: `runs-anti-flush-blindness/20260808-052220/best.pt` (auxiliary objective ACTIVE)

The control reproduces the val loss of the reference to 15 decimals (training report);
any treated − control gap is therefore attributable to the auxiliary objective alone.

**What this bench measures**: the **exploitation of a weak opponent**, not
strength at poker. PokerLM scores 14/52 on its own bench of situations, **below**
the "always fold" baseline (16/52) — see
`docs/7-what-it-learned.md` §3. A model that beats mediocre opponents poorly
is therefore no strong player; the question asked here is
only: does retraining change, measurably, the way
it exploits these opponents?

## 1. Central fact: the instruments contradict each other

Four instruments played against the treated model (and, for the local controls, against
the reference and the control). The BB/100 figure is what **the opponent**
wins — the higher it goes, the worse PokerLM plays:

| Instrument | against REFERENCE (BB/100, 95% CI) | against CONTROL | against TREATED | Reading |
|---|---|---|---|---|
| `deepseek-v4-flash` | +191.63 [+102.90, +285.27] *(measured 2026-08-08, `data/token-maxing/REPORT-league.md`)* | — (outside the bounded paid scope) | **+220.10** [+111.70, +335.87] | PokerLM **slightly worse** (+15% opponent gain) |
| `z-ai/glm-4.7-flash` | +271.20 [+100.77, +432.40] *(ditto)* | — | **+139.83** [-54.30, +332.30] | PokerLM **better** (-48% opponent gain) |
| `random-legal` | +137.10 [-115.03, +387.13] | +137.10 [-115.03, +387.13] | **+469.50** [+197.43, +747.07] | PokerLM **clearly worse** (×3.4) |
| `always-fold` | -70.60 [-71.80, -69.30] | -70.60 [-71.80, -69.30] | **-71.00** [-72.20, -69.80] | almost unchanged |

**On the three instruments that actually play the hands against the
treated model** (`deepseek`, `glm`, `random-legal`), the three point estimates
point in **two opposite directions**: `deepseek` and `random-legal`
say "worse", `glm` says "better". And **the four 95% confidence intervals
against the treated model overlap their comparison with the reference
or the control, without exception** — none is disjoint. This is not
only "each comparison taken in isolation is inconclusive": it is
the signature of an effect **dominated by sampling noise** at this
sample size (750 pairs), not of a coherent directional effect.

**Explicit answer to the pre-registered criterion** — "are the CIs disjoint
from the `always-fold` reference [-71.80, -69.30]?": only `random-legal`
against the **treated** model is disjoint from the `always-fold` reference
([+197.43, +747.07] does not overlap [-71.80, -69.30] — logical, they are
two opponents of a different nature, the comparison is informative only to place the two
controls relative to each other, see §2). No treated-vs-control or treated-vs-reference
comparison, on any instrument, is
disjoint. The disjointness criterion is satisfied by **none** of the three
checkpoints against one another.

## 2. `always-fold`: a non-regression control, not a postflop instrument

`always-fold` cannot, **by construction of the code**, ever go beyond the
preflop: `AlwaysFoldAgent` (`pokerlm/league/agents.py:212`) folds as soon as
it acts, whether in the SB (immediate fold, before PokerLM even
speaks) or in the BB (fold as soon as it faces a bet) — the hand therefore cannot
reach the flop, whatever PokerLM does. Its BB/100 depends only on
a **purely preflop** statistic (PokerLM's pot-entry frequency
in the SB), and its interval is narrow (2.5 BB) because it is nearly
deterministic, **not** because it would be informative about the postflop.

*Methodological correction recorded*: a first attempt to
prove it with `grep -c 'FLOP' *.jsonl` (counting 0 occurrences over 1500 lines)
was an **invalid** proof — the log of the local controls carries
**no street field** (keys: `abort_reason, cost_usd, fallback_count,
idempotency_key, illegal_response_count, model, net_bb_llm_seat0,
net_bb_llm_seat1, orientation, prompt_sha256, response_excerpt, retry_count,
seed, status, usage`), so this grep returns 0 for **all** the local controls,
including `random-legal`, whose hands do go to the flop. The right
proof is the code of `AlwaysFoldAgent`, not a grep on a log format that does not carry the information sought.

`always-fold` remains useful as a **"nothing broke" control**: control and
reference are strictly identical (-70.60 BB/100, same CI to the hundredth) —
4th confirmation of the determinism of the pipeline after the val loss (training report), the
postflop probe and these controls themselves on `random-legal` (see below).
But it can say nothing about the perception of suits, which is postflop
by nature — presenting it as the decisive instrument would be a framing
error, corrected here.

## 3. Proxy "hands played beyond the preflop"

The log carries no street field; for lack of anything better, the fraction of
hands with `|net_bb_llm_seat0| > 1.5` serves as a **proxy** — a pot that is
settled by a simple preflop fold is bounded to ~1 BB of stake, so a `|net_bb| >
1.5` implies an additional bet beyond the preflop (a fold in the course of
the hand aside, structurally rare given the blind sizes). This
proxy says which instrument actually exercises what was modified:

| Instrument | hands with \|net_bb\| > 1.5 | Interpretation |
|---|---:|---|
| `always-fold` (treated) | 0.0% (0/1500) | never beyond the preflop — consistent with §2 |
| `random-legal` (reference) | 47.5% (713/1500) | actually plays the hands |
| `random-legal` (treated) | 51.7% (775/1500) | actually plays the hands |
| `deepseek-v4-flash` (treated) | 53.0% (795/1500) | actually plays the hands |
| `z-ai/glm-4.7-flash` (treated) | 65.4% (979/1498, over non-`Aborted` hands) | actually plays the hands |

The three instruments that exercise the postflop (`random-legal`, `deepseek`,
`glm`) are therefore indeed those that feed the table of §1; `always-fold`
is structurally excluded from it.

## 4. Exact commands and raw `--report` outputs

### 4.1 Local controls (free, zero network)

```
python -m pokerlm league --play-witnesses --checkpoint checkpoints/pokerlm-reference.pt --seed-base 1000 --deals 750 --out data/anti-flush-blindness/league-after/reference
python -m pokerlm league --play-witnesses --checkpoint runs-anti-flush-blindness/20260808-053905/best.pt --seed-base 1000 --deals 750 --out data/anti-flush-blindness/league-after/control
python -m pokerlm league --play-witnesses --checkpoint runs-anti-flush-blindness/20260808-052220/best.pt --seed-base 1000 --deals 750 --out data/anti-flush-blindness/league-after/treated
```

**Output of `--report data/anti-flush-blindness/league-after/reference`**:

```
| Model | N pairs | N hands | BB/100 | 95% CI | Off-format | Fallback | Aborted | Actual cost | Cost/100 hands |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| random-legal | 750 | 1500 | 137.10 | [-115.03, +387.13] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |
| always-fold | 750 | 1500 | -70.60 | [-71.80, -69.30] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |

Neighbour comparisons (ranking by descending BB/100):
- random-legal vs always-fold: inconclusive gap (overlapping 95% CIs).
```

**Output of `--report data/anti-flush-blindness/league-after/control`**:

```
| Model | N pairs | N hands | BB/100 | 95% CI | Off-format | Fallback | Aborted | Actual cost | Cost/100 hands |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| random-legal | 750 | 1500 | 137.10 | [-115.03, +387.13] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |
| always-fold | 750 | 1500 | -70.60 | [-71.80, -69.30] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |

Neighbour comparisons (ranking by descending BB/100):
- random-legal vs always-fold: inconclusive gap (overlapping 95% CIs).
```

**Output of `--report data/anti-flush-blindness/league-after/treated`**:

```
| Model | N pairs | N hands | BB/100 | 95% CI | Off-format | Fallback | Aborted | Actual cost | Cost/100 hands |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| random-legal | 750 | 1500 | 469.50 | [+197.43, +747.07] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |
| always-fold | 750 | 1500 | -71.00 | [-72.20, -69.80] | 0.0% | 0.0% | 0 | 0.0000 $ | 0.0000 $ |

Neighbour comparisons (ranking by descending BB/100):
- random-legal beats always-fold conclusively (disjoint 95% CIs).
```

(This last line compares `random-legal` with `always-fold` **within the
same treated checkpoint** — two opponents of a different nature against the
same PokerLM. It says nothing about treated-vs-reference, whose analysis is in
§1.)

Control and reference are **identical to the hundredth of a BB/100 and to the CI**
on the two local controls — 4th confirmation of the determinism of the training
pipeline (after the val loss to 15 decimals at training, the postflop probe,
and this identity itself).

### 4.2 Paid subset, bounded (against the treated model only)

The two cheapest models per 100 hands of the reference run
(`deepseek-v4-flash`, $0.0234/100 hands; `z-ai/glm-4.7-flash`,
$0.0105/100 hands — ids confirmed at the canonical source,
`pokerlm/llm/pricing.py`, `MODEL_IDS = tuple(PRICING.keys())`):

```
setsid nohup bash -c 'cd <repository root> && python -m pokerlm league \
  --models deepseek-v4-flash,z-ai/glm-4.7-flash --seed-base 1000 --deals 750 \
  --checkpoint runs-anti-flush-blindness/20260808-052220/best.pt \
  --out data/anti-flush-blindness/league-after/paid \
  --cap-usd-deepseek 0.50 --cap-usd-openrouter 0.30 --cap-usd-anthropic 0.01 \
  > data/anti-flush-blindness/league-after/logs/paid.log 2>&1' &
```

**Output of `--report data/anti-flush-blindness/league-after/paid`**:

```
| Model | N pairs | N hands | BB/100 | 95% CI | Off-format | Fallback | Aborted | Actual cost | Cost/100 hands |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| deepseek-v4-flash | 750 | 1500 | 220.10 | [+111.70, +335.87] | 0.3% | 0.0% | 0 | 0.3532 $ | 0.0235 $ |
| z-ai/glm-4.7-flash | 750 | 1500 | 139.83 | [-54.30, +332.30] | 2.1% | 0.0% | 2 | 0.1926 $ | 0.0128 $ |

Neighbour comparisons (ranking by descending BB/100):
- deepseek-v4-flash vs z-ai/glm-4.7-flash: inconclusive gap (overlapping 95% CIs).
```

## 5. Incidents recorded

### 5.1 `--cap-usd-anthropic 0` blocked, then worked around with `0.01`

The command originally planned (`--cap-usd-anthropic 0`) was
**refused** by the CLI before any network call, cost $0:

```
ValueError: cap_usd must be a strictly positive number, got 0.0
```

**Exact cause, in the code**:
- `pokerlm/llm/budget.py:102-103` — `BudgetTracker.__init__` refuses any
  `cap_usd <= 0` ("a zero or negative cap makes no sense: nothing could ever run").
- `pokerlm/league/run.py:339-343` — the **three** `BudgetTracker`s
  (`deepseek`, `openrouter`, `anthropic`) are built
  **unconditionally**, including when no Anthropic model
  appears in `--models`.

**Workaround retained**: `--cap-usd-anthropic 0.01`. No Anthropic model
was selected (`deepseek-v4-flash,z-ai/glm-4.7-flash`), so
this tracker was never used — it is a workaround for an
**implementation constraint of the CLI** (which does not accept 0 as a valid
value), **not** a relaxation of a real spending bound. Checked on
arrival: `cost_usd_by_key` of the two `status.json` files of the paid run contains
**only** the keys `deepseek-v4-flash` and `z-ai/glm-4.7-flash` — the
`anthropic` key is **absent**, so real Anthropic spend = **$0.00**.

A clean-up of the CLI (building the `anthropic` tracker only if an
Anthropic model is selected) was considered and **declined for this
measurement** — out of scope, on a file that carries the measurement protocol,
to be recorded as an idea for later improvement rather than done here.

### 5.2 OpenRouter timeout on the `z-ai/glm-4.7-flash` side

The paid run suffered, along the way, a network incident:

```
LLMUnavailableError: z-ai/glm-4.7-flash: {'message': 'The operation was aborted', 'code': 504}
```

This is **not** a fatal state: `last_error` logs the **last**
incident seen, it does not interrupt the run. `z-ai/glm-4.7-flash` finishes at
750/750 pairs, with 2 `Aborted` hands and 2.1% off-format responses —
**exactly the same off-format rate as in the reference run**
(`data/token-maxing/REPORT-league.md`), so nothing abnormal attributable to the treated checkpoint.

### 5.3 No cap was hit

`stop_reason = null` on both paid models — neither `deepseek-v4-flash`
($0.3532 / cap $0.50) nor `z-ai/glm-4.7-flash` ($0.1926 / cap $0.30)
reached its spending ceiling.

## 6. Real spend

Read from `cost_usd_by_key` of the `status.json` files of the paid run:

| Key | Real cost | Cap | Cap hit? |
|---|---:|---:|---|
| `deepseek-v4-flash` | $0.3532 | $0.50 | no |
| `z-ai/glm-4.7-flash` | $0.1926 | $0.30 | no |
| `anthropic` (never used) | $0.00 | $0.01 | n/a |

**Subtotal of the league measurement**: $0.5458. **Cumulative total of the study**
($0.0869 for the flush corpus, + $0.5458 here): **$0.6327**.

## 7. For the verdict

The effect measured at the table does not settle the matter: three instruments active
postflop (`deepseek`, `glm`, `random-legal`) give point
estimates in two opposite directions, and **none of the four 95% CIs
against the treated model is disjoint** from its comparison with the control or the
reference. This absence of a coherent directional signal is **consistent**
with what the postflop probe saw after retraining: in the `raise` context,
the auxiliary objective clearly improves the flush-equity relation
(+0.0002 → +0.0863 per equity point, both conditions satisfied),
but in the `limp` context condition (1) fails and the straight relation
collapses by a factor of 6.5. An internal effect that behaves differently
depending on the betting context (`raise` vs `limp`) is a plausible candidate to
explain why the league, which aggregates all betting contexts
together, shows no clear signal at this sample size.
**This consistency is noted, not presented as proof** — the CIs do not
settle it, and nothing here demonstrates that the postflop effect measured by the probe
translates into a net gain or loss at the table.
