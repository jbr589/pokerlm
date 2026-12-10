# Chapter 7 — What it learned

This is **the** question of the project. A transformer of 2,737,536 parameters has read
60 million tokens of poker hands, with a single objective: to predict the
next token. Nobody ever gave it the rules. Nobody ever
told it that a pair of aces is worth more than 7-2. It was never even told
what a card was.

Has it learned **hand strength**?

The answer fits in one number — **rho = +0.9100** (p ≈ 10⁻⁶⁵, n = 169) — and
it comes with a sharp limit, measured too: it learned strength
through the **ranks**, and practically **nothing** about suits.

---

## 1. The benchmark: measuring strength without asking the model anything

To say "the model knows that AA is strong", we need a strength reference
that owes nothing to the model. Two candidates:

- a **published ranking** (Sklansky-Chubukov, ranking tables). Rejected:
  it would be a memorised table, unverifiable in the repository, and calibrated for
  a decision (all-in/fold at shallow depth) that is not the corpus's;
- **raw equity against a random hand**: the probability of winning
  against an opposing hand drawn uniformly, full board. Retained, for
  two reasons. It is **computed** here, from the rules of poker
  (`pokerlm/equity.py`), so it is verifiable line by line. And it is the
  right notion **for this precise spot**: the corpus is heads-up 200 BB where
  the opener raises 57% of their hands and the opponent defends wide — the opposing
  range is close to random.

A wrong benchmark would give a wrong verdict, silently. It is therefore proven
twice, before being used:

- **against a reference evaluator** written to be obvious (the maximum
  over the 21 5-card subsets of 7): on 4,000 randomly drawn hands and
  **50,000 pairwise comparisons**, the order returned is identical,
  ties included. Including on the cases where a vectorised evaluator
  classically goes wrong: two identical full houses wrongly separated by a dead
  card, a quads kicker stolen by a small pair, three pairs whose
  kicker is not the third pair;
- **against published values**: preflop equity has been tabulated for twenty
  years. AA comes out at 85.1% (known value 85.3), KK at 82.2 (82.4), TT at 75.0
  (75.1), 22 at 50.3 (50.3), AKs at 67.3 (67.0). The worst hand is 32o at 32.3%,
  as expected.

## 2. Three precautions, each paid for by a real bug

### `[BOS]`, or how to make a model dumb without noticing

The model was trained with `add_special_tokens=True`, hence on
sequences starting with `[BOS]`. Yet `PokerTokenizer.encode()` is
`add_special_tokens=False` **by default**. A prompt without `[BOS]` takes
the validation loss from 1.2506 to 3.1801 nats (perplexity 3.5 → 24).

On the probe, the effect is sneakier than a crash:

| | with `[BOS]` | without `[BOS]` |
|---|---|---|
| rho against equity | **+0.9100** | +0.5994 |
| P(aggressive) of the 10 best hands | 0.775 | 0.711 |
| P(aggressive) of the 10 worst hands | 0.273 | 0.585 |
| strong − weak gap | **+0.502** | +0.127 |

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm eval --checkpoint checkpoints/pokerlm-reference.pt --seed 20260730 --probe --no-corpus --no-bos | tail -n 6
SAME MODEL, PROMPTS WITHOUT [BOS] — Spearman correlation against the preflop equity
  rho = +0.5994   p = 7.351e-18   n = 169
  10 strongest hands (AA…AQs): p_aggressive mean = 0.711
  10 weakest hands (42s…32o): p_aggressive mean = 0.585
  strong - weak gap = +0.127 (a negative sign would mean the opposite of emergence)
  The only change is the head token: rho goes from +0.9100 to +0.5994. Forgetting `[BOS]` breaks nothing noisily — it whittles the signal down.
```

Without `[BOS]`, the correlation remains "significant" (p ≈ 7·10⁻¹⁸): a
hurried analyst would still conclude that something emerged, but four times
weaker than it is. A forgotten head token breaks nothing
noisily — it shaves down the signal. The code therefore adds `[BOS]` and **checks**
that the first identifier is 1 (`encode_prompt()`, tested on the 52 prompts
of the bench and the 2,652 of the probe).

The converse matters just as much: we **cannot** settle for
`add_special_tokens=True`, which would also add `[EOS]` **at the end**. The
model would then predict what follows the end of a hand, not the next action.

### A reversed sign must be visible

A correlation of −0.8 and one of +0.8 have the same magnitude and say
the opposite of each other. The correlation is therefore computed against
**equity** (larger = stronger hand), where the positive sign, and it alone,
means "more aggressive with good hands". The report also prints
the gap between the 10 best and the 10 worst hands, where a reversal
would leap out.

Same requirement on the corpus: that the SB speaks first preflop is not
assumed, it is **verified on the data**. On the hands whose preflop is
exactly "someone raises, the other folds", the raiser is necessarily the
winner; if the SB really is the first to speak, it is therefore the SB who wins,
every time. Measured: **200,000 out of 200,000**. Reversed SB/BB labels
would pass a 50/50 split test without flinching — not this one.

### The instrument is tested before the object

`probe_hand_strength()` takes a **distribution function**, not a model.
`tests/test_eval.py` therefore injects fabricated distributions whose
answer is known, which go through exactly the same code as the real model
(construction of the prompts, aggregation per hand, statistic):

| injected distribution | expected rho | obtained rho |
|---|---|---|
| aggression = strength of the hand | +1 | +1.000000 (p < 10⁻¹²) |
| aggression = **inverse** of the strength | −1 | −1.000000 (p < 10⁻¹²) |
| aggression drawn at random (seed 42) | ~0 | −0.0950 (p = 0.219) |

A probe unable to tell these three cases apart would prove nothing about the
model. The Student p-value is itself checked against two anchors where
it has a closed form, without a memorised table: dof = 1 (Cauchy distribution) and
dof = 2.

## 3. The 52-situation bench: 14/52, below the baseline

`bench/bench_easy.py` — 52 hand-written situations, never altered. Its
scoring avoids two verified bugs:

1. `predicted_type = predicted[0] if predicted[0] in 'fxcb'` would **forget
   `r`**: the 15 situations whose correct answer is a raise would be
   counted wrong even when the model answered correctly;
2. an error list that compared `expected[0]` (one character) to `predicted`
   (the whole string) — `'r' != 'r 2.5 x'` — would display **correct** answers
   as errors.

Both are held by a counter-example test: a dummy model
that answers correctly must score 15/15 on the raises and produce an **empty**
error list.

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm eval --checkpoint checkpoints/pokerlm-reference.pt --seed 20260730 --bench
Model       : checkpoints/pokerlm-reference.pt
Parameters  : 2,737,536
Prompt      : first identifier = 1 ([BOS]), last = [PREFLOP] — verified, not assumed

bench_easy — 52 situations, as written
--------------------------------------
category              type    exact
heads_up             5/10    4/10
position             0/7     0/7
postflop_air         0/6     0/6
postflop_draw        4/5     4/5
postflop_nuts        3/10    0/10
preflop_premium      1/7     0/7
preflop_trash        1/7     1/7
GLOBAL              14/52    9/52

Baseline "always fold": 16/52 (31%)
Model (action type)                 : 14/52 (27%) — BELOW the baseline

Action-type errors (38/52):
  [premium_002 ] expected r_2.5x   (r)  predicted [SHOWDOWN] (?)
  [premium_003 ] expected r_2.5x   (r)  predicted [SHOWDOWN] (?)
  [premium_004 ] expected r_7.5x   (r)  predicted c        (c)
  [premium_005 ] expected r_7.5x   (r)  predicted [SHOWDOWN] (?)
  [premium_006 ] expected r_2.5x   (r)  predicted [SHOWDOWN] (?)
  [premium_007 ] expected r_7.5x   (r)  predicted [FLOP]   (?)
  [trash_002   ] expected f        (f)  predicted [SHOWDOWN] (?)
  [trash_003   ] expected f        (f)  predicted [SHOWDOWN] (?)
  [trash_004   ] expected f        (f)  predicted [SHOWDOWN] (?)
  [trash_005   ] expected f        (f)  predicted [SHOWDOWN] (?)
  [trash_006   ] expected f        (f)  predicted r_3x     (r)
  [trash_007   ] expected f        (f)  predicted c        (c)
  [nuts_001    ] expected b_0.5p   (b)  predicted x        (x)
  [nuts_002    ] expected b_0.5p   (b)  predicted 2h       (?)
  [nuts_004    ] expected b_0.67p  (b)  predicted [FLOP]   (?)
  [nuts_005    ] expected b_0.33p  (b)  predicted Js       (?)
  [value_001   ] expected b_0.67p  (b)  predicted [TURN]   (?)
  [value_002   ] expected b_0.67p  (b)  predicted [TURN]   (?)
  [value_003   ] expected b_0.5p   (b)  predicted [SHOWDOWN] (?)
  [air_001     ] expected f        (f)  predicted c        (c)
  [air_002     ] expected f        (f)  predicted c        (c)
  [air_003     ] expected f        (f)  predicted c        (c)
  [air_004     ] expected f        (f)  predicted c        (c)
  [air_005     ] expected f        (f)  predicted c        (c)
  [air_006     ] expected f        (f)  predicted c        (c)
  [draw_005    ] expected r_2p     (r)  predicted c        (c)
  [pos_001     ] expected r_2.5x   (r)  predicted [SHOWDOWN] (?)
  [pos_002     ] expected f        (f)  predicted r_3x     (r)
  [pos_003     ] expected r_2.5x   (r)  predicted [SHOWDOWN] (?)
  [pos_004     ] expected f        (f)  predicted r_3x     (r)
  [pos_005     ] expected c        (c)  predicted [SHOWDOWN] (?)
  [pos_006     ] expected f        (f)  predicted r_3x     (r)
  [pos_007     ] expected r_3x     (r)  predicted [SHOWDOWN] (?)
  [hu_002      ] expected r_2.5x   (r)  predicted f        (f)
  [hu_003      ] expected c        (c)  predicted f        (f)
  [hu_004      ] expected r_20x    (r)  predicted b_80x    (b)
  [hu_007      ] expected r_2p     (r)  predicted c        (c)
  [hu_008      ] expected b_0.5p   (b)  predicted x        (x)

Subset brought back into the corpus domain (heads-up 200 BB, 6 situations): 3/6 in action type (against 3/6 with the original prompt, out of domain)
```

**14/52 against 16/52: the model does not beat the brick wall.** The two scoring
traps that `pokerlm/eval.py` avoids change nothing here: 14/52 in
both cases.

This figure is real, it is published as it is — but it does not measure what one
thinks, and that can be demonstrated:

**The 52 prompts are out of the training domain, 100%.** They describe
6-max tables at 100 BB. The corpus is *exclusively* heads-up at 200 BB.
Counted in the 1.4 GB of `data/train.jsonl` on the legacy split (`data/legacy/train.jsonl`):

| token | occurrences in the corpus | bench prompts that use it |
|---|---|---|
| `[100BB]` | **0** | 52/52 |
| `[6MAX]` | **0** | 42/52 |
| `BTN` | **0** | 20/52 |
| `CO` | **0** | 8/52 |
| `UTG` | **0** | 5/52 |

**And 13 of the 38 errors are the model correctly applying a rule
it really learned.** It answers `[SHOWDOWN]` — "the hand is over".
Twelve of these thirteen prompts contain a fold before the decision point.
In heads-up, a fold **ends** the hand: in the legacy split's `data/legacy/train.jsonl`, out of
4,550,430 preflop folds, `[SHOWDOWN]` immediately follows **4,550,430 times,
that is 100.00%**.
The model learned this rule perfectly. The bench presents it with a six-player
table, where three folds end nothing.

The clearest example is `hu_004` (AKs facing a 3-bet). With the original
prompt (100 BB, `BTN`), the model answers `b_80x`, which makes no sense.
The same prompt faithfully translated into the corpus's domain — `[200BB]`, and
`BTN` → `SB` since in heads-up the button **is** the small blind — gives
`r_20x`: exactly the expected answer.

The six preflop heads-up situations that can be translated without corrupting the ground
truth give 3/6, as before translation. Six situations is too few
to conclude. The real in-domain measurement is the probe — 2,652 prompts,
all written in the exact language of the corpus.

> Translating the other 46 would have corrupted the labels: "KJo UTG → fold"
> is true in 6-max and false in heads-up. Rewriting the expected answers after
> seeing the model's would no longer be a measurement.

**What the 14/52 measures, and what it cannot say about a duel.** Two differences separate this bench from the games
played elsewhere in the repository (the duplicate-deal duels of the README and of `data/*/RESULTS.md`):

- *The situations.* All 52 prompts are written for 100 BB and 42 of them for six players (the `[6MAX]` row of the table
  above, which can be recounted in `pokerlm/bench/bench_easy.py`); the duels are played heads-up at 200 BB, the only game
  the model has read.
- *The decision.* The bench takes the **greedy** argmax of the next token over the whole vocabulary and scores its type:
  nothing prevents that token from being `[SHOWDOWN]` or a card (13 of the 38 errors above are `[SHOWDOWN]`). In a duel,
  the engine first masks every token that is not a legal action, and the model then **samples** among the legal ones at a
  temperature (`pokerlm/ui/agent.py`). The 14/52 therefore does not test that legality layer, and a duel does not test
  the bench's situations: the two figures are two instruments, and neither predicts the other.

## 4. The probe: rho = +0.9100

The protocol: for each of the 169 distinct preflop hands (13 pairs, 78
suited, 78 offsuit), we place the model in an **identical** opening
situation — the SB, first to speak, in heads-up 200 BB — and read its
next-token distribution:

```
[BOS] [NLH] [CASH] [200BB] [HU] [HERO] SB Ah Ad [PREFLOP] -> ?
```

`P(aggressive) = P(r_*) + P(b_*)`, averaged over **all** the suit
realisations and the **two writing orders** (the corpus writes the cards in
dealing order, not sorted): 12 prompts per pair, 8 per
suited hand, 24 per offsuit hand — 2,652 in all.

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm eval --checkpoint checkpoints/pokerlm-reference.pt --seed 20260730 --probe --no-corpus
Model       : checkpoints/pokerlm-reference.pt
Parameters  : 2,737,536
Prompt      : first identifier = 1 ([BOS]), last = [PREFLOP] — verified, not assumed

MODEL — Spearman correlation against the preflop equity
  rho = +0.9100   p = 9.696e-66   n = 169
  10 strongest hands (AA…AQs): p_aggressive mean = 0.775
  10 weakest hands (42s…32o): p_aggressive mean = 0.273
  strong - weak gap = +0.502 (a negative sign would mean the opposite of emergence)
  (maximum P(all-in 'a') over the 169 hands: 0.0000)
  Suited vs offsuit (model): 61/78 in the right direction, mean gap +0.0003, median +0.0001, |gap| > 0.02 on 0/78, gap > 0.10 on 0/78 (max +0.001)
  Suited vs offsuit (real equity): 78/78 in the right direction, mean gap +0.0275, median +0.0270, |gap| > 0.02 on 66/78, gap > 0.10 on 0/78 (max +0.040)

model's P(aggressive) (y axis)  x  equity against a random hand (x axis)
 0.805 |                                   111311                 1  1
       |                            1  112211      1  1  1
       |                        1       21111  1             1 1
       |                     1     1 111
       |                    1  11 21 5113
       |                 111 321 24 3211
       |         2  121 23 1213 3121 1
       |      11  212 122 112  2
       |     1   1     1   1  1 1
       |            1    1
       |
       |               1  11 1
       |   1  1 1  2   1
       |        1   1
       |        12 112 1 1  1
       |    1   1     1   1
       |     11  11
       |      1  1
       | 13  121
 0.191 |1   1
       +--------------------------------------------------------------
        0.323                                                    0.851

Detail of the extremes:
  AA   equity  85.1%   P(aggressive) 0.805   P(fold) 0.001
  KK   equity  82.2%   P(aggressive) 0.795   P(fold) 0.001
  QQ   equity  80.0%   P(aggressive) 0.750   P(fold) 0.000
  JJ   equity  78.0%   P(aggressive) 0.738   P(fold) 0.000
  TT   equity  75.0%   P(aggressive) 0.782   P(fold) 0.000
  …
  62o  equity  34.4%   P(aggressive) 0.215   P(fold) 0.455
  72o  equity  34.4%   P(aggressive) 0.219   P(fold) 0.453
  52o  equity  34.2%   P(aggressive) 0.225   P(fold) 0.399
  42o  equity  33.3%   P(aggressive) 0.208   P(fold) 0.447
  32o  equity  32.3%   P(aggressive) 0.191   P(fold) 0.464
```

The scatter is that of a clear monotonic relation. At the extremes: AA raises
in **80.5%** of cases and never folds (0.1%); 32o raises in **19.1%**
of cases and folds in 46.4%.

The result does not depend on the noise of the benchmark — four independent
Monte Carlo estimates:

| samples per hand | seed | rho |
|---|---|---|
| 25,000 | 20260730 | +0.9100 |
| 25,000 | 1 | +0.9108 |
| 25,000 | 2 | +0.9107 |
| 100,000 | 20260730 | +0.9108 |

## 5. The ceiling: what the corpus already contained

A model imitates what it has seen. If the 2009 bots had never linked
hand strength and aggression, the model could not have learned it from them. This
ceiling can be measured: the same statistic, applied to the real
opening frequency of the SB in the corpus, over **2,880,000 hands**.

*(Evaluated on the legacy split: this checkpoint was trained on it, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/train.jsonl
$ python -m pokerlm eval --checkpoint checkpoints/pokerlm-reference.pt --seed 20260730 --corpus-only --train-path data/legacy/train.jsonl
Model       : checkpoints/pokerlm-reference.pt
Parameters  : 2,737,536
Prompt      : first identifier = 1 ([BOS]), last = [PREFLOP] — verified, not assumed

Corpus orientation: over 200000 hands "SB raises, the other folds", the SB wins 200000 times (100.0%) — the SB does speak first preflop.
CORPUS (the 2009 ACPC bots themselves) — Spearman correlation against the preflop equity
  rho = +0.8003   p = 6.132e-39   n = 169
  10 strongest hands (AA…AQs): p_aggressive mean = 0.771
  10 weakest hands (42s…32o): p_aggressive mean = 0.259
  strong - weak gap = +0.512 (a negative sign would mean the opposite of emergence)
  Suited vs offsuit (corpus): 65/78 in the right direction, mean gap +0.1291, median +0.1295, |gap| > 0.02 on 66/78, gap > 0.10 on 43/78 (max +0.510)
  Model / corpus agreement: rho = +0.8455  p = 2.311e-47  n = 169
  Hands observed: 2,880,000
```

Three numbers to read together:

- model ↔ equity: **+0.9100**
- corpus ↔ equity: **+0.8003**
- model ↔ corpus: **+0.8455**

The model correlates *more* with equity than with the corpus it learned it from.
The flattering reading — "the pupil has surpassed the master" — is **false**, and the
next section shows why.

## 6. The limit: ranks, yes; suits, no

A poker hand has two dimensions: the **rank** of the cards (A, K, …), and
their **relation** — same suit or not. The second is invisible card by
card: it exists only in the comparison of the two tokens. It is
exactly the kind of thing attention is supposed to be able to do.

Let us compare each suited hand with its offsuit twin (`AKs` against `AKo`),
78 pairs, with strictly identical ranks:

| | model | corpus (the bots) | real equity |
|---|---|---|---|
| suited more aggressive than offsuit | 61/78 | 65/78 | 78/78 |
| mean gap | **+0.0003** | **+0.1291** | +0.0275 |
| median gap | +0.0001 | +0.1295 | — |
| pairs whose gap exceeds 0.02 | **0/78** | 66/78 | — |
| pairs whose gap exceeds 0.10 | **0/78** | 43/78 | — |

The model gives the right **sign** a little more often than chance (61/78,
z = 4.98), but its maximum gap over the 78 pairs is **0.001** — a thousand
times too small. The bots, for their part, play their suited hands **13 points**
more aggressively, and exceed a 10-point gap on 43 pairs.

**The model did not learn suits.** It learned a ranking by ranks.

And this is what explains the paradox of §5. The hands on which the corpus
deviates most from raw equity are the suited connectors — 64s, 54s,
65s, 53s, 75s — which the bots over-play (rightly: their postflop playability
is worth more than their raw equity). The eight hands where the corpus is most
aggressive relative to the model are **all** suited: 82s (+0.40), 72s
(+0.36), 62s (+0.35), 42s (+0.32), 92s, 52s, 83s, 84s.

The model therefore correlates better with equity than its teacher not because
it would have understood something more, but because it **dropped**
the dimension that made its teacher deviate from raw equity. A
smoother model, not a finer one.

## 7. Verdict

**Yes, hand strength emerged — in its rank dimension, and that one alone.**

What is established:

- a model that was shown only sequences of tokens, without a single rule,
  produces a **monotonic and clear** function between the real strength of a hand and
  the probability of raising: rho = **+0.9100**, p ≈ 10⁻⁶⁵, n = 169, stable across
  four independent estimates of the benchmark;
- the signal is **massive**, not marginal: 80.5% aggression with AA against
  19.1% with 32o, on a protocol where **nothing** changes between the two
  prompts except two card tokens;
- the orientation is verified in both directions: the probe returns +1 and −1 on
  fabricated witness cases, and the corpus was checked (200,000/200,000) on
  the identity of the first player to speak.

What is not:

- **suits were not learned** (suited/offsuit gap ≤ 0.001 over
  78 pairs, against 0.129 on average for the imitated bots). What the model
  extracted is therefore not "the strength of a hand" in the poker sense, but an
  **order on the ranks**;
- none of this says that the model *represents* equity internally. A
  distributional imitation would suffice to produce the same curve. What the
  probe establishes is the **input-output relation**; looking inside to
  see whether a direction of the embedding space carries strength is the work
  of chapter 8;
- the measurement bears on **one** situation (SB opening, heads-up 200 BB). The
  bench suggests a much weaker model postflop, but since this bench is
  entirely out of domain, it does not allow a conclusion;
- **the bench remains below the baseline** (14/52 against 16/52). A model can
  perfectly well rank 169 hands by strength and remain unable to play a
  table it has never seen;
- **the 14/52 is not a duel result.** It scores the type of the greedy next token on 52 prompts written for 100 BB (42 of
  them six-player), whereas a duel is heads-up at 200 BB and samples among the legal actions (§3, last paragraph before
  the probe). The same model can therefore sit below an always-fold baseline on the bench and ahead of an always-fold
  opponent in a duel without contradiction: the two measure different things, and the bench does not test the
  legality layer.

The honest conclusion lies in the gap between these two findings. The same
model, the same hour, the same weights: **27%** on an out-of-domain
decision bench, and **rho = +0.91** on an in-domain probe. This is not a
contradiction, it is the difference between "knows how to play poker" and "has
discovered, on its own, that there is an order on hands". Only the second
claim is demonstrated here — and it was the question asked.

## Summary

| Point | Finding |
|---|---|
| Question | Does a model trained to predict the next token, with no rule at all, learn hand strength? |
| Benchmark | Equity against a random hand, computed in the repository (`pokerlm/equity.py`), validated against a reference evaluator (50,000 comparisons) and against published values |
| Probe | 169 hands × all the suit combinations × 2 orders = 2,652 prompts, identical opening situation |
| **Main result** | **rho = +0.9100, p = 9.696·10⁻⁶⁶, n = 169** |
| Magnitude | AA: 80.5% aggression, 0.1% fold — 32o: 19.1% aggression, 46.4% fold |
| Robustness | +0.9100 / +0.9108 / +0.9107 / +0.9108 over four Monte Carlo estimates |
| Corpus ceiling | The ACPC 2009 bots themselves: rho = +0.8003 (2,880,000 hands); model/corpus agreement: +0.8455 |
| Measured limit | Suits not learned: suited/offsuit gap ≤ 0.001 over 78 pairs (bots: +0.129 on average, > 0.10 on 43 pairs) |
| `bench_easy` | 14/52 on action type (27%), 9/52 exact — **below** the "always fold" baseline of 16/52 (31%) |
| Measured cause | 52/52 prompts out of domain (`[100BB]`, `[6MAX]`, `BTN`, `CO`, `UTG`: **0** occurrences in the corpus); 13 of the 38 errors are `[SHOWDOWN]`, the heads-up rule "a fold ends the hand" — true 4,550,430 times out of 4,550,430 in the corpus |
| Scoring bugs fixed | `r` missing from `'fxcb'` (15 raises counted wrong); error list comparing a character to a string |
| `[BOS]` pitfall | Without the head token, rho drops to +0.5994 and the strong/weak gap from +0.502 to +0.127 — without ever raising an error |
| Verdict | **Positive emergence on ranks, null on suits.** The model discovered on its own an order on hands; it did not discover that two cards of the same suit are worth more |
