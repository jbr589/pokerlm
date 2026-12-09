# Pre-registration: three rule-based opponents against PokerLM

Written on 2026-12-09, **before any pair of this campaign was played** against PokerLM. This file is committed,
tagged `rule-bots-prereg` and pushed before the first pair; the `meta.json` of every seat records its SHA-256 and
the commit that holds it. Nothing in it is a result.

## Question

PokerLM was measured against a model that plays the cards it sees (`data/claude-bench/`) and against two controls.
How does it fare against three **fixed, public rule sets** of the kind a player learns first: a tight-passive one, a
tight-aggressive one and a maniac? The opponents use no model, no network and no information the seat would not
have; they are deterministic from the seed. The question is asked once, on seeds fixed below.

## The opponents

`pokerlm/league/rulebots.py` (module docstring and tests `tests/test_rule_bots.py`). Preflop, a frozen table of the
169 starting hands ranked by their equity against a random hand; `R(x)` is the longest prefix of that ranking whose
combinations (pair 6, suited 4, offsuit 12) stay within `x * 1326`. The small blind raises to 2.5 BB with `R(sb_raise)`,
otherwise calls with `R(open)`, otherwise folds; the big blind after a limp re-raises with `R(reraise)` and otherwise
checks; facing a raise, a seat re-raises with `R(reraise)`, calls with `R(continue)`, folds the rest. Postflop, the
equity against a random hand by Monte Carlo (`mc_samples` draws) is compared with the pot odds `to_call / (pot +
to_call)`: facing a bet, a raise for value from `value_raise`, a call from the pot odds plus `call_margin`, otherwise
a bluff-raise with probability `bluff`, otherwise a fold; without a bet, a bet of `bet_pot_fraction` of the pot from
`value`, otherwise a bluff-bet with probability `bluff`, otherwise a check. A seat never folds when there is nothing
to call, and raises at most three times per street. A bet or raise takes the legal size closest to its target in
absolute distance in BB (a tie goes to the smaller amount).

Parameters, frozen (a change after this file is committed is a new pre-registration):

| profile | open | continue | reraise | sb_raise | value | value_raise | call_margin | bluff | bet_pot_fraction | raise_multiple | mc_samples |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tight-passive | 0.20 | 0.12 | 0.03 | 0.03 | 0.75 | 0.90 | 0.05 | 0.00 | 0.50 | 2.5 | 1000 |
| tight-aggressive | 0.30 | 0.15 | 0.08 | 0.30 | 0.62 | 0.62 | 0.00 | 0.10 | 0.66 | 3.0 | 1000 |
| maniac | 0.85 | 0.60 | 0.35 | 0.85 | 0.50 | 0.50 | -0.10 | 0.35 | 1.00 | 3.5 | 1000 |

Hash of the parameters, of the frozen preflop table and of the two constants (the 2.5 BB open and the cap of three
raises), printed by `python -c "from pokerlm.league.rulebots import params_sha256; print(params_sha256())"` on the
committed code:

`14fadb090801d64eb8a2e0c6996936b4a24b9a4bcdf6d3f4026a86248884ccc4`

## Design (fixed here, never extended)

- **Seeds 20000 to 21999**: 2,000 duplicate pairs (4,000 hands) per opponent, the same seeds for every opponent,
  disjoint from every seed in `data/` (the `seed` fields of the `.jsonl` files there run from 1 to 3249). No early
  stopping, no pilot: the sample size is fixed now.
- **Five seats against PokerLM**: the three profiles above, and the two controls `always-fold` and `random-legal`,
  which are descriptive (they enter neither the corrections nor the verdicts).
- **PokerLM**: the reference checkpoint, SHA-256
  `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`, temperature 0.8, on CPU, as in the other
  campaigns; the same sampling stream on every seed whoever the opponent is.
- **Play**: `python -m pokerlm league --play-witnesses --witnesses tight-passive,tight-aggressive,maniac,always-fold,random-legal
  --seed-base 20000 --deals 2000 --checkpoint <checkpoint> --checkpoint-sha256 <its SHA-256> --preregistration
  data/rule-bots/PRE-REGISTERED.md --preregistration-commit <commit> --out data/rule-bots --run-id rule-bots`, local,
  zero network, zero cost. Each seat writes a journal and a `meta.json` (clock, hashes of the checkpoint, of the code,
  of the equity sources, of the parameters and of this file, evaluator, counts).
- **Audit**: `python -m pokerlm league --verify-journals data/rule-bots` replays every line on the engine and, for a
  rule-based seat, every decision of the bot (the journaled token must be the token the bot plays). It must be run on
  the machine of the campaign: the order inside `numpy.argpartition` is not guaranteed across CPUs and numpy builds.

## Analysis (fixed here)

`python -m pokerlm league --report data/rule-bots --vs-pokerlm` prints, per opponent and from PokerLM's side (a pair
score is the opposite of the opponent's): pairs scored, excluded seeds, BB/100, 95 % CI (bootstrap over pairs,
10,000 resamples, fixed seed 20261008), two-sided p, standard error and minimum detectable difference (alpha 0.05,
80 % power); for the profiles also the minimum detectable difference at alpha/3. **The three profiles form one family,
Holm-corrected at alpha 0.05.** A gap is called "PokerLM wins" or "PokerLM loses" only if its Holm p is below 0.05;
otherwise it is an "inconclusive gap". **An inconclusive gap is not an equality**: it says the sample could not tell.
The controls carry no label.

- **Expected precision (a projection, not a result)**: the minimum detectable difference at 2,000 pairs is
  `3.13 x sd` at alpha 0.05 and `3.62 x sd` at alpha/3, where `sd` is the standard deviation of the pair score in BB
  (`50 * sd / sqrt(2000)` is the standard error in BB/100; the multipliers are `(z(0.975) + z(0.80))` and
  `(z(1 - 0.05/6) + z(0.80))` times `50 / sqrt(2000)`). The pair score of PokerLM against a model that plays its
  cards has `sd` of about 16.3 (`data/claude-bench/RESULTS.md`: the interval of the strongest model against PokerLM is
  about +-58 BB/100 over 750 pairs), i.e. about 51 BB/100 at alpha 0.05 and 59 at alpha/3; against `random-legal` it
  is about 70 (219 and 253 BB/100). **A low-variance opponent is the only case where a gap of about 50 BB/100 is
  detectable**; a high-variance one (the maniac, the random seat) will most likely end in an inconclusive gap.
  The observed `sd` is printed by the report (through the SE); it replaces this projection once the data exist.
- **Chain control**: PokerLM against `always-fold` must land in [65.6, 75.6] BB/100. The earlier campaign measured
  +70.60 with a 95 % interval of [+69.30, +71.80] (about +-1.3); the tolerance of +-5 around that value is chosen
  here, wider than that interval on purpose. Inside: the measurement chain works. Outside: **no verdict is read
  before the gap is diagnosed**, and the campaign is published all the same.
- **Aborted seeds**: a seed with an aborted orientation is excluded from every statistic and counted, never scored as
  0. When the excluded seeds exceed 0.5 % of an opponent's seeds, the report adds a sensitivity line: the excluded
  seeds counted at PokerLM's worst observed pair score against that opponent (BB/100, interval, Holm p).
- **Replay rule**: if a defect of a bot is found in review after play (a rule not doing what its docstring says), the
  **whole campaign is replayed** under `data/rule-bots-r2/` with run id `rule-bots-r2`, never patched in place: the first
  campaign is marked "superseded", both are published, and the verdict is read on the replay.
- **A negative result is published**: whatever the outcome (an inconclusive gap, a chain control outside its range,
  PokerLM ahead or behind), the journals, the metas and the report are committed and the write-up says what they
  show and what they cannot.

## Reporting

The results go to `data/rule-bots/RESULTS.md`; every figure in it is printed by a command of this repository on
committed files. `.gitignore` carries the exceptions that let the journals of `data/rule-bots/` and
`data/rule-bots-r2/` be committed.
