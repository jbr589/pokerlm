# Results: rule-based opponents against PokerLM

This file reports one measurement, taken on 2026-12-09: the reference PokerLM checkpoint plays heads-up no-limit
hold'em against three fixed, public rule sets (tight-passive, tight-aggressive, maniac) and against two free controls
(`always-fold`, `random-legal`), on duplicated deals. Every figure below is printed by a command of this repository
(listed under "Reproduce") on the committed journals; nothing here comes from anywhere else, except the items named in
"Limits" as not reproducible from this repository.

The measurement is a **comparison against three hand-written rule sets**, not a ranking of poker strength: PokerLM is a
small model that scores 14/52 on its own bench of 52 handwritten situations (see the chapters under `docs/`), and
the rule sets never look at their opponent. The protocol, the parameters and the analysis were fixed in
`data/rule-bots/PRE-REGISTERED.md` before any pair was played. Read the limits at the end before quoting a number.

## Summary

- **tight-passive: inconclusive gap.** PokerLM scores -16.61 BB/100 [-44.24, +11.28] against it over 2,000 duplicate
  pairs (Holm p 0.241). The interval contains 0, so this sample cannot tell whether PokerLM is ahead, behind or level.
  It does **not** show the two are equal: the gap this sample detects with 80 % power is 39.13 BB/100 (45.19 at
  alpha/3).
- **tight-aggressive: PokerLM loses.** -95.90 BB/100 [-141.86, -51.12] (Holm p 0.001).
- **maniac: PokerLM loses.** -266.86 BB/100 [-363.73, -166.59] (Holm p 0.001). The interval is wide: the maniac's
  results swing a lot from pair to pair (SE 49.69), so the size of the loss is poorly known even though its sign is not in
  doubt.
- **The chain control is inside its range.** PokerLM beats `always-fold` by +71.78 BB/100 [+71.10, +72.45], and the
  expected range written before the campaign is 65.6 to 75.6. This says the measurement chain works. It says nothing about
  the rule sets themselves.
- **Descriptive control `random-legal`**: -237.84 BB/100 [-383.31, -91.97] (SE 75.30). It is outside the Holm family and
  carries no label.
- All five cells have 2,000 pairs scored and 0 excluded seeds.

## Protocol

- **Unit and pairing.** The unit is the duplicate pair: the same deal (the same `seed`) is played twice, the seats
  swapped (`direct`, then `mirror`). The cards are balanced between the two players, so pairing **reduces the variance**
  of the score; it does not remove it, because the same deal can end as a small pot in one orientation and as an all-in
  in the other. The figures are PokerLM's:
  positive BB/100 means PokerLM is ahead. `BB/100 = 100 * sum of pair scores / (2 * pairs)`, where the pair score of
  PokerLM is its net big blinds in both orientations (the opponent's scores, negated).
- **Seeds and sample size.** Seeds 20000 to 21999, 2,000 pairs (4,000 hands) per opponent, the same seeds for every
  opponent, disjoint from every seed under `data/`. No early stopping, no pilot, no extension: the sample size was fixed
  before any pair was played.
- **The opponents.** `pokerlm/league/rulebots.py`. Preflop, a frozen table of the 169 starting hands ranked by their
  equity against a random hand, cut at a share of all 1,326 combinations. Postflop, the Monte Carlo equity of the hand
  against a random hand (1,000 draws), compared with the pot odds. A bet or raise takes the legal size closest to its
  target; a seat never folds when there is nothing to call and raises at most three times per street. The parameters
  are the table of `PRE-REGISTERED.md`, hashed by `params_sha256` (`14fadb090801d64eb8a2e0c6996936b4a24b9a4bcdf6d3f4026a86248884ccc4`,
  recorded in every profile `meta.json`). The bots use no model, no network, and only what their seat can see.
- **Controls.** `always-fold` (folds whenever it acts) and `random-legal` (a uniformly random legal action, seeded by
  the deal and the orientation). Descriptive only.
- **PokerLM.** The reference checkpoint, SHA-256 `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`,
  sampled at temperature 0.8, on CPU. A run refuses to start when the file does not match the SHA-256 given on the
  command line. Every `meta.json` records it. No network, no key, zero cost.
- **Statistics, pre-registered.** Bootstrap over pairs, 10,000 resamples, fixed seed 20261008, 95 % intervals,
  two-sided p. The three profiles form one family, corrected with Holm at alpha 0.05; a gap is called "PokerLM wins" or
  "PokerLM loses" only when its Holm p is below 0.05, otherwise it is an "inconclusive gap", never an equality. The MDE
  (minimum detectable difference) is `(z(1 - alpha/2) + z(0.80)) * SE`: the smallest gap this sample would detect with
  80 % power; for the profiles it is also given at alpha/3. A seed with an aborted orientation is excluded and counted,
  never scored as 0; a sensitivity line would be printed above 0.5 % excluded seeds (none was needed).
- **Chain control.** PokerLM against `always-fold` must land in [65.6, 75.6] BB/100; outside, no verdict is read before
  the gap is diagnosed.
- **Audit.** `--verify-journals` replays every journal line on the engine and, for a rule-based seat, every decision of
  the bot (the journaled token must be the token the bot plays).

## Results

`--report data/rule-bots --vs-pokerlm` prints:

| Adversary | Pairs | Excluded seeds | BB/100 | 95% CI | p | SE | MDE | MDE at alpha/3 | Holm p | Reading |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| tight-passive | 2000 | 0 | -16.61 | [-44.24, +11.28] | 0.241 | 13.97 | 39.13 | 45.19 | 0.241 | inconclusive gap |
| tight-aggressive | 2000 | 0 | -95.90 | [-141.86, -51.12] | 0.000 | 23.23 | 65.08 | 75.16 | 0.001 | PokerLM loses |
| maniac | 2000 | 0 | -266.86 | [-363.73, -166.59] | 0.000 | 49.69 | 139.20 | 160.77 | 0.001 | PokerLM loses |
| always-fold | 2000 | 0 | +71.78 | [+71.10, +72.45] | 0.000 | 0.34 | 0.95 | n/a | n/a | descriptive |
| random-legal | 2000 | 0 | -237.84 | [-383.31, -91.97] | 0.002 | 75.30 | 210.97 | n/a | n/a | descriptive |

Chain control: PokerLM against always-fold +71.78 BB/100, expected between 65.6 and 75.6: inside.

How to read it:

- "p 0.000" is the printed rounding of a very small bootstrap p-value; the Holm p of 0.001 is the adjusted value
  that carries the verdict.
- **tight-passive.** The gap is not distinguishable from 0. The MDE is 39.13 BB/100 (45.19 at alpha/3), so a real gap of
  that order could be present and missed; the result does not show that PokerLM and this rule set are level.
- **tight-aggressive and maniac.** Both intervals exclude 0 and both Holm p-values are 0.001, below 0.05. PokerLM loses
  to these two rule sets on this sample. The maniac's MDE (139.20, 160.77 at alpha/3) is large because its pair
  scores vary widely; the observed gap of -266.86 is nevertheless beyond it.
- **Ordering.** No test compares the three profiles with one another, and no claim is made about which of them is the
  strongest player: each is a separate comparison against PokerLM, with its own variance.
- **always-fold.** The control is almost free of variance (SE 0.34), which is why its interval is narrow.
  The chain control is satisfied, so the other four rows can be read as produced by a chain that behaves.
- **random-legal.** Descriptive only: a large interval and no multiplicity correction; it is not a primary result.
- **Projection versus observation.** `PRE-REGISTERED.md` projected a minimum detectable difference of about 51 BB/100
  at alpha 0.05 for a low-variance opponent and said a high-variance one would most likely end in an inconclusive
  gap. The observed MDE of tight-passive is 39.13, lower than that projection; the MDE columns above replace it.

## What the journals contain

Each seat has a journal (`*.jsonl`, 4,000 lines: 2,000 pairs, `direct` and `mirror`, all `ok`, 0 aborted line), a
`manifest.json`, a `status.json` and a `meta.json`. The `meta.json` of a seat records the clock (`started_at`,
`finished_at`, UTC), the checkpoint SHA-256, the hash of the package code (`code_sha256`, see "Limits" for how to recompute it), the hash of the equity
sources (`equity_sha256`), the package and numpy versions, the evaluator used (`c` for the profiles), the parameters and
their hash, the SHA-256 of `PRE-REGISTERED.md` and the pre-registration commit
(`fa8f7d3b7c87ee3853f6c1d5c1900b9a435670e7`), the seed base, the number of deals, the temperature, the pairs played and
the aborted lines. The five seats started within 7 ms of each other on 2026-12-09 and all finished within a minute and
twenty seconds; they ran concurrently.

## Limits

- **The rule sets look at their own cards only.** Each bot compares the equity of its hand against a random hand
  with the pot odds. It never models its opponent, never reads a pattern and never adapts. A result against it says how
  PokerLM fares against this fixed, simple behavior, not against a strong player.
- **PokerLM at temperature 0.8, one checkpoint.** The reference checkpoint, sampled at 0.8, on CPU. Another
  temperature or another checkpoint could give other numbers. The sampling stream is the same on every seed whoever the
  opponent is.
- **No ranking of strength.** The three profiles are not compared with each other, and nothing here says one is a
  better player than another. "PokerLM loses" is a statement about 2,000 pairs on seeds 20000 to 21999, not about poker
  skill; "inconclusive gap" is not equality.
- **Sample size and variance.** The MDE of each comparison (39.13, 65.08 and 139.20 BB/100 for the profiles at alpha 0.05)
  is the gap detected with 80 % power; a smaller gap can easily go unnoticed. The maniac and `random-legal` cells have
  wide intervals: their point estimates are imprecise.
- **One campaign, no replay.** One run of the pre-registered protocol. The pre-registration holds a replay rule for a
  defect found in review after play; none was triggered.
- **Chronology is attested by the private forge, not by this repository.** The pre-registration commit was tagged
  `rule-bots-prereg` and pushed before the first pair; the `started_at` of every `meta.json` is later than the push, per
  the event log of the private forge (the push at 2026-12-09T00:23:51Z, the first `started_at` at
  2026-12-09T00:25:39Z). The tag and the event log are not reproducible from this repository; the clocks in the
  `meta.json` files are the repository's own record.
- **`code_sha256` covers part of the code only.** It hashes `pokerlm/league/*.py` and `pokerlm/llm/*.py`, not
  `pokerlm/table/engine.py`, `pokerlm/table/sizing.py` nor the bucket definitions, which fix the menu of legal tokens
  a bot chooses from. A change there would not move `code_sha256` and would still change the legal sizes. The commit of
  the repository is the reference for those files.
- **What `code_sha256` attests, and how to recompute it.** The five `meta.json` files record
  `c5b5bca5ac7f489b13bf93a176fe4f949640ebc57af5030cf96d2dfce28ad018`. That value is recomputed by
  `python3 -c "from pokerlm.league.campaign import code_sha256; print(code_sha256())"` on the current code, which has
  not changed under `pokerlm/league/` and `pokerlm/llm/` since the campaign (these directories are frozen, because any
  edit, or any file added there, would move the hash), and on the tag `v0.1.3`, where the same command prints the same
  value. The tag `v0.1.2` has no `rulebots.py` and gives `f73ae2d6bdb267d8d499dee853414bd74fc17972555125cdf5bcaf5d3a15b426`.
  The `package_version` recorded in these files is 0.1.2, the version string of the working tree when the campaign ran;
  the code it hashed is the code published as `v0.1.3`.
- **The three rule sets share one decision engine.** `pokerlm/league/rulebots.py` has one preflop table, one postflop
  rule (equity against a random hand compared with the pot odds) and one size snapping; the profiles differ only by the
  parameters of `PRE-REGISTERED.md`, and those move together (range widths, value thresholds, bluff rate, bet size).
  A loss to `tight-aggressive` or to the maniac therefore does not isolate aggression as the cause: no run varies one
  parameter at a time.
- **What the two controls control.** `always-fold` controls essentially the first decision of the hand, so it checks
  the measurement chain and little else. `random-legal` plays a uniformly random legal action, so its result depends on
  the menu of legal sizes the engine offers (how many tokens are raises or all-ins), not only on the absence of a strategy.
- **What the intervals, p-values and MDE are.** The 95 % intervals are individual, one per cell, by bootstrap over
  pairs. A p-value is a count of bootstrap replications on the other side of 0 (an approximation, with a floor set by the
  number of resamples), not an exact test. The MDE is nominal, at 80 % power, computed from the observed standard error:
  it is not a bound on the real effect. There is no paired difference to a reference checkpoint here, because only one
  checkpoint was played; with a second checkpoint played on the same seeds, `python -m pokerlm paired-report <dir>
  --reference <dir_ref>` computes it, side by side with the individual intervals. Non-inferiority is not tested, so
  an "inconclusive gap" is never to be read as "level".
- **The 14/52 bench does not predict these duels, and does not test the legal-action layer.** The 52 situations are
  written for 100 BB, 42 of them with six players (counted in `pokerlm/bench/bench_easy.py`, where 42 prompts carry
  `[6MAX]` and the 10 others are heads-up), whereas PokerLM learned, and plays here, in heads-up at 200 BB. The
  14/52 counts the type of the single most probable next token over the whole vocabulary (which can be `[SHOWDOWN]` or a
  card, see `docs/7-what-it-learned.md`); in a duel PokerLM samples among the **legal** actions at temperature 0.8,
  after the engine has masked everything else. The score on the bench and the result of a duel are two instruments.
- **Decisions are replayable on the same machine only.** `--verify-journals` recomputes every bot decision from the
  seed; the order of ties inside `numpy.argpartition` is not guaranteed across CPUs and numpy builds, so a replay on
  another machine may report a "bot decision mismatch" that is not a defect of the journals. The campaign and the replay
  below ran on one machine with the C evaluator, the same environment for both.
- **Controls' `meta.json`.** The `meta.json` of `always-fold` and `random-legal` carries the clock and the hashes, but not
  the `evaluator`, `profile`, `params` and `params_sha256` fields, which only exist for a rule set.
- **Sensitivity to very large pots.** Whether the result depends on a few large pots (a handful of big pairs) was not checked.
- **Not reproducible from this repository**: the forge's event log and the tag push date quoted above.

## Reproduce

From the root of the repository, with the package installed, the C evaluator built, and the same environment for the
campaign and the audit (`POKER_EVAL_DIR` set to the directory of the evaluator). The last two commands read the committed
journals only: no key, no network, no checkpoint.

```sh
export POKER_EVAL_DIR=<directory of the C evaluator>

# The campaign (about a minute and a half on one machine, five commands in parallel).
for adv in tight-passive tight-aggressive maniac always-fold random-legal; do
  OMP_NUM_THREADS=1 python3 -m pokerlm league --play-witnesses --witnesses $adv \
      --seed-base 20000 --deals 2000 \
      --checkpoint checkpoints/pokerlm-reference.pt \
      --checkpoint-sha256 264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d \
      --preregistration data/rule-bots/PRE-REGISTERED.md \
      --preregistration-commit fa8f7d3b7c87ee3853f6c1d5c1900b9a435670e7 \
      --temperature 0.8 --out data/rule-bots --run-id rule-bots &
done; wait

# Replay every journal line, bot decisions included (same machine, same POKER_EVAL_DIR).
python3 -m pokerlm league --verify-journals data/rule-bots

# The report (twice: the two outputs are byte-identical).
python3 -m pokerlm league --report data/rule-bots --vs-pokerlm
```

`--verify-journals data/rule-bots` prints **OK: 20000, KO: 0**, 0 aborted lines, 0 skipped for missing actions and
0 skipped as not a deal line, over 20,000 journal lines in 5 files. Read the OK and KO counters, not only the exit
status.

The checkpoint is not needed to read these results. To check it, `sha256sum` of `pokerlm-reference.pt` must give the
value above. The `params_sha256` is the one that
`python3 -c "from pokerlm.league.rulebots import params_sha256; print(params_sha256())"` prints for the committed code.
The committed journals are the record; a new campaign writes new files.

## Erratum (0.1.4)

Changes of prose made in release 0.1.4 after an external review. No figure, interval, p-value, verdict, journal or
`meta.json` was changed.

- **Pairing and variance.** "Protocol", "Unit and pairing" said that the luck of the cards "cancels" inside the pair.
  It now says that pairing reduces the variance, without removing it. The older wording survives in three docstrings
  that are not edited, because the code they sit in is frozen in this release (an edit under `pokerlm/league/` or
  `pokerlm/llm/` would change `code_sha256`): `pokerlm/league/match.py` ("The variance of the cards cancels out within
  the pair"), `pokerlm/league/report.py` ("cancels the variance of the cards within the pair") and
  `pokerlm/weightedit/duel.py` ("so luck of the cards cancels out"). Read them as "reduces the variance".
- **Code fingerprint.** "What the journals contain" points to "Limits", where a new item says that `code_sha256` is
  recomputed on the current code (frozen under `pokerlm/league/` and `pokerlm/llm/` since the campaign) and on the tag
  `v0.1.3`, and that the recorded `package_version` is 0.1.2 although the hashed code is the one published as
  `v0.1.3`.
- **Limits.** Six items added: what `code_sha256` attests; the three rule sets share one decision engine; what the
  two controls control; what the intervals, p-values and MDE are (and that no paired difference to a reference
  checkpoint exists here); the 14/52 bench does not predict these duels and does not test the legal-action layer; and the sensitivity to very
  large pots (a handful of big pairs), which was not checked.

## Erratum (0.1.5)

Change of prose made in release 0.1.5. No figure, interval, p-value, verdict, journal or `meta.json` was changed; the
text above is left as it was written.

- **Code fingerprint.** "Limits", "What `code_sha256` attests, and how to recompute it" says that the current code
  prints `c5b5bca5ac7f489b13bf93a176fe4f949640ebc57af5030cf96d2dfce28ad018` and has not changed under
  `pokerlm/league/` and `pokerlm/llm/` since the campaign. That holds for the tags `v0.1.3` and `v0.1.4`, whose code
  is the code that wrote the five `meta.json` files, and no longer for the current code. The command now prints
  `a7695756d4b648dbcf5c7365ae5f782c500a33c589f10c1208ebfc11266f5f1b` (recomputed for this release; pinned by
  `tests/test_paired_report.py::test_the_hashed_code_keeps_its_attestations`). The only change under the hash is
  `bootstrap_bb100_samples` in `pokerlm/league/report.py`, now drawn by batches from the same seeded generator to
  bound memory: its samples are those of the one-shot draw, to the bit (`tests/test_league_bootstrap_batches.py`
  compares them with the one-shot code kept as an oracle, with digests written by the earlier code, and with the pairs
  of this directory; the `vs-pokerlm` report of these journals is unchanged). The journals keep the hash of the code
  that wrote them, which is the code of the tag `v0.1.4`.
