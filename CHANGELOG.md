# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.5] - 2026-12-11

### Added

- The distillation experiment (training one weight matrix of the reference model towards the strategy of an equilibrium
  solver on turn and river boards) is now published in the repository: its code (`pokerlm/distill/`), pre-registration
  and amendments, frozen configuration, calibration, decision, tables, per-arm descriptive outputs and tests
  (`tests/test_distill_*.py`), under `data/distill/`. The verdict, in the words of the report: "the pre-registered claim
  "C1 and no veto" holds on the imitation of the solver; nothing more is claimed." The same report says: "It is not
  evidence of better play." (see [`data/distill/RESULTS.md`](data/distill/RESULTS.md), "Verdict": the league and the
  duels show "no distinguishable difference", most of the gain is shared with a coarse base, and only one tier of
  training trees was read).
- The heads-up decision benchmark `bench-hu-v1` (a secondary instrument: imitation fidelity, costly decisions and duel
  loss, never aggregated) is now published in the repository: its code (`pokerlm/benchhu/`), protocol, freeze,
  diagnostics, decision table and tests (`tests/test_benchhu_*.py`), under `data/bench-hu-v1/`. It has no report of its
  own; its readings on the distilled models are in the "Bench HU v1" section of
  [`data/distill/RESULTS.md`](data/distill/RESULTS.md): "The bench thus sees the same as the league: no distinguishable
  difference in play between the students and the reference." Its stage-0 reading of the bet-size encoding is in
  [`data/bench-hu-v1/DECISION-STAGE0.md`](data/bench-hu-v1/DECISION-STAGE0.md): "The decision `d` is therefore EXPECTED,
  and the table cannot tell a mild encoding loss from a severe one."
- The bet-encoding experiment (the strategic cost of a collision between bet amounts, turn and river facing a first bet)
  is now published in the repository: its code (`pokerlm/betenc/`), pre-registration, sizes, decision, reports and tests
  (`tests/test_betenc_*.py`), under `data/bet-encoding/`. Its verdict is `indeterminate`, cause `strong-mute`, scope
  `turn+river`: "It does **not** say that collisions are harmless, and it does not say that they are costly." (see
  [`data/bet-encoding/d5/RESULTS.md`](data/bet-encoding/d5/RESULTS.md), "Verdict" and "What the cause says, and what it
  does not say"). Like the weight-editing and exploitation experiments, the three experiments are part of the repository
  but **not** of the wheel or the source distribution.

### Changed

- **Code fingerprint of the league.** The `code_sha256` of the league code (`pokerlm/league/*.py`, `pokerlm/llm/*.py`)
  is now `a7695756d4b648dbcf5c7365ae5f782c500a33c589f10c1208ebfc11266f5f1b`, no longer `c5b5bca5…`, which is the value of
  the code of the tag `v0.1.4`. The only change under the hash is the bootstrap of `pokerlm/league/report.py`, which now
  draws its resamples in batches (bounded memory) from the same seeded generator and gives the same samples to the bit.
  No journal and no `meta.json` was rewritten: the journals keep the fingerprint of the code that wrote them, which they
  replay at the tag `v0.1.4`. The reports of the league campaigns now carry an "Erratum (0.1.5)" that says so
  (see [`data/rule-bots/RESULTS.md`](data/rule-bots/RESULTS.md)).
- The seed-range judge of the exploitation guards (`tests/test_exploit_guards.py`, E8) now also declares the seed ranges
  of the distillation development deals and of the heads-up benchmark (eight ranges added to its `EXISTING` table), and
  the snapshot assertion `max(seeds) <= 21999`, which turned red as soon as any later experiment committed a journal
  with a higher seed, is removed: the law it checks is the per-range loop (no committed seed inside a range of the
  exploitation experiment) and the pairwise disjointness of all the ranges, both unchanged.
- The package version is 0.1.5.

### Notes

- The three experiments are published in the repository, outside the wheel and the source distribution. Their reports do
  not fingerprint their own code the way the league does, so they are not "frozen" in the sense of the league. The
  distillation records the hashes of its inputs (`frozen.toml` recomputes from `preregistration.toml`,
  `calibration.toml` and `targets-manifest.json`) and the `code_sha256` of the league code, not a hash of
  `pokerlm/distill/`. The bet-encoding decision names the commit of its instrument, not a hash of files. The run records
  of the benchmark readings (not published) carry the fingerprint of `pokerlm/benchhu/` that this release prints, except
  the four reference cells of the follow-up, played earlier. The code of `pokerlm/benchhu/` also changed after the
  freeze of `bench-hu-v1` (two corrections in `pokerlm/benchhu/paired.py`, pinned by
  `tests/test_benchhu_paired_sign.py`): the freeze replay of `data/bench-hu-v1/FREEZE.md` is silent only on the tree of
  the freeze and reports a difference on this release. The "Erratum (0.1.5)" of
  [`data/distill/RESULTS.md`](data/distill/RESULTS.md) gives the details; the sealed files were not touched.
- A review of the command lines of `pokerlm/distill/` and `pokerlm/benchhu/` made for this release found weaknesses
  (for example reads or guards that do not refuse a rerun, a stale tier or an incomplete input; a seal that checks no
  frozen file; deals aborted and counted 0.0; readers that fail on a torn line; and the `pilot` command, which records a
  wrong temperature, 0.8 instead of the 0.9 played by the proxy of the duel, and no dose in its registry of versions,
  a registry that is not published). The code is frozen and was not changed; the "Erratum (0.1.5)" of
  [`data/distill/RESULTS.md`](data/distill/RESULTS.md) lists them under "Known weaknesses of the frozen command lines
  (release review)" and states, for each, that the published readings were not affected.
- No weight and no output of the solver is published: not the trained students, not the targets, not the solver dumps.
  The reference checkpoint stays the asset of the release `v0.1.0`.
- The league journals and the journals of the loss breakdown of the distillation (`data/distill/league/` and
  `data/distill/loss-dev/`, 87.4 MB and 9.7 MB) are **not** in the repository. They can be regenerated; the replay of
  the league (`league --verify-journals`) and the reading of the loss breakdown need them, so those two checks are not
  available from a clone, while the tables, the pre-registration and the verdict files are.
- For the distillation, the heads-up benchmark and the bet-size encoding, the chronology of the pre-registrations and
  the tags or commits that their reports cite are attested by the private forge only: they are not in the public
  history. What a clone can check are the recorded SHA-256 fingerprints (`frozen.toml`, the `*.sha256` files,
  `manifest.json`), not the dates.
- The solver of the distillation, TexasSolver (AGPL-3.0), is cited by its pinned commit; it is neither redistributed nor
  linked, and this repository holds only an adapter.

## [0.1.4] - 2026-12-10

### Added

- `python -m pokerlm paired-report <dir> --reference <dir_ref>` (`pokerlm/paired.py`): for a new run of PokerLM against
  opponents, prints the **paired difference** to a reference run on the same adversaries and the same seeds, with its
  bootstrap interval, its Holm-adjusted p-value and its minimum detectable difference, side by side with the individual
  intervals. It stops with exit code 2 if an adversary or a seed is missing instead of merging silently. `league
  --report` is unchanged.
- `python -m pokerlm build-data --legacy-split`, which restores the original split by file. Its output is identical to
  the original one, whose SHA-256 are pinned by the weight-editing pre-registration, and `data/CHECKSUMS.txt` now holds
  two blocks (the default split, then the legacy one).
- A measurement of the overlap between the ACPC splits (`pokerlm/data/overlap.py`), with its command and its output under
  `data/acpc-overlap/` (`RESULTS.md`, `overlap.json`). See "Fixed".
- The exploitation experiment (a bounded overlay on the output distribution, against known opponents) is now published
  in the repository: its code (`pokerlm/exploit/`), pre-registration, frozen configuration, sheets, per-pair scores,
  manifests, reports, committed samples and tests (`tests/test_exploit_*.py`), under `data/exploit/`. Its verdict
  is `below_threshold`: the overlay did not improve on the reference against these opponents, and the safety
  statement concerns an overlay that moves the action distribution very little (see
  [`data/exploit/RESULTS.md`](data/exploit/RESULTS.md), "Publication (0.1.4)"). Like the weight-editing experiment,
  it is part of the repository but **not** of the wheel or the source distribution. The order of writing (freeze,
  then holdout sheets, then measurement) is attested by the private forge only: the public repository holds one commit
  per version and carries no public timestamp of that order. A post hoc, read-only control
  (`data/exploit/audit-sheet-hash.txt`) ties each journal to the committed sheet it used (23 cells: 16 green, 0 red,
  7 not applicable); it does not date anything.

### Changed

- **What the gate replays.** The README no longer says that every claim is replayed at every `make check`. It now
  separates what is recomputed from committed journals by separate commands, what is replayed with the weights, what
  is skipped for lack of a published artefact (each with an explicit `SKIP` line) and what is only described. The
  counts are those printed by `python -m pokerlm check-docs`: 80 `console` commands, of which 21 are verified by
  `make check-ci` (`--skip-requires`), 45 with the reference checkpoint in `checkpoints/` and 35 skipped, 0 divergences.
- **Variance.** The reports and the README said that the luck of the cards disappears inside a duplicate pair. They now
  say that pairing reduces the variance without removing it: the cards are balanced between the two players, but the
  same deal can end as a small pot in one orientation and as an all-in in the other. The older wording survives in
  three docstrings that are not edited (see "Notes").
- **Limits written down** in the reports of the rule-based opponents, the Claude bench, the weight-editing experiment
  and the exploitation experiment: what the intervals, p-values and minimum detectable differences are and are not; the
  three rule-based opponents share one decision engine, so a loss to two aggressive profiles does not isolate
  aggression; the `bench_easy` score does not predict the duels; pilot and anchor deals are not all new; the placebo
  sheet of `tight-aggressive` is nearly the same input as the real one. Each of these reports ends with an
  "Erratum (0.1.4)" that lists every change of prose. No figure, interval, p-value, verdict, journal or `meta.json`
  was changed.
- **Code fingerprint of the Claude bench.** The report said that the `code_sha256` recorded by the journals is the one
  of the code of the release. It is the one of the version that produced them (tags `v0.1.1` and `v0.1.2`); the current
  code gives the value recorded by the rule-based campaign. The report now says so.
- The package version is 0.1.4.

### Fixed

- **The training corpus was split by file, so deals were shared between `train`, `val` and `test`.** The 1,200 ACPC
  files are 10 bot pairings x 60 match numbers x 2 directions; the files of one match number replay the same deals under
  every pairing, and the two directions of a match replay the same cards. The original split gave each file to a split
  on its own. Measured by `data/acpc-overlap/RESULTS.md`: on that split, **64.03 % of the validation deals and 61.15 % of
  the test deals have a confirmed twin in `train`**. `build-data` now groups the files by match number (every pairing,
  both directions): 60 groups, 48 / 6 / 6, that is 960 / 120 / 120 files, and the measured intersection is **0** deals
  for the three pairs of splits. `--legacy-split` restores the original behaviour.
- **What this means for the published results.** The reference checkpoint was trained, and its validation loss, its
  generation and its evaluation figures were computed, on the **original split**. This release does not retrain it and
  does not recompute those figures: they are kept and attached to the legacy split, and a validation or test figure
  obtained on that split must be read knowing that most of those deals also appear in `train`. The descriptive counts
  of the corpus (sizes, deduplication) are regenerated on the new default split, with the legacy ones next to them. The
  weight-editing experiment, whose sets and hashes are pinned to the original split, is unchanged.
- The README no longer says that the whole public history is a single commit: it holds one commit per version.

### Notes

- Weight-editing experiment: the 0.0191 of the selection and the 0.0207 of the verdict are not a replication on new
  hands, because the grid read the same validation hands and the same set O. The vetoes are **not an independent
  validation**, and the KL veto is raised because non-inferiority is not shown, not because its 0.0429 exceeds its
  margin of 0.0500. `E_wins` stands.
- The code of `pokerlm/league/`, `pokerlm/llm/`, `pokerlm/exploit/` and `pokerlm/weightedit/` is **frozen** in this
  release: the hashes recorded by the journals and the attestations of the experiments are recomputed from that code,
  so an edit, even of a comment, would change them. This is why three docstrings that keep the older wording
  (`pokerlm/league/match.py`, `pokerlm/league/report.py`, `pokerlm/weightedit/duel.py`) are not edited; the reports say
  how to read them. The new `paired-report` lives in its own module for the same reason.
- The journals of `claude-bench` and `claude-bench-x` record a `code_sha256` that differs from the one of the current
  code: they are tied to the tag of the version that produced them (`v0.1.1` and `v0.1.2`), not to this release.

## [0.1.3] - 2026-12-09

### Added

- Three rule-based opponents for the league, `tight-passive`, `tight-aggressive` and `maniac`
  (`pokerlm/league/rulebots.py`): a frozen preflop table of the 169 starting hands, a Monte Carlo equity against a
  random hand compared with the pot odds postflop, no model, no network, only what their seat can see. Their
  parameters are hashed (`params_sha256`) and recorded in every run.
- A pre-registered campaign of PokerLM against those three opponents and two free controls, 2,000 duplicate pairs per
  opponent, under `data/rule-bots/` (the pre-registration, the journals and `RESULTS.md`), published as it came out.
  PokerLM **loses** against `tight-aggressive` (-95.90 BB/100 [-141.86, -51.12], Holm p 0.001) and against `maniac`
  (-266.86 BB/100 [-363.73, -166.59], Holm p 0.001). Against `tight-passive` the gap is **inconclusive**
  (-16.61 BB/100 [-44.24, +11.28], Holm p 0.241): the sample cannot tell whether PokerLM is ahead, behind or level,
  and a real gap below about 39 BB/100 could go unnoticed. The chain control (PokerLM against an agent that always
  folds, +71.78 BB/100) is inside the range written before the campaign. See
  [`data/rule-bots/RESULTS.md`](data/rule-bots/RESULTS.md) for the protocol, the limits and the commands that
  reproduce every figure without any key.
- `python -m pokerlm ui --opponent {pokerlm,tight-passive,tight-aggressive,maniac}`: play the local table against one
  of the rule-based opponents instead of the model (no model is loaded, so `--duel`, `--spectator`, `--self-check`,
  `--checkpoint` and `--allow-untrained` are refused with this option).
- The exploratory extension of the Claude bench, under `data/claude-bench-x/` (its pre-registration, configuration,
  journals, ledger and analysis script) and in a section of `data/claude-bench/RESULTS.md`: 1,500 more duplicate pairs
  of `claude-opus-4-8` against PokerLM, decided after the first results had been read, hence not a primary result.
  Pooled with the original cell (2,250 pairs), `claude-opus-4-8` against PokerLM is still not distinguishable from
  break-even (+29.32 BB/100 [-4.40, +63.08]). The primary comparisons of 0.1.1 are unchanged.

### Changed

- The interactive table draws the cards and the chips and paces its animations. The table state of the protocol
  gains a `street_bets_bb` field: what each seat has put in on the current street.
- The footer of the table names a rule-based opponent as the opponent rather than as a model, and the help of
  `python -m pokerlm ui` no longer breaks an option name across two lines.
- The package version is 0.1.3.

## [0.1.2] - 2026-12-07

### Added

- A pre-registered experiment on editing the weights of the model, under `data/weight-edit/` (the pre-registration, the
  sets including the sealed test set, the results of each run, `RESULTS.md`) with its code in `pokerlm/weightedit/` and its
  tests in `tests/test_weightedit_*.py`. It compares a **direct edit of one weight matrix** (the `fc2` of one block,
  closed-form update) with **fine-tuning** at the same FLOPs ceiling, on one measured preflop defect: the reference model does
  not fold weak hands priced out of the pot against a raise of more than 30 BB.
- The result, stated plainly. The pre-registered rule returned `E_wins`, which means "the edit passes and fine-tuning does
  not". It does **not** mean that the edit corrects the defect better: on the target, fine-tuning is far ahead (mean gain in
  target score 0.898 against 0.430 for the edit, over three seeds). Fine-tuning is set aside by two hard vetoes on collateral
  damage (loss on the validation corpus degraded by 0.0207 nats per token against a margin of 0.0200; KL to the reference
  degraded by 0.0429 against a margin of 0.0500, non-inferiority not shown). The configuration of fine-tuning was chosen on a
  selection set by a rule that kept the most damaging of three configurations that passed there, so the verdict depends on
  that choice. The limits are one defect, preflop heads-up at 200 BB, an oracle that is an equity against a random hand and
  not a solver, a model of 2.7 million parameters and three seeds. See
  [`data/weight-edit/RESULTS.md`](data/weight-edit/RESULTS.md) for the protocol, the hashes of the pre-registration and of
  the sealed set, and the commands that reproduce every figure without any key.
- The edited weights are not published: there is no edited checkpoint in the repository or among the assets of a release.

### Changed

- The package version is 0.1.2.

## [0.1.1] - 2026-12-07

### Added

- The Claude bench: `python -m pokerlm league --config <campaign.toml>` runs a campaign described by a
  configuration file (models, prices with their date, caps, pre-registered comparisons) on duplicated deals, against
  PokerLM or against the free opponents `always-fold` and `random-legal` (`--opponent`), with a checkpoint that must
  match a recorded SHA-256, an append-only spend ledger shared by every run (`--ledger`, `--budget-usd`), a
  deadline (`--stop-at`), a resume that replays interrupted pairs, and a worst-case cost estimate without any call
  (`--estimate`).
- `python -m pokerlm league --verify-journals <dir>`, which replays every journal line on the engine from its logged
  actions (no agent, no API, no checkpoint) and prints OK / KO counts.
- `python -m pokerlm league --report <dir> --matrix --config <campaign.toml>`: a pure report (no network, no `torch`)
  with the player by opponent matrix, bootstrap intervals, paired comparisons, a Holm correction over the
  pre-registered comparisons and the minimum detectable difference of each.
- The data and results of a campaign of two Claude models (`claude-haiku-4-5`, `claude-opus-4-8`) against PokerLM and
  the two free opponents, 750 duplicate pairs per cell, under `data/claude-bench/`, with `RESULTS.md` (protocol,
  matrix, limits, the commands that reproduce every figure without a key) and a pilot that includes a third model
  dropped for answering outside the required format.
- A section "How do Claude models fare against PokerLM?" in the README.

### Changed

- The README no longer says that PokerLM "plays worse than an agent that always folds": that is a score on a bench of
  52 situations (`bench_easy` 14/52 against 16/52), not a duel. Head to head, PokerLM beats an agent that always
  folds by +70.60 BB/100 [+69.30, +71.80].
- The package version is 0.1.1.

## [0.1.0] - 2026-12-04

### Added

- A small poker language model (a transformer written from scratch in PyTorch) with its notation and
  bucketed tokenizer, data pipeline, training loop, constrained generation and mechanical validity checker.
- Probes that measure what the model learned (hand strength, postflop board relations) and a handwritten
  benchmark, `bench_easy`.
- Ten chapters under `docs/` whose `console` blocks are replayed and compared byte for byte by
  `python -m pokerlm check-docs` (`make check`, or `make check-ci` without the checkpoint, corpus and GPU).
- An interactive table in the browser (`python -m pokerlm ui`, local use only) and a self-contained HTML atlas.
- A multi-model league on duplicated deals and a flush-targeted situation corpus, with the generated logs and
  reports under `data/token-maxing/` and `data/anti-flush-blindness/`.
- A C 7-card hand evaluator under `eval/`, bound through `ctypes` and used as an independent referee. It is
  built with `make -C eval libpokereval.so`; the Python wheel does not ship the library, the source
  distribution carries the C sources.
- `python -m pokerlm export-weights`, which writes the weights alone (no optimiser state) of a checkpoint.
- The reference checkpoint `pokerlm-reference.pt` (weights only, SHA-256
  `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`) as an asset of this release, uploaded
  right after the release is created
  (`https://github.com/jbr589/pokerlm/releases/download/v0.1.0/pokerlm-reference.pt`).
