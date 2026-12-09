# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
