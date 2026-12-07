# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
