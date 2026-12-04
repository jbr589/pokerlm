# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
