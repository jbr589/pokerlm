"""Heads-up decision benchmark (v1) of PokerLM: protocol, statistics, duels between versions, witnesses.

Everything here is a layer ON TOP of `pokerlm.league`, `pokerlm.weightedit` and `pokerlm.exploit`, which stay
untouched (a behaviour variant is a subclass defined here). The written protocol is `data/bench-hu-v1/PROTOCOL.md`
and `protocol.toml`.

Modules of this phase: `inventory` (seed ranges, role guard, seal, audit-of-sources schema), `paired` (paired gain
and the primary family), `sizing` (the sizing rule and the hour budget), `reads` (journal of the reads and of the
versions compared), `bots` (the three opponents), `witness` (draw offset, proxy candidates, fold-more bias, dose
calibration), `duels` (duels between versions and control (a)), `verify` (journal replay), `replay` (decision
accessor on the public engine API), `freeze` (deterministic manifest), `run` (command line,
`python -m pokerlm.benchhu`).
"""
