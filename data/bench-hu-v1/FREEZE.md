# Freeze of the heads-up decision benchmark v1

Frozen on 2026-12-10, local tag `bench-hu-v1` on the commit that adds this file (`data(benchhu): freeze`). The tag
`bench-hu-protocol` (`2199d47`) dated the written thresholds; this tag dates everything a later reader may lean on.

## What is frozen

- `manifest.json`: written by `python -m pokerlm.benchhu freeze`; the SHA-256 of every protocol file (15 entries,
  `freeze.REQUIRED`), of the code of `pokerlm/benchhu/` (24 files) and of the judges `tests/test_benchhu_*.py`
  (14 files), the seed ranges and the bot fingerprint. Replay: `python -m pokerlm.benchhu freeze --dry-run | cmp -
  data/bench-hu-v1/manifest.json` (silent when the tree is unchanged).
- `reference/fidelity-v.json`, `reference/fidelity-roots.json`: the imitation fidelity of the reference checkpoint
  (SHA-256 `264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d`) on V and on the reserved roots, each
  written by `python -m pokerlm.benchhu fidelity --lot {v,roots} --targets <tree directory> --checkpoint <file>
  --checkpoint-sha256 <sha> --out <file>`; two runs write the same bytes. The two lots are never pooled.
- `reference/follow-journals.sha256`: `sha256sum` of the journals of the reference on the follow-up (seeds
  71000-79999, 9000 pairs per cell, the 4 development opponents). The journals stay off the repository; `python -m
  pokerlm.benchhu verify --dir <journal directory>` replays them.

## Reference values (printed by the commands above)

| Lot | Classes | Lines | Items | KL mean [95 % CI, bootstrap by class] |
|---|---|---|---|---|
| V | 67 | 199 (2 trees without item) | 9429 | 1.2965 [1.2186, 1.3833] |
| reserved roots | 29 | 87 | 4116 | 1.3277 [1.2198, 1.4464] |

This is imitation fidelity against the solver targets, not a value loss.

## Hours (BC11)

Ceiling `H = 9` wall-clock hours (`sizes.toml`). Spent at gate B: reference on the follow-up 4 min 21 s (4 cells in
parallel, `started_at`/`finished_at` of the journals), reserved roots 54 min 46 s for the first 72 trees plus 11 min 14 s
for the 15 trees added after the review (4 threads, journal start and end stamps), fidelity under one minute.
The ceiling is not reached.

## Notes

- The follow-up journals record `benchhu_code_sha256` of the code at their run; the code changes after them rename
  the manifest file (`freeze.MANIFEST_NAME`) and set the alpha of the reserved roots (`sizes.ROOTS_ALPHA`, checked by
  `freeze.check_protocol`) and the default work directory (`run.DEFAULT_WORK`); none touches what is played.
- The reserved roots are sized with alpha 0.025, the rule of the cells (BC4, `sizing.roots_alpha` in `protocol.toml`):
  29 classes, relative MDE 0.1497. A first freeze used alpha 0.05 (24 classes); the review caught it before any push,
  the 24 classes are the prefix of the 29 and their trees were kept.
- BC11 in `PROTOCOL.md` no longer states "about 2.5 h" for the reserved roots (text of the tag `bench-hu-protocol`):
  it points at `hours.wall_hours.reserved_roots` of `sizes.toml`, the value the sizing command computes.
- The default work directory of the command line is `~/.local/share/pokerlm-bench-hu`, or `POKERLM_BENCH_HU_WORK`.
- `manifest.json` hashes the protocol files, the code and the judges; `reference/**`, `pilot/**` and this file are
  protected by the tag only.
- Every follow-up cell is under-powered (`sizes.toml`): an interval containing 0 reads "no difference seen", never "no
  difference".
