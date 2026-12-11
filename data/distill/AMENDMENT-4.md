# Amendment 4: decision bench v1 (secondary, exploratory)

Date: 2026-12-10, before the generation of T.

This file is written under the amendment procedure of `PRE-REGISTERED` (date, reason, state of the reads of T,
effect). `PRE-REGISTERED` (the document) and `preregistration.toml` are not modified; they stay as tagged
`distill-prereg`, as amended by `AMENDMENT-1`, `AMENDMENT-2` and `AMENDMENT-3`.

## State of the reads of T at this date

**None.** T has not been generated (the work directory holds no target of T), `t-reads.jsonl` does not exist and
`frozen.toml` is not committed. The grid of 24 configurations on V (tier 1,000, seed 0, selection half of
`val-hands`) has run; an uncommitted `frozen.toml` written by `campaign grid` sits in the working tree. No setting
chosen by the grid depends on this amendment, and the amendment changes none of them.

## Reason

An external review asked for a decision bench with a followed set and a reserved test, paired BB/100 gains and
diagnostics before any larger tier. The bench is frozen at tag `bench-hu-v1` =
`f665bbcf01fcf2b1e6efcd9a37d19cbf199b5fe9` (the `FREEZE` note of `data/bench-hu-v1/`); the SHA-256 of
`data/bench-hu-v1/manifest.json` is `a8f76b831dc39f1d7a2d003364a8e34fed9e24ad5ec70e16f35354ff390cf8d7`.

## Change

1. `frozen.toml` carries `bench_tag` (the commit the tag `bench-hu-v1` points at, read with git, no timestamp, so
   that the selection replays to the byte); the tag is an ancestor of the commit that freezes `frozen.toml`
   (guard in phases 1 and 3 of the T2 plan).
2. `calibration.toml` records, in a new `[bench]` table, the tag commit, the SHA-256 of the bench manifest and the
   SHA-256 of the reference follow-up measurement. The follow-up measurement is
   `data/bench-hu-v1/reference/follow-journals.sha256` (the `sha256sum` of the journals of the reference on the
   follow-up, seeds 71000-79999, 12 lines), SHA-256
   `a1a087bd1f63912cebf6988f8c82fa3e3ef4b8ac93d3f5083fa09c7ea52bbb4d`. **No margin, no MDE and no other value of
   `calibration.toml` changes**; the table is not read by the grid or by any verdict.
3. The follow set is read on the final students, on D0 and NS, and as Vn-versus-Vn+1 duels (registry of compared
   versions); no setting depends on it.
4. The reserved test is read once per final candidate, after `decision.json`, labelled `exploratory` in
   `bench-reads.jsonl`; any change guided by it declassifies the lot (spare range).
5. `RESULTS` gains a section "Bench HU v1" (paired gains with intervals, strata of lot `D`, coverage, stage 1 of
   the table), outside the test family and outside the verdict sentence.
6. Compute: the follow reads are declared at 9,000 pairs per cell (`[follow.*].n` of
   `data/bench-hu-v1/sizes.toml`: `bluff-hi`, `bluff-lo`, `maniac`, `tight-aggressive`; `[follow_duel].n` = 9,000)
   and `hours.wall_hours.follow_reads` = 0.819 wall hours; the test reads at 10,000 pairs per cell (`[test.*].n`,
   `[test_duel].n`) and `hours.wall_hours.test_reads` = 0.363 wall hours. They are counted in the bench ceiling
   `hours.H` = 9 wall hours (`sizes.toml`), separate from the 36-hour ceiling of T1 and T2. Every follow cell is
   under-powered (`sizes.toml`, `underpowered = true`): an interval containing 0 reads "no difference seen".

## Effect

C1, the vetoes, the verdicts, the escalation rule of `AMENDMENT-3` and everything else are unchanged. The bench is
secondary and exploratory; it never enters the verdict sentence.

Note on order: `calibration.toml` is touched after the grid ran (point 2, a provenance table only). The grid reads
`[margins]` alone, and `frozen.toml` records the SHA-256 of `calibration.toml` as it stands at the freeze commit.
