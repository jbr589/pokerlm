# Amendment 1 to the protocol of the heads-up decision benchmark (v1): the null witness is pooled by seed

Date: 2026-12-10. Decided by the project owner on 2026-12-10 ("amend and keep the refusal"). Amends clause BC12 of
`PROTOCOL.md` / `protocol.toml` (tag `bench-hu-protocol`); nothing else.

## State of the reads at this date

Read so far: the pilot only (seeds 70000-70999: the pilot cells, the duels of control (b) and of the proxies, the
witnesses, the sizing). **No read of the follow-up (71000-79999 and the prefix `200000 + i`) and none of the test
(`160000 + i`, `400000 + i`, the reserved roots)**: `bench-reads.jsonl` holds four lines, all of kind `duel` and role
`pilot`, over seeds 70000-70999. This amendment is therefore written and committed before any read it could have
guided (RC10): no threshold, lot, margin or rule changed after a read of the follow-up or of the test.

## Why

The rule of BC12 as tagged (`duels.accept_null`, judged by BJ9) pools the `k = 5` cells of the null witness (the four
opponents and duel (b)) as if they were independent: it divides the mean gain by `sqrt(sum SE_i^2) / k`. The five cells
play the **same 1000 seeds**, so their pair differences are correlated (mean pairwise Pearson correlation 0.35, in
`pilot/witnesses.json`, `null.correlation`): they are close to one observation, and the tagged pooled z grows like
`sqrt(k)` for what is one. On the pilot, every cell passes (`|z| <= 3.090`, z = -1.99, -0.93, -2.01, -1.94, -0.01) but
the tagged pooled z is **-2.92**, beyond 2.576: the witness is **refused** under the tagged rule.

An investigation of the harness (draw streams shared between the hero, the bots and the engine: none; four other draw
offsets: z between -0.1 and -1.3) found no bias of the instrument. The seeds are what the cells share.

The right pooled quantity, for cells that share their seeds, is `compute_stat` on the **per-seed mean** of the pair
differences of the cells. Every figure below is reproduced by one versioned command:

```
python -m pokerlm.benchhu witnesses --journals <pilot journals> --checkpoint <reference checkpoint> \
    --checkpoint-sha256 264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d
```

It writes `pilot/witnesses.json` (keys `null.tagged_rule`, `null.amendment_1`, `null.correlation`) and
`pilot/WITNESSES.md`:

| reading | cells | gain (BB/100) | SE | z | verdict |
|---|---|---|---|---|---|
| tagged rule (naive pooling) | 5 | -66.84 | n/a (`sqrt(sum SE^2) / 5`) | -2.92 | refused (pooled) |
| per-seed mean, four opponents only | 4 | -83.49 | 40.29 | -2.07 | (reading aid) |
| per-seed mean, four opponents + duel (b) = Amendment 1 | 5 | -66.84 | 33.57 | -1.99 | accepted (cells and pooled) |

## Change

BC12, null witness: **the pooled mean is the z of the per-seed mean of the cells**, computed by
`pokerlm.league.report.compute_stat` (the function of BC3), instead of the mean of the cell gains over
`sqrt(sum SE_i^2) / k`.

Choices written here, before the amended rule reads anything new:

- **Cells in the mean**: the `k` of BC12, kept: the opponents (`tight-aggressive`, `maniac`, `bluff-lo`, `bluff-hi`)
  **and** duel (b), that is `k = 5`. Every cell of the null witness that shares the seed enters the mean.
- **Per-seed value**: for a seed `s`, the arithmetic mean over the `k` cells of the pair difference of the cell at `s`
  (candidate minus reference for an opponent cell, the pair score of the duel for duel (b)).
- **Missing seed**: the mean is taken over the seeds present in **every** cell. A seed absent from a cell is excluded
  from the pooled mean and counted (`n_excluded`, reported next to `n_seeds`); it is never read as 0.
- **Threshold**: `z(1 - 0.01 / 2) = 2.576` on the pooled z (1 percent level), unchanged.
- **Condition per cell**: unchanged: `|gain_i| <= z(1 - 0.01 / (2k)) * SE_i` (Bonferroni, `z(0.999) = 3.090` for
  `k = 5`), with `gain_i` and `SE_i` from `compute_stat` on the pairs of the cell itself.

Code: `duels.accept_null_paired(cell_pairs, alpha=0.01)`. `duels.accept_null` and the BJ9 judges are **not modified**.
A new judge, `tests/test_benchhu_amendment1.py`, pins the new law with literal values.

## What does not change

Doses (`delta1`, `delta2`), the sizes of `sizes.toml`, every threshold and range of the protocol, the primary family
(Holm-2 on `tight-aggressive` and `maniac`), the tag `bench-hu-protocol` (not moved), the other witnesses (T = 0.7,
T = 0.9, fold-more) and their reading. **The verdict of the tagged rule on the pilot, "refused", is kept and reported as
it was**: `pilot/WITNESSES.md` and `pilot/witnesses.json` carry both verdicts (`tagged_rule`, `amendment_1`).

## Status of the amended reading on the pilot

The null witness is **re-read under the amended rule on the pilot**, as a **declared secondary reading**: it is what the
calculation gives (accepted: every cell passes, the pooled z is -1.99, within 2.576), and it does not erase the
tagged verdict. For every read after 2026-12-10, the amended rule is the rule of BC12.

## Decision

The project owner, 2026-12-10: amend and keep the refusal; the amendment committed before any read of the follow-up; BJ9
untouched and a new judge for the new law; the null witness re-read under the new rule on the pilot as a declared
secondary reading; then gate B.
