# Amendment 1: two local changes to the pinned solver build

Date: 2026-12-09.

This file is written under the amendment procedure of `PRE-REGISTERED` (date, reason, state of the reads of T,
effect). `PRE-REGISTERED` (the document) and `preregistration.toml` are not modified; they stay as tagged `distill-prereg`.

## State of the reads of T at this date

**None.** No read of the sealed set T exists, **no target has been generated** (no solver output of the
experiment, for any set), and `frozen.toml` does not exist. The only solver runs made before this amendment are
scratch solves on random ranges, used to read the console schema and to check the two changes below; their
outputs were discarded and enter no result.

## Reason

The pre-registration fixes a betting tree (at most one raise per street) and a range floor
(`RANGE_FLOOR = 1e-3 x max`). Measured on the pinned build (`solver.toml`, commit
`02c8021ee1307c18aa1e76b772c6ae1451601bc6`), two defaults of the console tool contradict them:

1. **Raise limit.** The console tool counts the opening stake as one raise: its default `raise_limit = 4` allows
   three raises per street, and no console command changes it. With the pre-registered sizes, the tree measured on
   line L3 has more actions than the pre-registered one. The value `2` (the stake plus one raise) gives exactly
   the pre-registered tree: 24 action nodes and 68 actions on the turn of L3, and a node by node comparison with
   the exact tree of the abstraction (`abstraction.enumerate_tree`) finds no difference on L1, L2 and L3.
2. **Range threshold.** The range reader of the solver silently skips every combo whose weight is `<= 0.005`.
   Ranges derived from the reference model are normalised to a maximum of 1 and pruned at `1e-3`, so the
   threshold would silently remove the combos between `1e-3` and `5e-3` and make the effective floor `5e-3 x max`.
   The threshold is local to the function that parses a range string (`rangeStr2Cards`), used nowhere else; the
   change keeps only the skip of weights `<= 0`.

## Change

A local patch of two lines, applied to the pinned commit and built locally. It is **never redistributed** and
never linked (the solver is AGPL-3.0; this repository holds only the adapter and the generation script).

* `include/tools/CommandLineTool.h`: `int raise_limit=4;` becomes `int raise_limit=2;`
* `src/tools/PrivateRangeConverter.cpp`: `if(weight <= 0.005){` becomes `if(weight <= 0){`

SHA-256 of the patch (unified diff against the pinned commit): `d065c81ee6a0797e0c7d433cb4b989be905c2f98064c0358ecab1a45fe954318`

SHA-256 of the patched `console_solver` binary: `0286e5cbd6528ff0ac507fe3550d2942a576cc96e4fd57f3294abb77648d2554`

`generate` refuses to run when the SHA-256 of the binary it is given differs from the one in `solver.toml`.

## Effect

* **Tree: unchanged** with respect to the pre-registration (one raise per street, sizes {33, 67, 100 %} for bets and
  {50, 100 %} for raises, all-in), verified node by node against the exact tree on the three lines; the raise
  convention of the solver matches the pre-registered one (gap 0.000 BB).
* **Range floor: unchanged** with respect to the pre-registration: `RANGE_FLOOR = 1e-3 x max`. A combo of weight
  `2e-3` was checked to survive in the solved tree (the pristine build drops it). The fallback floor of `5e-3 x max`
  provided for this case is **not** taken.
* Nothing else changes: precision, iteration cap, splits, projection and metrics are as pre-registered.
