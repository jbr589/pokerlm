# Amendment 2: the resource rule counts the memory of the process, not of every thread

Date: 2026-12-09.

This file is written under the amendment procedure of `PRE-REGISTERED` (date, reason, state of the reads of T,
effect). `PRE-REGISTERED` (the document) and `preregistration.toml` are not modified; they stay as tagged `distill-prereg`.

## State of the reads of T at this date

**None.** No read of the sealed set T exists and **no target has been generated** (no solver output of the
experiment, for any set); `frozen.toml` does not exist. The only solver runs made before this amendment are the
20 trees of the bench (drawn from Tr beyond the last tier, used for nothing else), which measure resources and
time only.

## Reason

The pre-registered resource rule (`[generation] resource_stop` of `preregistration.toml`) reads:

> dump size x threads > 15 GB of peak disk, or RSS x threads > 15 GB: reduce the threads, else stop and report

It multiplies the RSS by the number of threads as if each thread were a process. The solver is **one
multithreaded process**: its threads share one address space, and one tree is solved at a time, with a single
dump on disk. The multiplication therefore has no physical basis, and the resulting thread reduction is not
linear in the thread count (the RSS of the process does not scale with the threads). Measured at the bench
(`data/distill/bench.json`, 20 trees, 10 threads): p90 of 50.26 s per tree, RSS 4.17 GB, dump 1.03 GB, peak disk
1.03 GB, 20 trees out of 20 converged. The old rule would cut these 10 threads to 3 for a process that uses
4.17 GB of the 15 GB allowed.

## Change

The rule bears on the memory of the process:

* **peak RSS <= 15 GB**, and
* **peak disk <= 15 GB** (one tree at a time),

with **no multiplication by the threads**. Beyond either limit: **STOP and report**. There is no automatic
reduction of the threads (the RSS does not depend linearly on the thread count). The 15 GB bound itself is
unchanged.

## Effect

* **Threads: 10 kept** (the `[execution] solver_threads` bridle, <= `threads_cap_contract` = 14); the bench is
  measured at 10 threads, so the projected hours need no rescaling.
* **Tier selection: otherwise unchanged**: the highest complete tier whose projection (`trees x p90 of the
  bench seconds per tree`, after reserving the 402 trees of T) fits under the 36 wall-hour ceiling; stop when
  1 000 training trees plus the 603 evaluation trees do not fit.
* Nothing else changes: tree, ranges, precision, iteration cap, splits, projection and metrics are as
  pre-registered (and as amended by `AMENDMENT-1`).
