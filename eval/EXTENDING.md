# Extending the pokerlm evaluator

This document assumes the [`README.md`](README.md) has already been read (the
three steps (direct evaluator, DAG cache, 7-card stage) and the measured
figures are detailed there). It covers: the C↔Python boundary, the
architecture in 5 lines, how to modify or extend the code, and an index of the
gotchas already met.

## The architecture in 5 lines

1. `eval.c`: the direct 5-card evaluator, pure bit algebra (`eval5()`),
   proven exhaustively by `pokereval census` over the 2,598,960 hands.
2. `cache.c`: the same hand space, reorganised into a DAG by bottom-up
   hash-consing (`dag_build()` / `dag_eval5()`), 1,426,464 bytes, proven
   against step 1 by `pokereval cache`.
3. `eval7.c`: the 7-card stage (`eval7()` / `eval7_batch()`): the maximum
   over the C(7,5) = 21 5-card sub-hands, each evaluated by the step 2
   DAG. No new data structure, an enumeration on top of an instrument that is
   already proven, self-checked by `pokereval eval7-check`.

The public contract of all this is declared in a single file,
[`poker.h`](poker.h): it is the first thing to read to know what is exposed
(`eval5`, `dag_build`/`dag_eval5`/`score_to_class`, `eval7`/
`eval7_batch`) as opposed to what is internal to a `.c` file.

## The C↔Python boundary: measured, not assumed

The Python binding lives **outside this directory**, in pokerlm's Python
package: [`../pokerlm/eval7_c.py`](../pokerlm/eval7_c.py). It looks for
`libpokereval.so` first in the directory named by `POKER_EVAL_DIR`, then in
`eval/` at the root of the repository (build with `make -C eval
libpokereval.so`). This directory has no dependency on the Python code; it is
the Python code that depends on `libpokereval.so`.

What `eval7_c.py` does, precisely:

- `is_available()` tests that `libpokereval.so` exists and loads (it never
  raises: a caller must always be able to fall back on the pure Python
  evaluator `pokerlm.equity.eval7` if the library is absent);
- `_load()` does a `ctypes.CDLL(...)` once per process (cached in a module
  global) and declares the exact signature of
  `eval7_batch(hands, n, out)` (`uint8_t*`, `size_t`, `uint16_t*`);
- `eval7_c(cards)` converts a numpy `(N, 7)` array into a contiguous `uint8`
  buffer, calls `eval7_batch()` **once for the whole batch**, and returns
  `(N,)` `uint16` DAG classes (**1..7462, 1 = best hand**, the **opposite**
  sense to `equity.eval7`, where larger = better hand: never compare the raw
  values between the two evaluators, only the order of the differences, with
  the sign reversed).

**Why a single batched call and not a round trip per hand**: `eval7_batch()`
calls `dag_build()` at the top (`eval7.c`, idempotent: free after the first
call within a process). Building the DAG itself is fast (0.07 s, measured by
`pokereval cache`), but the **assembly of the classes** that feeds it
(`class_of`, enumeration + sort of the 2,598,960 5-card hands) costs
**~178 ms**, measured by isolating a batch of 1 hand in a **fresh** process
(fork+exec). Once the library is loaded in a process (`dlopen` reused), that
cost falls to 0.17 ms for an extra call: `ctypes` pays it **once per Python
process**, never per batch. The alternative mode, `pokereval eval7-batch` on
stdin/stdout with one subprocess per batch, pays that ~178 ms again in
**every** batch, which rules it out for any repeated use within a single
process (detailed measurements: README, section "The Python↔C boundary").

**Consequence for anyone extending this boundary**: any new function exposed
to ctypes must stay **batched** (N inputs → N outputs, a single call), never
one call per hand; otherwise the cost of `dag_build()` (or any equivalent
future initialisation cost) would be paid again at every crossing and would
cancel the DAG's throughput gain.

## How to modify or extend

- **Adding an evaluation path** (e.g. exposing `eval5` as a batch, or a new
  input format): follow the pattern of `eval7_batch()`: a batched signature
  in `poker.h`, the implementation in the `.c` file of the relevant step, a CLI
  subcommand added in `main.c` (`if (strcmp(argv[1], "...") == 0)
  return ...;`, see the existing dispatch table), and documented in
  `usage()`.
- **Tests and gates**: this directory has no separate `tests/`; the
  gates **are** the CLI subcommands themselves, each an exhaustive or
  statistical self-checker:
  - `pokereval census`: the exhaustive gate of step 1 (2,598,960 hands, 7,462
    classes, counts by category);
  - `pokereval cache`: builds the DAG, verifies `direct == naive == DAG`
    over the 2,598,960 hands (0 divergences expected), measures;
  - `pokereval eval7-check [n]`: the 7-card stage, DAG against direct
    evaluation over `n` random hands (default 500,000), independently of any
    external evaluator;
  - `make check` = the three gates above, in that order; it exits non-zero
    at the first failure.
  The **ordering** gate against the Python evaluator (`pokerlm.equity.eval7`)
  lives on the Python side,
  [`../tests/test_eval7_c.py`](../tests/test_eval7_c.py); it is what proves
  that the two independent evaluators agree on the ranking of hands (0
  divergences measured over 1,124,250 pairs). Any change to the output format
  of `eval7_batch()` must stay compatible with that test on the Python side,
  or update it accordingly.
- **Style**: `-Wall -Wextra -Werror`, C11, zero external dependencies; see
  `CFLAGS` in the [`Makefile`](Makefile). `-fPIC` everywhere (the same `.o`
  files serve the `pokereval` binary and `libpokereval.so`): a new `.c` file
  added to `LIBOBJS` inherits it automatically, with nothing more to
  configure.

## Index of gotchas

- **DAG level 1 keeps 48 nodes, not 13.** In raw index order, the column
  bound of a node encodes the suit of its card (3♣ and 3♦ do not have the
  same "last index", so their rows cannot merge). This can be checked in the
  table printed by `pokereval cache` ("nodes per level: 48 / 492 / 2,194 /
  8,246") and is explained in the README, section "Honest notes". Do not be
  surprised by a level 1 that is "too big": it is not a defect of the
  minimisation, it is the direct consequence of there being no suit
  canonicalisation at that level.
- **Known lead: suit canonicalisation.** The merge that would bring level 1
  down to 13 nodes would require canonicalising suits on the fly (the
  historical "Two Plus Two" evaluator does it); this is not done here, and is
  identified as the real tour de force that remains (README, end of
  step 2).
- **The two evaluators encode their scores in opposite senses.** `eval5()`
  (step 1, `poker.h`): a packed score where **larger** = better hand.
  `dag_eval5()` / `eval7()` (steps 2-3): a class where **smaller** = better
  hand (1 = royal flush). Comparing raw values between the two families is a
  silent error; only the order (with the sign reversed) is meaningful, and
  that is all the cross gates check.
- **`dag_build()` is idempotent, not free on the first call.** Do not call it
  in a hot loop thinking it costs nothing: a process's first call pays for
  the full assembly of the classes (~178 ms on the Python boundary side,
  dominated by the enumeration of the 2,598,960 5-card hands, not by the DAG
  itself at 0.06-0.07 s). It is a cost per **process**, not per call, which is
  the reason for choosing `ctypes` over one subprocess per batch (see above).
