# The pokerlm evaluator

A poker hand-value calculator in C, placed under `eval/` in the pokerlm
repository. It follows the established lineage of hand evaluators: the direct evaluator
replays Cactus Kev's approach (bit masks, equivalence classes), and the cache
replays the idea of the "Two Plus Two" evaluator (a state table walked card by
card), rediscovered here through automatic minimisation rather than through
hand-written rules.

Zero dependencies, C11, `make` is enough.

## Step 1: the direct evaluator (`eval.c`)

A 5-card hand in the 2-character format (`Ah Kd 7c …`) is projected onto the
13 rank × 4 suit matrix: four `uint16` masks, one per suit. Everything else is
bit algebra, in ordered checks from the strongest to the weakest:

- **flush**: popcount of a column == 5;
- **straight**: `m & m>>1 & m>>2 & m>>3 & m>>4` over the union of the columns,
  plus the special case of the A-2-3-4-5 wheel (`m & 0x100F`), a straight to
  the 5;
- **multiplicities** (pairs, three of a kind, four of a kind): with no
  counter at all, through intersections/unions of the 4 columns (`ge2`, `ge3`,
  `ge4`);
- **packed score**: `category << 26 | high_field << 13 | low_field`, the two
  fields being rank masks. Within a category, comparing the scores as integers
  orders the hands correctly.

**Exhaustive gate** (`pokereval census`): all 2,598,960 hands are enumerated,
and the census by category and the number of distinct classes must land
exactly on the known values, including the **7,462 equivalence classes**
popularised by Cactus Kev:

| category | hands | classes |
|---|---:|---:|
| straight flush | 40 | 10 |
| four of a kind | 624 | 156 |
| full house | 3,744 | 156 |
| flush | 5,108 | 1,277 |
| straight | 10,200 | 10 |
| three of a kind | 54,912 | 858 |
| two pair | 123,552 | 858 |
| pair | 1,098,240 | 2,860 |
| high card | 1,302,540 | 1,277 |
| **total** | **2,598,960** | **7,462** |

## Step 2: the cache (`cache.c`)

The tree of **ordered** hands (descending index: the first card of an ordered
hand is never a 2), walked one card per level, leaves = class 1..7462
(1 = royal flush, obtained by binary search over the distinct scores; a nod to
Cactus Kev's 4,888 products).

The tree is minimised into a **DAG by bottom-up hash-consing**: two nodes merge
as soon as their whole future is identical. The classic equivalences (a flush
that has become impossible, dead kickers) fall out on their own, with no
hand-written rule. The descending order is what makes the merge safe: an
"already consumed card" column is structurally unreachable.

**Measured figures** (`pokereval cache`, Intel Core Ultra 7 265K, WSL2):

| | size | nodes per level |
|---|---:|---|
| naive cache (combinadic index, `uint16`) | 5,197,920 B | — |
| raw tree (no merging) | 33,039,032 B | 52 / 1,326 / 22,100 / 270,725 |
| **minimised DAG** | **1,426,464 B** | 48 / 492 / 2,194 / 8,246 |

That is **27.4% of the naive cache** and **4.3% of the raw tree**. Build time:
0.07 s. Cross-check `direct == naive == DAG` over all 2,598,960 hands:
0 divergences.

| throughput (M hands/s, 5 runs) | sequential | random |
|---|---:|---:|
| direct evaluation | ~70 | ~25 |
| naive cache | 790-850 | 99-111 |
| DAG cache | 590-620 | 99-130 |

## Honest notes

- Sequential order flatters the tables outrageously (prefetching); the
  "random" column is the most representative of real use. The DAG beats the
  naive cache there in 4 runs out of 5 (typically ~125 against ~105 M hands/s),
  with overlap from one run to the next. The WSL2 noise is accepted, hence the
  ranges. The explanation for the gain: 1.4 MB fits in the CPU caches, 5.2 MB
  does not. Compression is not merely a RAM saving; it is what pays for the
  throughput.
- Level 1 keeps 48 nodes, not 13: in raw index order, the column bound of a
  node encodes the suit of its card (3♣ and 3♦ do not have the same "last
  index", so their rows cannot merge). The on-the-fly suit canonicalisation
  that would merge them is the real tour de force of the 2+2 evaluator, and
  remains an open lead.

## Step 3: the 7-card stage (`eval7.c`)

Hold'em is played with 7 cards (2 in hand + 5 on the board): the best hand is
the **maximum over the C(7,5) = 21 5-card sub-hands**, each evaluated by the
step 2 DAG (`dag_build()` / `dag_eval5()`, exported by `cache.c`; no new data
structure, the 7-card stage is only an enumeration on top of an instrument
that is already proven).

**The optimisation that delivered most of the gain**: sort the 7 cards
**once**, in descending order, rather than re-sorting each of the 21
sub-hands. Any subsequence with increasing indices of a descending array stays
descending (the order the DAG requires). Re-sorting per sub-hand capped
throughput at ~2.3 M hands/s; the single sort brings it to the range below.
`-flto` alone (without this change) brought nothing observable: the cost was
algorithmic (21 sorts instead of one), not an inlining defect.

**Self-check** (`pokereval eval7-check [n]`, default 500,000 random hands):
the DAG is compared with direct evaluation (`eval5`) over the 21 sub-hands,
independently of any external evaluator (and with no dependency at all).
This is the internal check; the **ordering** gate against
`pokerlm.equity.eval7` (Python, ≥ 1,000,000 pairs, ties included) lives in
`../tests/test_eval7_c.py` (the Python side of pokerlm) and ran with **0
divergences over 1,124,250 pairs** (1,500 random hands, all pairs).

**Throughput** (`pokereval eval7-bench`, random hands, Intel Core Ultra 7 265K,
WSL2), pure C, with no Python boundary:

| | throughput (M hands/s) |
|---|---|
| **C evaluator's eval7 (pure C, 20 runs over 4 invocations)** | **9.3 – 10.3** |
| `pokerlm.equity.eval7` (vectorised numpy, the Python reference) | 0.67 – 0.88 (measured on the Python side) |

That is a gain of **~11 to 15×**, well above the 5-9× anticipated by the
rough estimate (random 5-card DAG throughput ÷ 21): that estimate overlooked
that sorting once for 21 sub-hands costs far less than 21 independent sorts.

### The Python↔C boundary: measured, not assumed

Two batched mechanisms (N hands in, N classes out, in a single crossing; a
round trip per hand would cancel the gain above) were measured over ≥ 100,000
hands, 5 runs each, from pokerlm's Python code:

| mechanism | 200,000 hands | 1,000,000 hands |
|---|---:|---:|
| **ctypes** (`libpokereval.so`, chosen) | 8.65 – 9.50 M hands/s | 9.26 – 9.56 M hands/s |
| binary stdin (one subprocess per batch) | 0.98 – 1.01 M hands/s | 3.44 – 3.48 M hands/s |

**`ctypes` wins clearly, and the gap is explained**: `dag_build()`
(assembling the classes + the DAG itself) costs **~178 ms**, measured by
isolating a batch of 1 hand (`dlopen` + 1 call: 0.17 ms, since the library was
already loaded in the process and the cost was nil; fork+exec + 1 hand:
178.7 ms, which is the cost of `dag_build()` in a fresh process, dominated by
the enumeration + sort of the 2,598,960 5-card hands that feeds `class_of`,
not by the DAG build itself, measured at 0.06-0.07 s in step 2). `ctypes` pays
it **once per Python process** (shared between all later calls, through
`dlopen` reusing the already-mapped library); the stdin mode pays it again
**in every subprocess**, hence in every batch. At 1 M hands the amortised gap
falls to ~182 ns/hand, at 200,000 hands to ~897 ns/hand; in both cases far
above the cost of ctypes marshalling itself (compared with the pure C
throughput above, the numpy → ctypes → numpy round trip costs only ~5-10% more
than C alone, a few ns/hand).

**Choice made**: shared library + `ctypes`
(`pokerlm.eval7_c.eval7_c()`), for any repeated use within a single Python
process, which is pokerlm's case (performance benches, correctness of
showdowns). The `eval7-batch` mode (binary stdin) remains available in
`pokereval` for occasional shell-pipeline use, but has no dedicated Python
binding.

## Usage

```
make                       # builds ./pokereval (libpokereval.so: see below)
./pokereval Ah Kh Qh Jh Th             # → straight flush  (also: AhKhQhJhTh)
./pokereval census                     # exhaustive gate of step 1
./pokereval cache                      # step 2: builds, verifies, measures
./pokereval eval7 Ah Kh Qh Jh Th 2c 3d # step 3: best hand, 7 cards
./pokereval eval7-batch                # step 3: binary batch stdin/stdout
./pokereval eval7-check [n]            # step 3: DAG vs direct self-check
./pokereval eval7-bench [n] [runs]     # step 3: throughput
make check                 # census + cache + eval7-check, exits 0 if everything conforms
```

## Building the shared library

pokerlm's Python binding (`pokerlm.eval7_c`) loads `libpokereval.so`.
This library is not shipped in the wheel: it is built from the C sources.

```
make libpokereval.so             # from eval/
make -C eval libpokereval.so     # from the root of the pokerlm repository
```

On loading, the Python binding looks for the library in this order:

1. the directory named by the `POKER_EVAL_DIR` environment variable;
2. `eval/` at the root of the pokerlm repository.

If no library is found, `is_available()` returns `False` and the caller falls
back to the pure Python evaluator `pokerlm.equity.eval7`.

To modify or extend this code (the C↔Python boundary, adding an evaluation
path, known gotchas), see [`EXTENDING.md`](EXTENDING.md).
