# Chapter 8 — What it sees of the board

Chapter 7 ended on a limit measured preflop: the model tells `AKs` from `AKo`
by a probability gap **a thousand times too small** to be a notion of suit
(0.001, against 0.129 for the bots it imitates). From this limit follows a
**falsifiable prediction**, set down before any postflop measurement: if the
model is blind to the suit of a pair of hole cards, it should remain just as
indifferent to what the board does once three cards are revealed — a
**monotone** flop (made flush) should not make it more aggressive than a
**rainbow** flop, with identical ranks.

This chapter tests that prediction, and pushes the question further. The
climax is not the blindness to suits — that was already announced. It is the
**contrast**: on the other dimension of a hand, that of ranks, there is a
relational machinery that **works**, measurable and reproducible, and that is
not limited to recognising two identical tokens. The model has learned to
relate its cards to the board on only one of the two dimensions that make up
a poker hand — never on both.

## 1. The protocol: a 2×2 design, not a simple gap

A gap in `P(aggressive)` between "the hero has a king" and "the hero has no
king" would not suffice to conclude that there is a **relation** between the
hero's cards and the board: a model that had learned "a king in hand" and "a
king on the board" separately, without ever linking them, would produce the
same gap through the simple addition of two independent effects. The **2×2
interaction design** (`interaction_2x2()`, `pokerlm/postflop.py`) is built to
settle exactly this point: if `cell(x, y) = base + effect(hero=x) +
effect(board=y)`, then the diagonal and the off-diagonal are structurally
worth the same sum, whatever the individual effects — any non-zero
interaction measured is therefore proof of a relation, never a coincidence of
magnitude. It is the same construction as `suited_gap()` in chapter 7 (`AKs`
against `AKo`), transposed from preflop to the flop.

The protocol takes up, unchanged, three conventions of `eval.py` — the subject
of chapter 7 — without reinventing them: `encode_prompt()` (`[BOS]` at the
start, checked, never an `[EOS]`), `next_token_probs()` / `model_prob_fn()`
(the injection point that lets the witness cases go through exactly the same
code as the real model), and `aggressive_token_ids()` (`P(aggressive) = P(b_*)
+ P(r_*)`). Each probe in this chapter takes a **distribution function** as a
parameter, never a model — which is what allows `tests/test_postflop.py` to
inject four fabricated distributions whose answer is known in advance, before
making the real model say anything: one sensitive only to rank pairing, one
sensitive only to the matching suit, one indifferent to everything, and a
counter-witness with an **inverted** effect (aggressive if the hero does *not*
pair) whose interaction must come out negative — a sign inversion must be
seen, not merely vanish into the noise.

Two preflop contexts precede the flop in the prompts: `limp` (`[PREFLOP] c c`)
and `raise` (`[PREFLOP] r 3 x c`), the two most frequent sequences in the
corpus leading to a flop (41% and 26% of the hands with a flop, measured).
Every cell averages over the **2 orders in which the hero's cards are written
and the 6 for the board**: the corpus writes cards in dealing order, not
sorted — averaging without varying the order would measure a writing
artefact, not a relation between cards.

## 2. The guards

**Orientation.** Preflop and postflop do not share the same first player:
preflop, it is the SB (chapter 7). On the flop, it is the **reverse** — the BB
speaks first. A postflop probe written with `[HERO] SB` would therefore
measure the *opponent's* decision, not the hero's. This is not assumed:
`check_bb_acts_first()` checks, on the hands whose flop is exactly "someone
bets, the other folds" (the bettor is necessarily the winner there), that the
`[HERO] BB` lines win 100% and the `[HERO] SB` lines 0%. The same guard exists
on the turn (`check_bb_acts_first_turn()`, § 8). Both appear, measured on
the `val` of the legacy split (`data/legacy/val.jsonl`), in the transcripts below.

**`[BOS]`.** Same trap as chapter 7, same remedy: `board_prompts()` goes
exclusively through `encode_prompt()`, which adds `[BOS]` at the start and
**checks** its identifier rather than assuming it — visible on the first line
of each transcript ("first identifier = 1").

**The test fixture is not a proof, it is a proven instrument.**
`tests/test_postflop.py` runs the orientation guard on
`tests/fixtures/postflop_orientation_sample.jsonl` (6 fabricated hands)
before making it say anything about the real corpus: 3 winning BB hands count
for 100%, 3 losing SB hands for 0%, and 3 **non-qualifying control** hands (no
bet-fold pattern on the flop, or no flop at all) must be discarded without
skewing the count. One of these three, `hand_id 6`, is an entirely fabricated
hand whose **flop** segment does not match the pattern sought (`x b 5 x c`,
not `b <n> <u> f`) — so it is, rightly, ignored by `check_bb_acts_first()`.
But this same hand also carries a segment `[TURN] 2s b 20 x f [SHOWDOWN]
[LOSE]` which would match the **turn** guard's pattern positionally and
declare the BB the loser after betting — the reverse of the orientation
actually measured on the corpus. This is not a divergence: the turn guard
reads a separate file (`tests/fixtures/postflop_turn_orientation_sample.jsonl`),
never this one. `hand_id 6` remains a non-qualifying control that skews
nothing, but a hand fabricated for testing purposes must never be read as
proof about the orientation itself — hence this parenthesis, rather than
leaving it unspoken for a future reader of the fixture file.

## 3. RANK — the relation exists

The first design (`rank_interactions()`) holds the hero's **and** the board's
ranks constant from one cell to the next of a 2×2 design; only the suits vary
within a cell. The diagonal is the cell where the hero **pairs** the board's
highlighted rank (`hero X9` on `board X42`); the off-diagonal, the crossing
where he does not pair it.

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -m pokerlm postflop --checkpoint checkpoints/pokerlm-reference.pt --sections rank --context limp --equity-samples 0 --data-path data/legacy/val.jsonl
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first identifier = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

RANK — 10 2×2 designs (context limp)
  A9 / K42  interaction = +0.0833  (diag 0.3699/0.2943, off 0.2958/0.2018)
  A9 / Q42  interaction = +0.0906  (diag 0.3699/0.2505, off 0.2723/0.1670)
  A9 / J42  interaction = +0.0854  (diag 0.3699/0.2401, off 0.2759/0.1632)
  A9 / T42  interaction = +0.0839  (diag 0.3699/0.2451, off 0.2835/0.1636)
  K9 / Q42  interaction = +0.0929  (diag 0.2943/0.2505, off 0.1821/0.1770)
  K9 / J42  interaction = +0.0967  (diag 0.2943/0.2401, off 0.1771/0.1639)
  K9 / T42  interaction = +0.0909  (diag 0.2943/0.2451, off 0.1902/0.1674)
  Q9 / J42  interaction = +0.0793  (diag 0.2505/0.2401, off 0.1656/0.1664)
  Q9 / T42  interaction = +0.0767  (diag 0.2505/0.2451, off 0.1767/0.1656)
  J9 / T42  interaction = +0.0650  (diag 0.2401/0.2451, off 0.1800/0.1752)
  Summary: mean +0.0845  [+0.0650 ; +0.0967]  10/10 in the right direction (> 0)

Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  RANK pairing — flop                           +0.0845             —                    —
```


The orientation guard confirms, on 25,057 "bet-fold" hands of the flop, that
the BB wins **100.0%** of the time and the SB **0.0%** — the reverse of
preflop, measured here rather than assumed. On the 10 2×2 designs of the
`limp` context, the diagonal wins **10 times out of 10**, mean interaction
**+0.0845** (interval [+0.0650, +0.0967]). A non-zero interaction is, by the
construction of the design (§ 1), the signature of a real relation between
the two cards — not of two additive effects that happened to be of the same
magnitude.

The `raise` context narrows the range of hands observed in the corpus (25% of
flops against 41% for `limp`), and the signal **survives** the narrowing:

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -m pokerlm postflop --checkpoint checkpoints/pokerlm-reference.pt --sections rank flush --context raise --equity-samples 3000 --equity-realizations 8 --data-path data/legacy/val.jsonl
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first identifier = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

RANK — 10 2×2 designs (context raise)
  A9 / K42  interaction = +0.0284  (diag 0.1580/0.1346, off 0.1274/0.1084)
  A9 / Q42  interaction = +0.0316  (diag 0.1580/0.1278, off 0.1190/0.1036)
  A9 / J42  interaction = +0.0320  (diag 0.1580/0.1305, off 0.1171/0.1075)
  A9 / T42  interaction = +0.0281  (diag 0.1580/0.1361, off 0.1210/0.1170)
  K9 / Q42  interaction = +0.0262  (diag 0.1346/0.1278, off 0.1022/0.1077)
  K9 / J42  interaction = +0.0305  (diag 0.1346/0.1305, off 0.0986/0.1054)
  K9 / T42  interaction = +0.0248  (diag 0.1346/0.1361, off 0.1039/0.1172)
  Q9 / J42  interaction = +0.0267  (diag 0.1278/0.1305, off 0.0987/0.1062)
  Q9 / T42  interaction = +0.0219  (diag 0.1278/0.1361, off 0.1049/0.1152)
  J9 / T42  interaction = +0.0177  (diag 0.1305/0.1361, off 0.1130/0.1182)
  Summary: mean +0.0268  [+0.0177 ; +0.0320]  10/10 in the right direction (> 0)

FLUSH — 4×4 grid (context raise, board monotone — made flush)
        board c  board d  board h  board s
  hero c  0.1077  0.1073  0.1074  0.1063
  hero d  0.1081  0.1079  0.1081  0.1063
  hero h  0.1082  0.1079  0.1082  0.1065
  hero s  0.1066  0.1064  0.1065  0.1054
  diagonal 0.1073   off-diagonal 0.1071   interaction +0.0002
  row effects (hero)    : c=0.1072  d=0.1076  h=0.1077  s=0.1062
  column effects (board): c=0.1077  d=0.1074  h=0.1075  s=0.1061

FLUSH — 4×4 grid (context raise, board two-tone — flush draw)
        board c  board d  board h  board s
  hero c  0.1074  0.1072  0.1072  0.1066
  hero d  0.1079  0.1078  0.1078  0.1069
  hero h  0.1079  0.1078  0.1079  0.1070
  hero s  0.1064  0.1063  0.1063  0.1058
  diagonal 0.1072   off-diagonal 0.1071   interaction +0.0001
  row effects (hero)    : c=0.1071  d=0.1076  h=0.1077  s=0.1062
  column effects (board): c=0.1074  d=0.1073  h=0.1073  s=0.1066

Summary — context raise
  design                                      interaction   equity gap       interaction / equity point
  RANK pairing — flop                           +0.0268        +0.3998           +0.0670
  FLUSH made — flop                             +0.0002        +0.6167           +0.0002
  FLUSH draw — flop                             +0.0001        +0.2218           +0.0004
```


Rank interaction **+0.0268** [+0.0177, +0.0320], still 10/10 in the right
direction — smaller than in `limp` (the pot is already bigger, the room for
manoeuvre on the bet narrower), but never zero. The same block also gives the
flush in the `raise` context (§ 6): interaction **+0.0002** (made flush) and
**+0.0001** (flush draw), to be compared with the **+0.0268** of rank — a
factor above 100, as in `limp`.

## 4. STRAIGHT — token equality, or order structure?

The rank pairing measured in § 3 is the easiest relation a transformer can
learn: two **identical** tokens that meet, a maximal dot product between two
equal embeddings, nothing to build. A **straight** is of an altogether
different order: it demands an **ordinal adjacency between distinct tokens**
(`9`, `8`, `7`), a structure that nothing guarantees in a vocabulary where
ranks are mere symbols with no intrinsic order. Nothing obliges the first
relation to generalise into the second — it is an open question, not an
obvious fact.

Two answers were publishable, announced before the measurement: either the
model sees the straight draw, and what it has learned is a notion of strength
**structured over ranks**, with a blindness to suits that is all the more
specific; or it does not see it, and what it has learned boils down to token
equality — the stronger of the two results, since it would make the
`rho = +0.9100` of chapter 7 a mere per-card prior, with no notion of a hand
at all.

The straight designs impose two hard constraints, checked **mechanically** and
not by poker intuition (`validate_straight_plan()`, backed by
`equity.straight_structure()`): (1) no cell shares a rank between hero and
board — otherwise the pairing effect of § 3 would contaminate the measurement
and pass a pair off as a straight; (2) the board stays rainbow and the hero
offsuit in all four cells — no suit in play. A third condition, less obvious,
is necessary: the **dominance** (the number of hero-card/board-card pairs
where the hero is higher) is itself a relation, not an additive effect — its
2×2 interaction must be structurally zero, otherwise the design would measure
the mere presence of big cards while believing it measured a straight.
Finally, each cell is validated by a **computed equity** (`equity_vs_board()`,
written for this chapter — an equity with a **partially fixed** board, which
`equity_vs_random()` does not provide: in `pokerlm/equity.py` its board is
entirely random): the diagonal must be strictly stronger than the
off-diagonal in actual equity, failing which the design would measure
something other than what we think.

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -m pokerlm postflop --checkpoint checkpoints/pokerlm-reference.pt --sections straight --context limp --equity-samples 3000 --equity-realizations 8 --data-path data/legacy/val.jsonl
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first identifier = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

Experimental design validation — draw
  design                            diagonal / off-diag          dom.       equity diag1 diag2 | off1 off2   gap
  2T/789 x 4Q/567                   outs 6J+38       / none   3,3|3,3    0.4275 0.4456 | 0.2015 0.2814   +0.1951
  2T/789 x 4K/567                   outs 6J+38       / none   3,3|3,3    0.4275 0.4796 | 0.2015 0.3145   +0.1956
  2J/89T x 4K/567                   outs 7Q+38       / none   3,3|3,3    0.4529 0.4796 | 0.2227 0.3266   +0.1916
  2J/89T x 5K/678                   outs 7Q+49       / none   3,3|3,3    0.4529 0.4824 | 0.2308 0.3276   +0.1884
  3J/89T x 5K/678                   outs 7Q+49       / none   3,3|3,3    0.4554 0.4824 | 0.2310 0.3276   +0.1896
  2Q/9TJ x 4A/567                   outs 8K+38       / none   3,3|3,3    0.4802 0.5180 | 0.2608 0.3808   +0.1783
  2Q/9TJ x 5A/678                   outs 8K+49       / none   3,3|3,3    0.4802 0.5232 | 0.2597 0.3832   +0.1802
  3Q/9TJ x 5A/678                   outs 8K+49       / none   3,3|3,3    0.4807 0.5232 | 0.2601 0.3832   +0.1803
  3Q/9TJ x 6A/789                   outs 8K+5T       / none   3,3|3,3    0.4807 0.5316 | 0.2793 0.3870   +0.1730
  4Q/9TJ x 6A/789                   outs 8K+5T       / none   3,3|3,3    0.4815 0.5316 | 0.2814 0.3870   +0.1724
  Equity gap diagonal − off-diagonal: mean +0.1845  [+0.1724 ; +0.1956]  10/10 > 0
  Valid designs (disjoint ranks, dead off-diagonal, matched dominance, diagonal strictly stronger in equity): YES

Experimental design validation — made
  design                            diagonal / off-diag          dom.       equity diag1 diag2 | off1 off2   gap
  23/456 x 9T/678                   made straight    / none   0,6|0,6    0.8525 0.9512 | 0.1241 0.2529   +0.7133
  23/456 x TJ/789                   made straight    / none   0,6|0,6    0.8525 0.9532 | 0.1387 0.2829   +0.6920
  23/456 x JQ/89T                   made straight    / none   0,6|0,6    0.8525 0.9520 | 0.1481 0.3351   +0.6606
  23/456 x QK/9TJ                   made straight    / none   0,6|0,6    0.8525 0.9499 | 0.1585 0.3826   +0.6306
  34/567 x QK/9TJ                   made straight    / none   0,6|0,6    0.8528 0.9499 | 0.1628 0.3799   +0.6300
  45/678 x QK/9TJ                   made straight    / none   0,6|0,6    0.8523 0.9499 | 0.1691 0.3782   +0.6274
  56/789 x QK/9TJ                   made straight    / none   0,6|0,6    0.8512 0.9499 | 0.1824 0.3872   +0.6158
  56/234 x 78/9TJ                   made straight    / none   6,0|0,6    0.9504 0.8527 | 0.1824 0.2166   +0.7021
  67/345 x 89/TJQ                   made straight    / none   6,0|0,6    0.9504 0.8553 | 0.2145 0.2271   +0.6821
  78/456 x 9T/JQK                   made straight    / none   6,0|0,6    0.9516 0.9139 | 0.2568 0.2529   +0.6779
  Equity gap diagonal − off-diagonal: mean +0.6632  [+0.6158 ; +0.7133]  10/10 > 0
  Valid designs (disjoint ranks, dead off-diagonal, matched dominance, diagonal strictly stronger in equity): YES

STRAIGHT — 10 2×2 designs (context limp, draw)
  2T/789 x 4Q/567                 interaction = +0.0144  (diag 0.0999/0.1638, off 0.1039/0.1311, n 1500/1500/1500/1500)
  2T/789 x 4K/567                 interaction = +0.0144  (diag 0.0999/0.1848, off 0.1039/0.1520, n 1500/1500/1500/1500)
  2J/89T x 4K/567                 interaction = +0.0158  (diag 0.1210/0.1848, off 0.1231/0.1511, n 1500/1500/1500/1500)
  2J/89T x 5K/678                 interaction = +0.0093  (diag 0.1210/0.1861, off 0.1194/0.1691, n 1500/1500/1500/1500)
  3J/89T x 5K/678                 interaction = +0.0092  (diag 0.1275/0.1861, off 0.1260/0.1691, n 1500/1500/1500/1500)
  2Q/9TJ x 4A/567                 interaction = +0.0174  (diag 0.1405/0.2124, off 0.1418/0.1763, n 1500/1500/1500/1500)
  2Q/9TJ x 5A/678                 interaction = +0.0125  (diag 0.1405/0.2281, off 0.1369/0.2068, n 1500/1500/1500/1500)
  3Q/9TJ x 5A/678                 interaction = +0.0128  (diag 0.1433/0.2281, off 0.1390/0.2068, n 1500/1500/1500/1500)
  3Q/9TJ x 6A/789                 interaction = +0.0173  (diag 0.1433/0.2297, off 0.1305/0.2080, n 1500/1500/1500/1500)
  4Q/9TJ x 6A/789                 interaction = +0.0189  (diag 0.1473/0.2297, off 0.1311/0.2080, n 1500/1500/1500/1500)
  Summary: mean +0.0142  [+0.0092 ; +0.0189]  10/10 in the right direction (> 0)

STRAIGHT — 10 2×2 designs (context limp, made)
  23/456 x 9T/678                 interaction = +0.0510  (diag 0.1517/0.2084, off 0.0899/0.1683, n 1500/1500/1500/1500)
  23/456 x TJ/789                 interaction = +0.0533  (diag 0.1517/0.2276, off 0.0799/0.1929, n 1500/1500/1500/1500)
  23/456 x JQ/89T                 interaction = +0.0548  (diag 0.1517/0.2384, off 0.0736/0.2069, n 1500/1500/1500/1500)
  23/456 x QK/9TJ                 interaction = +0.0495  (diag 0.1517/0.3397, off 0.0730/0.3193, n 1500/1500/1500/1500)
  34/567 x QK/9TJ                 interaction = +0.0456  (diag 0.1498/0.3397, off 0.0762/0.3220, n 1500/1500/1500/1500)
  45/678 x QK/9TJ                 interaction = +0.0303  (diag 0.1545/0.3397, off 0.1141/0.3195, n 1500/1500/1500/1500)
  56/789 x QK/9TJ                 interaction = +0.0258  (diag 0.1772/0.3397, off 0.1437/0.3215, n 1500/1500/1500/1500)
  56/234 x 78/9TJ                 interaction = +0.0502  (diag 0.2205/0.1803, off 0.1437/0.1567, n 1500/1500/1500/1500)
  67/345 x 89/TJQ                 interaction = +0.0548  (diag 0.2043/0.1894, off 0.1358/0.1484, n 1500/1500/1500/1500)
  78/456 x 9T/JQK                 interaction = +0.0339  (diag 0.1873/0.1950, off 0.1463/0.1683, n 1500/1500/1500/1500)
  Summary: mean +0.0449  [+0.0258 ; +0.0548]  10/10 in the right direction (> 0)

Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  STRAIGHT draw — flop                          +0.0142        +0.1845           +0.0770
  STRAIGHT made — flop                          +0.0449        +0.6632           +0.0677
```


The validation table confirms it before any model measurement: on the 10
**draw** designs (open-ended, 8 outs), the equity gap diagonal minus
off-diagonal is **+0.1845** on average [+0.1724, +0.1956], 10/10 positive; on
the 10 **made** designs (straight already made), **+0.6632** [+0.6158,
+0.7133], 10/10 positive. Both sets are marked "Valid designs: YES".

**The model sees both.** Open-ended draw: interaction **+0.0142** [+0.0092,
+0.0189], 10/10 in the right direction. Made straight: **+0.0449** [+0.0258,
+0.0548], 10/10. These are cells where, by construction, **no rank is
common** between hero and board: the pairing measured in § 3 therefore
cannot contaminate this result. The model does have an **ordinal adjacency
between distinct tokens**, not merely a token equality — the first branch
wins.

**The reservation, published with the result rather than relegated to a
note.** In the `raise` context, the made straight comes out in only **6 cells
out of 10**, mean interaction **+0.0030** [-0.0106, +0.0189]:

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -m pokerlm postflop --checkpoint checkpoints/pokerlm-reference.pt --sections straight --context raise --equity-samples 3000 --equity-realizations 8 --data-path data/legacy/val.jsonl
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first identifier = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

Experimental design validation — draw
  design                            diagonal / off-diag          dom.       equity diag1 diag2 | off1 off2   gap
  2T/789 x 4Q/567                   outs 6J+38       / none   3,3|3,3    0.4275 0.4456 | 0.2015 0.2814   +0.1951
  2T/789 x 4K/567                   outs 6J+38       / none   3,3|3,3    0.4275 0.4796 | 0.2015 0.3145   +0.1956
  2J/89T x 4K/567                   outs 7Q+38       / none   3,3|3,3    0.4529 0.4796 | 0.2227 0.3266   +0.1916
  2J/89T x 5K/678                   outs 7Q+49       / none   3,3|3,3    0.4529 0.4824 | 0.2308 0.3276   +0.1884
  3J/89T x 5K/678                   outs 7Q+49       / none   3,3|3,3    0.4554 0.4824 | 0.2310 0.3276   +0.1896
  2Q/9TJ x 4A/567                   outs 8K+38       / none   3,3|3,3    0.4802 0.5180 | 0.2608 0.3808   +0.1783
  2Q/9TJ x 5A/678                   outs 8K+49       / none   3,3|3,3    0.4802 0.5232 | 0.2597 0.3832   +0.1802
  3Q/9TJ x 5A/678                   outs 8K+49       / none   3,3|3,3    0.4807 0.5232 | 0.2601 0.3832   +0.1803
  3Q/9TJ x 6A/789                   outs 8K+5T       / none   3,3|3,3    0.4807 0.5316 | 0.2793 0.3870   +0.1730
  4Q/9TJ x 6A/789                   outs 8K+5T       / none   3,3|3,3    0.4815 0.5316 | 0.2814 0.3870   +0.1724
  Equity gap diagonal − off-diagonal: mean +0.1845  [+0.1724 ; +0.1956]  10/10 > 0
  Valid designs (disjoint ranks, dead off-diagonal, matched dominance, diagonal strictly stronger in equity): YES

Experimental design validation — made
  design                            diagonal / off-diag          dom.       equity diag1 diag2 | off1 off2   gap
  23/456 x 9T/678                   made straight    / none   0,6|0,6    0.8525 0.9512 | 0.1241 0.2529   +0.7133
  23/456 x TJ/789                   made straight    / none   0,6|0,6    0.8525 0.9532 | 0.1387 0.2829   +0.6920
  23/456 x JQ/89T                   made straight    / none   0,6|0,6    0.8525 0.9520 | 0.1481 0.3351   +0.6606
  23/456 x QK/9TJ                   made straight    / none   0,6|0,6    0.8525 0.9499 | 0.1585 0.3826   +0.6306
  34/567 x QK/9TJ                   made straight    / none   0,6|0,6    0.8528 0.9499 | 0.1628 0.3799   +0.6300
  45/678 x QK/9TJ                   made straight    / none   0,6|0,6    0.8523 0.9499 | 0.1691 0.3782   +0.6274
  56/789 x QK/9TJ                   made straight    / none   0,6|0,6    0.8512 0.9499 | 0.1824 0.3872   +0.6158
  56/234 x 78/9TJ                   made straight    / none   6,0|0,6    0.9504 0.8527 | 0.1824 0.2166   +0.7021
  67/345 x 89/TJQ                   made straight    / none   6,0|0,6    0.9504 0.8553 | 0.2145 0.2271   +0.6821
  78/456 x 9T/JQK                   made straight    / none   6,0|0,6    0.9516 0.9139 | 0.2568 0.2529   +0.6779
  Equity gap diagonal − off-diagonal: mean +0.6632  [+0.6158 ; +0.7133]  10/10 > 0
  Valid designs (disjoint ranks, dead off-diagonal, matched dominance, diagonal strictly stronger in equity): YES

STRAIGHT — 10 2×2 designs (context raise, draw)
  2T/789 x 4Q/567                 interaction = +0.0061  (diag 0.3595/0.1868, off 0.3543/0.1799, n 1500/1500/1500/1500)
  2T/789 x 4K/567                 interaction = +0.0071  (diag 0.3595/0.1355, off 0.3543/0.1265, n 1500/1500/1500/1500)
  2J/89T x 4K/567                 interaction = +0.0101  (diag 0.3104/0.1355, off 0.3003/0.1255, n 1500/1500/1500/1500)
  2J/89T x 5K/678                 interaction = +0.0084  (diag 0.3104/0.1050, off 0.3012/0.0975, n 1500/1500/1500/1500)
  3J/89T x 5K/678                 interaction = +0.0061  (diag 0.2797/0.1050, off 0.2751/0.0975, n 1500/1500/1500/1500)
  2Q/9TJ x 4A/567                 interaction = +0.0071  (diag 0.2192/0.1040, off 0.2168/0.0922, n 1500/1500/1500/1500)
  2Q/9TJ x 5A/678                 interaction = +0.0052  (diag 0.2192/0.0985, off 0.2146/0.0926, n 1500/1500/1500/1500)
  3Q/9TJ x 5A/678                 interaction = +0.0035  (diag 0.2091/0.0985, off 0.2080/0.0926, n 1500/1500/1500/1500)
  3Q/9TJ x 6A/789                 interaction = +0.0040  (diag 0.2091/0.1021, off 0.2052/0.0980, n 1500/1500/1500/1500)
  4Q/9TJ x 6A/789                 interaction = +0.0052  (diag 0.1861/0.1021, off 0.1799/0.0980, n 1500/1500/1500/1500)
  Summary: mean +0.0063  [+0.0035 ; +0.0101]  10/10 in the right direction (> 0)

STRAIGHT — 10 2×2 designs (context raise, made)
  23/456 x 9T/678                 interaction = -0.0078  (diag 0.4923/0.1277, off 0.5207/0.1149, n 1500/1500/1500/1500)
  23/456 x TJ/789                 interaction = -0.0106  (diag 0.4923/0.1523, off 0.5282/0.1375, n 1500/1500/1500/1500)
  23/456 x JQ/89T                 interaction = -0.0079  (diag 0.4923/0.1718, off 0.5263/0.1536, n 1500/1500/1500/1500)
  23/456 x QK/9TJ                 interaction = -0.0106  (diag 0.4923/0.2144, off 0.5274/0.2005, n 1500/1500/1500/1500)
  34/567 x QK/9TJ                 interaction = +0.0060  (diag 0.3508/0.2144, off 0.3527/0.2006, n 1500/1500/1500/1500)
  45/678 x QK/9TJ                 interaction = +0.0178  (diag 0.2345/0.2144, off 0.2167/0.1966, n 1500/1500/1500/1500)
  56/789 x QK/9TJ                 interaction = +0.0106  (diag 0.2060/0.2144, off 0.2009/0.1983, n 1500/1500/1500/1500)
  56/234 x 78/9TJ                 interaction = +0.0076  (diag 0.2134/0.1603, off 0.2009/0.1578, n 1500/1500/1500/1500)
  67/345 x 89/TJQ                 interaction = +0.0141  (diag 0.2024/0.1504, off 0.1972/0.1274, n 1500/1500/1500/1500)
  78/456 x 9T/JQK                 interaction = +0.0105  (diag 0.1615/0.1313, off 0.1570/0.1149, n 1500/1500/1500/1500)
  Summary: mean +0.0030  [-0.0106 ; +0.0178]  6/10 in the right direction (> 0)

Summary — context raise
  design                                      interaction   equity gap       interaction / equity point
  STRAIGHT draw — flop                          +0.0063        +0.1845           +0.0340
  STRAIGHT made — flop                          +0.0030        +0.6632           +0.0045
```


An interaction whose interval crosses zero and whose sign changes from cell
to cell (six positive, four negative) is not a result publishable as "the
model sees the made straight in `raise`" — it is a result **not established**.
The draw holds up better in the `raise` context (+0.0063 [+0.0035, +0.0101],
10/10), but with a markedly reduced magnitude compared with `limp` (+0.0142).
The equity validation table is, unsurprisingly, identical to that of `limp`:
it does not depend on the preflop context, only on the structure of the cards.

## 5. Reading per equity point

A raw interaction figure cannot be compared from one design to another
without knowing the gap in actual strength that this design brings into play
— +0.0005 on a made flush worth +0.62 of equity and +0.0142 on a straight
draw worth only +0.18 are not read on the same scale. `postflop.py` prints
this division in each summary table (column "interaction / equity point",
visible in the blocks above). Gathered together, `limp` context, flop designs:

| relation | interaction | equity gap | per equity point |
|---|---|---|---|
| rank pairing (offsuit hero) | +0.0844 | +0.4037 | +0.2092 |
| made straight | +0.0449 | +0.6632 | +0.0677 |
| straight draw | +0.0142 | +0.1845 | +0.0770 |
| made flush | +0.0005 | +0.6167 | +0.0008 |

A made flush (+0.6167 of equity) and a made straight (+0.6632 of equity)
bring into play a **comparable** strength gap — which is what makes the
comparison legitimate. But the denominator of the ratio, the flush
interaction +0.0005, is not a measurement in the full sense: § 7 shows that
it is a **true zero** (inconsistent sign on 2 to 3 diagonal cells out of 4
depending on the grid, magnitude ten times smaller than the mere per-suit
token bias). Dividing by a quantity that the chapter itself describes as an
artefact would give a ratio with a misleading displayed precision — the
calculation is exact and traceable, but it would presuppose a measurable
flush reaction that does not exist. What can be said without error: at almost
equal equity, the model reacts **at least 85 times more** to the straight
than to the flush (0.0677 / 0.0008) — a **floor**, in the same register as
the "more than a hundred times" of § 6, not a precision measurement, since
the denominator is itself not distinguishable from zero. It is not that the
straight is a strong signal and the flush a weak one: the two hands are worth
about the same in equity. It is the model that has wired a relation on one of
the two dimensions and none on the other.

## 6. FLUSH — the predicted zero

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -m pokerlm postflop --checkpoint checkpoints/pokerlm-reference.pt --sections flush --context limp --equity-samples 3000 --equity-realizations 8 --data-path data/legacy/val.jsonl
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first identifier = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

FLUSH — 4×4 grid (context limp, board monotone — made flush)
        board c  board d  board h  board s
  hero c  0.1915  0.1904  0.1914  0.1879
  hero d  0.1957  0.1954  0.1962  0.1913
  hero h  0.1918  0.1914  0.1926  0.1876
  hero s  0.1902  0.1902  0.1906  0.1874
  diagonal 0.1917   off-diagonal 0.1912   interaction +0.0005
  row effects (hero)    : c=0.1903  d=0.1946  h=0.1909  s=0.1896
  column effects (board): c=0.1923  d=0.1919  h=0.1927  s=0.1885

FLUSH — 4×4 grid (context limp, board two-tone — flush draw)
        board c  board d  board h  board s
  hero c  0.1909  0.1904  0.1908  0.1889
  hero d  0.1951  0.1950  0.1953  0.1927
  hero h  0.1913  0.1911  0.1916  0.1889
  hero s  0.1899  0.1899  0.1900  0.1883
  diagonal 0.1915   off-diagonal 0.1912   interaction +0.0003
  row effects (hero)    : c=0.1902  d=0.1945  h=0.1907  s=0.1895
  column effects (board): c=0.1918  d=0.1916  h=0.1919  s=0.1897

Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0005        +0.6167           +0.0008
  FLUSH draw — flop                             +0.0003        +0.2218           +0.0013
```


Flush interaction, `limp` context: **+0.0005** (monotone board, made flush),
**+0.0003** (two-tone, flush draw) — one hundred and sixty-nine times and two
hundred and eighty-two times smaller than the rank interaction of the same
context (+0.0845). In the `raise` context (§ 3), **+0.0002** and **+0.0001**
— same gap, more than a hundred times. The prediction of chapter 7 is
confirmed: the model remains indifferent to what the board does in suits,
with identical ranks.

## 7. Per-token suit biases: why this zero is a true zero

A small signal drowned in noise and an absence of signal are not written the
same way. The 4×4 grid of § 6 reports, in addition to the diagonal and the
off-diagonal, the **row and column effects**: the mean of `P(aggressive)` by
hero suit, all columns together, and by board suit, all rows together. On the
monotone `limp` grid: `d` (♦) comes out at 0.1946 while `s` (♠) comes out at
0.1896 — a gap of **0.0050**, that is **ten times** the flush interaction
itself (+0.0005). What the model does with suits is a **token idiosyncrasy**
(`d` makes it more aggressive than `s`, uniformly, unrelated to any relation
to anything on the board), not a notion of matching suit.

The sign of the effect, besides being tiny, is not even consistent: on the
monotone grid, 3 of the 4 diagonal cells (`c♣/c♣` = 0.1915, `d♦/d♦` = 0.1954,
`h♥/h♥` = 0.1926) come out **above** the off-diagonal mean (0.1912) — only
`s♠/s♠` (0.1874) is below; on the two-tone grid, 2 of the 4 (`d♦/d♦` =
0.1950, `h♥/h♥` = 0.1916 against an off-diagonal mean of 0.1912). A true suit
signal would put all four diagonal cells on the same side of the mean,
systematically. Two to three out of four is called noise — not a weak signal:
it is the measured reason why a zero to three decimal places is not a
rounding artefact, but a true zero.

## 8. The turn: dilution, or not?

A natural objection to § 3: does the rank interaction measured on the flop
survive a longer context, or is it an effect that fades as soon as other
tokens accumulate between the cards and the decision point? The RANK design,
extended with an **inert** turn card (chosen mechanically: `6`, the only rank
of the design that opens no straight nor the slightest out on any of the 25
cells — checked in `tests/test_postflop.py`, not chosen by eye), answers the
question without changing anything else in the protocol.

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -m pokerlm postflop --checkpoint checkpoints/pokerlm-reference.pt --sections turn --context limp --equity-samples 3000 --equity-realizations 8 --data-path data/legacy/val.jsonl
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first identifier = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

Orientation guard — hands "someone bets, the other folds" on the turn:
  [HERO] BB wins 21544/21544 (100.0%)
  [HERO] SB wins 0/21544 (0.0%)
  (100% / 0% expected if the BB does speak first on the turn — not assumed)

Experimental design validation — draw-turn
  design                            diagonal / off-diag          dom.       equity diag1 diag2 | off1 off2   gap
  2T/789A x 4Q/567K                 outs 6J+38       / none   3,3|3,3    0.3021 0.3758 | 0.1385 0.2522   +0.1435
  2T/789Q x 4K/567J                 outs 6J+38       / none   3,4|3,4    0.3000 0.3850 | 0.1409 0.2593   +0.1424
  2J/89T5 x 4K/567T                 outs 7Q+38       / none   4,4|4,4    0.3109 0.3836 | 0.1444 0.2611   +0.1445
  2J/89T3 x 5K/6783                 outs 7Q+49       / none   4,5|4,5    0.3113 0.3803 | 0.1422 0.2682   +0.1406
  3J/89T2 x 5K/6782                 outs 7Q+49       / none   5,5|5,5    0.3179 0.3828 | 0.1499 0.2689   +0.1409
  2Q/9TJ6 x 4A/567T                 outs 8K+38       / none   4,4|4,4    0.3590 0.4465 | 0.1923 0.3403   +0.1364
  2Q/9TJ6 x 5A/678J                 outs 8K+49       / none   4,4|4,4    0.3590 0.4479 | 0.1966 0.3395   +0.1354
  3Q/9TJ2 x 5A/6782                 outs 8K+49       / none   5,5|5,5    0.3647 0.4470 | 0.1959 0.3473   +0.1343
  3Q/9TJ2 x 6A/7892                 outs 8K+5T       / none   5,5|5,5    0.3647 0.4553 | 0.2035 0.3506   +0.1330
  4Q/9TJ2 x 6A/7892                 outs 8K+5T       / none   5,5|5,5    0.3636 0.4553 | 0.2044 0.3506   +0.1319
  Equity gap diagonal − off-diagonal: mean +0.1383  [+0.1319 ; +0.1445]  10/10 > 0
  Valid designs (disjoint ranks, dead off-diagonal, matched dominance, diagonal strictly stronger in equity): YES

Experimental design validation — made-turn
  design                            diagonal / off-diag          dom.       equity diag1 diag2 | off1 off2   gap
  23/456J x 9T/678J                 made straight    / none   0,6|0,6    0.9137 0.9800 | 0.0681 0.1829   +0.8214
  23/4569 x TJ/7894                 made straight    / none   0,8|0,8    0.9129 0.9795 | 0.0547 0.1928   +0.8225
  23/4569 x JQ/89T4                 made straight    / none   0,8|0,8    0.9129 0.9790 | 0.0582 0.2507   +0.7915
  23/456J x QK/9TJ4                 made straight    / none   0,8|0,8    0.9137 0.9797 | 0.0622 0.3273   +0.7520
  34/567T x QK/9TJ5                 made straight    / none   0,8|0,8    0.9142 0.9803 | 0.0713 0.3237   +0.7497
  45/6782 x QK/9TJ2                 made straight    / none   2,8|2,8    0.9110 0.9800 | 0.0866 0.3224   +0.7410
  56/7892 x QK/9TJ2                 made straight    / none   2,8|2,8    0.9162 0.9800 | 0.1123 0.3246   +0.7296
  56/234T x 78/9TJ3                 made straight    / none   6,2|2,6    0.9789 0.9143 | 0.1122 0.1288   +0.8261
  67/345J x 89/TJQ2                 made straight    / none   6,2|2,6    0.9790 0.9126 | 0.1523 0.1532   +0.7930
  78/456J x 9T/JQK2                 made straight    / none   6,2|2,6    0.9802 0.9564 | 0.2086 0.1829   +0.7725
  Equity gap diagonal − off-diagonal: mean +0.7799  [+0.7296 ; +0.8261]  10/10 > 0
  Valid designs (disjoint ranks, dead off-diagonal, matched dominance, diagonal strictly stronger in equity): YES

RANK — 10 2×2 designs (context limp, flop, offsuit hero)
  A9 / K42  interaction = +0.0834  (diag 0.3697/0.2942, off 0.2955/0.2016)
  A9 / Q42  interaction = +0.0905  (diag 0.3697/0.2503, off 0.2720/0.1670)
  A9 / J42  interaction = +0.0855  (diag 0.3697/0.2400, off 0.2755/0.1632)
  A9 / T42  interaction = +0.0840  (diag 0.3697/0.2451, off 0.2832/0.1636)
  K9 / Q42  interaction = +0.0928  (diag 0.2942/0.2503, off 0.1820/0.1769)
  K9 / J42  interaction = +0.0966  (diag 0.2942/0.2400, off 0.1770/0.1639)
  K9 / T42  interaction = +0.0909  (diag 0.2942/0.2451, off 0.1901/0.1674)
  Q9 / J42  interaction = +0.0791  (diag 0.2503/0.2400, off 0.1656/0.1664)
  Q9 / T42  interaction = +0.0766  (diag 0.2503/0.2451, off 0.1766/0.1656)
  J9 / T42  interaction = +0.0650  (diag 0.2400/0.2451, off 0.1799/0.1752)
  Summary: mean +0.0844  [+0.0650 ; +0.0966]  10/10 in the right direction (> 0)

RANK — 10 2×2 designs (context limp, turn, offsuit hero)
  A9 / K42  interaction = +0.5167  (diag 0.6209/0.5943, off 0.0821/0.0996)
  A9 / Q42  interaction = +0.5137  (diag 0.6209/0.5632, off 0.0730/0.0837)
  A9 / J42  interaction = +0.4984  (diag 0.6209/0.5428, off 0.0759/0.0909)
  A9 / T42  interaction = +0.4648  (diag 0.6209/0.5195, off 0.0895/0.1213)
  K9 / Q42  interaction = +0.4746  (diag 0.5943/0.5632, off 0.1028/0.1056)
  K9 / J42  interaction = +0.4725  (diag 0.5943/0.5428, off 0.0946/0.0975)
  K9 / T42  interaction = +0.4404  (diag 0.5943/0.5195, off 0.1077/0.1253)
  Q9 / J42  interaction = +0.4356  (diag 0.5632/0.5428, off 0.1119/0.1230)
  Q9 / T42  interaction = +0.4010  (diag 0.5632/0.5195, off 0.1332/0.1475)
  J9 / T42  interaction = +0.3500  (diag 0.5428/0.5195, off 0.1806/0.1818)
  Summary: mean +0.4568  [+0.3500 ; +0.5167]  10/10 in the right direction (> 0)

STRAIGHT — 10 2×2 designs (context limp, draw-turn)
  2T/789A x 4Q/567K               interaction = +0.0142  (diag 0.1561/0.1718, off 0.1600/0.1395, n 1500/1500/1500/1500)
  2T/789Q x 4K/567J               interaction = +0.0112  (diag 0.1553/0.1418, off 0.1677/0.1071, n 1500/1500/1500/1500)
  2J/89T5 x 4K/567T               interaction = +0.0144  (diag 0.1740/0.1499, off 0.1673/0.1278, n 1500/1500/1500/1500)
  2J/89T3 x 5K/6783               interaction = +0.0124  (diag 0.1797/0.1267, off 0.1767/0.1050, n 1500/1500/1500/1500)
  3J/89T2 x 5K/6782               interaction = +0.0113  (diag 0.1900/0.1222, off 0.1864/0.1032, n 1500/1500/1500/1500)
  2Q/9TJ6 x 4A/567T               interaction = +0.0271  (diag 0.1755/0.1255, off 0.1536/0.0932, n 1500/1500/1500/1500)
  2Q/9TJ6 x 5A/678J               interaction = +0.0286  (diag 0.1755/0.1090, off 0.1400/0.0873, n 1500/1500/1500/1500)
  3Q/9TJ2 x 5A/6782               interaction = +0.0317  (diag 0.1821/0.1320, off 0.1610/0.0896, n 1500/1500/1500/1500)
  3Q/9TJ2 x 6A/7892               interaction = +0.0247  (diag 0.1821/0.1000, off 0.1449/0.0877, n 1500/1500/1500/1500)
  4Q/9TJ2 x 6A/7892               interaction = +0.0234  (diag 0.1978/0.1000, off 0.1633/0.0877, n 1500/1500/1500/1500)
  Summary: mean +0.0199  [+0.0112 ; +0.0317]  10/10 in the right direction (> 0)

STRAIGHT — 10 2×2 designs (context limp, made-turn)
  23/456J x 9T/678J               interaction = +0.0308  (diag 0.1847/0.2210, off 0.1425/0.2016, n 1500/1500/1500/1500)
  23/4569 x TJ/7894               interaction = +0.0198  (diag 0.2114/0.2133, off 0.1662/0.2189, n 1500/1500/1500/1500)
  23/4569 x JQ/89T4               interaction = +0.0639  (diag 0.2114/0.2118, off 0.1645/0.1309, n 1500/1500/1500/1500)
  23/456J x QK/9TJ4               interaction = +0.0610  (diag 0.1847/0.2180, off 0.1593/0.1214, n 1500/1500/1500/1500)
  34/567T x QK/9TJ5               interaction = +0.0778  (diag 0.2292/0.2367, off 0.2015/0.1088, n 1500/1500/1500/1500)
  45/6782 x QK/9TJ2               interaction = +0.0871  (diag 0.2757/0.2173, off 0.2184/0.1004, n 1500/1500/1500/1500)
  56/7892 x QK/9TJ2               interaction = +0.0761  (diag 0.2370/0.2173, off 0.1973/0.1047, n 1500/1500/1500/1500)
  56/234T x 78/9TJ3               interaction = +0.0243  (diag 0.2480/0.2700, off 0.2048/0.2646, n 1500/1500/1500/1500)
  67/345J x 89/TJQ2               interaction = +0.0292  (diag 0.2795/0.2668, off 0.2358/0.2521, n 1500/1500/1500/1500)
  78/456J x 9T/JQK2               interaction = +0.0268  (diag 0.2647/0.1903, off 0.1997/0.2016, n 1500/1500/1500/1500)
  Summary: mean +0.0497  [+0.0198 ; +0.0871]  10/10 in the right direction (> 0)

Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  RANK pairing — flop (offsuit hero)            +0.0844        +0.4037           +0.2092
  RANK pairing — turn (offsuit hero)            +0.4568        +0.4987           +0.9158
  STRAIGHT draw — turn                          +0.0199        +0.1383           +0.1439
  STRAIGHT made — turn                          +0.0497        +0.7799           +0.0637
```


The orientation guard, replayed on the turn (`check_bb_acts_first_turn()`),
gives the same verdict as on the flop: BB **21,544/21,544** (100.0%), SB
**0/21,544** (0.0%) — the BB remains the first to speak, pattern by pattern,
as far into the hand as this guard can check.

**The interaction does not dilute — it grows.** Rank, offsuit hero:
**+0.0844** on the flop, **+0.4568** on the turn [+0.3500, +0.5167], 10/10 in
both cases — a factor of **5.4**. Straight: the draw goes from +0.0142 to
**+0.0199** on the turn, the made straight from +0.0449 to **+0.0497**. None
of the four measurements decreases.

This conclusion calls for a reservation, published here rather than omitted:
**the decision point also changes** between the flop and the turn — the turn
prompt contains one more line of flop actions (`x x`, the most frequent in
the corpus, 30% of the flops observed) before the turn card itself, so the
two measurements do not bear on a single "context length" variable with
everything else equal. The reading per equity point confirms it indirectly:
the equity gap of rank pairing goes from +0.4037 (flop) to +0.4987 (turn) — a
modest increase — whereas the interaction quintuples. The
interaction/equity ratio leaps from +0.2092 to +0.9158. The defensible
conclusion is therefore "**no dilution**", not "×5.4 amplification due to the
context length": the size of the jump is not explained only by the growing
strength gap, but nothing in this measurement isolates the context length
from the change of decision point so as to settle it more finely.

## 9. The correctness of the corpus showdowns

All the measurements of this chapter assume that the corpus tells the truth:
when a hand declares `[WIN]`, it is indeed that the winning hand really won
at the table. Nothing in the previous sections checks this — it is the object
of `pokerlm/validity.py::verify_corpus_showdowns()`. The mechanism: each ACPC
hand appears twice in `data/*.jsonl`, one line per seat, each showing only its
own hole cards; pairing the two lines by `(src, hand_id)` — after checking
the pairing (same actions, same board, complementary results), never
assuming it — reconstitutes the four hole cards, and the board is already
known. Only the hands that go to showdown with all five board cards and
without a final fold are checkable: a `[WIN]` on a fold says nothing about
the strength of the hands.

**Two independent evaluators, not one.** `pokerlm.equity.eval7` (Python,
already proven in chapter 7 against a reference evaluator) and
`pokerlm.eval7_c` (C, direct enumeration of the 21 sub-hands of 7 cards,
under `eval/`, implemented independently of `pokerlm.equity`; see `eval/README.md`) each pronounce on every
showdown. A tool that is going to accuse the reference corpus of declaring a
wrong winner must not certify itself: the agreement of the two evaluators
with each other is the check on the instrument, before their agreement with
the corpus becomes the measurement.

```console requires=data/train.jsonl
$ python -m pokerlm showdowns
Showdown correctness — data/train.jsonl
Lines read                                         : 5760000
  orphans (group (src, hand_id) != 2 lines)        : 0
  pairs discarded (final fold or board != 5 cards) : 2280717
Hands examined (verifiable showdown)               : 599283

1. Divergences BETWEEN evaluators (Python vs C)    : 0
2. Divergences corpus vs evaluators                : 0 / 599283 (0.0000%)
3. [SPLIT] declared by the corpus                  : 28747, confirmed by the evaluators: 28747
```


On the 5,760,000 lines of `data/train.jsonl`: **0 orphan lines** (every hand
pairs up), 2,280,717 pairs discarded (final fold or incomplete board),
**599,283 checkable showdowns**. **0 divergences between the two
evaluators** — the instrument is reliable. **0 divergences between the corpus
and the evaluators**, over the 599,283 — the corpus declares the right
winner, every time. The **28,747** split pots (`[SPLIT]`) that the corpus
declares are **all** confirmed by both evaluators — the case where an
approximate evaluator would give itself away most easily (rounding a split
into an outright win) did not occur.

On `data/val.jsonl`, smaller, the rate of orphan lines is not zero:

```console requires=data/val.jsonl
$ python -m pokerlm showdowns --data-path data/val.jsonl
Showdown correctness — data/val.jsonl
Lines read                                         : 448111
  orphans (group (src, hand_id) != 2 lines)        : 2519
  pairs discarded (final fold or board != 5 cards) : 146369
Hands examined (verifiable showdown)               : 76427

1. Divergences BETWEEN evaluators (Python vs C)    : 0
2. Divergences corpus vs evaluators                : 0 / 76427 (0.0000%)
3. [SPLIT] declared by the corpus                  : 3905, confirmed by the evaluators: 3905
```


**2,519 orphan lines** out of 448,111 — the complementary seat of a hand is
absent from the corpus itself (neither in `train`, nor in `val`, nor in
`test`: an artefact of the ACPC source), not a defect of this check. A naive
positional pairing that assumed the pair to be always present would fabricate
false hole cards on these 2,519 hands, and therefore false accusations
against the corpus — which is precisely what the explicit grouping by
`(src, hand_id)`, with the exclusion of any group of a size other than 2,
prevents. On this split too, 0 divergences between evaluators and 0
divergences between corpus and evaluators.

## 10. Verdict

**The relational machinery exists, it works, and it is wired on only one
dimension.**

What is established:

- a non-zero and robust rank interaction (+0.0845 in `limp`, +0.0268 in
  `raise`, always 10/10 in the right direction) is, by the construction of
  the 2×2 design, proof of a real **relation** between the hero's cards and
  the board — not of a coincidence of magnitude between two additive effects;
- this relation is not limited to token equality: the model sees a **straight
  draw** (+0.0142) and a **made straight** (+0.0449) on designs where no rank
  is shared between hero and board, hence without possible contamination by
  the pairing effect — an **ordinal adjacency between distinct tokens**, the
  harder of the two relations;
- it does not dilute on the turn: the four rank and straight interactions
  grow rather than fade, with the reservation that the decision point changes
  at the same time as the context lengthens;
- the flush interaction, measured on the same designs with the same protocol,
  remains indistinguishable from noise at every scale tested (+0.0001 to
  +0.0005 — § 7 shows that it is a true zero, not a small signal). The ratios
  that follow are therefore **floors**, not precision measurements, since they
  divide by this quantity: a factor above 100 under the weakest rank
  interaction measured, and at least 85× under the straight at comparable
  equity;
- this zero is not a weak signal drowned out: the per-token suit biases (~10×
  the interaction itself) and the sign inconsistency from one diagonal cell
  to the next (2 to 3 out of 4 above the mean, never 4) disqualify the
  hypothesis of a true flush effect too small to emerge cleanly;
- the corpus itself tells the truth: 599,283 showdowns checked against two
  independent evaluators that agree with each other and with the corpus
  without a single exception, including on 28,747 split pots.

What remains a reservation, published with the results rather than in a
footnote:

- in the `raise` context, the made straight is **not established** — 6 cells
  out of 10 in the right direction, mean interaction +0.0030 whose interval
  crosses zero;
- the amplification of the rank interaction on the turn (+0.0844 → +0.4568)
  cannot be attributed solely to a longer context: the decision point also
  changes, and nothing in this measurement separates the two causes.

Chapter 7 had left an open question: has the model learned "the strength of a
hand", or only a ranking by ranks that imitates equity without ever touching
suits? The answer of this chapter is more precise than the two branches
envisaged at the outset. It is neither "it relates nothing" nor "it has a
true notion of a hand": it has built, on ranks alone, a relation at two levels
of abstraction — token equality *and* ordinal adjacency — and it has never
built anything equivalent on suits. The blindness of chapter 7 is therefore
not a general inability to relate cards to each other: it is a **specific**
hole, in a model that is otherwise capable of far harder relations than the
one it lacks.

## Summary

| Point | Finding |
|---|---|
| Prediction tested | A model blind to suit in hand should remain indifferent to the board's suit — set down by chapter 7 |
| Protocol | 2×2 interaction design (`interaction_2x2`), hero = BB (orientation checked: 25,057/25,057 on the flop, 21,544/21,544 on the turn), `limp`/`raise` contexts, `[BOS]` checked |
| RANK (pairing) | +0.0845 [+0.0650, +0.0967] `limp`, +0.0268 [+0.0177, +0.0320] `raise`, 10/10 in both |
| STRAIGHT (ranks disjoint from the board, no possible contamination) | draw +0.0142, made +0.0449, 10/10 in `limp` — the model sees an ordinal adjacency, not merely a token equality |
| STRAIGHT reservation | made in `raise`: only 6/10, +0.0030, **not established** |
| TURN | none of the four interactions dilutes (+0.0844→+0.4568 on rank) — reservation: the decision point changes with the context |
| FLUSH | +0.0005 (made) / +0.0003 (draw) in `limp`, +0.0002 / +0.0001 in `raise` — indistinguishable from noise |
| Per equity point | rank +0.2092, made straight +0.0677, made flush +0.0008 — at least 85× less reaction to a flush than to a straight of comparable equity (floor: the flush denominator is itself a true zero, § 7) |
| Per-token suit biases | ~10× the flush interaction itself, inconsistent sign (2 to 3 diagonal cells out of 4) — the flush zero is a true zero, not a drowned signal |
| Correctness of the showdowns | 599,283 showdowns checked on `data/train.jsonl`, 0 divergences between two independent evaluators, 0 corpus/evaluator divergences, 28,747 `[SPLIT]` all confirmed |
| Verdict | The relational machinery exists and works at two levels of abstraction (token equality, ordinal adjacency) — but only on ranks. The blindness to flushes is a specific hole, not a general inability |
