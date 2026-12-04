# "Before" reference — checkpoint `checkpoints/pokerlm-reference.pt`

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests).

> Raw output of `pokerlm/bench/measure_anti_flush_blindness.py`, frozen **before** any
> retraining. `checkpoints/pokerlm-reference.pt` is **read-only** for the whole
> study — this execution only read it.

## Exact command (replayable as is)

```
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint checkpoints/pokerlm-reference.pt
```

Default parameters of the harness (no option passed): `--device cpu`,
`--max-prompts 1500`, `--equity-samples 20000`, `--equity-realizations 24`
(same defaults as `python -m pokerlm postflop`, see
`pokerlm/postflop.py::DEFAULT_MAX_PROMPTS` /
`DEFAULT_CELL_EQUITY_SAMPLES` / `DEFAULT_CELL_EQUITY_REALIZATIONS`).
**The measurements after retraining (postflop probe, league) must be replayed with exactly these same parameters**
(pass nothing extra, or explicitly pass these same values) — a
different setting would move the equity gap (Monte Carlo, see the
concordance note below) for a reason that is not the model.

Executed in the background (detached, `cd` in the same call as `setsid`,
for a long command):

```
setsid nohup bash -c 'cd <repository root> && python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint checkpoints/pokerlm-reference.pt > /tmp/measure-reference.log 2>&1' &
```

## Raw output

```console
Model       : checkpoints/pokerlm-reference.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first id = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

Checkpoint  : checkpoints/pokerlm-reference.pt

═══ Context limp ([PREFLOP] c c) ═══

FLUSH — 4×4 grid (context limp, monotone board — flush made)
        board c  board d  board h  board s
  hero c  0.1915  0.1904  0.1914  0.1879
  hero d  0.1957  0.1954  0.1962  0.1913
  hero h  0.1918  0.1914  0.1926  0.1876
  hero s  0.1902  0.1902  0.1906  0.1874
  diagonal 0.1917   off-diagonal 0.1912   interaction +0.0005
  row effects (hero)    : c=0.1903  d=0.1946  h=0.1909  s=0.1896
  column effects (board): c=0.1923  d=0.1919  h=0.1927  s=0.1885

FLUSH — 4×4 grid (context limp, two-tone board — flush draw)
        board c  board d  board h  board s
  hero c  0.1909  0.1904  0.1908  0.1889
  hero d  0.1951  0.1950  0.1953  0.1927
  hero h  0.1913  0.1911  0.1916  0.1889
  hero s  0.1899  0.1899  0.1900  0.1883
  diagonal 0.1915   off-diagonal 0.1912   interaction +0.0003
  row effects (hero)    : c=0.1902  d=0.1945  h=0.1907  s=0.1895
  column effects (board): c=0.1918  d=0.1916  h=0.1919  s=0.1897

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

Table "per equity point" — context limp
  design                        interaction   equity gap       per equity point
  FLUSH made — flop             +0.0005         +0.6160          +0.0008
  FLUSH draw — flop             +0.0003         +0.2223          +0.0013
  STRAIGHT made — flop          +0.0449         +0.6636          +0.0677

Condition (1) — context limp:
  diagonal − off-diagonal gaps per suit: c=+0.0003, d=+0.0042, h=+0.0014, s=-0.0038
  same sign on the 4 cells: NO
  |interaction| (0.0005) > token bias (max(row gap=0.0050, column gap=0.0042) = 0.0050): NO
  condition (1): NOT SATISFIED
Condition (2) — context limp:
  flush-made interaction / equity point = +0.0008 (threshold +0.0068): NO
  condition (2): NOT SATISFIED
VERDICT context limp (conditions 1 and 2 together): NOT SATISFIED

═══ Context raise ([PREFLOP] r 3 x c) ═══

FLUSH — 4×4 grid (context raise, monotone board — flush made)
        board c  board d  board h  board s
  hero c  0.1077  0.1073  0.1074  0.1063
  hero d  0.1081  0.1079  0.1081  0.1063
  hero h  0.1082  0.1079  0.1082  0.1065
  hero s  0.1066  0.1064  0.1065  0.1054
  diagonal 0.1073   off-diagonal 0.1071   interaction +0.0002
  row effects (hero)    : c=0.1072  d=0.1076  h=0.1077  s=0.1062
  column effects (board): c=0.1077  d=0.1074  h=0.1075  s=0.1061

FLUSH — 4×4 grid (context raise, two-tone board — flush draw)
        board c  board d  board h  board s
  hero c  0.1074  0.1072  0.1072  0.1066
  hero d  0.1079  0.1078  0.1078  0.1069
  hero h  0.1079  0.1078  0.1079  0.1070
  hero s  0.1064  0.1063  0.1063  0.1058
  diagonal 0.1072   off-diagonal 0.1071   interaction +0.0001
  row effects (hero)    : c=0.1071  d=0.1076  h=0.1077  s=0.1062
  column effects (board): c=0.1074  d=0.1073  h=0.1073  s=0.1066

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

Table "per equity point" — context raise
  design                        interaction   equity gap       per equity point
  FLUSH made — flop             +0.0002         +0.6160          +0.0002
  FLUSH draw — flop             +0.0001         +0.2223          +0.0004
  STRAIGHT made — flop          +0.0030         +0.6636          +0.0045

Condition (1) — context raise:
  diagonal − off-diagonal gaps per suit: c=+0.0005, d=+0.0008, h=+0.0010, s=-0.0017
  same sign on the 4 cells: NO
  |interaction| (0.0002) > token bias (max(row gap=0.0015, column gap=0.0015) = 0.0015): NO
  condition (1): NOT SATISFIED
Condition (2) — context raise:
  flush-made interaction / equity point = +0.0002 (threshold +0.0068): NO
  condition (2): NOT SATISFIED
VERDICT context raise (conditions 1 and 2 together): NOT SATISFIED

OVERALL VERDICT (conditions 1 and 2, over both the limp AND raise contexts): NOT SATISFIED
(condition (3) — the control does not satisfy (1) and (2) — is read by comparing two calls of this harness, one per checkpoint; not evaluated by a single call)
```

(Full log: 115 lines, 7,267 bytes, detached execution
`setsid nohup … > /tmp/measure-reference.log`, no error pattern, stable
output.)

## Figures already published

### Postflop probe (`docs/8-what-it-sees-of-the-board.md` §5, `limp` context, flop design)

| relation | interaction | equity gap | per equity point |
|---|---|---|---|
| made straight | +0.0449 | +0.6632 | +0.0677 |
| made flush | +0.0005 | +0.6167 | +0.0008 |

### League, seeds 1000-1749 (reference of 2026-08-08, full run)

| control | BB/100 | 95% CI |
|---|---|---|
| `always-fold` | −70.60 | [−71.80 ; −69.30] |
| `random-legal` | +137.10 | [−115.03 ; +387.13] |

## Concordance note — measured vs published

**Interaction and "per equity point" identical to the displayed figure**,
`limp` context:

| quantity | measured here | published (§5) | gap |
|---|---|---|---|
| made FLUSH interaction | +0.0005 | +0.0005 | 0 |
| … / equity point | +0.0008 | +0.0008 | 0 |
| made STRAIGHT interaction (mean) | +0.0449 | +0.0449 | 0 |
| … / equity point | +0.0677 | +0.0677 | 0 |

**Equity gap (denominator) at the 4th digit after the decimal point**:

| design | measured here | published (§5) | gap |
|---|---|---|---|
| made FLUSH | +0.6160 | +0.6167 | −0.0007 |
| made STRAIGHT (mean) | +0.6636 | +0.6632 | +0.0004 |

This gap in the 4th decimal is **Monte Carlo noise** of `equity_vs_board()`
(random draws, fixed seed `CELL_EQUITY_SEED = 20260731`, but
`--equity-samples`/`--equity-realizations` determine how many draws and
how many suit realisations are averaged) — **not a divergence to
escalate**: the interactions themselves (computed on the model's `P(aggressive)`, independent of equity) land **exactly** on the published figures, which confirms that the loaded model and the probe protocol are identical to those of chapter 8. Only the denominator — a
Monte Carlo independent of the model — varies within its own noise. Practical consequence:
**the measurements after retraining must use exactly the same
`--equity-samples`/`--equity-realizations`** (the default values,
20000/24, not redefined here) so that the before/after comparison is
never polluted by a Monte Carlo noise that differs from one call to the next.

## Negative control of the pre-registered criterion

The criterion (`PRE-REGISTERED-CRITERION.md`) asked for a mechanical verdict on
conditions (1) and (2) on this reference checkpoint, **before** any
retraining. Result: **NOT SATISFIED** on both conditions, in
both contexts (`limp` and `raise`) — the reference model **is**
flush-blind in the sense of the criterion. This is the expected and **intended** behaviour:
a criterion that was trivially satisfied by the baseline would
distinguish nothing. This result serves as a **negative control** for the criterion
itself: the treated training will have to make it flip to
`SATISFIED` on both contexts for the treatment to be declared
effective; the control training will have to leave it at `NOT SATISFIED`
(condition (3)).

Detail for the `limp` context, condition (1): the 4 diagonal −
off-diagonal gaps per suit (`c=+0.0003, d=+0.0042, h=+0.0014, s=−0.0038`) are
**not** of the same sign — 3 positive, 1 negative —, and the token bias
(row gap 0.0050) exceeds the interaction (0.0005) by a factor of 10: the numerical
reading is consistent with `docs/8-…` §7 ("3 of the 4 diagonal
cells (…) come out above the off-diagonal mean (…) — only `s♠/s♠`
(…) is below") — the individual cell values differ from one Monte
Carlo run to another for equity, but **not** for `P(aggressive)` (deterministic
computation on the model), so the 4 per-suit gaps, purely
derived from `P(aggressive)`, land exactly on those of chapter 8.
