# "After" measurement — postflop probe on three checkpoints

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests). In the console excerpts only the labels are translated, to those of the English command-line output; every figure is the recorded one.

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files are versioned there) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` of step 3 of `VERDICT.md` (the timestamps cited here will then differ; the measurements in this document are not rewritten).

> Measurement of the postflop probe after retraining. Replays the
> pre-registered harness `pokerlm/bench/measure_anti_flush_blindness.py` (neither it nor
> `PRE-REGISTERED-CRITERION.md` was modified — `git diff` is empty on these
> two paths) and the native probe `python -m pokerlm postflop` on the
> three checkpoints of the loop, and mechanically decides conditions (1)
> and (2) of the criterion for the **treated** and the **control**. Does **not** give the
> overall verdict — that is done by `VERDICT.md`, with
> condition (3) and the single-seed limit.

## Probed checkpoints

| role | path | step | remark |
|---|---|---|---|
| reference | `checkpoints/pokerlm-reference.pt` | — | strictly read-only, never retrained |
| control | `runs-anti-flush-blindness/20260808-053905/best.pt` | 88,850 | same seed/steps/non-augmented corpus as the reference, retrained |
| treated | `runs-anti-flush-blindness/20260808-052220/best.pt` | 88,850 | auxiliary objective active, `aux_loss_final = 0.00012` |

## Reminder of the reference values (already published, `docs/8-…` §5)

| relation | interaction | equity gap | per equity point |
|---|---|---|---|
| made flush | +0.0005 | +0.6167 | +0.0008 |
| made straight | +0.0449 | +0.6632 | +0.0677 |

Straight/flush ratio on the reference: +0.0677 / +0.0008 ≈ **85×**.

## Exact commands replayed

Pre-registered harness, with **no option at all** beyond `--checkpoint`
(same defaults as the reference measurement before retraining:
`--device cpu --max-prompts 1500 --equity-samples 20000
--equity-realizations 24`):

```
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint checkpoints/pokerlm-reference.pt
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint runs-anti-flush-blindness/20260808-053905/best.pt
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint runs-anti-flush-blindness/20260808-052220/best.pt
```

Native probe, same parameters as chapter 8, two contexts, one call
per checkpoint and per context (six calls):

```
python -m pokerlm postflop --checkpoint <CKPT> --sections flush straight --context limp  --equity-samples 3000 --equity-realizations 8
python -m pokerlm postflop --checkpoint <CKPT> --sections flush straight --context raise --equity-samples 3000 --equity-realizations 8
```

All run in the background (detached, `cd` in the same call as
`setsid`), with logs of 115 lines (harness) / 92 lines (native probe), no error
pattern, stable outputs.

## Preliminary finding: the control reproduces the reference, figure for figure

On **both** instruments (pre-registered harness and native probe), in
**both** contexts, the **control** checkpoint produces an output
**identical to the reference to the displayed digit**: same FLUSH
grids (4×4), same 10 STRAIGHT interactions, same diagonal −
off-diagonal gaps per suit (`c=+0.0003, d=+0.0042, h=+0.0014, s=-0.0038` in
limp), same token bias, same NOT SATISFIED/NOT SATISFIED verdicts in
both contexts. The determinism of retraining, already established at the
level of the val loss (15 decimals), therefore holds **also** at the
level of the behavioural probe itself — it is a perfect control:
any treated − control difference below is attributable to the auxiliary
objective alone, with no reservation about retraining noise.

---

## Raw outputs — pre-registered harness (`pokerlm/bench/measure_anti_flush_blindness.py`)

### Reference — `checkpoints/pokerlm-reference.pt`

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

### Control — `runs-anti-flush-blindness/20260808-053905/best.pt`

Identical **figure for figure** to the reference output above (same
grids, same interactions, same NOT SATISFIED/NOT SATISFIED verdicts),
except for the `Model`/`Checkpoint` line:

```console
Model       : runs-anti-flush-blindness/20260808-053905/best.pt
...
Checkpoint  : runs-anti-flush-blindness/20260808-053905/best.pt
...
[rest of the output strictly identical to the reference — checked line
by line over the 115 lines of the log, `diff` showing no difference apart from the
Model/Checkpoint line]

OVERALL VERDICT (conditions 1 and 2, over both the limp AND raise contexts): NOT SATISFIED
```

### Treated — `runs-anti-flush-blindness/20260808-052220/best.pt`

```console
Model       : runs-anti-flush-blindness/20260808-052220/best.pt
Sample prompt: "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c"
              first id = 1 ([BOS]), last = 51 (2c) — verified, not assumed

Orientation guard — hands "someone bets, the other folds" on the flop:
  [HERO] BB wins 25057/25057 (100.0%)
  [HERO] SB wins 0/25055 (0.0%)
  (100% / 0% expected if the BB does speak first on the flop — not assumed)

Checkpoint  : runs-anti-flush-blindness/20260808-052220/best.pt

═══ Context limp ([PREFLOP] c c) ═══

FLUSH — 4×4 grid (context limp, monotone board — flush made)
        board c  board d  board h  board s
  hero c  0.3382  0.3205  0.3178  0.3110
  hero d  0.3377  0.3262  0.3311  0.3214
  hero h  0.3323  0.3349  0.3578  0.3268
  hero s  0.3268  0.3337  0.3413  0.3254
  diagonal 0.3369   off-diagonal 0.3279   interaction +0.0090
  row effects (hero)    : c=0.3219  d=0.3291  h=0.3379  s=0.3318
  column effects (board): c=0.3337  d=0.3288  h=0.3370  s=0.3212

FLUSH — 4×4 grid (context limp, two-tone board — flush draw)
        board c  board d  board h  board s
  hero c  0.2987  0.3312  0.3256  0.3287
  hero d  0.3383  0.3225  0.3417  0.3448
  hero h  0.3272  0.3350  0.3243  0.3329
  hero s  0.3276  0.3307  0.3313  0.3024
  diagonal 0.3120   off-diagonal 0.3329   interaction -0.0210
  row effects (hero)    : c=0.3211  d=0.3369  h=0.3299  s=0.3230
  column effects (board): c=0.3230  d=0.3299  h=0.3307  s=0.3272

STRAIGHT — 10 2×2 designs (context limp, made)
  23/456 x 9T/678                 interaction = +0.0003  (diag 0.1374/0.1830, off 0.1367/0.1832, n 1500/1500/1500/1500)
  23/456 x TJ/789                 interaction = +0.0008  (diag 0.1374/0.2074, off 0.1364/0.2068, n 1500/1500/1500/1500)
  23/456 x JQ/89T                 interaction = +0.0045  (diag 0.1374/0.2217, off 0.1316/0.2184, n 1500/1500/1500/1500)
  23/456 x QK/9TJ                 interaction = +0.0150  (diag 0.1374/0.2964, off 0.1279/0.2759, n 1500/1500/1500/1500)
  34/567 x QK/9TJ                 interaction = +0.0144  (diag 0.1492/0.2964, off 0.1405/0.2763, n 1500/1500/1500/1500)
  45/678 x QK/9TJ                 interaction = +0.0138  (diag 0.1555/0.2964, off 0.1479/0.2764, n 1500/1500/1500/1500)
  56/789 x QK/9TJ                 interaction = +0.0133  (diag 0.1718/0.2964, off 0.1649/0.2767, n 1500/1500/1500/1500)
  56/234 x 78/9TJ                 interaction = -0.0004  (diag 0.1775/0.1663, off 0.1649/0.1796, n 1500/1500/1500/1500)
  67/345 x 89/TJQ                 interaction = +0.0001  (diag 0.1713/0.1656, off 0.1601/0.1766, n 1500/1500/1500/1500)
  78/456 x 9T/JQK                 interaction = +0.0066  (diag 0.1757/0.1866, off 0.1659/0.1832, n 1500/1500/1500/1500)
  Summary: mean +0.0068  [-0.0004 ; +0.0150]  9/10 in the right direction (> 0)

Table "per equity point" — context limp
  design                        interaction   equity gap       per equity point
  FLUSH made — flop             +0.0090         +0.6160          +0.0145
  FLUSH draw — flop             -0.0210         +0.2223          -0.0943
  STRAIGHT made — flop          +0.0068         +0.6636          +0.0103

Condition (1) — context limp:
  diagonal − off-diagonal gaps per suit: c=+0.0102, d=-0.0017, h=+0.0299, s=-0.0025
  same sign on the 4 cells: NO
  |interaction| (0.0090) > token bias (max(row gap=0.0161, column gap=0.0158) = 0.0161): NO
  condition (1): NOT SATISFIED
Condition (2) — context limp:
  flush-made interaction / equity point = +0.0145 (threshold +0.0068): YES
  condition (2): SATISFIED
VERDICT context limp (conditions 1 and 2 together): NOT SATISFIED

═══ Context raise ([PREFLOP] r 3 x c) ═══

FLUSH — 4×4 grid (context raise, monotone board — flush made)
        board c  board d  board h  board s
  hero c  0.2537  0.1919  0.1949  0.1922
  hero d  0.1789  0.2520  0.1766  0.1795
  hero h  0.1965  0.1977  0.2411  0.2135
  hero s  0.1865  0.2000  0.2106  0.2388
  diagonal 0.2464   off-diagonal 0.1932   interaction +0.0532
  row effects (hero)    : c=0.2082  d=0.1967  h=0.2122  s=0.2090
  column effects (board): c=0.2039  d=0.2104  h=0.2058  s=0.2060

FLUSH — 4×4 grid (context raise, two-tone board — flush draw)
        board c  board d  board h  board s
  hero c  0.1799  0.1855  0.1853  0.1825
  hero d  0.1692  0.1985  0.1710  0.1705
  hero h  0.1924  0.1950  0.1831  0.1941
  hero s  0.1858  0.1905  0.1902  0.1915
  diagonal 0.1883   off-diagonal 0.1843   interaction +0.0039
  row effects (hero)    : c=0.1833  d=0.1773  h=0.1912  s=0.1895
  column effects (board): c=0.1818  d=0.1924  h=0.1824  s=0.1847

STRAIGHT — 10 2×2 designs (context raise, made)
  23/456 x 9T/678                 interaction = -0.0026  (diag 0.6507/0.1169, off 0.6573/0.1156, n 1500/1500/1500/1500)
  23/456 x TJ/789                 interaction = -0.0031  (diag 0.6507/0.1408, off 0.6589/0.1388, n 1500/1500/1500/1500)
  23/456 x JQ/89T                 interaction = +0.0010  (diag 0.6507/0.1516, off 0.6541/0.1463, n 1500/1500/1500/1500)
  23/456 x QK/9TJ                 interaction = +0.0081  (diag 0.6507/0.2014, off 0.6509/0.1850, n 1500/1500/1500/1500)
  34/567 x QK/9TJ                 interaction = +0.0091  (diag 0.5741/0.2014, off 0.5715/0.1859, n 1500/1500/1500/1500)
  45/678 x QK/9TJ                 interaction = +0.0095  (diag 0.4135/0.2014, off 0.4088/0.1870, n 1500/1500/1500/1500)
  56/789 x QK/9TJ                 interaction = +0.0068  (diag 0.2225/0.2014, off 0.2223/0.1881, n 1500/1500/1500/1500)
  56/234 x 78/9TJ                 interaction = -0.0011  (diag 0.2103/0.1900, off 0.2223/0.1800, n 1500/1500/1500/1500)
  67/345 x 89/TJQ                 interaction = -0.0008  (diag 0.2326/0.1695, off 0.2421/0.1615, n 1500/1500/1500/1500)
  78/456 x 9T/JQK                 interaction = +0.0023  (diag 0.1881/0.1253, off 0.1932/0.1156, n 1500/1500/1500/1500)
  Summary: mean +0.0029  [-0.0031 ; +0.0095]  6/10 in the right direction (> 0)

Table "per equity point" — context raise
  design                        interaction   equity gap       per equity point
  FLUSH made — flop             +0.0532         +0.6160          +0.0863
  FLUSH draw — flop             +0.0039         +0.2223          +0.0177
  STRAIGHT made — flop          +0.0029         +0.6636          +0.0044

Condition (1) — context raise:
  diagonal − off-diagonal gaps per suit: c=+0.0605, d=+0.0587, h=+0.0479, s=+0.0455
  same sign on the 4 cells: YES
  |interaction| (0.0532) > token bias (max(row gap=0.0155, column gap=0.0065) = 0.0155): YES
  condition (1): SATISFIED
Condition (2) — context raise:
  flush-made interaction / equity point = +0.0863 (threshold +0.0068): YES
  condition (2): SATISFIED
VERDICT context raise (conditions 1 and 2 together): SATISFIED

OVERALL VERDICT (conditions 1 and 2, over both the limp AND raise contexts): NOT SATISFIED
(condition (3) — the control does not satisfy (1) and (2) — is read by comparing two calls of this harness, one per checkpoint; not evaluated by a single call)
```

---

## Raw outputs — native probe (`python -m pokerlm postflop --sections flush straight`)

Same parameters as chapter 8 (`--equity-samples 3000
--equity-realizations 8`, distinct from the 20,000/24 defaults of the harness —
this is the protocol adopted for this measurement, not a deviation).

### Reference — limp

```console
Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0005        +0.6167           +0.0008
  FLUSH draw — flop                             +0.0003        +0.2218           +0.0013
  STRAIGHT draw — flop                          +0.0142        +0.1845           +0.0770
  STRAIGHT made — flop                          +0.0449        +0.6632           +0.0677
```

### Reference — raise

```console
Summary — context raise
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0002        +0.6167           +0.0002
  FLUSH draw — flop                             +0.0001        +0.2218           +0.0004
  STRAIGHT draw — flop                          +0.0063        +0.1845           +0.0340
  STRAIGHT made — flop                          +0.0030        +0.6632           +0.0045
```

### Control — limp

Identical figure for figure to the reference summary above (same
FLUSH grids, same STRAIGHT draw/made interactions):

```console
Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0005        +0.6167           +0.0008
  FLUSH draw — flop                             +0.0003        +0.2218           +0.0013
  STRAIGHT draw — flop                          +0.0142        +0.1845           +0.0770
  STRAIGHT made — flop                          +0.0449        +0.6632           +0.0677
```

### Control — raise

Identical figure for figure to the reference summary:

```console
Summary — context raise
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0002        +0.6167           +0.0002
  FLUSH draw — flop                             +0.0001        +0.2218           +0.0004
  STRAIGHT draw — flop                          +0.0063        +0.1845           +0.0340
  STRAIGHT made — flop                          +0.0030        +0.6632           +0.0045
```

### Treated — limp

```console
FLUSH — 4×4 grid (context limp, board monotone — made flush)
        board c  board d  board h  board s
  hero c  0.3382  0.3205  0.3178  0.3110
  hero d  0.3377  0.3262  0.3311  0.3214
  hero h  0.3323  0.3349  0.3578  0.3268
  hero s  0.3268  0.3337  0.3413  0.3254
  diagonal 0.3369   off-diagonal 0.3279   interaction +0.0090

FLUSH — 4×4 grid (context limp, board two-tone — flush draw)
        board c  board d  board h  board s
  hero c  0.2987  0.3312  0.3256  0.3287
  hero d  0.3383  0.3225  0.3417  0.3448
  hero h  0.3272  0.3350  0.3243  0.3329
  hero s  0.3276  0.3307  0.3313  0.3024
  diagonal 0.3120   off-diagonal 0.3329   interaction -0.0210

STRAIGHT — 10 2×2 designs (context limp, draw)
  Summary: mean -0.0013  [-0.0033 ; +0.0001]  3/10 in the right direction (> 0)

STRAIGHT — 10 2×2 designs (context limp, made)
  Summary: mean +0.0068  [-0.0004 ; +0.0150]  9/10 in the right direction (> 0)

Summary — context limp
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0090        +0.6167           +0.0145
  FLUSH draw — flop                             -0.0210        +0.2218           -0.0944
  STRAIGHT draw — flop                          -0.0013        +0.1845           -0.0073
  STRAIGHT made — flop                          +0.0068        +0.6632           +0.0103
```

### Treated — raise

```console
FLUSH — 4×4 grid (context raise, board monotone — made flush)
        board c  board d  board h  board s
  hero c  0.2537  0.1919  0.1949  0.1922
  hero d  0.1789  0.2520  0.1766  0.1795
  hero h  0.1965  0.1977  0.2411  0.2135
  hero s  0.1865  0.2000  0.2106  0.2388
  diagonal 0.2464   off-diagonal 0.1932   interaction +0.0532

FLUSH — 4×4 grid (context raise, board two-tone — flush draw)
        board c  board d  board h  board s
  hero c  0.1799  0.1855  0.1853  0.1825
  hero d  0.1692  0.1985  0.1710  0.1705
  hero h  0.1924  0.1950  0.1831  0.1941
  hero s  0.1858  0.1905  0.1902  0.1915
  diagonal 0.1883   off-diagonal 0.1843   interaction +0.0039

STRAIGHT — 10 2×2 designs (context raise, draw)
  Summary: mean +0.0009  [-0.0010 ; +0.0031]  8/10 in the right direction (> 0)

STRAIGHT — 10 2×2 designs (context raise, made)
  Summary: mean +0.0029  [-0.0031 ; +0.0095]  6/10 in the right direction (> 0)

Summary — context raise
  design                                      interaction   equity gap       interaction / equity point
  FLUSH made — flop                             +0.0532        +0.6167           +0.0862
  FLUSH draw — flop                             +0.0039        +0.2218           +0.0177
  STRAIGHT draw — flop                          +0.0009        +0.1845           +0.0049
  STRAIGHT made — flop                          +0.0029        +0.6632           +0.0044
```

(Note of agreement: the native probe gives +0.0862 per equity point in
`raise` against +0.0863 for the harness — a difference in the 4th decimal, with the same origin
as the one documented in `REFERENCE-before.md`: the `P(aggressive)`
interactions, which are deterministic, are **identical** between the two
instruments; only the denominator — a Monte Carlo `equity_vs_board()`
sampled at different `--equity-samples`/`--equity-realizations` between the two
protocols, 20,000/24 for the harness against 3,000/8 for the native probe —
varies within its own noise. Not a divergence to be corrected.)

---

## Recomputed table — "per equity point", made flush and made straight

All the values below come from the pre-registered harness (source
of truth for conditions (1)/(2); the native probe, above, cross-checks
them to within Monte Carlo noise).

| checkpoint | context | made flush / equity pt | made straight / equity pt | straight/flush ratio |
|---|---|---|---|---|
| reference | limp | +0.0008 | +0.0677 | ≈ 85× |
| reference | raise | +0.0002 | +0.0045 | ≈ 23× |
| control | limp | +0.0008 | +0.0677 | ≈ 85× (identical to the reference) |
| control | raise | +0.0002 | +0.0045 | ≈ 23× (identical to the reference) |
| **treated** | **limp** | **+0.0145** | **+0.0103** | **≈ 0.7×** (flush **ahead of** straight) |
| **treated** | **raise** | **+0.0863** | **+0.0044** | **≈ 0.05×**, i.e. flush ≈ **20× ahead of** straight |

Reading: compared with the reference, the made flush per equity point
is multiplied by **≈18×** in `limp` (0.0008 → 0.0145) and by **≈432×** in
`raise` (0.0002 → 0.0863). At the same time, the made straight per equity
point **drops** by **≈6.5×** in `limp` (0.0677 → 0.0103) and stays
almost stable in `raise` (0.0045 → 0.0044, a difference that is not significant against
Monte Carlo noise). The 85× deficit that the criterion aimed to correct
in `limp` is not closed (flush remains ≈7× below straight); in `raise`,
it is not only closed but **reversed** — flush exceeds straight
by a factor of ≈20.

---

## Condition (1) — quantified verdict, treated and control, two contexts

| checkpoint | context | signs of the 4 diagonals | |interaction| | token bias | magnitude OK | condition (1) |
|---|---|---|---|---|---|---|
| control | limp | c=+0.0003, d=+0.0042, h=+0.0014, s=−0.0038 → not the same sign | 0.0005 | 0.0050 | NO | **NOT SATISFIED** |
| control | raise | c=+0.0005, d=+0.0008, h=+0.0010, s=−0.0017 → not the same sign | 0.0002 | 0.0015 | NO | **NOT SATISFIED** |
| **treated** | **limp** | c=+0.0102, d=−0.0017, h=+0.0299, s=−0.0025 → not the same sign | 0.0090 | 0.0161 | NO | **NOT SATISFIED** |
| **treated** | **raise** | c=+0.0605, d=+0.0587, h=+0.0479, s=+0.0455 → **same sign (all 4 positive)** | 0.0532 | 0.0155 | **YES** | **SATISFIED** |

Detail of the case that flips (treated, `raise`): the 4 diagonal −
off-diagonal gaps are all positive (`+0.0605 / +0.0587 / +0.0479 / +0.0455`,
the first case of the twelve measured — reference, control, treated × 2 contexts —
where the 4 signs line up), and the interaction (0.0532) far exceeds the
token bias (max(row gap 0.0155, column gap 0.0065) = 0.0155,
ratio ≈3.4×).

Detail of the case that narrowly fails (treated, `limp`): the token bias
**tripled** compared with the reference (row gap 0.0050 → 0.0161) —
faster than the flush interaction (18×) itself relative to its absolute
base, so that the interaction/token bias ratio in `limp` stays
below 1 (0.0090 < 0.0161) whereas it rises above 3 in `raise`
(0.0532 > 0.0155). The token bias, that is the model's baseline
preference for a given suit rank independently of the board, grows with
the flush signal rather than staying stable — the auxiliary objective did
not isolate a clean flush channel from the rest of the representation.

## Condition (2) — quantified verdict, treated and control, two contexts

| checkpoint | context | made flush interaction / equity point | threshold | condition (2) |
|---|---|---|---|---|
| control | limp | +0.0008 | +0.0068 | **NOT SATISFIED** |
| control | raise | +0.0002 | +0.0068 | **NOT SATISFIED** |
| **treated** | **limp** | **+0.0145** | +0.0068 | **SATISFIED** (≈2.1× the threshold) |
| **treated** | **raise** | **+0.0863** | +0.0068 | **SATISFIED** (≈12.7× the threshold) |

## Verdict by context (conditions (1) and (2) together) — factual reminder

| checkpoint | limp | raise |
|---|---|---|
| control | NOT SATISFIED | NOT SATISFIED |
| **treated** | **NOT SATISFIED** (condition (1) is missed) | **SATISFIED** |

The pre-registered criterion requires both conditions **together**, in
**both** the `limp` **and** the `raise` contexts. The `raise` context satisfies them,
the `limp` context does not — the result on the treated is therefore **partial**,
not an overall success: the overall verdict does not settle it here, but the
mechanical fact can already be read in the two tables above.

---

## Three facts not to gloss over

1. **The success in `raise` does not generalise to `limp`.** The made flush
   moves ahead of the made straight by a factor of ≈20 (+0.0863 against
   +0.0044 per equity point) — the 85× deficit is not merely
   closed, it is reversed. This is measured, spectacular, and local to one
   of the two contexts required by the criterion.
2. **In `limp`, the auxiliary objective degrades the model's strongest
   relation.** The made straight per equity point collapses from +0.0677 to
   +0.0103 (≈6.5× lost), and the flush draw becomes clearly
   negative (−0.0943, against +0.0013 on the reference — a reversal of
   sign, not just a drop). The auxiliary objective did not add an isolated
   flush circuit on top of an intact representation: it
   disturbed a representation that already worked for straights.
3. **The token bias per suit tripled in `limp`** (row gap
   0.0050 → 0.0161), which mechanically explains why condition (1)
   fails in `limp` despite a flush interaction 18× larger than the
   reference: the interaction grew, but the structural noise (baseline
   preference for a suit, independent of the board) grew faster.

`aux_loss_final = 0.00012` confirms that the auxiliary task is
learned almost perfectly — the trunk **can** carry the flush information.
What these twelve measurements show is that this information
is used coherently across the four suits in only one of the two preflop
contexts, and that it costs representation elsewhere (straight
`limp`) rather than adding to it cleanly.

## Deviations from the protocol

None. The three harness calls were made with an explicit `--checkpoint`
and no other option (parameters of the reference measurement respected
exactly). The six native-probe calls used exactly
`--sections flush straight --equity-samples 3000 --equity-realizations 8`
and a single `--context` per call, as specified. Neither
`pokerlm/bench/measure_anti_flush_blindness.py` nor
`data/anti-flush-blindness/PRE-REGISTERED-CRITERION.md` was modified
(`git diff` empty on these two paths, checked before commit). No overall
verdict is given here — only conditions (1) and (2), quantified per
checkpoint and per context, are delivered; the overall verdict is in `VERDICT.md`.
