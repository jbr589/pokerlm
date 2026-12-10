# ACPC deal overlap between train, val and test

The corpus is split into `train`, `val` and `test` before the model is trained.
This directory measures how many **deals** (the cards of a hand) appear in more
than one split, before and after the split was changed from "by file" to "by
match number".

## Result

On the original split by file, **64.03 % of the validation deals and 61.15 % of
the test deals have a confirmed twin in `train`**; on the split by match number
(`build-data`, the default) it is **0 % and 0 %**. The published results (loss,
generation, evaluation chapters) come from the checkpoint trained on the original
split, with the original `val`; they are not recomputed here and not retrained.

## What overlaps, and why

The corpus holds 1,200 files: 10 bot pairings x 60 match numbers x 2 directions
(`...matchNfwd.phhs`, `...matchNrev.phhs`). Two things replay the same deals:

- the `fwd` and the `rev` file of one match replay the same cards, with the two
  bots in each other's seats;
- the matches that carry **the same number** replay the same deals under every
  pairing: a number says which deals were dealt, not which bots played them. The
  report counts 13,360,857 confirmed pairs of deals between different pairings of
  one number, and 0 confirmed pairs between deals of different numbers (see the
  relation `same_number` and the null `distinct_number` below).

The original split assigned each file to a split on its own (seeded shuffle,
80/10/10 of the files), so the files of one number were spread over the splits.
Keeping only the two files of one match together would still spread the ten
pairings of a number over the splits, so the group is the number alone. The split now
groups all the files of a match number (every pairing, `fwd` and `rev`): 60
groups, 48 / 6 / 6, that is **960 / 120 / 120 files** (`train` / `val` / `test`)
and 2,880,000 / 360,000 / 360,000 deals.

## Definitions

- **Deal**: the two hole hands plus the board that was revealed, read from the
  `d dh` / `d db` actions of the `.phhs` TOML.
- **Key**: the *set* of the two hands, independent of the seat (812,175 values:
  on its own it collides by chance among millions of deals).
- **Compatible boards**: the revealed boards agree on the cards both sides saw
  (the flop as a set, the turn and the river in order); a side may fold before
  the flop or the river, so one board can be a prefix of the other.
- **Classes** of two deals with the same key: `confirmed` (the three flop cards are
  seen on both sides and agree), `no_board` (a side never saw a flop: the key
  alone cannot tell a replay from a coincidence, reported apart and never added to
  the confirmed count) and `conflict` (both saw a flop but the cards differ).
- **Relations**: `fwdrev` (the two files of one match), `same_file`,
  `same_number` (two matches that carry the same number under different
  pairings) and `distinct_number` (matches of different numbers: the null, what
  chance alone produces).

## Reproduce

The raw corpus is not versioned. Download the PHH Dataset (Zenodo record
17136841, `poker-hand-histories.zip`), and extract the 2009 ACPC files under
`data/acpc/2009/` (see `docs/0-the-data.md`, section 1). Then, from the repository
root:

```text
python -m pokerlm.data.overlap --source-dir data/acpc/2009 --split both --json-out data/acpc-overlap/overlap.json
```

The report is deterministic (no duration, no path): running it twice gives the
same bytes. It takes about four minutes (it parses the 1,200 files once).
`overlap.json` holds the same counts. `python -m pokerlm build-data --legacy-split`
regenerates the original split (SHA-256 in `data/CHECKSUMS.txt`).

## Output

Printed by the command above, unchanged:

```text
ACPC deal overlap - split: legacy
files : train 960, val 120, test 120 (total 1200)
deals : train 2,880,000, val 360,000, test 360,000 (total 3,600,000)

Pairs of deals sharing a key, by relation and class
(cross-split columns count the pairs whose two deals sit in different splits)
  relation         class               all   train|val  train|test  val|test
  fwdrev           confirmed       778,243     138,718     127,788    14,445
  fwdrev           no_board      1,025,469     140,758     151,793    18,608
  fwdrev           conflict          2,802         466         469        57
  same_file        confirmed             0           0           0         0
  same_file        no_board          3,609           0           0         0
  same_file        conflict          2,905           0           0         0
  same_number      confirmed    13,360,857   2,113,841   2,166,968   299,440
  same_number      no_board     18,785,066   2,813,274   3,031,539   394,928
  same_number      conflict         47,449       6,955       7,739       930
  distinct_number  confirmed             0           0           0         0
  distinct_number  no_board      4,630,282     724,723     738,342    90,533
  distinct_number  conflict      3,182,438     529,718     507,169    67,212

(i) fwd/rev pairs of one match sharing a deal
    confirmed : 778,243 (same hand index in both files: 778,243)
    no common board : 1,025,469 (same hand index: 1,021,757) - reported apart, never added to the confirmed count

(ii) confirmed deals shared by two splits (record pairs, then deals)
    train & val  : 2,252,559 pairs; val deals with a twin in train: 230,502 of 360,000 (64.03%); train deals with a twin in val: 1,207,406 of 2,880,000 (41.92%)
    train & test : 2,294,756 pairs; test deals with a twin in train: 220,129 of 360,000 (61.15%); train deals with a twin in test: 1,322,865 of 2,880,000 (45.93%)
    val & test :   313,885 pairs; test deals with a twin in val: 163,240 of 360,000 (45.34%); val deals with a twin in test: 175,988 of 360,000 (48.89%)

(iii) same match number under different pairings (same deck dealt again)
    confirmed : 13,360,857 pairs, of which cross-split 4,580,249

(iv) null: the same procedure on deals of matches of different numbers (coincidences)
    confirmed : 0 pairs, of which cross-split 0
    no common board : 4,630,282 pairs, of which cross-split 1,553,598

(v) origin of the confirmed cross-split pairs
       280,951 of 4,861,200 (5.78%): fwd/rev files of one match, (i)
     4,580,249 of 4,861,200 (94.22%): same match number under another pairing, (iii)
             0 of 4,861,200 (0.00%): matches of different numbers, the null (iv)
             0 of 4,861,200 (0.00%): one file

By pairing (confirmed pairs; a pair of two different pairings is listed apart)
  pairing                                  files   fwd/rev  cross t|v  cross t|te  cross v|te
  (distinct pairings)                          0         0  2,113,841   2,166,968     299,440
  HyperboreanNL-BR vs BluffBot4              120    59,729      9,996       3,971           0
  HyperboreanNL-BR vs Tartanian3             120   149,434     50,034      32,463       3,000
  HyperboreanNL-BR vs Tartanian3RM           120    87,639     15,057       6,830       1,143
  HyperboreanNL-Eqm vs BluffBot4             120    52,974      8,065       7,862           0
  HyperboreanNL-Eqm vs HyperboreanNL-BR      120    78,452     10,501      15,574       2,720
  HyperboreanNL-Eqm vs Tartanian3            120    73,880     11,166      11,119       2,230
  HyperboreanNL-Eqm vs Tartanian3RM          120    73,906      9,321      19,103           0
  Tartanian3 vs BluffBot4                    120    58,256      4,844       7,743       1,988
  Tartanian3 vs Tartanian3RM                 120    85,851     12,920      15,391       1,417
  Tartanian3RM vs BluffBot4                  120    58,122      6,814       7,732       1,947

ACPC deal overlap - split: grouped
files : train 960, val 120, test 120 (total 1200)
deals : train 2,880,000, val 360,000, test 360,000 (total 3,600,000)

Pairs of deals sharing a key, by relation and class
(cross-split columns count the pairs whose two deals sit in different splits)
  relation         class               all   train|val  train|test  val|test
  fwdrev           confirmed       778,243           0           0         0
  fwdrev           no_board      1,025,469           0           0         0
  fwdrev           conflict          2,802           0           0         0
  same_file        confirmed             0           0           0         0
  same_file        no_board          3,609           0           0         0
  same_file        conflict          2,905           0           0         0
  same_number      confirmed    13,360,857           0           0         0
  same_number      no_board     18,785,066           0           0         0
  same_number      conflict         47,449           0           0         0
  distinct_number  confirmed             0           0           0         0
  distinct_number  no_board      4,630,282     735,697     769,437    94,478
  distinct_number  conflict      3,182,438     510,583     540,923    68,722

(i) fwd/rev pairs of one match sharing a deal
    confirmed : 778,243 (same hand index in both files: 778,243)
    no common board : 1,025,469 (same hand index: 1,021,757) - reported apart, never added to the confirmed count

(ii) confirmed deals shared by two splits (record pairs, then deals)
    train & val  :         0 pairs; val deals with a twin in train: 0 of 360,000 (0.00%); train deals with a twin in val: 0 of 2,880,000 (0.00%)
    train & test :         0 pairs; test deals with a twin in train: 0 of 360,000 (0.00%); train deals with a twin in test: 0 of 2,880,000 (0.00%)
    val & test :         0 pairs; test deals with a twin in val: 0 of 360,000 (0.00%); val deals with a twin in test: 0 of 360,000 (0.00%)

(iii) same match number under different pairings (same deck dealt again)
    confirmed : 13,360,857 pairs, of which cross-split 0

(iv) null: the same procedure on deals of matches of different numbers (coincidences)
    confirmed : 0 pairs, of which cross-split 0
    no common board : 4,630,282 pairs, of which cross-split 1,599,612

(v) origin of the confirmed cross-split pairs
             0 of 0 (n/a): fwd/rev files of one match, (i)
             0 of 0 (n/a): same match number under another pairing, (iii)
             0 of 0 (n/a): matches of different numbers, the null (iv)
             0 of 0 (n/a): one file

By pairing (confirmed pairs; a pair of two different pairings is listed apart)
  pairing                                  files   fwd/rev  cross t|v  cross t|te  cross v|te
  (distinct pairings)                          0         0          0           0           0
  HyperboreanNL-BR vs BluffBot4              120    59,729          0           0           0
  HyperboreanNL-BR vs Tartanian3             120   149,434          0           0           0
  HyperboreanNL-BR vs Tartanian3RM           120    87,639          0           0           0
  HyperboreanNL-Eqm vs BluffBot4             120    52,974          0           0           0
  HyperboreanNL-Eqm vs HyperboreanNL-BR      120    78,452          0           0           0
  HyperboreanNL-Eqm vs Tartanian3            120    73,880          0           0           0
  HyperboreanNL-Eqm vs Tartanian3RM          120    73,906          0           0           0
  Tartanian3 vs BluffBot4                    120    58,256          0           0           0
  Tartanian3 vs Tartanian3RM                 120    85,851          0           0           0
  Tartanian3RM vs BluffBot4                  120    58,122          0           0           0
```
