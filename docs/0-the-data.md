# Chapter 0 — The data

Before talking about the tokenizer or the model, we need poker hands. This chapter
explains where they come from, why they are heads-up, and above all
why the train/val/test split is made by **match number** rather than
by **hand** or by **file** — the easiest decision to get wrong in this whole
project, and the one that would make any learning measurement (chapter 5)
misleading if it were made badly.

## 1. Origin of the corpus: PHH Dataset (Zenodo), ACPC subset

The hands come from the **PHH Dataset** (University of Toronto Computer Poker
Research Group), published on Zenodo:

```console
$ echo "Zenodo record : 17136841"
Zenodo record : 17136841
$ echo "URL           : https://zenodo.org/records/17136841"
URL           : https://zenodo.org/records/17136841
$ echo "Archive       : poker-hand-histories.zip (~20 GB)"
Archive       : poker-hand-histories.zip (~20 GB)
```

**This archive and its full extraction are not versioned**
(`.gitignore` excludes `data/acpc/`). Only the year 2009, the only one used by
this project, is extracted under `data/acpc/2009/`. To recreate it:
download the archive from the URL above, then extract from it the
no-limit heads-up `.phhs` files of 2009 into `data/acpc/2009/` (the repository does not provide
a download script).

In this zip, the subdirectory that interests us is
`data/annual-computer-poker-competition/competitions/<year>/...` — the logs
of the **Annual Computer Poker Competition** (ACPC), the yearly competition
of poker bots. The no-limit heads-up
`.phhs` files of the year **2009** are extracted into `data/acpc/2009/`:

```console requires=data/acpc/2009
$ ls data/acpc/2009 | wc -l
1200
$ du -sh data/acpc/2009
1.2G	data/acpc/2009
```

**1,200 files, the year 2009 only.** This is not a provisional
subsample: a single file already contains 3,000 hands, and the full parse
of the 1,200 files (~3.6M hands) takes a few minutes to produce ~88M
tokens at 24.4 tokens/hand — well beyond the ~54M tokens needed
to train a model of 2.7M parameters. Parsing the 7 other available
years (2010-2017) would add volume that no compute budget of this
project would use.

## 2. The PHH format: multi-hand TOML

A `.phhs` file (the final `s` = *multi-hand*) is a TOML document in which
each hand is a numbered section:

```console requires=data/acpc/2009
$ python3 -c "
import tomllib
data = tomllib.load(open('data/acpc/2009/2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.HyperboreanNL-BR.BluffBot4.match0fwd.phhs', 'rb'))
h = data['1']
print('variant           :', h['variant'])
print('blinds_or_straddles:', h['blinds_or_straddles'])
print('starting_stacks    :', h['starting_stacks'])
print('players            :', h['players'])
print('actions            :', h['actions'])
"
variant           : NT
blinds_or_straddles: [1, 2]
starting_stacks    : [400, 400]
players            : ['HyperboreanNL-BR', 'BluffBot4']
actions            : ['d dh p1 Kh2d', 'd dh p2 5dJs', 'p2 cbr 7', 'p1 cc', 'd db 9h4c3s', 'p1 cbr 74', 'p2 f']
```

The `actions` field encodes the whole hand in a compact grammar: `d dh
p1 Kh2d` = the dealer deals the hole cards to `p1`; `d db 9h4c3s` =
the dealer deals the board; `p2 cbr 7` = `p2` bets/raises to
7 chips; `p1 cc` = `p1` checks or calls depending on the context; `p2 f` = `p2`
folds. `pokerlm/data/phh.py` reads this grammar directly and converts it to
CPN notation.

## 3. Why heads-up: the proof in the metadata

A naive parser would tag every hand `[MTT] [6MAX]` (which is what a
parser that does not read the metadata gives). Both tags
are wrong, and the proof is in the extract above:

- `starting_stacks = [400, 400]`: **two** players, not six or nine;
- `blinds_or_straddles = [1, 2]`: a small and a big blind, the
  structure of a two-player game;
- `400 / 2 = 200`: a starting stack of **200 BB**, a typical heads-up
  depth (multi-table tournaments rarely go that deep,
  and never uniformly over 3.6M hands);
- `players` has length 2 across the 1,200 files.

Typical root cause of this bug: a hand
structure that never initialises `table_size`, which stays at the dataclass
default (`6`) → `hand_to_cpn` falls back on the `[6MAX]` branch.
`pokerlm/data/phh.py` does not go through this dataclass: it tags
`[HU]` directly, with no possible default branch since only 2-player hands
are accepted (`len(starting_stacks) != 2` → hand rejected).

## 4. The two perspectives — and a discovery by omission

In a naive implementation, `_detect_hero()` always returns the
first seat with known cards, that is, `p1`. Out of 200,000 sampled hands,
**200,000 are tagged `[HERO] SB`**. The bias is not
subtle: the BB perspective is simply never learned.

The direct fix is to emit both perspectives (hero = seat 0,
then hero = seat 1) — both sets of cards are already in the file
(`d dh p1 ...` and `d dh p2 ...`), nothing to infer. `pokerlm/data/phh.py`
does this for every hand.

**But in implementing it, a second bug
appeared: `p1` is not systematically the SB.** The naive hypothesis would be
to use `blinds_or_straddles[0]` (the smallest amount = SB) to decide
that `p1` = SB, as a naive reading of `blinds_or_straddles` would.
That is wrong, and
it is directly verifiable in the order of action:

```text
Over 8 files x 20 hands = 160 hands:
first preflop actor  : {'p2'}
first postflop actor : {'p1'}
```

(a one-off investigation script, written in `/tmp/` at the time of the analysis
and never kept in the repository — it loops over 8 randomly drawn files —
different bots, `players` alternating from one hand to the next — and notes who acts
first preflop and then after the flop. **Not admissible in a `console`
fence** in the sense of `check-docs`: the script no longer exists, `check-docs`
has nothing to replay. The conclusion it produced remains true and verifiable
otherwise — see the 160 hands of this file above, where `p2` does open the
preflop and `p1` the flop.)

In heads-up, the rule is invariant: **the SB (= the button) acts first
preflop, and the BB acts first from the flop on** (it has the
unfavourable position for the whole rest of the hand). Here, `p2` systematically acts
first preflop and `p1` systematically first after the flop, over
160 hands and 8 different matches, without a single exception. Therefore: **`p2` =
SB, `p1` = BB**, whatever `blinds_or_straddles[0]` says.

Why it matters: had we kept the naive hypothesis (`positions[0] =
"SB"` for `p1`), emitting both perspectives would still have produced
an overall SB/BB breakdown of 50/50 — **a test of the
hero breakdown in [45%, 55%] would have passed** while
**100% of the SB/BB tags would have been inverted**. `pokerlm/data/phh.py`
therefore determines the SB/BB role by the actual order of action (first actor of the
preflop = SB), not by the index of the blinds array — see
`_parse_one_hand()` in that file.

## 5. Leak no. 1: why the split is made by match number

A `.phhs` file is **one match** between two specific bots, with a
fixed-seed card generator. All the hands of a given file
therefore share: the same two bot strategies, often very repetitive
patterns of play (a GTO-like bot raises systematically to the same amount
in the same situation), and sometimes the same sequence of dealt cards
(ACPC competitions replay the same deals card for card with the
bots swapped — hence the pairs of files `matchNfwd.phhs` /
`matchNrev.phhs`).

Concrete example taken from the file above (hands 1 to 50 of the same
file): the same preflop raise `r 3.5 x` (7 chips / 2 BB) comes back
dozens of times, with the same follow-up `c` (`HyperboreanNL-BR` raises in the SB,
`BluffBot4` calls in the BB, or the reverse every other hand). **If the split
were made hand by hand**, some of these nearly identical hands would end up
in train, the others in val — the model would "validate well" simply because
it had already seen this exact pattern of match, not because it generalises to
a style of play never encountered. A split by **file** removes that leak, but not
the next one, which this project first missed and then measured.

**What the first split got wrong.** The first version of
`pokerlm/data/build.py` assigned each file to a split on its own (80/10/10,
seed `20260730`). Both files of a match replay the same cards, and so do the
matches that carry **the same number** under the ten bot pairings: a match
number says which deals were dealt, not which bots played them. Counting the
deals (the two hands plus the revealed board) that two splits share —
`python -m pokerlm.data.overlap`, reported in `data/acpc-overlap/` — showed that, on
that split by file, 64.03% of the validation deals and 61.15% of the test deals
had a confirmed twin in `train`, against 0 confirmed pairs between matches of
different numbers (what chance alone produces). 94.22% of the confirmed
pairs across splits came from the same number under another pairing, 5.78% from
the `fwd`/`rev` files of one match.

**The correction.** `pokerlm/data/build.py::split_files_grouped()` now assigns all the
files of one match number (every pairing, `fwd` and `rev`) to one split: 60
groups, 48 / 6 / 6, that is 960 / 120 / 120 files, shuffled deterministically
(fixed seed, `20260730`) before cutting — never any hand-by-hand shuffling. The
overlap report counts 0 shared deal on this split. `python -m pokerlm
build-data --legacy-split` regenerates the original split by file
(`pokerlm/data/build.py::_split_files()`), whose `train.jsonl`, `val.jsonl` and
`test.jsonl` are the corpus the reference checkpoint was trained on: its published
results were obtained on that corpus, where `val` overlaps `train`, and are
**not** recomputed on the grouped split (the checkpoint is not retrained). The
chapters that evaluate the checkpoint say so where they do.

## 6. Leak no. 2: why val/test are deduplicated against train

Once the tags are corrected and both perspectives emitted, the rate of
textually identical CPN lines does not fall to zero: it stays high.
This is measured, not assumed — and **it is not a defect of the parser**:

- before the fix (SB bug included): 38% of text duplicates (62,166 unique
  lines out of 100,000, independent measurement, made outside this repository);
- after the tag fix + both perspectives, on a sample of
  60 files (360,000 lines): **~28%** (independent measurement, made
  outside this repository);
- after the tag fix + both perspectives, **on the full corpus
  built here** (1,200 files, 7,200,000 lines before val/test dedup):
  **47.1%** — see the output of `python -m pokerlm build-data` in section 7.

The rate measured on the full corpus (47.1%) is clearly higher than
the one measured on the 60-file sample (~28%). This is not a
contradiction: the textual collision rate of a corpus of short sequences
over a finite vocabulary grows mechanically with the size of the
sample (the "birthday" effect) — the more hands there are, the more
likely it is that a short CPN sequence already seen reappears. The baseline
measurement covered 360,000 lines; this one covers 7.2M
lines, or ~20x more. Both measurements are correct; it is the same
property of the corpus, observed at two different scales.

The reason is structural, not accidental: in a bot-vs-bot corpus, a
bot plays a nearly deterministic strategy for a given class of hands
(same position, same stack bucket, cards of comparable strength once
grouped into categories). Two genuinely distinct hands — different
cards, different seeds — therefore often produce the **same
short CPN sequence**: `[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Ad
[PREFLOP] r 3.5 x c [SHOWDOWN] [WIN]` can be the exact output of two
different hands in which the bot raises to the standard size with a high-value
pair and wins — the text does not encode *which* specific cards
came out if they belong to the same decision category. **Pushing
this rate below an arbitrary threshold would destroy real information**
(the repetitions are an authentic property of the bots' style of play),
which is why this project sets no threshold on it — only a
measurement.

The consequence for validation, however, is very real and must be
dealt with: if 47.1% of the lines of `val.jsonl`/`test.jsonl` have a
text-for-text twin in `train.jsonl`, the model can obtain a decent score
on those lines by **pure memorisation**, without having learned anything
generalisable — and the verdict of chapter 5 (whether the model has learned
anything) would be wrong in this particular case. `pokerlm/data/build.py::build()`
therefore removes from `val.jsonl` and `test.jsonl` every line whose exact text
already appears in `train.jsonl`, after the split by match number (structural
uniqueness `(src, hand_id, seat)`, for its part, never needs to be
touched up: it is guaranteed by construction — a file contributes to
a single split, and each hand produces only two lines there, one per
seat). This filter works on the **text** of a line; it is not the same
guarantee as the split of section 5, which keeps the same **deal** out of two
splits.

**What this filter costs, and why that is intended.** On the corpus built
here (§7), this removal makes `val.jsonl` lose 271,889 lines (37.8% of its
720,000 lines before filtering) and `test.jsonl` 274,205 (38.1%) — more than a
third of each held-out split disappears. (On the corpus of the original split by
file, built with `--legacy-split`, the figures were 352,055 lines (48.9%) for `val`
and 378,844 (52.6%) for `test`: part of what that filter removed there were
the deals that `val` and `test` shared with `train`, section 5.) This is not a miss: it is
the explicit price of an honest measurement. What *remains* in
`val.jsonl`/`test.jsonl` after this filtering is, by construction, the
**rarest** part of their original distribution (everything that resembled
a sequence already seen in train — hence more frequent, more "easy" —
has been removed). A reader who then observes, in chapter 5, a val loss
durably above the train loss should not see it as a sign
of overfitting: it is the expected mechanical consequence of this filtering,
val no longer being a representative sample of the same distribution as
train, but deliberately biased towards its least frequent cases.

## 7. Commands actually run

Building the corpus (fixed seed `20260730` for reproducibility — `make
data` invokes exactly this command, `python -m pokerlm build-data`).
**Not admissible in a `console` fence** in the sense of `check-docs`: the command
parses 1,200 files in ~3-5 minutes (not a candidate for a gate that
must stay instantaneous), and its output contains a duration that varies from one
run to the next — exactly the two exclusion criteria established in
chapter 5 (§9). The default split is by match number (section 5). Output actually
obtained, pasted as it was:

```text
$ python -m pokerlm build-data
Hands per split (files -> CPN lines, 2 perspectives/hand):
  train :  960 files -> 5,760,000 lines
  val   :  120 files ->   448,111 lines
  test  :  120 files ->   445,795 lines
  total : 6,653,906 lines

Hero SB/BB breakdown: {'SB': 50.00410285327145, 'BB': 49.99589714672855}
Textual collision rate measured (before val/test dedup): 47.1%
Lines removed from val/test for textual overlap with train: val=271889, test=274205
Parse duration: 229.4 s
Outputs written to: data
```

The corpus the reference checkpoint was trained on is the one of the original
split by file, regenerated with `--legacy-split` (written here under `data/legacy/` so
that it does not replace the corpus above):

```text
$ python -m pokerlm build-data --legacy-split --out-dir data/legacy
Hands per split (files -> CPN lines, 2 perspectives/hand):
  train :  960 files -> 5,760,000 lines
  val   :  120 files ->   367,945 lines
  test  :  120 files ->   341,156 lines
  total : 6,469,101 lines

Hero SB/BB breakdown: {'SB': 50.00322301352228, 'BB': 49.99677698647772}
Textual collision rate measured (before val/test dedup): 47.1%
Lines removed from val/test for textual overlap with train: val=352055, test=378844
Parse duration: 281.0 s
Outputs written to: data/legacy
```

**Reproducibility verified by two independent runs**, not
assumed: the first command above was run a second time (parse duration varies
with the load on the machine, 253.6 s this time, identical result). The two
runs produce `.jsonl` files that are identical **byte for byte** (the original
split by file had been checked the same way, 3m44s then 3m48s):

```console requires=data/train.jsonl,data/val.jsonl,data/test.jsonl
$ md5sum data/train.jsonl data/val.jsonl data/test.jsonl   # run 1
09671ab7e369799a5b56ed0fd2107900  data/train.jsonl
50b3a9362d3c1ae139816d55a4a27cf1  data/val.jsonl
bd418c8abd371f4268cfe2d4b4b3ffad  data/test.jsonl

$ md5sum data/train.jsonl data/val.jsonl data/test.jsonl   # run 2, after a second `make data`
09671ab7e369799a5b56ed0fd2107900  data/train.jsonl
50b3a9362d3c1ae139816d55a4a27cf1  data/val.jsonl
bd418c8abd371f4268cfe2d4b4b3ffad  data/test.jsonl
```

The SHA-256 fingerprints of the two corpora (the default split, and the one built
with `--legacy-split`) are in `data/CHECKSUMS.txt` (not excluded by `.gitignore` — it is a `.txt`, not
a `.jsonl`): a future `make data` can be compared against it without having to
reparse to check that it still produces the same corpus.

Verification of the guarantees (structural uniqueness, absence of leakage,
SB/BB breakdown, absence of `[MTT]`/`[6MAX]`, volume):

```console requires=data/train.jsonl,data/val.jsonl,data/test.jsonl
$ pytest tests/test_data.py -v
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.1.0, pluggy-1.6.0 -- .../bin/python
cachedir: .pytest_cache
rootdir: ...
configfile: pyproject.toml
plugins: anyio-4.14.2
collecting ... collected 22 items

tests/test_data.py::TestHeroSeatRepair::test_hero_position_split_between_45_and_55_percent PASSED [  4%]
tests/test_data.py::TestStructuralUniqueness::test_no_duplicate_src_hand_id_seat_triplet PASSED [  9%]
tests/test_data.py::TestSplitByFile::test_src_sets_are_disjoint_across_splits PASSED [ 13%]
tests/test_data.py::TestTextualDedupValTest::test_no_textual_overlap_between_train_and_val_or_test PASSED [ 18%]
tests/test_data.py::TestTagsHeadsUp::test_no_mtt_or_6max_tag PASSED      [ 22%]
tests/test_data.py::TestVolume::test_at_least_three_million_lines_total PASSED [ 27%]
tests/test_data.py::TestGroupKey::test_fwd_and_rev_of_a_match_share_a_group PASSED [ 31%]
tests/test_data.py::TestGroupKey::test_group_is_pairing_plus_match_number PASSED [ 36%]
tests/test_data.py::TestGroupKey::test_number_key_is_shared_across_pairings PASSED [ 40%]
tests/test_data.py::TestGroupKey::test_a_file_off_the_pattern_is_its_own_group PASSED [ 45%]
tests/test_data.py::TestGroupedSplit::test_a_match_number_is_never_spread_over_two_splits PASSED [ 50%]
tests/test_data.py::TestGroupedSplit::test_every_file_lands_in_exactly_one_split_with_all_its_siblings PASSED [ 54%]
tests/test_data.py::TestGroupedSplit::test_proportions_are_80_10_10_of_the_match_numbers PASSED [ 59%]
tests/test_data.py::TestGroupedSplit::test_split_is_deterministic_and_does_not_depend_on_the_input_order PASSED [ 63%]
tests/test_data.py::TestGroupedSplit::test_the_legacy_split_can_spread_a_match PASSED [ 68%]
tests/test_data.py::TestLegacySplitSwitch::test_select_split_legacy_is_the_original_order PASSED [ 72%]
tests/test_data.py::TestLegacySplitSwitch::test_select_split_defaults_to_grouped PASSED [ 77%]
tests/test_data.py::TestLegacySplitSwitch::test_cli_exposes_the_legacy_switch PASSED [ 81%]
tests/test_data.py::TestLegacySplitSwitch::test_build_end_to_end_on_a_tiny_corpus PASSED [ 86%]
tests/test_data.py::TestGroupedCorpus::test_match_numbers_are_disjoint_across_splits PASSED [ 90%]
tests/test_data.py::TestChecksumsFile::test_two_blocks_of_three_fingerprints PASSED [ 95%]
tests/test_data.py::TestChecksumsFile::test_legacy_block_is_last_and_pinned_by_the_weight_edit_preregistration PASSED [100%]

============================== 22 passed in 29.86s ==============================
```

**Blocks that require a file absent from the repository.** The raw corpus
(`data/acpc/2009/`), the built corpus (`data/{train,val,test}.jsonl`) and the
reference checkpoint (`checkpoints/pokerlm-reference.pt`, see the README)
are not versioned. The ```` ```console ```` blocks that rely on one
of them declare it on their opening line: ```` ```console
requires=<path>[,<path>…] ```` (paths relative to the root; the reserved
word `cuda` requires a GPU: the outputs of a seeded draw on GPU cannot be
reproduced on CPU; the demonstration checkpoints `runs/demo/*.pt`
are those that the preceding `ablation` blocks write). `python -m pokerlm check-docs` **skips** such a
block, with an explicit message (`SKIP <doc>:<line> — missing prerequisite:
<path>`), as long as one of the prerequisites is missing, and replays it as soon as they
are all present. `make check` therefore replays everything that can be replayed on the
machine; `make check-ci` (`check-docs --skip-requires`) skips **all** these
blocks and stays reproducible on a machine without a checkpoint, without a corpus and
without a GPU. The full convention is in `pokerlm/checkdocs.py`.

## Summary

| Point | Finding |
|---|---|
| Origin | PHH Dataset, Zenodo record `17136841` (`poker-hand-histories.zip`), ACPC 2009 subdirectory |
| Format | `.phhs` — multi-hand TOML, ACPC action grammar |
| Topology | Heads-up 200 BB (`starting_stacks=[400,400]`, `blinds_or_straddles=[1,2]`) — never 6-max or MTT |
| SB bias | Fixed by emitting both perspectives; SB/BB role determined by the actual order of action, not by the index of the blinds array |
| Split | By match number (every pairing, `fwd` and `rev`), 80/10/10 of the 60 numbers (960/120/120 files), seed `20260730`; the original split by file (`--legacy-split`) shared 64.03% of the `val` deals and 61.15% of the `test` deals with `train`, the grouped split shares none (`data/acpc-overlap/`) |
| Textual collision | 47.1% measured on the full corpus (7,200,000 lines before dedup) — a property of the corpus, no threshold |
| Dedup | Structural `(src, hand_id, seat)` by construction; textual val/test **against train only** — 271,889 lines removed from val (37.8%), 274,205 from test (38.1%) (`--legacy-split`: 352,055 and 378,844) |
| Final volume | train 5,760,000 · val 448,111 · test 445,795 · total 6,653,906 lines (`--legacy-split`: 5,760,000 · 367,945 · 341,156 · 6,469,101) |
| Reproducibility | Verified by two independent runs of `build-data` on each split, `.jsonl` identical byte for byte (fingerprints in `data/CHECKSUMS.txt`) |
