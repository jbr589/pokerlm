# Chapter 1 — The language

Before training anything, we must decide how a poker hand
becomes a sequence of numbers. That is the role of the **tokenizer**: cutting a
string into atomic units (the *tokens*) and associating with each one an integer
identifier — the `id` the model actually manipulates. Poker has no
vocabulary to learn from a text corpus: its concepts are
countable (52 cards, 14 positions, a handful of actions, a few
bet sizes) — the vocabulary can therefore be written by hand, once
and for all, in `pokerlm/lang/vocab.py`.

## 1. A token = a poker concept, not a word fragment

A hand encoded in compact notation (CPN) looks like this:

```console
$ python -m pokerlm tokens "[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Ah Ad [PREFLOP] r 2.5 x f f"
Vocabulary: 152 tokens

 #  token      id
-----------------
 0  [NLH]      5
 1  [CASH]     7
 2  [100BB]    16
 3  [6MAX]     11
 4  [HERO]     19
 5  BTN        37
 6  Ah         101
 7  Ad         100
 8  [PREFLOP]  26
 9  r_2.5x     137
10  f          31
11  f          31

[UNK]: 0 occurrences
```

Each token carries a complete, unambiguous poker meaning: `[NLH]` (No-Limit
Hold'em), `BTN` (button position), `Ah` (the Ace of hearts), `f` (fold). Nothing
here is an isolated character or a fragment without meaning — unlike a
natural-language tokenizer (BPE) which would cut a rare word into
arbitrary sub-pieces. Row 9 deserves a pause: `r_2.5x` is **a single**
token, whereas the source contained three separate words (`r`, `2.5`, `x`). We
come back to it in section 4 — it is the structuring decision of this chapter.

## 2. Why ~150 tokens when GPT has 100,000

The line `Vocabulary: 152 tokens` above is not a provisional figure:
it is the definitive size, printed by the program itself on every
invocation (`pokerlm/lang/vocab.py::VOCAB_SIZE`, computed once at import).
It breaks down as follows: 5 special tokens, ~20 game-context tags
(format, table size, stack depth, role, result), 5 streets,
6 actions without an amount, 14 positions, 52 cards, 3 hand descriptors, and
46 atomic sizing tokens (`b_*`/`r_*`, section 4).

A natural-language tokenizer like GPT's aims for ~100,000 tokens because
its vocabulary is **open**: any word of any
language, plus the fragments that make it possible to recompose words absent from the
vocabulary. Poker, by contrast, is a **closed** domain: there are only 52
cards, a finite number of positions and actions. Nothing to learn by
fragments, everything can be enumerated in advance.

A direct consequence, not just an aesthetic one: the first layer of any
language model is an embedding table of size
`vocab_size × d_model`. With `vocab_size ≈ 100,000` (GPT), this table alone
already weighs hundreds of millions of parameters. With `vocab_size = 152`,
it fits in a few tens of thousands of parameters — negligible
next to the rest of the network. That is what makes a poker language model
trainable end to end on a consumer GPU, where replicating GPT requires a
cluster.

## 3. The blocking flaw of a vocabulary of isolated digits

A tokenizer with a vocabulary of 129 tokens that knew only the isolated
digits `0`-`9` would have a blocking flaw. An amount like `2.5`, read as
a whole word by the pre-tokenizer (which splits on spaces), is never
in such a table. To prove it, the
command below **builds** in a few lines a minimal WordLevel
tokenizer whose vocabulary contains, like it, only
the isolated digits (plus the action tokens needed for the
demonstration):

```console
$ python3 -c "from tokenizers import Tokenizer, models, pre_tokenizers; vocab = {'[UNK]': 0, **{str(d): i + 1 for i, d in enumerate(range(10))}, 'r': 11, 'x': 12}; tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token='[UNK]')); tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit(); print(tk.encode('r 2.5 x').tokens)"
['r', '[UNK]', 'x']
```

`2.5` falls into `[UNK]`: the pre-tokenizer presents it as a whole word to the
WordLevel model, and no vocabulary entry equals `2.5` — only the isolated
digits are there. The same flaw affects `37`, `20`, and by extension
every answer of the easy benchmark (`r 2.5 x`, `r 7.5 x`, `r 20 x`): these
answers would be **literally inexpressible** for the model — not
merely badly predicted, but absent from the language it could produce.

## 4. The decision: a sizing is an atomic token, not a number written in digits

Writing an amount in digits (`2`, `.`, `5`) forces the model to learn
decimal arithmetic (composing digits into a number, knowing that `10`
is worth more than `9`) before it can even reason about strategy. That is not
the problem we want it to solve: in poker, what matters
is not the exact value of a bet but its strategic **order of
magnitude** — a raise to 2.5x is not fundamentally different from a
raise to 2.4x, but very different from a raise to 7.5x. That is exactly what
a **bucket** captures: a handful of canonical sizes, as a fraction of the
pot or as a multiple of the big blind:

```console
$ python3 -c "from pokerlm.lang.buckets import POT_BUCKETS, BB_BUCKETS; print('POT_BUCKETS =', [label for _, label in POT_BUCKETS]); print('BB_BUCKETS  =', [label for _, label in BB_BUCKETS])"
POT_BUCKETS = ['0.33p', '0.5p', '0.67p', '0.75p', '1p', '1.5p', '2p']
BB_BUCKETS  = ['2x', '2.5x', '3x', '3.5x', '4x', '5x', '7.5x', '10x', '15x', '20x', '30x', '40x', '60x', '80x', '120x', '200x']
```

`tokenizer.encode()` snaps any amount to the nearest bucket (in
relative distance) and merges action + bucket into a **single** atomic token
(`b_0.5p`, `r_2.5x`, …) — no need to learn to compose digits any more, the
model chooses directly among ~46 possible sizes, exactly as it
chooses a card among 52. The three answers of the easy benchmark that such a
vocabulary could not express are single tokens:

```console
$ python -m pokerlm tokens "r 2.5 x"
Vocabulary: 152 tokens

#  token   id
-------------
0  r_2.5x  137

[UNK]: 0 occurrences
```

```console
$ python -m pokerlm tokens "r 7.5 x"
Vocabulary: 152 tokens

#  token   id
-------------
0  r_7.5x  142

[UNK]: 0 occurrences
```

```console
$ python -m pokerlm tokens "r 20 x"
Vocabulary: 152 tokens

#  token  id
------------
0  r_20x  145

[UNK]: 0 occurrences
```

**A design decision to note**: this bucketing lives in the *tokenizer*, not
in the parser. The parser (`pokerlm/data/phh.py`) stays faithful to the source and emits the
real amounts — `tokenizer.encode()` alone is responsible for the snapping. The
bucket table can therefore be changed (adding some, tightening others)
**without re-parsing** the 3.6 million hands of the ACPC corpus.

Beyond a certain threshold (1.5× the largest tabulated bucket), an amount is
considered an effective all-in and snapped to `a` — the same token as
the literal all-in, rather than to a dedicated `b_allin`/`r_allin` bucket: beyond
this threshold, the precise size loses its distinctive value, and all that still matters is that
it is (almost) an all-in. `b 37 x` (common with a deep stack, see the next section) stays well below this threshold and is snapped
normally:

```console
$ python -m pokerlm tokens "[NLH] [MTT] [200BB] [6MAX] [HERO] SB Kh 2d [PREFLOP] r 4 x c [FLOP] 9h 4c 3s b 37 x f [SHOWDOWN] [WIN]"
Vocabulary: 152 tokens

 #  token       id
------------------
 0  [NLH]       5
 1  [MTT]       8
 2  [200BB]     18
 3  [6MAX]      11
 4  [HERO]      19
 5  SB          38
 6  Kh          97
 7  2d          52
 8  [PREFLOP]   26
 9  r_4x        140
10  c           33
11  [FLOP]      27
12  9h          81
13  4c          59
14  3s          58
15  b_40x       124
16  f           31
17  [SHOWDOWN]  30
18  [WIN]       22

[UNK]: 0 occurrences
```

An amount that *truly* exceeds the representable stack depth
(by construction, beyond 200x × 1.5 = 300 BB, outside the scope of this
corpus) always snaps to the shared token `a`:

```console
$ python -m pokerlm tokens "b 500 x"
Vocabulary: 152 tokens

#  token  id
------------
0  a  34

[UNK]: 0 occurrences
```

### A bucket table must cover the real stack depth of the corpus

The bet of `37` BB above (row 15, which becomes `b_40x`) is correct only
because the table goes high enough. A table of `BB_BUCKETS` stopping at `20x` would be a
reasonable choice for a 100 BB context, but the ACPC 2009 corpus is **200 BB heads-up**
(`starting_stacks = [400, 400]`, `blinds = [1, 2]`): in such a context,
postflop bets naturally go well beyond 20 BB without being
all-ins. With the switch "beyond 1.5× the largest bucket → all-in",
20x × 1.5 = 30 is enough to wrongly switch common bets such as `b 37 x`
or `b 31 x` to `allin`. Measured on 200,000 hands of this corpus with such a
cap: **3.43% of the sizing** (11,167 tokens out of 325,444) snap to `allin`, whereas
no literal all-in appears in the source of this corpus — a silent
loss of information, found by measurement and not by reading the
code. `BB_BUCKETS` goes up to `200x` (list above) to cover
this real depth; the same measurement on `data/train.jsonl`
(the current corpus, two perspectives and correct tags — see `docs/0-the-data.md`),
gives:

```console requires=data/train.jsonl
$ python3 -c "import json; from pathlib import Path; from pokerlm.lang import get_default_tokenizer; tk=get_default_tokenizer(); texts=[json.loads(l)['text'] for i,l in enumerate(Path('data/train.jsonl').open()) if i<200000]; encs=tk.encode_batch(texts); sizing=[t for e in encs for t in e.tokens if t.startswith('b_') or t.startswith('r_') or t=='a']; allin=[t for t in sizing if t=='a']; print(f'{len(sizing)} sizing tokens'); print(f'  a (allin) in output: {len(allin)}  ({len(allin)/len(sizing):.2%})')"
336688 sizing tokens
  a (allin) in output: 0  (0.00%)
```

The general lesson, not only for this corpus: a bucket table is not
chosen in the abstract, it must be sized on the real stack depth
of the data it serves — on pain of silently making disappear exactly the information this language exists to preserve.
`tests/test_lang.py::TestAllinFallbackRateRegression` locks this point down:
over 100,000 lines of the current corpus, fewer than 0.1% of the sizing tokens
may be `a`.

## 5. `[UNK]` has only one meaning

Without a dedicated token, `[UNK]` would carry two incompatible meanings: the
out-of-vocabulary case (a defect of the tokenizer) and the unknown hand result
(`[SHOWDOWN] [UNK]`, present on 100% of the lines of a corpus of decision
points — see the synthetic fixture
`tests/fixtures/synthetic_6max_decisions.jsonl`: situations without replaying
the hand through to the result, as a solver or a situation bench
produces — a **legitimate** case, not a defect). With the two meanings conflated,
aiming for "zero `[UNK]`" would be a goal that is both impossible to
reach and incapable of detecting the real defect.

`pokerlm/lang/tokenizer.py` rewrites this legitimate case into a dedicated token,
`[RESULT_UNKNOWN]`, before the WordLevel model even sees the text:

```console
$ python -m pokerlm tokens "[NLH] [CASH] [100BB] [HERO] BTN Ah Ad [PREFLOP] r 2.5 x f [SHOWDOWN] [UNK]"
Vocabulary: 152 tokens

 #  token             id
------------------------
 0  [NLH]             5
 1  [CASH]            7
 2  [100BB]           16
 3  [HERO]            19
 4  BTN               37
 5  Ah                101
 6  Ad                100
 7  [PREFLOP]         26
 8  r_2.5x            137
 9  f                 31
10  [SHOWDOWN]        30
11  [RESULT_UNKNOWN]  25

[UNK]: 0 occurrences
```

Zero `[UNK]` — as expected, this missing result is not a defect. To
prove that the mechanism really distinguishes the two meanings (and does not merely
always say "zero"), we inject into the same string a made-up sizing
token that matches no bucket of the table:

```console
$ python -m pokerlm tokens "[NLH] [CASH] [100BB] [HERO] BTN Ah Ad [PREFLOP] r 2.5 x f [SHOWDOWN] [UNK] xyz_bucket_nonexistent"
Vocabulary: 152 tokens

 #  token             id
------------------------
 0  [NLH]             5
 1  [CASH]            7
 2  [100BB]           16
 3  [HERO]            19
 4  BTN               37
 5  Ah                101
 6  Ad                100
 7  [PREFLOP]         26
 8  r_2.5x            137
 9  f                 31
10  [SHOWDOWN]        30
11  [RESULT_UNKNOWN]  25
12  [UNK]             3  <-- [UNK]

[UNK]: 1 occurrence(s) — position(s) [12]
```

`[RESULT_UNKNOWN]` (row 11, legitimately absent result) and `[UNK]` (row
12, real out-of-vocabulary) coexist in the same output, counted
separately — exactly 1 real defect detected, no more, no less. This is what
`tests/test_lang.py` checks on the real corpora: zero `[UNK]` over 100,000
lines of `data/train.jsonl` (the current corpus, when it is built), over
the 1,000 lines of the synthetic fixture
`tests/fixtures/synthetic_6max_decisions.jsonl` (generated by
`tests/fixtures/make_synthetic_fixtures.py`, no external data), and the 52
expected answers of `pokerlm/bench/bench_easy.py`.

## 6. What to remember

- The vocabulary is closed and fits in ~152 tokens — each token is a
  complete poker concept, never a fragment.
- A tiny embedding table (152 rows, not 100,000) makes
  training accessible on a consumer GPU.
- A sizing is an atomic token chosen among buckets, not a number
  composed digit by digit — the bucketing lives in the tokenizer, not in
  the parser, so that it stays modifiable without re-parsing the corpus.
- A bucket table must cover the real stack depth of the
  data: capped too low, it silently turns normal bets
  into false all-ins (3.43% measured on this
  200 BB corpus with a table that was too short) — a regression locked down by a test.
- `[UNK]` (out-of-vocabulary, a defect) and `[RESULT_UNKNOWN]` (legitimately
  absent result) are two distinct tokens — a necessary condition
  for a "zero `[UNK]`" to mean something.
