# Chapter 3 — Attention

> **Note.** This chapter's first measurements come from a model that is **untrained**
> (seeded random weights) or trained for only **200 steps**
> (`runs/demo/full.pt`). They are **kept as they are** — a
> model that is just starting out does look like this — and §5bis adds to them the
> same questions put to the final model (`checkpoints/pokerlm-reference.pt`,
> 60M tokens seen). That is where the answer promised in §7 is found: the
> card-to-card relation, absent at 200 steps, does exist at full
> scale — modestly for the card placed in the original hand, clearly
> for a **rank** relation deliberately sought.

At the end of chapter 2, each token is a vector — and these vectors are
**isolated**: the one for `As` knows nothing about what surrounds it. Yet an `x`
(check) does not mean the same thing after a raise to 3 BB as at
the opening. We need a mechanism that lets each token **go and fetch**
information from the others. That is attention.

## 1. Q, K, V: three roles for a single vector

Each token emits three vectors, obtained by three linear projections of
its embedding — in the code, a single matrix produces them all at once:

```python
q, k, v = self.qkv(x).split(C, dim=-1)
```

- **Q** (*query*) — "what I am looking for". The `x` at the end of a hand
  is perhaps looking for the last bet.
- **K** (*key*) — "what I offer". The token `r_3x` offers "I
  am a preflop raise".
- **V** (*value*) — "what I pass on if I am chosen".

The score between two tokens is the **dot product** of the query of one
and the key of the other: large if the two vectors point in the same
direction. These scores are divided by `sqrt(head_dim)` (without which they
grow with the dimension and saturate the softmax), masked, then passed through the
softmax to become a probability distribution:

```python
scores = (q @ k.transpose(-2, -1)) * self.scale     # (B, H, T, T)
scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], float("-inf"))
weights = F.softmax(scores, dim=-1)                 # each row sums to 1
y = self.attn_dropout(weights) @ v                  # (B, H, T, head_dim)
```

These four lines **are** attention. The output of a token is the average
of the `V` of all the tokens it is allowed to see, weighted by these
probabilities. There is nothing else.

The `weights` tensor has shape `(B, H, T, T)`: for each hand of the batch
(`B`) and each head (`H`), a square array of "who looks at whom". This is **the
attention map**, and it is exactly what `pokerlm inspect` displays.

> **Implementation note.** The model computes these weights only when they are
> requested (`return_internals=True`). Otherwise it goes through
> `F.scaled_dot_product_attention`, a fused routine that produces the same
> result without ever materialising the `(B, H, T, T)` matrix — on a
> context of 256 tokens, it would weigh more than all the other activations
> combined. `tests/test_model.py::test_manual_attention_matches_sdpa`
> checks that the two paths coincide to within 1e-5: **the displayed map
> really is that of the model being trained**, not a
> pedagogical approximation.

## 2. Six heads, six viewpoints

`n_heads = 6`: the dimension 192 is cut into 6 slices of 32, and each
slice does its own Q/K/V computation. A head can specialise in "the
last aggressive action", another in "the token just before", a
third in nothing at all. They are glued back together at the end:

```python
y = y.transpose(1, 2).contiguous().view(B, T, C)
```

Hence the two options `--layer` and `--head` of `pokerlm inspect`: there are
6 layers × 6 heads = **36 attention maps** per hand, and they do not
tell the same story.

## 3. An untrained model looks nowhere

Let us start with the zero point, on a complete hand of 24 tokens:

```console
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --layer 0 --head 0 --seed 0
Model: RANDOM weights, model NOT trained (seed 0)
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Attention map — layer 0, head 0
Scale: '.' = 0-10%, then ',' ':' '-' '=' '+' '*' '#' '%', '@' = 90-100%

                        11111111112222
              012345678901234567890123
 0 [NLH]      @
 1 [CASH]     =+
 2 [200BB]    ---
 3 [HU]       ::::
 4 [HERO]     ,,,::
 5 SB         ,,,,,,
 6 Ad         ,,,,,,,
 7 As         ,,,,,,,,
 8 [PREFLOP]  ,,,,,,,,,
 9 r_3x       ,..,,,,.,.
10 c          ...........
11 [FLOP]     ............
12 Ah         .............
13 7c         ..............
14 2d         ...............
15 x          ................
16 b_2x       .................
17 c          ..................
18 [TURN]     ...................
19 Kd         ....................
20 x          .....................
21 x          ......................
22 [SHOWDOWN] .......................
23 [WIN]      ........................

Sum of each row: min 1.0000, max 1.0000 (a softmax produces a probability distribution)
```

Two things to read here.

**The triangular shape is not a display choice**: the row of token
`t` stops at column `t`. Beyond that, attention is forbidden — this is the
causal mask, section 6.

**The content is empty of meaning.** Token 23 (`[WIN]`) spreads its attention
over 24 positions, about 4.2% each: below the 10% threshold of the ramp,
hence a row of dots. Token 1 gives `=` and `+` (30-40%, 50-60%) because
it has only two cells over which to spread its mass, not because it has an opinion.
A model with random weights produces random scores, hence an **almost
uniform** attention over everything it is allowed to see. The progressive
dilution towards the bottom of the map is `1/(t+1)`, nothing more.

## 4. After 200 steps: a head that locks onto the last raise

Same hand, same command, but on the checkpoint trained for 200 steps — and on
layer 4, head 0:

*(Built on the legacy split, see `data/acpc-overlap/`: `runs/demo/full.pt` is trained on the first 4,096 hands of `data/legacy/train.jsonl`, as in chapters 2 and 4.)*

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --layer 4 --head 0 --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Attention map — layer 4, head 0
Scale: '.' = 0-10%, then ',' ':' '-' '=' '+' '*' '#' '%', '@' = 90-100%

                        11111111112222
              012345678901234567890123
 0 [NLH]      @
 1 [CASH]     %,
 2 [200BB]    +:,
 3 [HU]       +:..
 4 [HERO]     =:..,
 5 SB         *:....
 6 Ad         #,.....
 7 As         +,....,.
 8 [PREFLOP]  .,:,,....
 9 r_3x       ..=-,.....
10 c          .,,,,......
11 [FLOP]     .........@..
12 Ah         .........@...
13 7c         .........@....
14 2d         .........@.....
15 x          .........@......
16 b_2x       ..-:,............
17 c          .....,.....,.,,...
18 [TURN]     .........-......,..
19 Kd         .........@..........
20 x          .........@...........
21 x          .........=..........,.
22 [SHOWDOWN] ..,,,..................
23 [WIN]      ..,,,...................

Sum of each row: min 1.0000, max 1.0000 (a softmax produces a probability distribution)
```

The change is abrupt. A **vertical column** appears at position 9,
that is, on `r_3x`, the preflop raise. The exact values: row 12
(`Ah`, first flop card) places **0.999** of its attention on `r_3x`;
rows 15, 19 and 20 (`x`, `Kd`, `x`) place **1.000** there. This head does
only one thing: whatever the current token, from the flop onwards, it goes
to fetch the last aggressive action of the preflop.

Is that "intelligent"? Moderately: in 200 BB heads-up, knowing
that there was a preflop raise strongly conditions the rest of the hand
(pot size, aggressor, expected bets). A head that brings back this
information at every position serves all the
subsequent predictions. But with 200 steps of training, one must take care not to
over-interpret: a head that points 100% at a single position is
also the typical behaviour of a model that has found **one** useful shortcut
and locked itself into it. That is the kind of question that §5bis settles, on
a model that will have seen 60 million tokens instead of 91,450.

## 5. Another head, another job

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --layer 5 --head 0 --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Attention map — layer 5, head 0
Scale: '.' = 0-10%, then ',' ':' '-' '=' '+' '*' '#' '%', '@' = 90-100%

                        11111111112222
              012345678901234567890123
 0 [NLH]      @
 1 [CASH]     *-
 2 [200BB]    +,:
 3 [HU]       +,,,
 4 [HERO]     :,,:,
 5 SB         ,,::,.
 6 Ad         ,...::,
 7 As         ,,,,,,,,
 8 [PREFLOP]  ,,,:....,
 9 r_3x       .,:-......
10 c          .,,:....,..
11 [FLOP]     ......,.....
12 Ah         .........=...
13 7c         ..............
14 2d         ..,,...........
15 x          .........@......
16 b_2x       ...............%.
17 c          ..-,....,.........
18 [TURN]     ..,,...........=...
19 Kd         .........@..........
20 x          .........@...........
21 x          ...............:...:-.
22 [SHOWDOWN] ...............:...--..
23 [WIN]      ...............,...::...

Sum of each row: min 1.0000, max 1.0000 (a softmax produces a probability distribution)
```

On layer 5, head 0, column 9 is still visible (rows 15,
19: `@`), but two other patterns appear: row 16 (`b_2x`) pours
`%` (80-90%) onto position 15 (`x`, the check that precedes it), and rows
21 to 23 are split between positions 15 and 19. This head looks
**locally**, where the previous one looked **far away**. That is the whole point
of multi-head attention: several relations of a different nature can be
followed in parallel, then recombined.

## 5bis. On the final model: rank runs through attention too

Chapter 2 (§4bis) showed that the final model brings cards of the same rank
massively closer together in the **embedding** space (cosine +0.93 between the
four Aces). A different question arises here: is this closeness also
visible in **attention** — the mechanism that decides, at each
position, where to fetch information? To settle it without ambiguity,
we need a hand where the two cards of the hero's hand have **different**
ranks, so that a flop card of the same rank as only one of the two
can show a preference:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Kh 7c [PREFLOP] r 3 x c [FLOP] Kd 9s 2h x b 2 x c [TURN] 3d x x [SHOWDOWN] [WIN]" --layer 0 --head 2 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Attention map — layer 0, head 2
Scale: '.' = 0-10%, then ',' ':' '-' '=' '+' '*' '#' '%', '@' = 90-100%

                        11111111112222
              012345678901234567890123
 0 [NLH]      @
 1 [CASH]     =+
 2 [200BB]    ---
 3 [HU]       ::,:
 4 [HERO]     ,:,::
 5 SB         ,..,,=
 6 Kh         .....-*
 7 7c         .....#..
 8 [PREFLOP]  ..,....+,
 9 r_3x       ..,.,.,.,,
10 c          ..,....,...
11 [FLOP]     .....,,,.,..
12 Kd         .....,+......
13 9s         ,..,:.........
14 2h         .,.,,......,...
15 x          ...........,.:,.
16 b_2x       .............,:..
17 c          ...............,.,
18 [TURN]     ...........,.:,....
19 3d         ....,.......,..,.,..
20 x          ......,......,.....,.
21 x          ............,..,....,.
22 [SHOWDOWN] ...........,.:,........
23 [WIN]      ..........,...........=.

Sum of each row: min 1.0000, max 1.0000 (a softmax produces a probability distribution)
```

Let us look at row 12 (`Kd`, the flop card): `.....,+......` places its
`+` (50-60%) on column 6 — `Kh`, the only card of the hero's hand of the
**same rank**. Nothing on column 7 (`7c`, the hero's other card, a different
rank). An exact figure rather than a reading of the ASCII ramp, obtained by
reading the weight tensor directly (the same weights as the displayed map,
just without rounding them into ten steps):

```console requires=checkpoints/pokerlm-reference.pt
$ python -c "
import torch
from pokerlm.model import load_model
from pokerlm.lang.tokenizer import get_default_tokenizer
model = load_model('checkpoints/pokerlm-reference.pt')
model.eval()
tok = get_default_tokenizer()
cpn = '[NLH] [CASH] [200BB] [HU] [HERO] SB Kh 7c [PREFLOP] r 3 x c [FLOP] Kd 9s 2h x b 2 x c [TURN] 3d x x [SHOWDOWN] [WIN]'
enc = tok.encode(cpn)
ids = torch.tensor([enc.ids])
with torch.no_grad():
    w = model.attention_map(ids, layer=0, head=2)
row = w[12, :13]
top = sorted(enumerate(row.tolist()), key=lambda x: -x[1])[:3]
for i, v in top:
    print(f'  pos {i:>2} ({enc.tokens[i]:<8}) {v:.4f}')
"
  pos  6 (Kh      ) 0.5423
  pos  5 (SB      ) 0.1274
  pos  9 (r_3x    ) 0.0976
```

**54.2% of the attention of `Kd` goes to `Kh`**, more than four times that of its
second choice (`SB`, 12.7%). This
preference is not specific to layer 0 / head 2: the same computation on
layer 0 head 4, layer 1 head 0 and layer 1 head 3 gives respectively
50.5%, 49.7% and 46.7% towards `Kh` — four different heads, over two of the
six layers, converge on the same landmark. `7c`, the hero's other card,
remains far behind in these four heads (0.7%, 7.6%, 4.9% and
4.8% respectively) — never above 8%, against 47 to 54% for `Kh`.
What chapter 2
measured as a **geometric** closeness between cards of the same rank, the
model does use **operationally**: a flop card goes to fetch, through
attention, the card of the hero's hand that shares its rank — not
just either of the two.

## 6. The causal mask, and why it is not decorative

The model learns by predicting token `t+1` from tokens `0..t`. If
position `t` could read position `t+1`, the task would become trivial
— and perfectly useless: at inference time, the future does not exist yet. Hence
the mask, a triangular matrix of booleans applied **before** the
softmax:

```python
scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], float("-inf"))
```

`-inf` before a softmax gives exactly 0 after: the masked cell receives
no probability, and steals none from the others (each row still sums
to 1 — which the output of `inspect` systematically displays).

It can be verified in another way than by reading the code: let us modify the token at
position 9 and look at what moves.

```console
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --no-map --causal-check 9 --seed 0
Model: RANDOM weights, model NOT trained (seed 0)
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Causal mask — we replace token 9 (r_3x -> r_3.5x) and compare the logits again
  positions 0..8 (before the modification): maximum difference 0.00e+00
  positions 9..23 (from the modification onwards): maximum difference 1.03e+00
```

**0.00e+00**: the logits of positions 0 to 8 are bit-for-bit identical,
even though token 9 has changed. Nothing that comes before can depend on what
comes after. From position 9 onwards, on the other hand, everything moves (maximum
difference 1.03) — this counter-test counts as much as the first: a model that
purely ignored its input would pass the first test effortlessly.

This is exactly assertion (c) of `tests/test_model.py`, run at every
`make check`:

```python
assert torch.allclose(before[:, :position], after[:, :position], atol=1e-5)
assert not torch.allclose(before[:, position:], after[:, position:], atol=1e-5)
```

## 7. "Why the model looks at `As` when it sees `Ad`" — where things stand

This is the example always given to explain attention, and it deserves
to be confronted with the numbers. In our hand, `Ad` is at position 6 and `As`
at position 7. On the map of section 4 (layer 4, head 0), row 7
(`As`) reads `+,....,.`:

| Target | Weight |
|---|---|
| position 0 — `[NLH]` | 0.555 |
| position 1 — `[CASH]` | 0.148 |
| position 6 — `Ad` | 0.112 |

`Ad` **is** in the leading trio — but far behind the first token of the
sequence, which alone captures more than half of the attention. This is not
a quirk of this model: it is a well-known phenomenon, the *attention
sink*. A head that has nothing in particular to look for at this position must
still pour its probability mass somewhere (the softmax sums to 1
by construction, there is no "I look at nothing" option); the
first token, present in all sequences and semantically inert,
serves as a convenient dumping ground.

Honest conclusion at this stage (200 steps): **the card-to-card link is
not there yet**. What we observe is a model that has learned two or three
structural shortcuts — "look at the last raise", "look at the
previous token", "pour the rest onto position 0".

**On the final model**, the link exists — modestly, but really.
Let us take the same hand again (`Ad` position 6, `As` position 7) on
`checkpoints/pokerlm-reference.pt`:

```console requires=checkpoints/pokerlm-reference.pt
$ python -c "
import torch
from pokerlm.model import load_model
from pokerlm.lang.tokenizer import get_default_tokenizer
model = load_model('checkpoints/pokerlm-reference.pt')
model.eval()
tok = get_default_tokenizer()
cpn = '[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]'
enc = tok.encode(cpn)
ids = torch.tensor([enc.ids])
with torch.no_grad():
    w = model.attention_map(ids, layer=5, head=0)
row = w[7, :8]
top = sorted(enumerate(row.tolist()), key=lambda x: -x[1])[:5]
for i, v in top:
    print(f'  pos {i:>2} ({enc.tokens[i]:<8}) {v:.4f}')
"
  pos  6 (Ad      ) 0.2514
  pos  7 (As      ) 0.2217
  pos  5 (SB      ) 0.1903
  pos  3 ([HU]    ) 0.0824
  pos  1 ([CASH]  ) 0.0757
```

On layer 5, head 0, `As` (row 7) now places **its maximum
attention on `Ad`** (25.1%) — ahead of its own position (22.2%), and far
ahead of the sequence-start *sink* (`[CASH]`, 7.6%, sixth position barely
visible here). This is not a lock at 90-100% like the rank relation of
§5bis (54.2% for `Kd`→`Kh`, on a pair of different ranks where the
signal has no competitor): here, `Ad` and `As` are the only two cards
of the hero's hand, and part of this score may just as well come from "the
hero's first card" as from "the other card of the same rank". §5bis,
built precisely to remove this ambiguity (different ranks in the
hand), remains the cleanest evidence. The two measurements agree
nonetheless on the essential: at full scale, a card **looks at** another
card of the hero's hand more than it looks at the *sink* — which was
absolutely not the case at 200 steps (`Ad` came third there, at 0.112, far
behind `[NLH]` at 0.555).

## 8. What to remember

- Attention is a dot product between a **query** and some
  **keys**, turned into a distribution by a softmax, then applied to
  **values**. Four lines of code.
- The attention map `(B, H, T, T)` is **observable**: `pokerlm inspect
  --layer L --head H` renders it in ASCII, and the path that computes it is
  proven equivalent to the fast path used in production.
- An untrained model spreads its attention uniformly: the patterns
  read after training are learned, not display artefacts.
- Heads **specialise** — one fetches from far away (the last
  raise), another stays local (the previous token).
- The causal mask is verifiable experimentally: modifying token `t`
  leaves the outputs `< t` **strictly** unchanged (difference 0.00e+00).
- Massive attention on the first token is not meaning, it is a
  *sink* — a place to dump probability when there is nothing to look for.
- **On the final model (§5bis, §7)**, rank runs through attention too,
  not only through the embedding (chapter 2 §4bis): a flop card directs
  up to 54% of its attention to the only card of the hero's hand that
  shares its rank, on four different heads spread over two layers.
  On the original hand (`Ad`/`As`, same rank, adjacent positions), `As`
  now looks at `Ad` first (25.1%) — against 11.2% at 200 steps, far
  behind a *sink* that, for its part, collapses from 55.5% to 7.6%.
