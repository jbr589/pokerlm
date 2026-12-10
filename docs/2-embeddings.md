# Chapter 2 — Embeddings

> **Note.** This chapter reports two sets of measurements. The first comes from
> a model that is **not properly trained**: random weights (the `--seed` option,
> reproducible), then 200 steps on 4,096 hands — less than 0.1% of the corpus.
> The second comes from `checkpoints/pokerlm-reference.pt`, the final model (60M
> tokens seen, chapter 5). The contrast between the two is the heart of this chapter:
> at 200 steps, rank is **not** learned (§4); at 60M tokens, it is learned
> spectacularly (§4bis) — and at least one of the three findings made at 200 steps
> is **overturned**, not merely refined. Both are deliberately kept side by side:
> seeing what we believe at 200 steps, and what the
> final model actually gives, teaches more than the final model alone.

Chapter 1 stopped at an integer identifier: `Ad` → `100`. An integer
cannot be differentiated, cannot usefully be added up, and above all says nothing about the
proximity between two cards — `100` is not "closer" to `101` than to
`37`. The model needs something else: a **vector**.

## 1. A token becomes a vector

The very first layer of the model is a simple lookup table:

```python
self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
```

152 rows (one per token), 192 columns. The token `Ad`, with identifier 100,
is row 100 of this table: 192 floating-point numbers. Nothing more. Those
192 numbers are **parameters** — they start out random and are
modified by training just like the rest of the network.

Two tables actually coexist:

| Table | Size | Parameters | Role |
|---|---|---|---|
| `token_embedding` | 152 × 192 | 29,184 | *what* — which token |
| `position_embedding` | 256 × 192 | 49,152 | *where* — at which place in the hand |

The vector that enters the first block is the **sum** of the two:

```python
pos = torch.arange(T, dtype=torch.long, device=tokens.device)
x = self.drop(self.token_embedding(tokens) + self.position_embedding(pos))
```

This is the only thing that distinguishes the `x` at position 15 from the `x` at position
20: their token vector is identical (same table row), their position vector
is not. Without this addition, a transformer would be
completely blind to order — a bag of tokens.

A detail that is not one: the embedding table is used **twice**. At the
input to read the tokens, and at the output to score them:

```python
self.lm_head.weight = self.token_embedding.weight
```

This is *weight tying*. The same tensor on both sides of the network: 29,184
parameters saved, but above all a single geometry to learn. A token
"close" to another at the input is also a token that will tend to be
predicted in the same contexts. Section 5 will show that this elegance has
a perfectly observable side effect.

## 2. At the start, the vector contains nothing

`pokerlm inspect` can display the nearest neighbours of a token in the
embedding space, in the sense of **cosine similarity** — the angle between the
two vectors, between −1 (opposite) and +1 (collinear). On a model that has just
been drawn at random:

```console
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors Ad --seed 0
Model: RANDOM weights, model NOT trained (seed 0)
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'Ad' in the embedding space (cosine, top 8)
   1. +0.1781  r_0.75p
   2. +0.1770  [UNK]
   3. +0.1648  6c
   4. +0.1556  [WIN]
   5. +0.1490  3h
   6. +0.1480  [VILLAIN]
   7. +0.1478  As
   8. +0.1412  5s
```

The eight nearest neighbours of the Ace of diamonds are: a bet size,
the error token, a six, a hand result, a three… No structure.
`As` is indeed in the list, but in 7th place, behind `[UNK]` — that is
chance, not meaning.

The eight neighbours of one token are anecdotal. The command can also
measure the space **globally**, over the 1,326 possible pairs of cards:

```console
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --stats --seed 0
Model: RANDOM weights, model NOT trained (seed 0)
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Structure of the embedding space — mean cosine similarity
  cards of the same rank (Ad/As): +0.0074   (78 pairs)
  cards of the same suit (Ad/Kd): -0.0041   (312 pairs)
  any two cards                 : -0.0037   (1326 pairs)
  card / non-card token         : +0.0004   (5200 pairs)
```

The four averages are **indistinguishable**, all within a few thousandths of
zero. This is the expected result, and it is worth understanding: in
192 dimensions, two randomly drawn vectors are almost always nearly
orthogonal (cosine ≈ 0). The starting space is a shapeless cloud, where
each token is an isolated point, equally far from all the others. **All the
geometry the model will exploit is learned geometry.**

## 3. 200 training steps, just to see

The real training is the subject of chapter 5. For this chapter, 200 steps
are enough — a few seconds on GPU — and produce a checkpoint that we will
inspect:

*(Built on the legacy split, see `data/acpc-overlap/`: the demo below, its checkpoint and the counts of this chapter read `data/legacy/train.jsonl`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=cuda,data/legacy/train.jsonl
$ python -m pokerlm.ablation --steps 200 --seed 0 --device cuda --variants full --save runs/demo --quiet --data data/legacy/train.jsonl
Corpus : 4096 hands, 91450 tokens (train.jsonl)
Setup  : 200 steps, batch 32, lr 0.001, seed 0, device cuda

 step     full
--------------
    1     5.00
   26     1.54
   51     1.28
   76     1.22
  101     1.20
  126     1.18
  151     1.16
  176     1.17
  200     1.15
```

The loss starts at 5.00 — which is exactly `ln(152) = 5.02`, the average
surprise of a model that would answer "at random, uniformly among my 152
tokens". It falls to 1.15. The model has learned something; we will see
what.

## 4. After 200 steps: the cards recognise each other

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors Ad --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'Ad' in the embedding space (cosine, top 8)
   1. +0.6249  3h
   2. +0.6191  6c
   3. +0.6138  Kd
   4. +0.6093  Jc
   5. +0.6079  As
   6. +0.6074  5s
   7. +0.5986  8d
   8. +0.5729  3s
```

The eight neighbours are **eight cards**. No more bet sizes, no
more tags. In 200 steps, the model has separated the cards from the rest of the vocabulary.
The global measurement confirms this and quantifies it:

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --stats --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Structure of the embedding space — mean cosine similarity
  cards of the same rank (Ad/As): +0.5206   (78 pairs)
  cards of the same suit (Ad/Kd): +0.5142   (312 pairs)
  any two cards                 : +0.5135   (1326 pairs)
  card / non-card token         : -0.0323   (5200 pairs)
```

An honest reading of these four numbers, in order of importance:

1. **The cards form a block.** Any two cards are at +0.51 of
   similarity, a card and a non-card at −0.03. The gap is massive: the
   model has learned the "card" category. Why? Because after
   `[FLOP]`, what comes is a card — never an `f`, never a `[TURN]`.
   Cards appear in the same contexts, so they migrate to the
   same place. That is **all** that "learning an embedding" means:
   interchangeable tokens become neighbours.
2. **Rank, however, is not learned.** Same rank: +0.5206. Any pair
   of cards: +0.5135. A difference of seven thousandths, to be compared with the 54 hundredths
   that separate the cards from the rest. In other words: at 200 steps, `Ad` is
   **not** closer to `As` than to `3h` — and the neighbour list above
   already showed it, with `3h` arriving first and `As` fifth.
3. **Neither is suit** (+0.5142 against +0.5135: three ten-thousandths).

This is a result, not a failure. The question "does the model learn that the Ace
is worth more than the 3?" is **the** question of the project, and chapter 7 will
answer it on the properly trained model. What can be said here: nothing
in the "predict the next token" objective forces a model to distinguish
`Ad` from `3h` as long as it does not use the difference to predict. If hand strength
emerges, it will be because it **helps** the prediction, not because it was
asked for.

## 4bis. After 60 million tokens: rank, not just the card

The final model (`checkpoints/pokerlm-reference.pt`, chapter 5) has seen 656 times
more tokens than the 200-step checkpoint. Same commands, same card
`Ad`:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors Ad --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'Ad' in the embedding space (cosine, top 8)
   1. +0.9601  As
   2. +0.9552  Ah
   3. +0.9526  Ac
   4. +0.5178  Kd
   5. +0.5144  Kc
   6. +0.4996  Ks
   7. +0.4986  Kh
   8. +0.4498  r_0.5p
```

**Reversal.** At 200 steps, the other three Aces were not even in the
top 8 neighbours of `Ad`; here, they occupy **exactly** the first three
places, at +0.95-0.96 — a massive gap over everything else. Rank
is no longer a signal drowned in noise (+0.007 gap in §4): it is,
and by far, the strongest relation in the whole embedding space.

Positions 4 to 7 add a second level of reading: they are **the
four Kings**, at +0.50-0.52 — clearly below the Aces (+0.95) but just as
clearly above position 8 (+0.45, a sizing token). A
hypothesis immediately suggests itself: the King, the rank immediately below
the Ace, would form a second circle of proximity — the beginnings of an order between
ranks, not only an equality of rank. Before believing it, the lesson of §5
(below) imposes a reflex: widen the list and check that it is not,
once again, an artefact of rare tokens.

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors Ad --topk 20 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'Ad' in the embedding space (cosine, top 20)
   1. +0.9601  As
   2. +0.9552  Ah
   3. +0.9526  Ac
   4. +0.5178  Kd
   5. +0.5144  Kc
   6. +0.4996  Ks
   7. +0.4986  Kh
   8. +0.4498  r_0.5p
   9. +0.4489  [9MAX]
  10. +0.4475  r_1.5p
  11. +0.4464  r_2x
  12. +0.4464  LJ
  13. +0.4457  b_0.5p
  14. +0.4457  r_1p
  15. +0.4454  b_2p
  16. +0.4454  HJ
  17. +0.4453  b_0.67p
  18. +0.4448  b_1.5p
  19. +0.4445  r_0.67p
  20. +0.4443  MP2
```

Reassuring rather than worrying: from rank 9 on, we fall precisely
on the cluster of §5 — `[9MAX]`, `LJ`, `HJ`, `MP2` (table positions and
sizes that exist only in 6-max/MTT, never in heads-up, and so never
seen by this corpus, see chapter 0 §3) — all packed at +0.44-0.45, a clean
and stable noise floor. The four Kings (+0.50-0.52) are **above** this
floor, with a margin of six to eight hundredths that never overlaps
across the eight draws. The King-Ace proximity is therefore not the same artefact as
`r_2.5x` — it is a real signal, weaker than exact rank but distinct
from noise. What this chapter cannot settle, for lack of having tested
other pairs of adjacent ranks (King/Queen, Queen/Jack, …): whether it is
truly an **order** between ranks that emerges, or a proximity
specific to the Ace/King pair (the most played of the unpaired hands, a
special status in heads-up) — a question for a later pass, not
for this chapter.

The global measurement confirms and qualifies:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --stats --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Structure of the embedding space — mean cosine similarity
  cards of the same rank (Ad/As): +0.9332   (78 pairs)
  cards of the same suit (Ad/Kd): +0.3605   (312 pairs)
  any two cards                 : +0.3927   (1326 pairs)
  card / non-card token         : +0.3988   (5200 pairs)
```

Two readings, in order of importance — and the second is the real
reversal of this chapter, not the first:

1. **Rank explodes**: +0.9332, against +0.5206 at 200 steps and +0.0074 at
   initialisation. This is the measurement that answers, unambiguously, the
   question posed in §4: yes, `Ad` ends up much closer to `As`
   than to any other card.
2. **The "card" category itself has been diluted.** At 200 steps, the card-card
   gap (+0.51) against card/non-card (−0.03) was the dominant
   signal — the lesson of §4 was "the cards form a block".
   On the final model, these two numbers have become +0.3927 and +0.3988:
   **almost indistinguishable**, and even any card against a
   non-card (+0.3988) slightly exceeds any two cards (+0.3927).
   The coarse boundary "is it a card?" is no longer the dominant axis
   of the space once the model has learned a finer structure — the
   **exact rank** has taken its place. What §2 measured as the first
   thing learned (membership of a broad category) is not what the
   final model considers most important: suit (+0.3605) is even
   **slightly behind** "any two cards", a sign
   that it hardly structures the space at all, unlike rank.

In other words: §4 was right to say that rank was not yet
learned at 200 steps, but the implicit prediction one could have drawn from it — that
the "card" category would remain the dominant axis — does not hold at
scale. Once the model has the material (60M tokens) to learn
a fine structure that is useful for prediction, it prefers it to the
coarse structure that was enough for a young model.

## 5. The trap: the cluster of never-seen tokens

A neighbour list can lie. Let us look at `r_2.5x` — a raise to 2.5 BB,
a perfectly legitimate token of the vocabulary:

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors r_2.5x --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'r_2.5x' in the embedding space (cosine, top 8)
   1. +0.9207  paired
   2. +0.9165  [UNK]
   3. +0.9137  [6MAX]
   4. +0.9130  suited
   5. +0.9130  b_2p
   6. +0.9119  offsuit
   7. +0.9119  [PAD]
   8. +0.9116  r_4x
```

Similarities of +0.92, much higher than anything seen so far — a very tight
cluster, mixing a raise, a hand descriptor, a 6-max table
tag and the error token. No semantic interpretation holds
up. Let us instead count the occurrences in the 4,096 training hands:

```console requires=data/legacy/train.jsonl
$ python -c "import json,itertools,collections; from pokerlm.lang.tokenizer import preprocess; c=collections.Counter(tok for l in itertools.islice(open('data/legacy/train.jsonl'),4096) for tok in preprocess(json.loads(l)['text']).split()); print([(t,c[t]) for t in ['Ad','c','f','r_3x','r_2.5x','paired','[6MAX]']])"
[('Ad', 367), ('c', 6240), ('f', 3274), ('r_3x', 2860), ('r_2.5x', 0), ('paired', 0), ('[6MAX]', 0)]
```

That is the explanation: `r_2.5x`, `paired` and `[6MAX]` appear **zero
times**. Their embedding row never received any gradient through the input of the
network. But — weight tying, section 1 — that same row serves as an
output weight, and **there** it receives a gradient at every step: "never predict this
token". All the absent tokens undergo exactly the same
push, so they converge to the same place. This is not a
semantic cluster, it is a **shared dead end**.

The general lesson goes beyond poker: in an embedding space, a strong
similarity between rare tokens more often signals a lack of data
than a kinship of meaning. Checking the frequency before interpreting the
geometry is not caution, it is method.

**On the final model, this dead end has disappeared — not because it was
repaired, but because its cause has disappeared.** The full corpus (5.76M
hands) contains `r_2.5x` in abundance; only the tiny sample of the
demo (4,096 hands) never saw it:

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/train.jsonl
$ python -c "
import json,itertools,collections
from pokerlm.lang.tokenizer import preprocess
c=collections.Counter(tok for l in itertools.islice(open('data/legacy/train.jsonl'),500000) for tok in preprocess(json.loads(l)['text']).split())
print('subset 500000:', [(t,c[t]) for t in ['Ad','c','f','r_3x','r_2.5x','paired','[6MAX]']])
"
subset 500000: [('Ad', 43711), ('c', 702610), ('f', 384526), ('r_3x', 268442), ('r_2.5x', 19892), ('paired', 0), ('[6MAX]', 0)]
```

`r_2.5x` appears 19,892 times in a mere sample of 500,000 hands
(1.3% of the full corpus) — it has received as much gradient through the input as an ordinary
sizing token. `paired` and `[6MAX]` stay at zero, for their part: they
are multi-table tokens (see chapter 0 §3), absent by construction
from an exclusively heads-up corpus. The neighbourhood of `r_2.5x` on the final
model is transformed as a result:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors r_2.5x --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'r_2.5x' in the embedding space (cosine, top 8)
   1. +0.4626  r_3.5x
   2. +0.4349  r_3x
   3. +0.4309  2h
   4. +0.4240  2c
   5. +0.4227  [SPLIT]
   6. +0.4225  2s
   7. +0.4163  2d
   8. +0.4135  4d
```

Its two nearest neighbours are now `r_3.5x` and `r_3x` — two
other preflop raise sizes, exactly the expected semantic kinship. The rest of the ranking (cards of rank 2, `[SPLIT]`) has
no explanation as clear, and this chapter will not invent one: at
+0.41-0.43, these cosines are in the same range as "any two
cards" in §4bis (+0.3927), not far enough above the ambient noise to
deserve a story. The lesson of the dead end remains valid: **it was an
artefact of the demonstration sample, not of the model** — and it
continues to apply to any measurement made on a subset that is too
small of the vocabulary actually encountered.

## 6. And the positions?

The position table is inspected in the same way, with the `pos:N` syntax:

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors pos:12 --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'pos:12' in the embedding space (cosine, top 8)
   1. +0.2210  pos:11
   2. +0.1936  pos:218
   3. +0.1724  pos:156
   4. +0.1556  pos:164
   5. +0.1548  pos:59
   6. +0.1520  pos:35
   7. +0.1476  pos:25
   8. +0.1473  pos:77
```

A mixed result, and it must be stated as such: position 11 is indeed the
nearest neighbour of position 12 (+0.22), which is the beginning of what we
hope for — neighbouring positions with neighbouring vectors. But the lead over
noise is slim (+0.22 against +0.19 for position 218, which makes no sense),
and the rest of the ranking is pure chance. Two reasons, both
put forward as temporary at 200 steps: 200 steps is very few; and above all
hands are 20 to 40 tokens long, so **positions beyond 40 are
never visited** and stay at their initialisation value.

**On the final model, the result stays mixed — so it is not merely a
question of training scale.** Same command, same position:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x f" --no-map --neighbors pos:12 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 11 tokens ([UNK]: 0)

Neighbours of 'pos:12' in the embedding space (cosine, top 8)
   1. +0.1930  pos:14
   2. +0.1789  pos:31
   3. +0.1755  pos:35
   4. +0.1567  pos:30
   5. +0.1557  pos:4
   6. +0.1492  pos:77
   7. +0.1486  pos:59
   8. +0.1423  pos:10
```

`pos:11`, one of the two immediate neighbours, **no longer even appears in the top
8**. A direct check, comparing `pos:12` with a few
chosen positions rather than relying on the automatic ranking alone:

```console requires=checkpoints/pokerlm-reference.pt
$ python -c "
import torch
from pokerlm.model import load_model
model = load_model('checkpoints/pokerlm-reference.pt')
model.eval()
pos_emb = model.position_embedding.weight
def cos(i, j):
    a, b = pos_emb[i], pos_emb[j]
    return torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
for j in [10, 11, 13, 14, 20, 30, 40, 60, 100, 200]:
    print(f'pos:12 vs pos:{j:<4} {cos(12, j):+.4f}')
"
pos:12 vs pos:10   +0.1423
pos:12 vs pos:11   -0.0651
pos:12 vs pos:13   -0.0351
pos:12 vs pos:14   +0.1930
pos:12 vs pos:20   +0.0667
pos:12 vs pos:30   +0.1567
pos:12 vs pos:40   +0.0718
pos:12 vs pos:60   +0.0424
pos:12 vs pos:100  -0.1337
pos:12 vs pos:200  -0.1119
```

Unmistakable: the two **immediate** neighbours, `pos:11` and `pos:13`, have a
**negative** cosine with `pos:12` (−0.065 and −0.035), whereas `pos:14` (two
positions further) is at +0.193 and `pos:30` (eighteen positions further)
at +0.157. There is no smooth decay with distance — the ranking
is not monotonic, not even locally. The second excuse of §6 ("positions
beyond 40 are never visited") does not apply here, however:
`pos:12` is an early position, visited by practically every hand
in the corpus.

This chapter stops where it should stop: the question remains open,
but the most defensible hypothesis has changed. It is probably not a
lack of training — it is that **position information does not
need to live in the geometry of the embedding table**. The model
has a second mechanism to exploit it: attention (chapter 3),
whose weights depend on content AND position at once, and which can
perfectly well encode "look at the token from 3 positions ago" without the
two position vectors in question being particularly close in the
cosine sense. A low position similarity therefore does not prove that
position is ignored — only that it is not coded **in this
particular vector** in the way rank identity is in the token
embedding. Settling it would require inspecting how attention actually uses
position, not only the table that carries it — outside the
scope of this chapter.

## 7. What to remember

- An embedding is a **table**: one row of 192 numbers per token,
  learned like any other parameter.
- A transformer adds the **token** embedding and the **position**
  embedding — without the second, it would be blind to order.
- At initialisation, the space is isotropic: all pairs are at
  cosine ≈ 0, measured here over 1,326 pairs of cards. Any later structure
  is learned.
- What is learned first is **contextual interchangeability**: in
  200 steps, the 52 cards form a block (+0.51 among themselves, −0.03 against the
  rest) because they appear in the same places. **Rank** and
  **suit**, for their part, are not yet distinguished (+0.007 gap).
- **Reversal at 60M tokens (§4bis)**: rank explodes to +0.9332 (the
  other three Aces become the first three neighbours of `Ad`, and the
  four Kings form a clear second circle at +0.50-0.52) — but the
  coarse "card" category that dominated at 200 steps (+0.51 against −0.03) has
  been diluted (+0.3927 against +0.3988, almost indistinguishable). The final model
  prefers a fine, useful structure to the coarse structure that was enough
  for the young model. Suit, for its part, has never emerged from the noise.
- An abnormally high similarity between **rare** tokens is an artefact of
  weight tying, not of meaning: check the frequency before interpreting — the
  lesson still holds at full scale (§5): `r_2.5x`, absent from the
  demonstration subset but common in the full corpus, loses
  its dead end as soon as it is actually seen, and finds sensible sizing
  neighbours again (`r_3.5x`, `r_3x`).
- Positions, on the other hand, remain an open question even at full
  scale (§6): `pos:12` has a **negative** cosine with its immediate
  neighbours `pos:11`/`pos:13`. This is probably not a training
  deficit but a choice of where to put things — position information can
  live in attention (weights that depend on position as much as on
  content) rather than in the raw geometry of the embedding table.
- Chapter 3 tackles the next question: these vectors are isolated from one
  another — how does the model make the vector of `As`
  take into account what is around it? And now that we know that rank
  is strongly structured in the embedding, a more precise question arises
  too: is this structure also visible in attention?
