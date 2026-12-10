# Chapter 4 — The block: residuals, LayerNorm, MLP

> **Note.** The training runs in this chapter take **200 steps** on
> 4,096 hands — enough to compare four architectures with one another, not
> enough to produce a useful model. The loss values quoted here are therefore
> not those of the final model (chapter 5): what mattered was the gap
> between the curves, not their absolute level — and that still holds, so these
> measurements are kept as they are. §5 ended on an open question:
> is the MLP visible at full scale? The answer, in §5bis, is a complete
> reversal — not a nuance.

Chapters 2 and 3 covered the two parts that carry the meaning: embeddings
and attention. What remains is to explain the rest of the block — three
parts that compute nothing "semantic" and without which nothing learns,
all the same.

## 1. A block, in code

Here is `TransformerBlock.forward` in full — it is everything there is in one
stage of a transformer:

```python
attn_out, weights = self.attn(self.ln1(x), return_weights=return_weights)
x = x + attn_out if self.use_residual else attn_out

if self.mlp is not None:
    mlp_out = self.mlp(self.ln2(x))
    x = x + mlp_out if self.use_residual else mlp_out

return x, weights
```

Two sub-layers (attention, then MLP), each preceded by a **LayerNorm**
and followed by an **addition**. This is the so-called *pre-norm* layout: we normalise
before entering the sub-layer, never after leaving it. The model
stacks six identical blocks.

Three switches in `ModelConfig` make it possible to remove each of these
parts — `use_residual`, `use_layernorm`, `use_mlp`. They exist for this
chapter: rather than asserting that these parts are indispensable, we
remove them and watch.

## 2. The experiment: four architectures, one protocol

`pokerlm/ablation.py` trains the **same** model on the **same** hands in the
**same** order (identical seed for the weight initialisation and
for the batch sampling), removing one part each time. The only
variable is the architecture.

*(Built on the legacy split, see `data/acpc-overlap/`: this experiment and its checkpoints read `data/legacy/train.jsonl`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=cuda,data/legacy/train.jsonl
$ python -m pokerlm.ablation --steps 200 --seed 0 --device cuda --save runs/demo --data data/legacy/train.jsonl
Corpus : 4096 hands, 91450 tokens (train.jsonl)
Setup  : 200 steps, batch 32, lr 0.001, seed 0, device cuda

full              2737536 parameters  final loss 1.15
no residuals      2737536 parameters  final loss 3.77
no LayerNorm      2732544 parameters  final loss 1.21
no MLP             965760 parameters  final loss 1.16

 step     full  no residuals  no LayerNorm   no MLP
---------------------------------------------------
    1     5.00          5.13          5.02     5.03
   26     1.54          3.92          2.63     2.40
   51     1.28          3.80          1.50     1.44
   76     1.22          3.79          1.36     1.27
  101     1.20          3.79          1.31     1.22
  126     1.18          3.78          1.27     1.21
  151     1.16          3.77          1.23     1.18
  176     1.17          3.79          1.24     1.19
  200     1.15          3.77          1.21     1.16

Loss smoothed over 10 steps — lower = better
 5.24 |ooo
      |x++oo
      |
      | x + o
      |  x   o
      | #  +  ooooooooooooooooooooooooooooooooooooooooooooooooo
      |  #x
      |    x+
      |
      |   # x+
      |      xx
      |    #   x
      |     #   x+
      |      #   xx+
      |       #####xxxxxxxx++++++ +++++
 1.15 |             #######xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
      +--------------------------------------------------------
       step 1                                            step 200
legend: # full, o no residuals, + no LayerNorm, x no MLP
```

## 3. No residuals: the model learns almost nothing

The `o` curve is unambiguous: starting from 5.13, it stagnates at **3.77** while the
full model drops to **1.15**. And 3.77 is not just a "worse score": it
is roughly what a model gets when it has memorised the global
frequencies of the tokens and nothing else: the starting point, `ln(152) = 5.02`,
corresponds to total ignorance; most of the remaining distance
has not been covered.

Why? Without a residual, each sub-layer **replaces** the state instead of
**adding to it**: `x = f(x)` instead of `x = x + f(x)`. With 12 stacked
sub-layers (6 blocks × 2), the gradient that has to travel back from the output to
the embedding passes through 12 successive transformations, and is diluted. With
the residual, there is on the contrary a **direct path** from the output to the input
— the addition lets the gradient through unchanged. That is the whole
invention of ResNet (2015), taken over as it is by transformers.

It can also be measured without training, on the activations. `pokerlm inspect
--norms` shows the mean norm of a token vector at the output of
the embedding and then of each block. On an untrained model:

```console
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --no-map --norms --seed 0
Model: RANDOM weights, model NOT trained (seed 0)
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Residual stream — mean L2 norm of a token vector
  embedding output     :   0.395
  after block 1        :   0.521
  after block 2        :   0.630
  after block 3        :   0.729
  after block 4        :   0.815
  after block 5        :   0.891
  after block 6        :   0.961
```

Each block adds a small contribution to a state that grows
steadily: 0.395 → 0.961. This is called the **residual
stream** — a sort of conveyor belt running through the whole network, on which
each sub-layer drops its contribution without overwriting those of the others.

The same model, trained for 200 steps **without** residuals:

```console requires=runs/demo/no-residuals.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --no-map --norms --checkpoint runs/demo/no-residuals.pt
Model: checkpoint runs/demo/no-residuals.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Residual stream — mean L2 norm of a token vector
  embedding output     :   0.434
  after block 1        :  37.182
  after block 2        :  31.183
  after block 3        :  29.339
  after block 4        :  23.592
  after block 5        :  26.841
  after block 6        : 129.589
```

The state goes from 0.434 to 37.2 in the very first block, then oscillates (31.2 · 29.3 ·
23.6 · 26.8) before exploding to 129.6. There is no conveyor belt any more: each
block throws away what the previous one had produced and imposes its own scale.
The information carried by the embedding — that is, *which token we are
currently reading* — has disappeared as early as block 1.

Compare with the full model, trained under the same conditions:

```console requires=runs/demo/full.pt
$ python -m pokerlm inspect "[NLH] [CASH] [200BB] [HU] [HERO] SB Ad As [PREFLOP] r 3 x c [FLOP] Ah 7c 2d x b 2 x c [TURN] Kd x x [SHOWDOWN] [WIN]" --no-map --norms --checkpoint runs/demo/full.pt
Model: checkpoint runs/demo/full.pt
Config: 6 layers × 6 heads, dim 192, context 256, vocab 152
Parameters: 2,737,536

Sequence: 24 tokens ([UNK]: 0)

Residual stream — mean L2 norm of a token vector
  embedding output     :   0.761
  after block 1        :  10.532
  after block 2        :  18.994
  after block 3        :  27.150
  after block 4        :  35.504
  after block 5        :  43.928
  after block 6        :  52.978
```

Steady, monotonic growth, 0.761 → 53.0: the residual stream accumulates,
block after block, without ever starting again from zero.

## 4. No LayerNorm: it still works, but it starts badly

The `+` curve ends at **1.21** against 1.15 — a modest gap. But the
table tells the beginning of the story: at step 26, the full model is at
**1.54** while the one without LayerNorm is still at **2.63**. It then catches up
most of its delay.

LayerNorm brings each token vector back to mean 0 and variance 1, up to a
learned gain and bias — that is `2 × 192 = 384` parameters per
normalisation. The parameter gap between the two variants confirms it:
2,737,536 − 2,732,544 = **4,992**, exactly 13 × 384, that is, the two
LayerNorms of each of the 6 blocks plus the final LayerNorm.
`use_layernorm=False` therefore removes **all** of them.

What LayerNorm buys is not capacity, it is
**stability**: sub-layer inputs always at the same scale, hence
gradients that do not depend on the accidental amplitude of the state at that
spot. At 200 steps on 6 layers, this shows up mostly as a slow start;
over a long training run, it is what stops an activation spike from making the loss
diverge. And if the model without LayerNorm gets by all the same here,
it is because it still has the residual — the part of the previous section,
the one whose absence, by contrast, is unforgiving.

## 5. No MLP: the most surprising result

The `x` curve ends at **1.16**, against 1.15 for the full model. With
**965,760** parameters instead of 2,737,536 — a third of the model — the
difference is one hundredth of loss.

This is an honest result and it must not be embellished: at 200 steps on 91,450
tokens, **the MLP is of no measurable use**. The most
plausible explanation is that the task within reach in so few steps is essentially
statistical — "after `[FLOP]`, a card", "after `x`, often `x` or
`b_*`" — and that attention alone, followed by the output projection, is
enough. The MLP is the part that transforms *each token taken in isolation*: its
value shows when things must be composed, not when they must be counted.

What this chapter therefore cannot conclude: "the MLP is useless". What
it can conclude: **at this budget, it is not visible**. The right way
to settle it is to repeat the experiment at the scale of chapter 5 (60M tokens),
and that is done in §5bis. An ablation run on too short a budget
is a classic trap: it measures the speed of the start, not the capacity.

## 5bis. On the final model: the MLP becomes indispensable

Repeating the experiment of §2 **literally** at the scale of chapter 5 —
retraining four architectures from scratch on 60M tokens — would cost
about 4 × 14 minutes (the time of one full training run, chapter 5 §9):
beyond the budget of this chapter, whose gate must stay on the order of a minute.
The question asked in §5 does admit a more direct and far
cheaper answer, by interrogating **the model that actually exists**
(`checkpoints/pokerlm-reference.pt`) rather than retraining a new one:
if we **surgically erase** the MLP's contribution from this already
trained model — by forcing its output to zero in every block, touching nothing
else — what becomes of its val loss?

*(Evaluated on the legacy split: this checkpoint was trained on it, and its `val` overlaps `train`, see `data/acpc-overlap/`. Regenerate it with `python -m pokerlm build-data --legacy-split --out-dir data/legacy`.)*

```console requires=checkpoints/pokerlm-reference.pt,data/legacy/val.jsonl
$ python -c "
import json, torch, torch.nn as nn
from pokerlm.model import load_model
from pokerlm.train import full_evaluate
from pokerlm.lang.tokenizer import get_default_tokenizer

class Zero(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)

tok = get_default_tokenizer()
val_hands = []
with open('data/legacy/val.jsonl') as f:
    for i, line in enumerate(f):
        if i >= 5000:
            break
        val_hands.append(tok.encode(json.loads(line)['text'], add_special_tokens=True).ids)

model = load_model('checkpoints/pokerlm-reference.pt')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)
model.eval()

baseline = full_evaluate(model, val_hands, batch_size=64, device=device)
print(f'val loss (MLP intact) : {baseline:.4f}')

for block in model.blocks:
    block.mlp = Zero()

ablated = full_evaluate(model, val_hands, batch_size=64, device=device)
print(f'val loss (MLP zeroed) : {ablated:.4f}')
print(f'gap                   : {ablated - baseline:+.4f} nats')
"
val loss (MLP intact) : 1.2268
val loss (MLP zeroed) : 5.7669
gap                   : +4.5401 nats
```

**What this `1.2268` covers, and what it does not.** The script
above stops at the first 5,000 lines of `data/legacy/val.jsonl` (`if i >=
5000: break`) — a subsample chosen to stay fast, not to
represent the whole of that `val.jsonl`. As the legacy split is **by file** (§5 of
chapter 0), these 5,000 lines cover only one or two of the 120 val
files, never the full 367,945 lines. The reference number for
this model is the `1.2506` of chapter 5 (`final_val_loss`, obtained by
`full_evaluate()` on the whole of `val.jsonl`). The two figures are therefore
not directly comparable term for term: `1.2268` here serves only to
measure a **delta** before/after ablation on a fixed sample, not to
replay the reference measurement of chapter 5 — their gap (~0.024 nat) does not
signal any drift, only the expected effect of a smaller and less
representative subsample.

**A complete reversal.** At 200 steps, removing the MLP cost one hundredth of
loss (1.15 → 1.16). Here, clipping it to zero on the model trained at full
scale makes the val loss explode from 1.2268 to 5.7669 — **above**
`ln(152) = 5.02`, the loss of a model that has learned nothing (chapter 5 §1).
A model with its MLP amputated is **worse than total ignorance** on this
corpus: the other parts (attention, LayerNorm, output head) have, over
the course of training, tuned their scales and weights on the assumption that the MLP
contributes in every block. Taking it away
all at once does not merely make the network worse — it breaks the
calibration of everything that remains.

**This is not the same experiment as in §2, and it needs to be said plainly.**
§2 trains four networks **from scratch**, with and without MLP — it measures
whether the extra capacity is necessary to *learn*. Here, we start
from a network already trained *with* an MLP and amputate it *after the fact* — we measure
whether the other parts have *learned to depend on it*. The two questions are
different, and nothing prevents them from having different answers:
that is exactly what we observe. At 200 steps, the network has not had time
to develop that dependence (the two architectures, with and without MLP,
learn the same thing as fast as each other); at 60M tokens, the
dependence has set in, to the point that today it is impossible to
know, at this budget, whether a model trained **from scratch without MLP** at full
scale would plateau as in §2 (no gap) or like a model that has
learned elsewhere to compensate (a gap, but not necessarily catastrophic
— nothing like the post-hoc amputation, which deprives the rest of the network of
any chance to adapt). The two experiments complement each other, they do not
replace each other: this one answers the question we can afford within
the budget of this chapter, not that of §2 replayed on a larger scale.

## 6. Why *pre*-norm

There are two schools: normalise **before** the sub-layer (`x + f(LN(x))`,
chosen here) or **after** (`LN(x + f(x))`, the original 2017 transformer). The
second puts a LayerNorm **on the residual path itself**, which breaks
precisely the property that makes the residual useful: the gradient no longer crosses
the addition unchanged, it is renormalised at every stage. In practice,
post-norm requires a carefully tuned learning-rate *warmup* so as
not to diverge; pre-norm does without. That is why all modern
GPTs are pre-norm, and why this project is too.

## 7. Where the parameters are

For one block, with `dim = 192`:

| Part | Formula | Parameters |
|---|---|---|
| LayerNorm ×2 | `2 × 2 × dim` | 768 |
| Attention Q,K,V | `3 × dim²` | 110,592 |
| Attention output | `dim²` | 36,864 |
| MLP up-projection (4×) | `4 × dim²` | 147,456 |
| MLP down-projection | `4 × dim²` | 147,456 |
| **Block total** | | **443,136** |

Six blocks: 2,658,816. Plus the token embedding (29,184, shared with the output
head), the position embedding (49,152) and the final LayerNorm (384):
**2,737,536 parameters**. That is exactly what assertion (d) of
`tests/test_model.py` checks, which recomputes this count from the configuration instead of
hard-coding it — the day `dim` changes, the test follows.

Two lessons from this table: two thirds of the model is in the
MLPs, and the LayerNorms — whose absence costs a start twice as slow
— weigh 768 parameters per block, that is 0.17%. The number of parameters is
not a measure of importance.

## 8. What to take away

- **Residuals**: indispensable. Without them, the same model plateaus at 3.77
  instead of 1.15, and its stream of activations is crushed from the first block
  (0.43 → 37.2 → … → 129.6 instead of steady growth). They create a
  direct path for the gradient, from the output to the embedding.
- **LayerNorm**: cheap (0.17% of the parameters), it buys
  stability and start-up speed (1.54 against 2.63 at step 26).
- **MLP**: two thirds of the parameters, but **no measurable effect at 200
  steps** trained from scratch — a result that is not invalidated by what
  follows, only complemented by a different question.
- **Reversal at full scale (§5bis)**: erasing the MLP's contribution
  **after the fact** on the final model makes the val loss explode from 1.2268 to
  5.7669 — above total ignorance (`ln(152)=5.02`). This is not the
  same experiment as §5 (post-hoc ablation of a network already trained
  *with* an MLP, not retraining *without* an MLP): it answers "have the other
  parts learned to depend on it?", not "is the capacity
  necessary to learn?". The two answers can diverge, and they
  diverge here — without either of them being wrong.
- **Pre-norm** rather than post-norm, so as to put nothing on the residual
  path.
- A short ablation, trained from scratch, measures the **start-up
  speed**, not the final capacity — and a post-hoc ablation on an
  already trained model measures something else again (the acquired dependence, not
  the capacity). Three experiments, three questions: confusing them would be
  the mistake, not the fact that they give different answers.
