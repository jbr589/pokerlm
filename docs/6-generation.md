# Chapter 6 — Generating, and checking what was generated

The trained model (`checkpoints/pokerlm-reference.pt`, val loss 1.2506 nats
against a unigram baseline of 3.9116 — chapter 5) can predict a
probability distribution over the next token. This chapter builds
two distinct things on that one capability:

1. **generation** (`pokerlm/sample.py`) — how to turn a
   distribution into a sequence, with a dial (the temperature) on the
   exploration/quality trade-off;
2. the **mechanical checker** (`pokerlm/validity.py`) — the only judge
   used here, and that is deliberate: no LLM, no human review,
   only fixed rules on the shape of a hand.

The two are needed together: generating without checking proves nothing
("it looks like a poker hand" is not a measurement), and a
checker that has never been seen to fail on a fault fabricated on purpose
has no claim to any trust on the real outputs (§5-6).

## 1. From logit to probability: the softmax

At each position, the model produces a vector of 152 real numbers (the
*logits*, one per vocabulary token) with no constraint on sign or sum.
The softmax turns them into a true probability distribution:

```
softmax(z)_i = exp(z_i) / Σⱼ exp(z_j)
```

Every output is positive, and the sum over the 152 tokens is exactly 1
— which is already what `tests/test_model.py` checks on the attention
weights (chapter 3), the same softmax, applied here to the final output
rather than to the internal attention scores. `python -m pokerlm next` displays
this distribution directly, sorted, for a given hand prefix:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm next "" --seed 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Prefix: 1 token(s), [BOS] included, never an [EOS] (see the module docstring)
  [BOS]

Distribution of the next token (top 8):
 1. [NLH]      100.00%  ##############################
 2. [HU]         0.00%  
 3. [PREFLOP]    0.00%  
 4. [CASH]       0.00%  
 5. [FLOP]       0.00%  
 6. [SHOWDOWN]   0.00%  
 7. [SPLIT]      0.00%  
 8. BB           0.00%  
```

After `[BOS]` alone, the model is 100.00% certain: every hand in the corpus
starts with `[NLH]` (§1 of chapter 1, the only game type ever encountered),
so nothing else was ever a valid target at this position — the
distribution has collapsed entirely onto this token. This is the useful
limiting case for reading what follows: as soon as the context leaves a real choice
open, the distribution spreads out.

⚠️ **Verified pitfall.** The model was trained with
`add_special_tokens=True` (`pokerlm.train.tokenize_texts`), hence with
`[BOS]` at the head of every sequence seen in training. A prefix encoded
without `[BOS]` places the model outside its training distribution: measured
on the full val, the loss goes from **1.2506 to 3.1801 nats** (perplexity
3.5 → 24) if it is omitted. `pokerlm/sample.py::encode_prefix_ids()` therefore
systematically prefixes with `[BOS_ID]` — never `tokenizer.encode(...,
add_special_tokens=True)`, whose `TemplateProcessing` would also add a
terminal `[EOS]`, which makes no sense for a *partial* prefix ("what
comes after the end of a sequence?" is a question without an answer). The
first id of every sequence generated or tested here is therefore always **1**
(`[BOS_ID]`) — explicitly verified, not assumed.

A second example, with a real strategic choice open, shows that the
model has learned something about the relative strength of hands — two
prefixes identical except for the hero's two cards:

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm next "[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Ad [PREFLOP]" --seed 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Prefix: 10 token(s), [BOS] included, never an [EOS] (see the module docstring)
  [BOS] [NLH] [CASH] [200BB] [HU] [HERO] SB Ah Ad [PREFLOP]

Distribution of the next token (top 8):
 1. r_3x        52.27%  ################
 2. c           19.36%  ######
 3. r_3.5x      11.45%  ###
 4. r_2.5x       6.02%  ##
 5. r_7.5x       4.48%  #
 6. r_20x        3.54%  #
 7. r_4x         2.13%  #
 8. r_200x       0.43%  
```

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm next "[NLH] [CASH] [200BB] [HU] [HERO] SB 7c 2d [PREFLOP]" --seed 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Prefix: 10 token(s), [BOS] included, never an [EOS] (see the module docstring)
  [BOS] [NLH] [CASH] [200BB] [HU] [HERO] SB 7c 2d [PREFLOP]

Distribution of the next token (top 8):
 1. f           46.66%  ##############
 2. c           31.95%  ##########
 3. r_3x        18.96%  ######
 4. r_3.5x       2.12%  #
 5. r_4x         0.21%  
 6. [LOSE]       0.01%  
 7. r_2.5x       0.01%  
 8. r_20x        0.01%  
```

With `Ah Ad` (a pair of aces, the best possible hand), the model puts
**71.7%** of its mass on a raise (`r_*` cumulated) and almost never considers
folding (absent from the top 8). With `7c 2d` (a weak hand,
unconnected, offsuit), it is the opposite: `f` (fold) dominates at 46.7%,
and the rest is split between limping (`c`) and raising as a bluff (`r_3x`). Nothing
in the architecture encodes the strength of a hand: it is a regularity
learned from 5.76 million real hands.

## 2. What temperature really does

Sampling applies the temperature **before** the softmax, by dividing
the logits: `softmax(z / T)`. The smaller `T` is, the more the gaps between
logits are *amplified* before the exponential — the distribution
tightens around its mode. The larger `T` is, the more the gaps are *flattened* —
the distribution tends towards uniform. `T = 1` leaves the logits unchanged
(the model's "raw" softmax); `T → 0` tends towards the argmax (§3); `T → ∞`
tends towards a uniform draw over the 152 tokens.

The same hand (same seed, `--seed 7`, same two hero cards drawn each
time by coincidence of the shared random stream) at three different
temperatures, showing precisely where the trajectory diverges:

```console requires=checkpoints/pokerlm-reference.pt,cuda
$ python -m pokerlm sample --n 1 --seed 7 --temp 0.1 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 1 hand(s), temperature 0.1, seed 7

  1. [NLH] [CASH] [200BB] [HU] [HERO] BB 9c 8d [PREFLOP] r_3x c [FLOP] 3d Jh 8s x x [TURN] 5d x x [RIVER] 2c x x [SHOWDOWN] [WIN]
```

```console requires=checkpoints/pokerlm-reference.pt,cuda
$ python -m pokerlm sample --n 1 --seed 7 --temp 0.8 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 1 hand(s), temperature 0.8, seed 7

  1. [NLH] [CASH] [200BB] [HU] [HERO] BB 9c 8d [PREFLOP] c r_3x c [FLOP] Jh 3s Ts b_3x c [TURN] 7s x x [RIVER] 4d x x [SHOWDOWN] [LOSE]
```

```console requires=checkpoints/pokerlm-reference.pt,cuda
$ python -m pokerlm sample --n 1 --seed 7 --temp 1.5 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 1 hand(s), temperature 1.5, seed 7

  1. [NLH] [CASH] [200BB] [HU] [HERO] BB 9c 8d [PREFLOP] c r_3x c [FLOP] Jh 3s Ts b_5x f [SHOWDOWN] [WIN]
```

At `T = 0.1`, the line is the most "settled" of the three: preflop in a single
raise-call, then check-check all the way — the most probable
trajectory, almost the mode of the distribution. At `T = 0.8`, the preflop
gets more complicated (a limp before the raise) and the flop sees a real bet followed
by a call — more variety in the actions, without anything absurd. At
`T = 1.5`, same start to the hand, but the flop ends with a bigger
bet (`b_5x` instead of `b_3x`) followed by a fold rather than a call — the
higher temperature has reintroduced a rarer option (bigger
sizing) that a more cautious model would have under-weighted. The three remain
mechanically valid (§7); it is by raising `T` well beyond 1.5,
or by accumulating over thousands of draws, that grammar failures
appear in numbers (§8).

## 3. Greedy versus sampling — why greedy goes round in circles

*Greedy* decoding picks the `argmax` of the logits at each step — the most
probable token, with no random draw. Since there is **no source of
randomness**, greedy is a pure function of the prefix: the same prefix always
produces exactly the same continuation, whatever seed is passed as an
argument (`--seed` then has nothing left to sample):

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm sample --n 3 --greedy --seed 0 --max-new-tokens 60 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 3 hand(s), greedy (argmax), seed 0

  1. [NLH] [CASH] [200BB] [HU] [HERO] SB 2c 7c [PREFLOP] f [SHOWDOWN] [LOSE]
  2. [NLH] [CASH] [200BB] [HU] [HERO] SB 2c 7c [PREFLOP] f [SHOWDOWN] [LOSE]
  3. [NLH] [CASH] [200BB] [HU] [HERO] SB 2c 7c [PREFLOP] f [SHOWDOWN] [LOSE]
```

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm sample --n 3 --greedy --seed 42 --max-new-tokens 60 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 3 hand(s), greedy (argmax), seed 42

  1. [NLH] [CASH] [200BB] [HU] [HERO] SB 2c 7c [PREFLOP] f [SHOWDOWN] [LOSE]
  2. [NLH] [CASH] [200BB] [HU] [HERO] SB 2c 7c [PREFLOP] f [SHOWDOWN] [LOSE]
  3. [NLH] [CASH] [200BB] [HU] [HERO] SB 2c 7c [PREFLOP] f [SHOWDOWN] [LOSE]
```

**Six invocations, a single hand**, produced identically whatever
`--seed`. That is the very definition of "going round in circles": poker is a
game of imperfect information where the optimal strategy is necessarily
**mixed** (sometimes raising, sometimes checking, with the same hand, in order to
stay unpredictable) — a decoder that endlessly repeats "the continuation most
probable on average over 5.76 million hands" can, by
construction, produce only a single line of play, never a policy.
It is also a simple averaging effect: `SB 2c 7c` (a weak hand) followed
by an immediate fold is the most frequent trajectory in the corpus in
absolute terms (most hands fold before the flop) — greedy
finds it and can no longer escape from it, whatever the number of hands
requested.

Outside the training distribution (a prefix that forces an unlikely
raising war, for example), greedy degenerates more
clearly still: instead of a plausible but generic line, it may
pick the argmax over an almost flat distribution, landing on a token
genuinely out of vocabulary — precisely what `validate_hand` categorises as
`grammar/token_out_of_vocabulary` (§7), a defect that sampling
with temperature, by spreading the mass elsewhere than on this point of
near-indecision, meets markedly less often.

## 4. The mechanical checker — four categories, not a judge

`pokerlm/validity.py` takes a generated hand (a list of tokens
`[BOS] ... [EOS]`) and answers with a binary verdict, **without** a model, without
an LLM, without human review — only fixed rules on the shape and
the sequencing of the tokens. Each failure carries one category out of
exactly four, and a finer reason for the detailed breakdown:

| Category | What it checks |
|---|---|
| `grammar` | the order metadata → hero → preflop → [flop → [turn → [river]]] → showdown; the `[BOS]`/`[EOS]` envelope; each slot contains a token of the right type |
| `card_uniqueness` | no card (hero or board) reappears in the hand |
| `board_size` | 3 cards on the flop, 1 more on the turn, 1 more on the river — never any other count |
| `illegal_action` | no check facing an open bet, no action after a street closes (or after a fold), the street closes cleanly before the next one |

Two subtleties of heads-up poker are modelled explicitly rather than
left to approximation:

- **The "big blind option".** Preflop, the big blind is already an
  open bet from the first token: measured on 300,002 real hands of
  `data/train.jsonl` (legacy split), the token `x` (check) **never** appears preflop
  (0 occurrences). Even when the small blind merely matches (a
  simple `c`), the big blind keeps a turn before the preflop can
  close — a simple `c c` closes the street in 2 actions, not 1.
- **The all-in with an "empty" board.** A postflop street without a single
  action is legitimate — both players are already all-in before the board
  has finished being revealed ("*run-out*"). Measured on a sample of
  500,000 hands of `data/train.jsonl` (legacy split): **2,532** have a flop with no
  action at all. The checker therefore tolerates an empty postflop street, but
  still requires that a *non*-empty street close cleanly (a bet/raise
  always followed by a response).

## 5. The proof that the checker bites

A checker that has never been seen to fail has no claim to any trust:
`tests/test_validity.py` fabricates deliberately faulty hands — a
duplicated card, a 6-card board, a check after a bet, and nine
other families of faults covering the four categories — then checks that
each is rejected with the expected category and reason. Three positive
witnesses (a valid complete hand, a preflop fold, an all-in with an empty
board) guarantee in return that the checker does not reject everything out of
excess caution. The last two tests (`TestConstrainedDecoding`)
concern the constrained decoding of §8 — detailed there:

```console
$ pytest tests/test_validity.py -v
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.1.0, pluggy-1.6.0 -- .../bin/python3
cachedir: .pytest_cache
rootdir: ...
configfile: pyproject.toml
plugins: anyio-4.14.2
collecting ... collected 47 items

tests/test_validity.py::TestPositiveWitnesses::test_complete_hand_valid PASSED [  2%]
tests/test_validity.py::TestPositiveWitnesses::test_all_in_with_empty_board_is_valid PASSED [  4%]
tests/test_validity.py::TestPositiveWitnesses::test_preflop_fold_is_valid PASSED [  6%]
tests/test_validity.py::TestPositiveWitnesses::test_validate_ids_matches_validate_hand PASSED [  8%]
tests/test_validity.py::TestDuplicateCard::test_duplicate_hero_card PASSED [ 10%]
tests/test_validity.py::TestDuplicateCard::test_card_repeated_between_flop_and_turn PASSED [ 12%]
tests/test_validity.py::TestDuplicateCard::test_duplicate_card_within_the_flop PASSED [ 14%]
tests/test_validity.py::TestBoardSize::test_six_card_board_on_the_flop PASSED [ 17%]
tests/test_validity.py::TestBoardSize::test_two_card_flop_only PASSED    [ 19%]
tests/test_validity.py::TestBoardSize::test_two_card_turn PASSED         [ 21%]
tests/test_validity.py::TestBoardSize::test_river_without_card PASSED    [ 23%]
tests/test_validity.py::TestIllegalAction::test_check_after_a_bet PASSED [ 25%]
tests/test_validity.py::TestIllegalAction::test_check_forbidden_preflop PASSED [ 27%]
tests/test_validity.py::TestIllegalAction::test_two_actions_after_a_fold PASSED [ 29%]
tests/test_validity.py::TestIllegalAction::test_street_not_closed PASSED [ 31%]
tests/test_validity.py::TestIllegalAction::test_call_without_open_bet PASSED [ 34%]
tests/test_validity.py::TestIllegalAction::test_bet_when_a_bet_is_already_open PASSED [ 36%]
tests/test_validity.py::TestIllegalAction::test_raise_without_prior_bet PASSED [ 38%]
tests/test_validity.py::TestGrammar::test_no_bos PASSED                  [ 40%]
tests/test_validity.py::TestGrammar::test_no_eos_truncated_generation PASSED [ 42%]
tests/test_validity.py::TestGrammar::test_content_after_eos PASSED       [ 44%]
tests/test_validity.py::TestGrammar::test_turn_before_flop PASSED        [ 46%]
tests/test_validity.py::TestGrammar::test_street_after_a_fold PASSED     [ 48%]
tests/test_validity.py::TestGrammar::test_missing_showdown PASSED        [ 51%]
tests/test_validity.py::TestGrammar::test_invalid_result PASSED          [ 53%]
tests/test_validity.py::TestGrammar::test_token_out_of_vocabulary PASSED [ 55%]
tests/test_validity.py::TestGrammar::test_missing_hero PASSED            [ 57%]
tests/test_validity.py::TestGrammar::test_invalid_position PASSED        [ 59%]
tests/test_validity.py::TestGrammar::test_metadata_in_the_wrong_order PASSED [ 61%]
tests/test_validity.py::TestGrammar::test_extra_tokens_after_the_result PASSED [ 63%]
tests/test_validity.py::TestValidationResultInvariants::test_only_valid_categories PASSED [ 65%]
tests/test_validity.py::TestValidationResultInvariants::test_a_success_carries_neither_category_nor_reason PASSED [ 68%]
tests/test_validity.py::TestValidationResultInvariants::test_a_failure_always_carries_a_known_category PASSED [ 70%]
tests/test_validity.py::TestValidateMany::test_breakdown_on_a_small_fabricated_batch PASSED [ 72%]
tests/test_validity.py::TestConstrainedDecoding::test_no_repeated_card_under_constraint PASSED [ 74%]
tests/test_validity.py::TestConstrainedDecoding::test_the_same_batch_without_constraint_does_repeat_cards PASSED [ 76%]
tests/test_validity.py::TestParseShowdownLine::test_complete_hand_at_showdown PASSED [ 78%]
tests/test_validity.py::TestParseShowdownLine::test_preflop_fold_empty_board_unverifiable PASSED [ 80%]
tests/test_validity.py::TestParseShowdownLine::test_fold_on_the_river_full_board_remains_unverifiable PASSED [ 82%]
tests/test_validity.py::TestParseShowdownLine::test_line_without_hero_returns_none PASSED [ 85%]
tests/test_validity.py::TestParseShowdownLine::test_line_without_showdown_returns_none PASSED [ 87%]
tests/test_validity.py::TestVerifyCorpusShowdowns::test_count_by_pattern PASSED [ 89%]
tests/test_validity.py::TestVerifyCorpusShowdowns::test_zero_divergence_between_evaluators PASSED [ 91%]
tests/test_validity.py::TestVerifyCorpusShowdowns::test_the_pot_split_is_confirmed PASSED [ 93%]
tests/test_validity.py::TestVerifyCorpusShowdowns::test_counterexample_reversed_result_is_detected PASSED [ 95%]
tests/test_validity.py::TestVerifyCorpusShowdowns::test_format_report_contains_the_three_figures PASSED [ 97%]
tests/test_validity.py::TestVerifyCorpusShowdownsWithoutCEvaluator::test_raises_if_c_evaluator_missing PASSED [100%]

============================== 47 passed in 14.09s ==============================
```

(The total duration varies slightly from one run to the next depending on the load
on the machine — the number of tests and their outcome, for their part, do not vary.)

Only after this proof is the same `validate_hand` applied to the
real outputs of the model (§6-7), then to constrained decoding (§8).

## 6. Measurement on 10,000 hands, T = 0.8

`python -m pokerlm sample --n 10000 --temp 0.8 --seed 0 --validate` generates
10,000 complete hands (starting from `[BOS]` alone — the model chooses everything,
metadata and cards included) and runs them through
`pokerlm/validity.py`:

```console requires=checkpoints/pokerlm-reference.pt,cuda
$ python -m pokerlm sample --n 10000 --seed 0 --temp 0.8 --validate --show 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 10000 hand(s), temperature 0.8, seed 0

10000 hands generated (T=0.8, seed=0, free decoding)
Valid: 8488 / 10000 (84.88%)

Breakdown of failures (1512 in total):
  grammar           :     2  (0.1%)
    - invalid_action_token        :     1
    - invalid_result              :     1
  card_uniqueness   :  1506  (99.6%)
    - duplicate_card              :  1506
  board_size        :     2  (0.1%)
    - river_size                  :     1
    - turn_size                   :     1
  illegal_action    :     2  (0.1%)
    - raise_without_bet           :     1
    - call_without_bet            :     1
```

**84.88% mechanically valid hands.** An initial target of 95%
was an assumption with no empirical basis, withdrawn as a
success criterion: what matters is a rate that is **measured, reproducible and
explained**, not an arbitrary threshold reached (or not) through leniency of the
checker. The number above was repeated twice on this machine, identically
(reproducibility of `torch.Generator(device=...).manual_seed(
seed)`), so it is not a one-off measurement artefact. And it is
extremely concentrated: **99.6% of the 1,512 failures** (1,506 out of 1,512)
come down to a single reason, `card_uniqueness/duplicate_card` — the model
hands out again a card already dealt earlier in the same hand. All the
rest — grammar, board size, legality of actions — totals **6
failures out of 10,000** (0.06%). A real example, captured in this batch (`Ad` on
the flop, then `Ad` again on the turn):

```
[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 5h [PREFLOP] c c [FLOP] Ad 3d 6h x b_2x c [TURN] Ad x x [RIVER] 8d b_2x f [SHOWDOWN] [WIN]
```

## 7. Investigation: why below 95%, and what was ruled out

The principle is explicit: a documented real figure is worth more
than a threshold reached through leniency of the checker. Three possible
causes were checked, each ruled out by a measurement — not by
supposition:

1. **Missing `[BOS]`?** No: every generated sequence starts with id 1
   (`BOS_ID`), checked directly on the raw tensors before truncation
   (`generate_batch` initialises the batch to `[[BOS_ID]] * batch_size` — see
   also the pitfall of §1). Ruled out.
2. **Context truncation?** No: over the 10,000 hands of §6, zero
   `grammar/eos_missing` failures (the category that would signal a sequence
   cut by the 256-token limit before it had produced `[EOS]`) — the real
   average length of a hand (~21 tokens, chapter 5 §5) leaves a considerable
   margin. Ruled out.
3. **The temperature?** Only in part. Replaying the same measurement at
   three temperatures (2,000 hands, same seed, to isolate the effect of
   `T` from sampling noise):

   | Temperature | Valid | Breakdown of failures |
   |---|---|---|
   | 0.1 (almost deterministic) | 1,892 / 2,000 (**94.60%**) | 100% `card_uniqueness` |
   | 0.8 (the criterion's) | 1,714 / 2,000 (**85.70%**) | 100% `card_uniqueness` |
   | 1.5 | 1,447 / 2,000 (**72.35%**) | 43.4% `card_uniqueness`, 35.1% `grammar`, 13.6% `illegal_action`, 8.0% `board_size` |

   Lowering the temperature drastically (`0.8 → 0.1`, almost a
   greedy decoding, §3) raises the validity rate by ~9 points —
   but it plateaus at 94.60%, still under 95%, and with **exactly the
   same** fault in 100% of the failures: a card dealt again. If the problem
   were only sampling noise at high temperature, lowering it
   almost to zero would have absorbed it; that is not the case. The temperature
   does, on the other hand, fully explain the collapse at `T = 1.5`: that is where
   the three *other* categories (grammar, board, actions) that
   remained anecdotal at `T = 0.8` (0.06% for the three together) become
   significant again — consistent with an artificially
   flattened distribution that lets through tokens that the model, left to itself,
   would have all but excluded.

**Conclusion, without make-up:** the dominant defect is neither a bug in the
generation harness, nor an artefact of the chosen temperature (0.8) — both
have been ruled out by measurement. It is a real limit of the model: with
2,737,536 parameters and 59,966,536 tokens seen, it has not reliably learned
the constraint "never deal again a card that has already come out" —
a constraint that bears on tokens potentially separated by
several actions (the flop and the turn, for example), and that nothing in
the architecture enforces *structurally* (no explicit
"discard" mechanism for a 52-card deck, only attention over
the tokens already emitted). Two credible developments, outside the scope of
this chapter: a larger or more heavily trained model would
presumably learn this constraint more firmly (it is purely
combinatorial, hence in principle learnable); failing that, a
generation filter that explicitly masks the cards already drawn (outside the
model, at draw time) would eliminate it by construction rather than by
learning — but it would then change what is being measured: it would no longer be
"what the model learned on its own".

## 8. Constrained decoding: what the mask guarantees, what the model knows

§7 concludes that the dominant defect (dealing a card again) is a real
limit of the model, and mentions in passing a filter that would eliminate it
"by construction rather than by learning". `--constrained` on
`sample` is exactly that filter: at each generation step, the logit of
every card **already dealt earlier in the same hand** (hero cards
as well as board cards, whatever the street) is set to `-inf` before the
softmax — its probability becomes exactly zero, whether the draw is
`argmax` or `multinomial`. Nothing else changes: same model, same
temperature, same seed.

The two regimes, measured on the **same** batch (10,000 hands, T = 0.8,
seed = 0):

```console requires=checkpoints/pokerlm-reference.pt,cuda
$ python -m pokerlm sample --n 10000 --seed 0 --temp 0.8 --validate --show 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 10000 hand(s), temperature 0.8, seed 0

10000 hands generated (T=0.8, seed=0, free decoding)
Valid: 8488 / 10000 (84.88%)

Breakdown of failures (1512 in total):
  grammar           :     2  (0.1%)
    - invalid_action_token        :     1
    - invalid_result              :     1
  card_uniqueness   :  1506  (99.6%)
    - duplicate_card              :  1506
  board_size        :     2  (0.1%)
    - river_size                  :     1
    - turn_size                   :     1
  illegal_action    :     2  (0.1%)
    - raise_without_bet           :     1
    - call_without_bet            :     1
```

```console requires=checkpoints/pokerlm-reference.pt,cuda
$ python -m pokerlm sample --n 10000 --seed 0 --temp 0.8 --validate --show 0 --constrained --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Generation: 10000 hand(s), temperature 0.8, CONSTRAINED decoding (cards already dealt masked to -inf), seed 0

10000 hands generated (T=0.8, seed=0, constrained decoding)
Valid: 9992 / 10000 (99.92%)

Breakdown of failures (8 in total):
  grammar           :     4  (50.0%)
    - invalid_result              :     2
    - invalid_action_token        :     2
  board_size        :     3  (37.5%)
    - river_size                  :     1
    - flop_size                   :     1
    - turn_size                   :     1
  illegal_action    :     1  (12.5%)
    - raise_without_bet           :     1
```

**`card_uniqueness` falls to zero, exactly as expected** — the mask
makes the fault *impossible*, not merely rare. But the overall rate does not
rise to 100%: there remain **8 failures out of 10,000**, spread over the
three categories that were already anecdotal in free decoding
(grammar, board size, legality of actions — 6 failures cumulated in
free decoding, 8 in constrained). Closing the dominant fault channel does not
make any of the others disappear: it only makes them visible in their
turn in the breakdown, since they no longer represent a speck
drowned among 1,512 failures. These are not *new* faults — they are the
same categories, of the same orders of magnitude (a single-digit
figure out of 10,000), that were already there in free decoding.

**And this is the central point of this chapter.** The two regimes do not measure
the same thing:

- **free decoding** (§6-7) measures **what the model knows** — its
  capacity, alone, to respect the grammar of the game, including the
  combinatorial rule "do not deal a card again". This is the number that says
  something true about a transformer of 2,737,536 parameters, and
  it is what remains the main result of this chapter: **84.88%**.
- **constrained decoding** measures **what the sampler guarantees** — a
  property of the generation code, not of the model. **99.92% obtained this way proves
  nothing about what the model has learned**: it is the mask that
  does the work, not the model. A model that produced a uniform logit over the 152
  tokens at every position would reach the same 100% on `card_uniqueness`
  under constraint, without having learned anything at all — the proof being that the
  guarantee holds even with **random**, untrained weights
  (`tests/test_validity.py::TestConstrainedDecoding`, below).

Why this gap between the two, precisely on this fault and not
on the others? The grammar (the order of the tags, the size of the board) and the
choice of a sizing are **local regularities**: at each position, the
immediately useful context (the current street, the previous action)
is enough to predict the expected token — and the model, measured in §6, already
respects them more than 99.9% of the time. The uniqueness of cards is of a different
nature: a **combinatorial constraint on a state** that accumulates
throughout the hand (the hero's 2 cards, then 0 to 5 board cards,
potentially separated by several actions) — the model has to
remember *the set* of cards already out, not just the last
token seen, and nothing in its architecture represents this set as an
explicit object (no symbolic "discard" of a 52-card deck,
only attention over past tokens). It is a rule that can in
principle be learned — it is purely combinatorial, unambiguous — but one
that demands more capacity or more examples than a local regularity
to be internalised reliably.

Proof that the mask keeps its promise, independently of the quality of the
model — two witnesses, one positive (the mask blocks every repetition,
even at temperature 2.0 and random weights) and one negative (the same
model, the same seed, WITHOUT the mask, does repeat cards — without this
witness, the first would prove nothing):

```console
$ pytest tests/test_validity.py -k TestConstrainedDecoding -v
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.1.0, pluggy-1.6.0 -- .../bin/python3
cachedir: .pytest_cache
rootdir: ...
configfile: pyproject.toml
plugins: anyio-4.14.2
collecting ... collected 47 items / 45 deselected / 2 selected

tests/test_validity.py::TestConstrainedDecoding::test_no_repeated_card_under_constraint PASSED [ 50%]
tests/test_validity.py::TestConstrainedDecoding::test_the_same_batch_without_constraint_does_repeat_cards PASSED [100%]

======================= 2 passed, 45 deselected in 13.74s =======================
```

## 9. Known limit of the checker

`validate_hand` does **not** check that the announced result (`[WIN]`,
`[LOSE]`, `[SPLIT]`) is consistent with the hand actually played beyond
a fold (e.g. re-simulating which of the hero's hand or an unobserved
opponent's would actually win at a real showdown would require a complete
poker hand evaluator — outside the mechanical scope of this
chapter, which checks the **shape** of a hand, not the **strength** of the cards
that make it up). This is an accepted limit, not an oversight: documented here
rather than hidden.

## Summary

| Point | Finding |
|---|---|
| `pokerlm/sample.py` | batch generation, `--temp`/`--top-k`/`--greedy`/`--constrained`, always `--seed`; `[BOS]` systematically at the head (the pitfall measured in chapter 5 and recalled here in §1) |
| `pokerlm/validity.py` | mechanical checker, 4 categories (`grammar`, `card_uniqueness`, `board_size`, `illegal_action`), with no model or human judge |
| Proof that the checker bites | `pytest tests/test_validity.py` — 47 tests, including the 3 faults fabricated from the outset (duplicated card, 6-card board, check after a bet), 3 positive witnesses, and the guarantee of constrained decoding (positive witness + negative witness) — the remainder covers the correctness of the corpus showdowns (outside the scope of this chapter) |
| Success threshold | the initial 95% is withdrawn (assumption with no empirical basis) — the criterion becomes a measured, reproducible, explained rate |
| Measurement, 10,000 hands, T = 0.8, **free** | **84.88%** valid — main result, what says something true about the model |
| Breakdown of failures (free) | 99.6% `card_uniqueness` (card dealt again); grammar + board + actions: 0.06% cumulated |
| Cause ruled out no. 1 | `[BOS]` absent — no, id 1 verified at the head of every sequence |
| Cause ruled out no. 2 | context truncation — no, zero `eos_missing` over 10,000 hands |
| Cause partly retained | temperature — `T = 0.1` rises to 94.60% (same fault at 100%); `T = 1.5` brings the 3 other categories back |
| Measurement, same 10,000 hands, **constrained** (§8) | **99.92%** — `card_uniqueness` falls to 0 (guaranteed by the mask), the 3 other categories remain (8 failures) |
| What the constrained regime proves (and does not prove) | proves that the mask keeps its guarantee (even with random weights, `TestConstrainedDecoding`); proves NOTHING about what the model has learned — free = what the model knows, constrained = what the sampler guarantees |
| Why this gap precisely there | grammar/sizing = local regularities, already learned at >99.9%; uniqueness of cards = combinatorial constraint on a state that accumulates — not explicitly represented in the architecture |
| Verdict | **84.88%** remains the main result; real limit of the model on a combinatorial constraint, not a measurement artefact — figure reported as it is |

