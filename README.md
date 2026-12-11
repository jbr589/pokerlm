# pokerlm

A small poker language model (a transformer written from scratch) with its data pipeline, probes and an interactive table, explained chapter by chapter.

## Why

Poker is not the point of this repository. It is the **pretext**: a language formal enough that what a model has
learned can be checked mechanically, and small enough that an entire transformer (tokenizer, embeddings, attention,
training, generation) fits on a consumer graphics card and can be read in an evening. The deliverable is as much the
**documentation** as the **model**: ten chapters in which every claim is backed by a command that was actually run.
The `console` blocks of those chapters are replayed by `make check` and compared with the recorded output, as far as their
prerequisites are present; the figures of the measurement files under `data/` are recomputed from committed journals by
separate commands that `make check` does not run (see "What `make check` replays, and what it does not" below).

Concrete result, obtained and verified on this repository (reference checkpoint `pokerlm-reference.pt`,
2,737,536 parameters, 59,966,536 tokens seen):

| Measure | Value | Reference |
|---|---|---|
| Final validation loss | **1.2506** nats | unigram baseline: 3.9116 nats |
| Mechanical validity of generated hands | 84.88% (free) / 99.92% (constrained) | full CPN grammar |
| `bench_easy` (52 handwritten situations) | 14/52 | "always fold" baseline: 16/52 |
| Hand-strength probe (Spearman rho, 169 preflop hands) | **+0.9100**, p ≈ 1e-65 | 0 = no structure |
| Embedding cosine, cards of the same rank | **+0.933** | against +0.393 for two arbitrary cards |

**Read the validation loss with this caveat.** The checkpoint was trained and the figures above were measured on the
original split of the corpus, made by file, in which 64.03 % of the validation deals have a confirmed twin in the
training set (see "Limitations" and `data/acpc-overlap/RESULTS.md`). The corpus is now split by match number, with no
shared deal, but the checkpoint was not retrained: the validation figure is not a measure on deals the model has never seen.

The first figure says the model clearly learned a structure of the game; the third says, just as honestly, that on a
bench of 52 handwritten situations it names the expected kind of action less often (14/52) than an agent that always
folds would (16/52). That is a score on situations, not a duel: played head to head on duplicated deals, PokerLM beats
an agent that always folds by +70.60 BB/100 [+69.30, +71.80] (see "How do Claude models fare against PokerLM?"
below). Both are true at the same time, and chapter 7 explains why this is not a contradiction.

## Install

```sh
python -m venv .venv && . .venv/bin/activate
pip install pokerlm
```

The package requires Python 3.11 or later. The base package needs PyTorch, `tokenizers` and NumPy. On a machine without a GPU, `pip install pokerlm
--extra-index-url https://download.pytorch.org/whl/cpu` pulls the CPU-only PyTorch wheel instead of the CUDA one.
Two extras exist: `pokerlm[test]` (pytest) and `pokerlm[llm]` (the `anthropic` client, for the league and
flush-corpus commands that call remote model APIs).

## Quick start

Runs as-is after the install above, without cloning this repository and without any checkpoint:

```sh
python -m pokerlm tokens "[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Ah Ad [PREFLOP] r 2.5 x f f"
python -c "import numpy as np; from pokerlm.equity import card_index, eval7; score = lambda hand: eval7(np.array([[card_index(c) for c in hand.split()]]))[0]; print('royal flush beats a full house:', score('Ah Kh Qh Jh Th 2c 3d') > score('As Ad Ac Ks Kd 2c 3d'))"
```

The first command prints the token table of a hand written in the notation the model reads (bet sizes are rounded
into buckets by the tokenizer); the second compares two seven-card hands with the pure-Python evaluator.

Everything that needs the trained weights (`inspect`, `sample`, `eval`, `postflop`, `ui`) takes
`--checkpoint <file>`: see "Reference checkpoint" below.

## The documentation

Each of the ten chapters starts from the previous one:

0. [`docs/0-the-data.md`](https://github.com/jbr589/pokerlm/blob/main/docs/0-the-data.md): where the hands come from, why heads-up, why the split is made by match number and not by file or by hand.
1. [`docs/1-the-language.md`](https://github.com/jbr589/pokerlm/blob/main/docs/1-the-language.md): the CPN notation, the bucketed tokenizer, the closed vocabulary.
2. [`docs/2-embeddings.md`](https://github.com/jbr589/pokerlm/blob/main/docs/2-embeddings.md): the embedding table, from initial isotropy to rank clustering at full scale.
3. [`docs/3-attention.md`](https://github.com/jbr589/pokerlm/blob/main/docs/3-attention.md): Q/K/V, the causal mask, specialised heads.
4. [`docs/4-the-block.md`](https://github.com/jbr589/pokerlm/blob/main/docs/4-the-block.md): residuals, LayerNorm, MLP: what breaks when each is removed.
5. [`docs/5-training.md`](https://github.com/jbr589/pokerlm/blob/main/docs/5-training.md): honest training: separate validation split, unigram baseline, token budget.
6. [`docs/6-generation.md`](https://github.com/jbr589/pokerlm/blob/main/docs/6-generation.md): autoregressive generation, constrained decoding, mechanical validity checker.
7. [`docs/7-what-it-learned.md`](https://github.com/jbr589/pokerlm/blob/main/docs/7-what-it-learned.md): the hand-strength probe, the `bench_easy` verdict.
8. [`docs/8-what-it-sees-of-the-board.md`](https://github.com/jbr589/pokerlm/blob/main/docs/8-what-it-sees-of-the-board.md): the postflop probe.
9. [`docs/9-playing-against-the-model.md`](https://github.com/jbr589/pokerlm/blob/main/docs/9-playing-against-the-model.md): the playable table, a laboratory instrument rather than an opponent.

Plus a self-contained HTML atlas, [`docs/atlas.html`](https://github.com/jbr589/pokerlm/blob/main/docs/atlas.html)
(no network request, openable from `file://`). The pitfalls met while writing the chapters are in
[`PITFALLS.md`](https://github.com/jbr589/pokerlm/blob/main/PITFALLS.md); adding a probe is described in
[`GUIDE-PROBE.md`](https://github.com/jbr589/pokerlm/blob/main/GUIDE-PROBE.md).

## Architecture

- `pokerlm/lang/`: the notation, the bucketed tokenizer and the closed vocabulary.
- `pokerlm/data/`: the corpus builder (PHH hand histories to training lines).
- `pokerlm/model.py`, `pokerlm/train.py`, `pokerlm/sample.py`: the transformer, its training loop and generation.
- `pokerlm/eval.py`, `pokerlm/postflop.py`, `pokerlm/validity.py`, `pokerlm/bench/`: probes, validity checker and handwritten benchmarks.
- `pokerlm/table/`, `pokerlm/ui/`: the no-limit heads-up engine and the local web table.
- `pokerlm/league/`, `pokerlm/llm/`, `pokerlm/flushcorpus/`: the multi-model league (with three rule-based opponents) and the flush-targeted corpus.
- `pokerlm/weightedit/`: the harness of the weight-editing experiment (sets, oracle, budget meter, arms, decision rule).
- `pokerlm/exploit/`: the harness of the exploitation experiment (rule-based bots, overlay, sheets, audit, verdict). Like
  `pokerlm/weightedit/`, it is in the repository but not in the wheel nor in the source distribution.
- `pokerlm/distill/`: the harness of the distillation experiment (adapter to an external solver, targets, the student
  that trains one matrix, the campaign and its descriptive tables). Like `pokerlm/weightedit/`, it is in the repository
  but not in the wheel nor in the source distribution.
- `pokerlm/benchhu/`: the heads-up decision benchmark `bench-hu-v1` (protocol checks, diagnostics, paired reads, decision
  table). Same status: repository only.
- `pokerlm/betenc/`: the bet-encoding experiment (the strategic cost of a collision between bet amounts). Same status:
  repository only.
- `pokerlm/paired.py`: the paired difference between two league runs (`python -m pokerlm paired-report`).
- `pokerlm/checkdocs.py`: the gate that replays every `console` block of `docs/*.md`.
- `eval/`: the C 7-card hand evaluator (see below).

## How do Claude models fare against PokerLM?

`python -m pokerlm league` plays language models against PokerLM on duplicated deals (the same deal twice, seats
swapped, which reduces the variance due to the cards without removing it: the cards are balanced between the two
players, but the same deal can end as a small pot in one orientation and as an all-in in the other). The same protocol was run in December 2026 with two Claude
models, `claude-haiku-4-5` and `claude-opus-4-8`, without any reasoning setting and on the frozen league prompt,
against PokerLM and against two free opponents: 750 duplicate pairs (1,500 hands) per cell. Net BB/100 of the row
player, with its 95 % bootstrap interval:

| Player | vs PokerLM | vs an agent that always folds |
|---|---|---|
| `claude-haiku-4-5` | -26.83 [-79.70, +27.07] | +55.50 [+53.20, +57.90] |
| `claude-opus-4-8` | +3.40 [-55.37, +61.23] | +65.40 [+63.50, +67.10] |
| PokerLM | n/a | +70.60 [+69.30, +71.80] |

Against PokerLM, neither Claude model is distinguishable from break-even, and the two are not distinguishable from each
other: "inconclusive" means the sample cannot tell (the smallest gap it can resolve is about 83 BB/100 for Opus vs
break-even and about 104 for the gap between the two models), not that they are equal. Of the four comparisons registered before the campaign, only PokerLM beating the always-fold agent holds
after the Holm correction. This remains a bench against a weak opponent, with one prompt and one configuration, not a
measure of strength at poker.
[`data/claude-bench/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/claude-bench/RESULTS.md) has the
protocol, the full matrix, the limits and the commands that reproduce every figure without any key. An exploratory
extension (`data/claude-bench-x/`), decided after these results had been read, played 1,500 more pairs of
`claude-opus-4-8` against PokerLM: pooled with the 750 above, +29.32 BB/100 [-4.40, +63.08], still not distinguishable
from break-even, and not a primary result.

What these intervals are, and are not. The 95 % intervals are bootstrap percentiles over pairs, individual to each
cell; the two-sided p-values count the resamples on either side of zero, which is an approximation and not an exact
test, and the Holm correction applies inside the family of comparisons fixed before the campaign. The smallest
detectable gaps quoted above are projections at 80 % power from the observed standard error: neither a bound on the
true effect nor a guarantee of power for the whole decision. Several cells share seeds, so they are not independent
repetitions. To compare a **new** model with the reference checkpoint, do not compare two intervals of levels: play it on
the same adversaries and the same seeds and run
`python -m pokerlm paired-report <dir> --reference <dir_ref>`, which prints the interval of the **paired difference**,
its Holm-adjusted p-value and its minimum detectable difference next to the individual intervals (it stops if an
adversary or a seed is missing).

## How does PokerLM fare against rule-based opponents?

Three fixed, public rule sets play PokerLM on duplicated deals: `tight-passive`, `tight-aggressive` and `maniac`
(`pokerlm/league/rulebots.py`: a frozen preflop hand table, then the equity of the hand against a random hand compared
with the pot odds; no model, no network). The protocol, the parameters and the analysis were pre-registered before any
pair was played, and the result is published as it came out: 2,000 duplicate pairs per opponent, net BB/100 of
PokerLM with its 95 % bootstrap interval, Holm correction over the three profiles.

| Opponent | PokerLM BB/100 | Holm p | Reading |
|---|---|---:|---|
| `tight-passive` | -16.61 [-44.24, +11.28] | 0.241 | inconclusive gap |
| `tight-aggressive` | -95.90 [-141.86, -51.12] | 0.001 | PokerLM loses |
| `maniac` | -266.86 [-363.73, -166.59] | 0.001 | PokerLM loses |
| an agent that always folds (control) | +71.78 [+71.10, +72.45] | n/a | inside the expected range |

PokerLM loses clearly to the two aggressive rule sets. Against `tight-passive` the sample cannot tell whether it is
ahead, behind or level: a real gap below about 39 BB/100 could go unnoticed. These are three hand-written rule sets
that never adapt to their opponent, not a ranking of poker strength: the three share one decision engine, and their
opening ranges, bluff frequency and bet sizes change together, so two losses to aggressive profiles do not isolate
aggression as the cause. The `bench_easy` score (14/52) does not predict these duels. For a new model, compare it with
this campaign through `paired-report` rather than by comparing intervals of levels (see above).
[`data/rule-bots/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/rule-bots/RESULTS.md) has the protocol,
the limits and the commands that reproduce every figure without any key. The same opponents can be played by hand at
the local table: `python -m pokerlm ui --opponent tight-aggressive` (no checkpoint needed).

## Can one weight matrix be edited to correct a defect?

The reference model has a measured preflop defect: heads-up at 200 BB, facing a raise of more than 30 BB with a weak hand
that is priced out of the pot, it often does not fold. A pre-registered experiment compares two ways of correcting it at
the same FLOPs ceiling: a **direct edit of one weight matrix** (the `fc2` of one block, a closed-form update, every other
tensor identical to the bit) and **fine-tuning** of all parameters. The rule, the sets and the thresholds were written
before any run, and the sealed test set was read once per arm and seed for the verdict.

The rule returned `E_wins`, in the sense "the edit passes and fine-tuning does not". It does **not** say that the edit
corrects the defect better, and on that question fine-tuning is far ahead:

| | edit | fine-tuning |
|---|---|---|
| mean gain in target score on the sealed set (3 seeds; reference 0.102) | +0.430 | +0.898 |
| hard vetoes on collateral damage raised | none | 2 of 4 (validation loss, KL to the reference) |

Fine-tuning is set aside by those vetoes: its validation loss degrades by 0.0207 nats per token against a margin of 0.0200,
a narrow miss. The configuration of fine-tuning was picked on a selection set by a rule that kept the most damaging of three
configurations that passed there, so the verdict depends on that choice, and the report says so. The validation hands
behind those two vetoes are the ones the grid read to choose each configuration (the set O as well, for the KL veto): the
0.0207 is not a replication on new hands of the 0.0191 seen at selection, and **the vetoes are not an independent
validation**. The KL veto is raised because non-inferiority is not shown, not because its 0.0429 exceeds its margin of
0.0500. Exploratory runs after the
verdict (not part of it) fine-tune only the one matrix and get a similar gain (+0.895) with a fraction of the damage (loss degradation 0.0048 nats per token against 0.0207). Limits: one
defect, preflop heads-up at 200 BB, an oracle that is the equity against a random hand (not a solver), a model of 2.7
million parameters, three seeds, a 52-situation bench that is out of distribution. The edited weights are not published.
[`data/weight-edit/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/weight-edit/RESULTS.md) has the protocol,
the hashes of the pre-registration and of the sealed set, the limits and the commands that reproduce every figure without any key.

## Can a bounded overlay exploit a known opponent?

A second pre-registered experiment, published in 0.1.4, asks whether the output distribution of the reference
checkpoint can be shifted by a small, bounded overlay (a mixture whose total variation to the reference is at most 0.1,
with no learned weight) towards the profile of a known rule-based opponent, and whether that wins more against it.
The verdict rule, the sizes and the thresholds were fixed before any measurement pair was played, and the result is
negative, published as such: **`below_threshold`**. No training profile is a winner (a Holm-significant gain *and* a
Holm-significant contrast against a placebo sheet): the estimated gains are +4.25 (`tight-passive`, Holm p 0.0654),
-0.12 (`tight-aggressive`) and +0.49 (`maniac`) BB/100, against the 20 BB/100 the overlay was designed to reach. No cell
among the 14 of the safety family is significantly negative, with a safety MDE of 23.04 BB/100: that is **not** a proof
of the absence of harm, and the overlay moves the action distribution very little (mean total variation at most
0.0107 on the evaluable cells). On one discarded profile the overlay never fires, on the other it fires on about a
quarter of the decisions and moves each by a hair. The experiment tests the use of a sheet that is given, not the
discovery of an unknown opponent online.

What is published: the code (`pokerlm/exploit/`), the pre-registration, the frozen configuration, the sheets, the
per-pair scores, the manifests, the reports, the committed samples and the tests, in full, under `data/exploit/` and
`tests/test_exploit_*.py`. They are in the repository, **not** in the wheel nor in the source distribution. What is not
attested publicly: the chronology (freeze, then holdout sheets, then measurement) rests on the private forge, and this
repository holds one commit per version, so it carries no public timestamp of the order in which these files were
written. A post hoc control ties each journal to the sheet it used; it does not date anything.
[`data/exploit/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/exploit/RESULTS.md) has the protocol, the
limits, "Publication (0.1.4)" and the commands that reproduce every figure without any key.

## Can an equilibrium solver be distilled into one weight matrix?

On a narrow slice of the game (turn and river, heads-up, 200 BB, pots of 20 to 80 BB), can the reference model be brought
closer to the strategy of an equilibrium solver by training **one weight matrix** (the `fc2` of one block, every other
tensor identical to the byte), at an acceptable price for the rest of its behaviour? The experiment was pre-registered
and is an imitation test of a solver, not a claim about playing strength. The solver, TexasSolver (AGPL-3.0), is cited
by its pinned commit and is neither redistributed nor linked: this repository holds only an adapter.

The pre-registered decision function returned **`pass`**: on sealed boards, at the tier of 1,000 training trees, the
three students reduce the KL to the solver's strategy by 57.9 % against the reference (`R` = 0.5788, 95 % interval
[0.5680, 0.5897]), and none of the five vetoes is raised. In the words of the report: "the pre-registered claim "C1 and
no veto" holds on the imitation of the solver; nothing more is claimed." What it does not say, from the same report: it
is **not** evidence of better play (the league against five rule-based opponents and the duels against the reference
show no distinguishable difference, an "inconclusive gap" and never "equal"); a coarse base with no model at all
already reduces the KL by about 51 % on its own, and the gain beyond it is 0.135; the gain is uneven (nothing measurable
facing a raise); and only one tier of training trees was read.

Limits: the target is the equilibrium of a sub-game against ranges derived from the reference model itself, **not** a
global equilibrium; one slice, one model of 2.7 million parameters, three training seeds; the sizes the model can name
are the 16 bucket tokens. The trained weights, the solver targets and every output of the solver are **not** published.
The league journals and the journals of the loss breakdown (`data/distill/league/` and `data/distill/loss-dev/`,
87.4 MB and 9.7 MB) are not in this repository either: they can be regenerated, and `league --verify-journals` and the
reading of the loss breakdown need them, so those two checks cannot be run from a clone.
[`data/distill/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/distill/RESULTS.md) has the protocol, the
tables, the limits and the commands. Four of its tables replay from a clone without a key, a network, a checkpoint or
those journals, and print what is committed:

```sh
python -m pokerlm.distill.descriptive categories --repo . | cmp - data/distill/categories.json
python -m pokerlm.distill.descriptive novelty --repo . | cmp - data/distill/novelty.json
python -m pokerlm.distill.descriptive duels --repo . | cmp - data/distill/duels.json
python -m pokerlm.benchhu reads show --reads data/distill/bench-reads.jsonl
```

The first three are silent when the files are identical; the fourth lists the registry of reads of the benchmark below.
Regenerating the targets needs the solver built again from source (about 19 hours of solver time) and is described in
"Reproduce" of that report.

## What does the heads-up decision benchmark see?

`bench-hu-v1` is a benchmark written to measure, on the same models, three things that are never aggregated: imitation
fidelity (the gap to a solver's target), costly decisions (a lot of diagnostic situations) and duel loss (the paired gain
in BB/100 against the reference). It is secondary and exploratory with respect to the distillation verdict. It has no
report of its own: its protocol and freeze are under `data/bench-hu-v1/`, and its readings on the distilled models are in
the "Bench HU v1" section of the distillation report.

The reading, in the words of that report: "The bench thus sees the same as the league: no distinguishable difference in
play between the students and the reference." Every cell is **under-powered by design**: an interval that contains 0
reads "no difference seen", never "no difference". On the reserved test lot the reference was not read, so there is no
paired gain per opponent there; the only paired quantity is the duel against the reference, and the report says that it
"is consistent with a gain of a few BB/100 and with none; it is not evidence of a gain". The stage-0 reading of the
decision table points at the encoding of the bet sizes (see the next section): "The decision `d` is therefore EXPECTED,
and the table cannot tell a mild encoding loss from a severe one"
([`data/bench-hu-v1/DECISION-STAGE0.md`](https://github.com/jbr589/pokerlm/blob/main/data/bench-hu-v1/DECISION-STAGE0.md)).
The journals of the follow-up are not in the repository. Two checks need nothing but the repository:

```sh
python -m pokerlm.benchhu verify --protocol
python -c "from pokerlm.benchhu import decide; print(decide.decide_stage1({'train_fit': 'good', 'reserved_fit': 'good', 'duel_gain_null': True}, lock={}))"
```

The first compares the written protocol with the constants of the code; the second prints the stage-1 decision for the
labels the distillation report gives (branch `c`, no escalation required, which is the report's own reading of those
labels and not a rule of the protocol).

## Does a collision between bet amounts cost anything?

The tokenizer rounds a bet to one of 16 bucket tokens, so two different raw amounts can give the same context. This
pre-registered experiment (D5) asks what such a collision costs in strategy on the turn and the river, facing a first
bet, with pots of 20 to 80 BB, by solving the same root at two raw amounts and comparing the cost. The verdict is
**`indeterminate`**, cause **`strong-mute`**, scope `turn+river`: the instrument is declared mute on its strong witness (the
same root solved at bets of 33 % and 100 % of the pot): none of its 12 roots reaches the pre-registered level of 0.605 BB per
decision, so by the written rule it cannot certify an absence of cost. The report is explicit: "It does **not** say that
collisions are harmless, and it does not say that they are costly." Descriptively, and outside the verdict rule, the
95 % interval of `K_floor` (0.00572 [0.00324, 0.00823] BB/100 per player) lies entirely below the pre-registered level
`TAU` of 5.0 BB/100, which is **not** a `no-go`; and the point estimate is only 1.35 times the share that the instrument's
own noise contributes (0.0042 BB/100).

Limits: turn and river facing a first bet only (not preflop, flop, nor decisions facing a raise); `K` is a floor on the
range side; the corpus is not the engine; the solver stops at a tolerance far above the costs measured; nothing here
opens or closes preflop work. No raw solver output is published, only numeric summaries per pair and fingerprints.
[`data/bet-encoding/d5/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/bet-encoding/d5/RESULTS.md) gives
the figures and the commands (`d5 population`, `d5 decide`, `d5 report`); they need the work directory of the run and the
built corpus, which are not in the repository, so the committed `decision.json` and `report.json` can be read but not
recomputed from a clone.

## What `make check` replays, and what it does not

The gate reads **only `docs/*.md`**: not this README, not the measurement files under `data/`. What it prints is a count
of verified and skipped commands, and that count depends on which files are present. Measured with
`python -m pokerlm check-docs` on a checkout that holds the reference checkpoint but no built corpus (80 `console`
commands, 0 divergences), the claims of the repository fall into four groups:

1. **Recomputed from committed journals or committed JSON files, not replayed by the gate.** The figures of the
   measurement files under `data/` are recomputed from the committed journals by separate commands that need no key and
   no network (`league --report <dir>`, `league --verify-journals <dir>`, the report modules of `weightedit` and
   `exploit`). The descriptive tables of `distill` are recomputed from committed JSON files, not from journals.
   `make check` does not run any of them, so a figure in those files could drift from its journal or its JSON file
   without the gate failing.
2. **Replayed with the weights.** With `checkpoints/pokerlm-reference.pt` present, the gate verifies 45 commands; with
   `--skip-requires` (the `make check-ci` target) it verifies 21.
3. **Skipped for lack of a published artefact**, each with an explicit `SKIP` line that does not fail the gate: 35
   commands (a corpus that is not versioned, demonstration checkpoints, the training logs of the reference checkpoint).
4. **Only described**: prose, commands too long or too variable to be admissible in a `console` block, and every
   measurement that played against remote models or needed a key.

A hash that matches confirms the bytes, not the date of their first examination.

## The C evaluator

Some measurements (showdown correctness, the flush corpus) rely on a 7-card evaluator written in C under `eval/`,
used as a second, independent referee. The Python wheel does not ship the shared library; the source distribution
and a clone carry the C sources (see [`eval/README.md`](https://github.com/jbr589/pokerlm/blob/main/eval/README.md)).
Build it with a C compiler and `make`:

```sh
make -C eval libpokereval.so      # or: make lib
```

`pokerlm.eval7_c` looks for the library in `$POKER_EVAL_DIR`, then in `eval/` at the root of the repository. Without
it, the tests that target it are reported as skipped with a message that says what to run, and
`pokerlm.equity.eval7` (pure Python) serves as the fallback.

## Reference checkpoint

The checkpoint is **not** in the repository nor in the wheel. It is published as an asset of the `v0.1.0` release,
uploaded right after the release is created (the download below fails in the short window before that): the weights
alone (no optimiser state), 10,965,767 bytes.

```sh
mkdir -p checkpoints
curl -L -o checkpoints/pokerlm-reference.pt \
  https://github.com/jbr589/pokerlm/releases/download/v0.1.0/pokerlm-reference.pt
echo "264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d  checkpoints/pokerlm-reference.pt" | sha256sum --check
```

Provenance: the file is produced by the command of this repository
`python -m pokerlm export-weights --checkpoint runs/20260730-172646/best.pt --out checkpoints/pokerlm-reference.pt`;
the source `best.pt` was trained by `python -m pokerlm train` on the data described below. SHA-256 and size are the
ones to check before use. `pokerlm` loads checkpoints with `torch.load(..., weights_only=True)`, which refuses arbitrary pickled objects; still, only use a file whose sum matches.

With the checkpoint in `checkpoints/`, a clone replays the `console` blocks of the documentation whose prerequisites are
present (45 of 80, see "What `make check` replays, and what it does not"); the others are skipped, with a message, for
lack of the corpus, of demonstration checkpoints or of the training-run artefacts (`metrics.csv`, `summary.json`),
which are not published:

```sh
git clone https://github.com/jbr589/pokerlm && cd pokerlm
make -C eval libpokereval.so
uv sync --locked --extra test        # torch is resolved on the CPU index
uv run make check                    # pytest + replay of every console block of docs/*.md
```

`make check-ci` is the same gate without the checkpoint, the corpus and a GPU: it is what the CI of this repository
runs.

## Data and credits

The training corpus is derived from *A Dataset of Poker Hand Histories* (PHH Dataset, including Annual Computer
Poker Competition hand histories) by Juho Kim (University of Toronto; GitHub organisation
uoftcprg), <https://zenodo.org/records/17136841>, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes were made: the published checkpoint is a model
trained on a subset (the ACPC 2009 hands) converted to this repository's notation, on the original split by file
(see "Limitations"). The reference checkpoint is a derivative of that
dataset and is distributed under the same attribution requirement (see [NOTICE](https://github.com/jbr589/pokerlm/blob/main/NOTICE)).
The raw corpus (the PHH Dataset archive, about 20 GB; the 2009 subset used here is about 1.2 GB once extracted) is
not in this repository; chapter 0 explains how to regenerate the training files.

The reports and logs under `data/token-maxing/` (a league of remote language models against PokerLM and two free
witnesses, a flush-targeted situation corpus), `data/claude-bench/` and `data/claude-bench-x/` (the Claude models above), `data/rule-bots/` (the rule-based
opponents), `data/weight-edit/` (the weight-editing experiment), `data/exploit/` (the exploitation experiment),
`data/acpc-overlap/` (the overlap between the splits), `data/distill/` (the distillation experiment), `data/bench-hu-v1/`
(the heads-up decision benchmark), `data/bet-encoding/` (the bet-encoding experiment) and
`data/anti-flush-blindness/` are outputs of the commands recorded in
their reports, with the exceptions stated there: some logs (for instance `data/token-maxing/PILOT-league.md`) come from a
harness that is not versioned, as the report itself says. The language models' answers are third-party generated text.

## Limitations

- The model is a **weak poker player**: `bench_easy` 14/52, below the "always fold" baseline (16/52) on that bench of
  situations (not a duel: head to head, it beats an agent that always folds). The league ranking and the Claude bench
  measure how much a weak opponent can be exploited, not strength at poker in general.
- The Claude bench is one prompt, one configuration and one run of 750 pairs per cell: the detectable gap
  (80 % power) is about 83 BB/100 for Opus vs break-even and about 104 for the gap between the two models; a smaller gap
  can easily go unnoticed, and the absence of a significant result does not prove equality. An API model is not
  deterministic, so a new run will not match its lines to the byte.
- The rule-based campaign is one checkpoint at one temperature against three fixed rule sets, 2,000 pairs each; the
  maniac cell swings a lot from pair to pair, so the size of that loss is poorly known even though its sign is not. The
  three rule sets share one decision engine, so the campaign does not identify aggression as the cause of the losses.
- The weight-editing experiment covers one defect, preflop heads-up at 200 BB, with an oracle that is not a solver, one
  model of 2.7 million parameters and three seeds. Its `E_wins` verdict means "the edit passes and fine-tuning does not",
  not "the edit is better": fine-tuning gains more on the target and is set aside by vetoes, with a configuration whose
  selection the verdict depends on. The vetoes use the validation hands that the grid read to select the configuration:
  they are **not an independent validation**.
- The exploitation experiment is a negative result (`below_threshold`) on three training bots and two discarded
  profiles; its safety statement is a bound on what was measured (23.04 BB/100), not a proof that the overlay is
  harmless. It tests the use of a sheet that is given, not the discovery of an unknown opponent. Its chronology (freeze,
  then holdout sheets, then measurement) is attested by the private forge only, and this repository carries no public
  timestamp of it.
- The distillation experiment is one slice (turn and river, heads-up, 200 BB, pots of 20 to 80 BB), one tier of
  training trees and three seeds; its `pass` is about imitating a solver whose ranges come from the reference model, not
  about playing better (the league and the duels show no distinguishable difference). Its solver targets, the trained
  weights and the league and loss-breakdown journals are not published, so the replay of the league and the reading of
  the loss breakdown cannot be run from a clone.
- For the distillation, the heads-up benchmark and the bet-size encoding, the chronology of the pre-registrations and
  the tags or commits that their reports cite are attested by the private forge only: they are not in the public
  history. What a clone can check are the recorded SHA-256 fingerprints (`frozen.toml`, the `*.sha256` files,
  `manifest.json`), not the dates.
- The heads-up decision benchmark is under-powered by design: an interval that contains 0 reads "no difference seen". Its
  reserved test lot has no read of the reference, hence no paired gain per opponent.
- The bet-encoding experiment is `indeterminate`: its instrument is mute on the strong witness, so it certifies neither
  that collisions between bet amounts are harmless nor that they are costly; it covers turn and river facing a first bet
  and nothing else.
- **The reference checkpoint was trained on an ACPC split that shared deals between `train`, `val` and `test`.** The
  original split gave each file to a split on its own, but the files of one match number replay the same deals under
  every pairing, and the two directions of a match replay the same cards: 64.03 % of the validation deals and 61.15 % of
  the test deals had a confirmed twin in `train` (`data/acpc-overlap/RESULTS.md`). The corpus is now split by match
  number (0 shared deals), but the checkpoint was **not retrained**: its published validation loss and the evaluation
  figures computed on that split are kept as they were, attached to the original split (`--legacy-split`), and are not
  measures on unseen deals. The duels are played on deals generated from seeds, not on the validation or test files.
- The duplicate-pair protocol reduces the variance due to the cards; it does not remove it, and the cells of a campaign
  share seeds, so they are not independent repetitions. Intervals, p-values and minimum detectable differences are
  approximations (see "How do Claude models fare against PokerLM?").
- It was trained on heads-up no-limit cash hands only; other formats are out of its vocabulary or untested.
- The reference checkpoint was trained once, on one machine (a consumer GPU); there is no seed-to-seed variance study.
- The playable table is a laboratory instrument bound to `127.0.0.1`, not a production server.
- Measurements and figures are those of the documentation at the time of the release; the `console` blocks are replayed
  by `make check` as far as their prerequisites are present (see above), and nothing is guaranteed on other hardware or
  library versions.
- The public history holds **one commit per version**, not the development history; statements in the reports about
  commit order, `git diff` output or commit timestamps refer to the private development history and cannot be
  verified here.

## Language and contributions

Everything is in English, except the following, kept verbatim in French so that results stay
reproducible.

- The frozen prompts sent to the language models: `pokerlm/league/prompt.py`, `_FORMAT_REMINDER` in
  `pokerlm/league/agents.py`, and `pokerlm/flushcorpus/generate.py`.
- The corpus category table `_CATEGORY_CLASS_COUNTS` in `pokerlm/flushcorpus/label.py`, and the `category` field it
  fills.
- Recorded data, never rewritten: everything under `data/token-maxing/league/` and `data/token-maxing/runs/`,
  `data/token-maxing/flush-corpus.jsonl`, the journals, manifests and ledgers of `data/claude-bench/` and
  `data/claude-bench-x/` (the manifests
  hold the frozen French prompt; the language models' answers in the journals are third-party generated text),
  everything under `data/anti-flush-blindness/league-after/` (manifests and
  logs; the logs are recorded command output, whose first three lines are French), and
  the `out_dir` of the recorded `summary.json` files, which holds the former directory name (explained in
  `data/anti-flush-blindness/REPORT-training.md`).
- The test fixtures that mirror these frozen strings: the category names in `tests/test_flushcorpus_label.py` and a
  fragment of the system prompt in `tests/test_league_integrity.py`.

This is a mirror repository: contributions are reviewed and ported by hand. Issues are welcome;
pull requests are read but not merged as such, and a change that is accepted lands in a later release.
Security reports: see [SECURITY.md](https://github.com/jbr589/pokerlm/blob/main/SECURITY.md).

## License

Apache License 2.0, see [LICENSE](https://github.com/jbr589/pokerlm/blob/main/LICENSE) and [NOTICE](https://github.com/jbr589/pokerlm/blob/main/NOTICE).
