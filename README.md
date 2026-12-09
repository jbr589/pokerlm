# pokerlm

A small poker language model (a transformer written from scratch) with its data pipeline, probes and an interactive table, explained chapter by chapter.

## Why

Poker is not the point of this repository. It is the **pretext**: a language formal enough that what a model has
learned can be checked mechanically, and small enough that an entire transformer (tokenizer, embeddings, attention,
training, generation) fits on a consumer graphics card and can be read in an evening. The deliverable is as much the
**documentation** as the **model**: ten chapters in which every claim is backed by a command that was actually run,
replayed and compared byte for byte at every `make check`.

Concrete result, obtained and verified on this repository (reference checkpoint `pokerlm-reference.pt`,
2,737,536 parameters, 59,966,536 tokens seen):

| Measure | Value | Reference |
|---|---|---|
| Final validation loss | **1.2506** nats | unigram baseline: 3.9116 nats |
| Mechanical validity of generated hands | 84.88% (free) / 99.92% (constrained) | full CPN grammar |
| `bench_easy` (52 handwritten situations) | 14/52 | "always fold" baseline: 16/52 |
| Hand-strength probe (Spearman rho, 169 preflop hands) | **+0.9100**, p ≈ 1e-65 | 0 = no structure |
| Embedding cosine, cards of the same rank | **+0.933** | against +0.393 for two arbitrary cards |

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

0. [`docs/0-the-data.md`](https://github.com/jbr589/pokerlm/blob/main/docs/0-the-data.md): where the hands come from, why heads-up, why the split is made by file and not by hand.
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
- `pokerlm/checkdocs.py`: the gate that replays every `console` block of `docs/*.md`.
- `eval/`: the C 7-card hand evaluator (see below).

## How do Claude models fare against PokerLM?

`python -m pokerlm league` plays language models against PokerLM on duplicated deals (the same deal twice, seats
swapped, so the luck of the cards cancels inside the pair). The same protocol was run in December 2026 with two Claude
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
that never adapt to their opponent, not a ranking of poker strength.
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
configurations that passed there, so the verdict depends on that choice, and the report says so. Exploratory runs after the
verdict (not part of it) fine-tune only the one matrix and get a similar gain (+0.895) with a fraction of the damage (loss degradation 0.0048 nats per token against 0.0207). Limits: one
defect, preflop heads-up at 200 BB, an oracle that is the equity against a random hand (not a solver), a model of 2.7
million parameters, three seeds, a 52-situation bench that is out of distribution. The edited weights are not published.
[`data/weight-edit/RESULTS.md`](https://github.com/jbr589/pokerlm/blob/main/data/weight-edit/RESULTS.md) has the protocol,
the hashes of the pre-registration and of the sealed set, the limits and the commands that reproduce every figure without any key.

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

With the checkpoint in `checkpoints/`, a clone replays the whole documentation, nothing skipped except the blocks
that need the corpus or a GPU, or the training-run artefacts (`metrics.csv`, `summary.json`), which are not published:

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
trained on a subset (the ACPC 2009 hands) converted to this repository's notation. The reference checkpoint is a derivative of that
dataset and is distributed under the same attribution requirement (see [NOTICE](https://github.com/jbr589/pokerlm/blob/main/NOTICE)).
The raw corpus (the PHH Dataset archive, about 20 GB; the 2009 subset used here is about 1.2 GB once extracted) is
not in this repository; chapter 0 explains how to regenerate the training files.

The reports and logs under `data/token-maxing/` (a league of remote language models against PokerLM and two free
witnesses, a flush-targeted situation corpus), `data/claude-bench/` and `data/claude-bench-x/` (the Claude models above), `data/rule-bots/` (the rule-based
opponents), `data/weight-edit/` (the weight-editing experiment) and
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
  maniac cell swings a lot from pair to pair, so the size of that loss is poorly known even though its sign is not.
- The weight-editing experiment covers one defect, preflop heads-up at 200 BB, with an oracle that is not a solver, one
  model of 2.7 million parameters and three seeds. Its `E_wins` verdict means "the edit passes and fine-tuning does not",
  not "the edit is better": fine-tuning gains more on the target and is set aside by vetoes, with a configuration whose
  selection the verdict depends on.
- It was trained on heads-up no-limit cash hands only; other formats are out of its vocabulary or untested.
- The reference checkpoint was trained once, on one machine (a consumer GPU); there is no seed-to-seed variance study.
- The playable table is a laboratory instrument bound to `127.0.0.1`, not a production server.
- Measurements and figures are those of the documentation at the time of the release; they are replayed by
  `make check`, not guaranteed on other hardware or library versions.
- The public history is a single squashed commit; statements in the reports about commit order, `git diff` output
  or commit timestamps refer to the private development history and cannot be verified here.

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
