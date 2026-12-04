# Adding a probe

This repository has two probes today: the preflop hand-strength probe
(`pokerlm/eval.py`, chapter 7) and the postflop probe (`pokerlm/postflop.py`,
chapter 8). This guide derives the structure of a new probe from those two
— it describes nothing that does not already exist in the code.

## Where the code lives

- **Preflop probe** — `pokerlm/eval.py`: `probe_prompts()` (builds the
  prompts), `probe_hand_strength()` (aggregates into `P(aggressive)` per hand),
  `format_probe()` (computes the Spearman correlation and formats it).
- **Postflop probe** — `pokerlm/postflop.py`: `board_prompts()` (builds
  the prompts with a board), `interaction_2x2()` (the generic 2×2 protocol,
  reused by all the postflop probes), `rank_interactions()` /
  `suit_grid()` / `straight_interactions()` (one function per probed
  dimension), and their associated `format_*()`.

A new postflop probe that follows the same 2×2 protocol does **not** need
to rewrite `interaction_2x2()` — it passes it its own cell-selection
function (see `keep_rainbow_board()` / `_keep_suit_cell()` for
examples) and merely formats the result.

## How it is wired into the CLI

The two probes are **not** wired into `make` in the same way — check
before assuming either for a new probe:

- **Preflop probe**: it is an **option** of the `eval` subcommand
  (`add_eval_arguments()` declares `--probe` in `pokerlm/eval.py`, mounted
  in `__main__.py`). `make eval` (`python -m pokerlm eval $(ARGS)`) therefore
  triggers it through `make eval ARGS=--probe`.
- **Postflop probe**: it is a **subcommand in its own right**,
  `python -m pokerlm postflop` (declared in `__main__.py` via
  `add_postflop_arguments()` / `from .postflop import run`). There is
  **no** `make postflop` target — it is invoked directly,
  `python -m pokerlm postflop --sections rank --context limp …` (see the
  ```console``` blocks of `docs/8-what-it-sees-of-the-board.md` for real
  calls).

A new probe takes one of the two patterns according to its nature: a
variant of the same protocol (a new option of an existing probe) or a
genuinely new axis of analysis (a new subcommand, as `postflop` is
with respect to `eval`).

## What a probe must produce

The four requirements below are not a matter of style: they are
what `tests/test_eval.py` and `tests/test_postflop.py` check
mechanically on the two existing probes.

1. **A distribution function as a parameter, never a hard-coded model.**
   `probe_hand_strength(prob_fn, hands=...)` and `interaction_2x2(prob_fn,
   ...)` both take a `Callable` (`prob_fn` / `model_prob_fn`) that
   turns prompts into probability distributions. This is what
   lets the tests inject a **fabricated** distribution, whose expected
   answer is known in advance, without ever loading a checkpoint.
2. **Witness cases with a known answer, on the same code path as the real
   model.** At least three: a distribution perfectly correlated
   with the signal sought (expected rho/interaction at ±1 or a clear planted
   value), an **inverted** one (the sign must show — this is the witness
   most often forgotten), and an unrelated one (noise, close to zero). The
   existing probes have respectively three (preflop,
   `test_witness_the_probe_sees_a_perfect_correlation` /
   `..._an_inverted_sign_is_seen` / `..._no_link_does_not_produce_a_correlation`)
   and four (postflop: rank, flush, constant, inverted sign — see
   `tests/test_postflop.py::test_witness_*`).
3. **`[BOS]` first, checked — never assumed.** Every prompt construction
   goes through `encode_prompt()` (never a direct call to the tokenizer),
   and a dedicated test checks that the first identifier is 1 on the
   prompts the probe actually produces
   (`test_the_prompt_starts_with_bos_and_does_not_end_with_eos`,
   `test_every_produced_prompt_has_bos_first_and_zero_unk`). See
   `PITFALLS.md` — it is the most costly pitfall in the repository.
4. **An orientation guard if the probe depends on who speaks first.**
   Preflop and postflop do not have the same first actor (SB preflop,
   BB postflop) — a probe written with the wrong convention would measure
   the opposite of what it thinks it measures, with no visible error. Each probe
   checks this assumption **on the data**, rather than assuming it:
   `check_sb_acts_first()` on the preflop side, `check_bb_acts_first()` /
   `check_bb_acts_first_turn()` on the postflop side, each tested against a
   known fixture and against a fabricated result that must be detected
   (`test_check_bb_acts_first_detects_a_fabricated_result`).

Beyond these four points, a formatted output (`format_probe()`,
`format_rank_interactions()`, …) remains useful for human readability and
for illustrating the probe in a chapter — but if the command block that
illustrates it goes into `docs/*.md`, it must be **deterministic** (fixed seed)
to remain replayable by `make check` (see the `--seed` convention,
documented in `pokerlm/checkdocs.py`).

See also [`PITFALLS.md`](PITFALLS.md) for the pitfalls already met while
building the two existing probes — most of them would apply just as
well to a new one.
