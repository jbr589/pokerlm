# League pilot — real cost, caching decision, sizing

> **Unversioned artefact.** `data/token-maxing/pilot-league/decisions.jsonl` is not in the repository, and no command in the repository regenerates it: it was written by an external instrumentation harness (see “Method”), whereas `python -m pokerlm league` does not log usage per decision. The figures in this report are its aggregates.

> Token-maxing module, league part.
> Written on 2026-08-07 after a real run of 5 duplicate pairs (10 hands) per model, `--max-tokens`
> at its default (16), plus two targeted calibration mini-runs on the models that fall outside the format.

## Method — why an instrumentation harness

`python -m pokerlm league` was indeed run as is (same flags as requested). But
`pokerlm/league/run.py` **never writes** the per-decision `usage` to its JSONL — it logs
`usage={}` and `cost_usd=0.0` hard-coded, and only the AGGREGATE cost per model travels (through the
`on_usage` callback of `LLMAgent`) to the `BudgetTracker`, which keeps only the sum. To measure
tokens in/out **per decision**, this pilot used an external harness (outside the repository, not committed)
that patches at run time — in that process only, **no file under `pokerlm/league/**` was
modified** — `OpenAICompatClient.complete` / `AnthropicClient.complete` to log every real
network call to `data/token-maxing/pilot-league/decisions.jsonl` (usage, latency, length of
the response — never the prompt or the full response). It is the source of truth of this report.
**Recommendation going forward**: have `usage` persisted per decision natively in
`RunLog.record()` (currently overwritten by `{}`) — useful from the league run onwards so as not to depend on an
external harness.

## 1. Table per model (5 pairs = 10 hands, `max_tokens=16`, the CLI's default setting)

| Model | provider | tokens in/decision | tokens out/decision | cost/hand | cost/pair | off-format (empty) | fallback (% decisions) | median latency | p90 latency | aborted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `claude-haiku-4-5` | anthropic | 884 | 4.3 | $0.002443 | $0.004886 | 0% | 0% | 0.63 s | 1.53 s | 0 |
| `mistralai/mistral-small-3.2-24b-instruct` | openrouter | 754 | 3.6 | $0.000143 | $0.000286 | 0% | 0% | 0.59 s | 1.35 s | 0 |
| `google/gemini-3-flash-preview` | openrouter | 764 | 1.6 | $0.000967 | $0.001934 | 0% | 0% | 1.05 s | 1.24 s | 0 |
| `moonshotai/kimi-k2.5` | openrouter | 817 | 1,870 | $0.017960 | $0.035920 | 32% | 19% | 14.22 s | 96.82 s | 0 |
| `deepseek-v4-flash` | deepseek | 874 | 16.0 | $0.001243 | $0.002486 | 100% | **100%** | 0.99 s | 1.22 s | 0 |
| `qwen/qwen3.7-flash` | openrouter | 840 | 18.0 | $0.000270 | $0.000540 | 100% | **100%** | 0.66 s | 0.83 s | 0 |
| `z-ai/glm-4.7-flash` | openrouter | 789 | 16.0 | $0.000527 | $0.001054 | 100% | **100%** | 0.86 s | 2.82 s | 0 |
| `openai/gpt-oss-120b` | openrouter | 821 | 123.6 | $0.000375 | $0.000750 | 88% | 77% | 1.15 s | 7.59 s | 0 |

**No `aborted` deal** in the 80 hands played (the only two exceptions that abandon a
deal — `PrefixTooLongError`, `LLMUnavailableError` — occurred nowhere).

**Reading the “fallback (% decisions)” column**: in this repository, an off-format response (including an empty one) follows
retry → documented fallback (`x → c → f`), never a crash. “fallback” counts the fraction of **decisions**
(not calls — a decision can cost 2 calls with the retry) that **never** produced a legal
token from the model itself and were therefore played by the fallback heuristic, not by the LLM.

**Major finding of this pilot, beyond what the league module reported** (which only reported
`deepseek-v4-flash` and `qwen/qwen3.7-flash`): at `max_tokens=16` (the CLI's default setting),
**four models out of eight** spend their entire output budget on hidden reasoning and
never produce visible text: `deepseek-v4-flash` (100% of decisions on fallback),
`qwen/qwen3.7-flash` (100%), `z-ai/glm-4.7-flash` (100%), `openai/gpt-oss-120b` (77%). For these
four, the league would **not** measure the LLM but the `FALLBACK_PRIORITY` fallback heuristic, a
scripted bot — a ranking built on it would be an artefact, not a measurement.

## 2. `max_tokens` calibration — the initially suggested route is not enough

Two calibration mini-runs (2 pairs, outside the main pilot, `data/token-maxing/pilot-league/calib-256/`,
not committed) tested `--max-tokens 256` (×16 the default) on the four failing models:

| Model | empty @16 | empty @256 | mean out @16 | mean out @256 | max latency @16 | max latency @256 |
|---|---:|---:|---:|---:|---:|---:|
| `deepseek-v4-flash` | 100% | 97% | 16.0 | 252.8 | 1.22 s | 4.6 s |
| `qwen/qwen3.7-flash` | 100% | 100% | 18.0 | 258.0 | 0.83 s | 3.5 s |
| `z-ai/glm-4.7-flash` | 100% | 100%* | 16.0 | 256.0 | 2.82 s | 27.7 s |
| `openai/gpt-oss-120b` | 88% | 100%* | 123.6 | 256.0 | 7.59 s | 45.9 s |

<sub>* partial sample (9-12 calls) — the calibration run was stopped once the trend was
clearly confirmed (no improvement + exploding latency), so as not to spend any more
budget on a route already invalidated.</sub>

**Quantified verdict: multiplying `max_tokens` by 16 fixes nothing** (the empty rate stays at
97-100%) and **sharply degrades latency** (`z-ai` ×10, `gpt-oss` ×6) — the hidden reasoning of
these models does not fit in 256 tokens either, and pushing further (512, 1024…) would cost more
in output tokens and in latency with no guarantee, outside the budget and time scope of this
pilot. **Recommendation**: the real fix is not a larger `max_tokens` but a native setting
disabling hidden reasoning on the provider side (e.g. a `reasoning`/`thinking` parameter on the
OpenRouter side depending on the model) — a change to `pokerlm/llm/client.py`, which this pilot does not make,
to be dealt with separately if these four models are to be saved.

## 3. Haiku caching decision — measured, not assumed

`AnthropicClient.count_tokens` (a real `messages/count_tokens` API call, free) on the system prompt
`pokerlm.league.prompt.SYSTEM_PROMPT` (1,049 characters; the recorded prompts are in French) and on the full prompt (system + 1 real
user turn, seed 1000, preflop — the heaviest turn because it lists all the
raise sizings):

- `count_tokens(system + 1-character placeholder)` = **415 tokens**
- `count_tokens(system + real user turn)` = **910 tokens**

Both measurements are **far below** the minimum cacheable size of Haiku 4.5 (**4,096 tokens**).
In line with the module's rule (no caching below the cacheable threshold):

> **Decision: Anthropic caching (`cache_system=True`) stays disabled.** The measured prompt (910
> tokens in the worst case) is not artificially padded to reach 4,096 — that would have
> multiplied the input by ~3.5 for the 7 other models and broken the fairness of the league (prompt
> identical byte for byte). No replay of hands with caching was done: there is nothing to
> prove through `cache_read_input_tokens > 0` since the module's rule precisely forbids
> enabling caching below the threshold.

## 4. Integrity check (log lines)

Lines inspected: `league-claude-haiku-4-5.jsonl` (3 lines), `league-deepseek-v4-flash.jsonl`
(2 lines), `league-moonshotai_kimi-k2.5.jsonl` (3 lines), plus a `grep` for key patterns
(`sk-…`, `sk-or-…`) over all of `data/token-maxing/pilot-league/`.

- **No card** of the opposing seat (nor of the hero, for that matter) in the official log — the
  `response_excerpt` field there is systematically `"ok"` or `"aborted"` (it is `DealResult.status`, not
  the LLM's response); the instrumentation log (`decisions.jsonl`) only stores an excerpt of
  the response of the model **itself** (e.g. `"r_2.5x"`, its own choice of action), never the state of
  the table.
- **No full prompt**: only `prompt_sha256` (official log) or a character length
  (`prompt_user_chars`, instrumentation log) goes through — never the text.
- **No key fragment** (`grep -rE "sk-[A-Za-z0-9]{10,}|sk-or-[A-Za-z0-9]{10,}"` over the whole
  pilot directory: 0 matches).

Sound on both logs.

## 5. Real spend cross-checked (`llm-preflight` before/after)

| Key | spend measured by the provider (17:24 → 18:38 UTC) | delta computed from `decisions.jsonl` (pilot + calibration) |
|---|---:|---:|
| DeepSeek | **$0.02** | $0.01953 |
| OpenRouter | **$0.20** | $0.20709 |
| Anthropic | — (no local counter exists: `anthropic-spend.local.json`, referenced by `pokerlm/llm/preflight.py`, was **written by no module** at the time of this pilot — since filled by `pokerlm/llm/spendlog.py`) | $0.02444 |

The two providers with a balance API agree with the independent calculation (rounding difference to the
cent, consistent with the precision of the DeepSeek/OpenRouter API). **Total real spend of
this pilot (5 pairs × 8 models + `max_tokens` calibration): $0.2511** — well below
the $1 threshold of the success criterion.

## 6. GO / NO-GO verdict per model

| Model | Verdict | Quantified reason |
|---|---|---|
| `claude-haiku-4-5` | **GO** | 0% empty, 0% fallback, median latency 0.63 s. Remains the limiting factor for the budget (see §7). |
| `mistralai/mistral-small-3.2-24b-instruct` | **GO** | 0% empty, 0% fallback, the cheapest ($0.000143/hand), median latency 0.59 s. |
| `google/gemini-3-flash-preview` | **GO** | 0% empty, 0% fallback, median latency 1.05 s, moderate cost ($0.000967/hand). |
| `moonshotai/kimi-k2.5` | **NO-GO for the shared pool** (conditional GO under an isolated dedicated cap) | 32% empty responses, p90 latency **96.8 s** (a single call took nearly 1.5 min — in the sequential loop of `run.py`, a call that drags blocks the whole run) and a cost 20-125× the other OpenRouter models ($0.01796/hand against $0.000143-$0.000967/hand). Reintegrated into the shared pool, it would make `N_pairs` fall from ≈ 754 (limited by Haiku) to ≈ 218 (limited by itself, cf. §7) — removing it from the common pool preserves the sizing. Recommendation: exclude it from the main league, or allocate it a separate dedicated budget (~$1 ⇒ ~27 hands) and report it separately. |
| `deepseek-v4-flash` | **NO-GO** | 100% of decisions on fallback (`FALLBACK_PRIORITY`, never the model) at `max_tokens=16` **and** at `max_tokens=256` (97% still empty) — the league would not measure this model. |
| `qwen/qwen3.7-flash` | **NO-GO** | 100% of decisions on fallback at `max_tokens=16` **and** at `max_tokens=256` (still 100% empty). |
| `z-ai/glm-4.7-flash` | **NO-GO** | 100% of decisions on fallback at `max_tokens=16` **and** at `max_tokens=256` (still 100% empty, latency multiplied by ~10). |
| `openai/gpt-oss-120b` | **NO-GO** | 77% of decisions on fallback at `max_tokens=16`, **worsened** to 100% empty at `max_tokens=256` (latency multiplied by ~6, up to 45.9 s). |

**Outcome: 3 models GO out of 8** (`claude-haiku-4-5`, `mistralai/mistral-small-3.2-24b-instruct`,
`google/gemini-3-flash-preview`), 1 isolated conditional GO (`kimi-k2.5`), 4 NO-GO confirmed by two
different `max_tokens` settings.

## 7. League sizing — `N_pairs`

Formula adopted: `N_pairs = min over the 3 keys (available_key_cap / measured_cost_per_pair) × 0.85`.
Computed on the **3 GO models retained** (Haiku remains the limiting factor, as anticipated):

- **Anthropic** (`claude-haiku-4-5` alone): cost $0.004886/pair (no balance API to
  cross-check — local tracking only; the spend of this pilot, $0.02444, is deducted from the cap).
- **OpenRouter** (`mistral` + `gemini`, shared pool): combined cost $0.002220/pair; a cap
  about five times wider than Anthropic's in number of pairs.
- **DeepSeek**: no model retained on this key (`deepseek-v4-flash` NO-GO) ⇒ no longer constrains
  `N_pairs`.

`N_pairs = N_anthropic × 0.85 ≈ 754` (Anthropic is the limiting factor)

**Recommended `N_pairs` for the league run: 750** (prudent rounding), i.e. **1,500 hands** per
model retained (3 models × 1,500 hands + PokerLM as common opponent). Haiku remains the hard point: at this
rate it would consume 85% of its cap (a 15% margin
built in).

**If `kimi-k2.5` is reintegrated** into the shared OpenRouter pool rather than isolated: combined cost
`mistral + gemini + kimi` = $0.038140/pair, i.e. 17 times more: OpenRouter becomes the new
limiting factor (ahead of Haiku) and `N_pairs` would fall to ≈ 218 — less than a third of the
recommended sizing. **Hence the recommendation to exclude it from the common pool.**

## 8. Recommendations going forward (not dealt with by this pilot)

1. **Persist `usage` per decision** in `RunLog.record()` (`pokerlm/league/run.py`) —
   currently overwritten by `{}`/`0.0`. Without that, any measurement of tokens per decision depends on an
   external harness like the one in this pilot.
2. **Write a local counter `data/token-maxing/anthropic-spend.local.json`** — read by
   `pokerlm/llm/preflight.py` but **never written** by any module at the time of this pilot
   (since done: `pokerlm/llm/spendlog.py`):
   since Anthropic has no balance API, this file is the only intended source of truth and it
   was then empty.
3. **Disable hidden reasoning** for `deepseek-v4-flash`, `qwen/qwen3.7-flash`,
   `z-ai/glm-4.7-flash`, `openai/gpt-oss-120b` through a native provider setting (not
   `max_tokens`, proven insufficient in §2) before reconsidering their inclusion in a future
   league — otherwise exclude them permanently.
4. **`kimi-k2.5`**: either excluded from the main league, or given a separate dedicated budget and
   reported independently (never mixed into the shared OpenRouter pool of the fast models).

## Executive summary

| | |
|---|---|
| Models GO | `claude-haiku-4-5`, `mistralai/mistral-small-3.2-24b-instruct`, `google/gemini-3-flash-preview` |
| Model conditional GO (dedicated cap) | `moonshotai/kimi-k2.5` |
| Models NO-GO | `deepseek-v4-flash`, `qwen/qwen3.7-flash`, `z-ai/glm-4.7-flash`, `openai/gpt-oss-120b` |
| Anthropic caching | disabled — prompt measured at 910 tokens, below the 4,096 threshold |
| Recommended `N_pairs` (league run, 3 GO models) | **750** pairs (1,500 hands/model) |
| Limiting factor | Anthropic (`claude-haiku-4-5`), 85% of the cap consumed at `N_pairs=750` |
| Real spend of this pilot (main run + calibration) | $0.2511 (cross-checked against DeepSeek/OpenRouter by `llm-preflight`) |
| `aborted` deals | 0 / 80 |
| Integrity check | sound (no opposing card, no prompt in clear, no key) |
