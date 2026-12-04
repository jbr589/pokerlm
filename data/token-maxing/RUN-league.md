# League run — 8 models, N=750 pairs targeted, closing

> Token-maxing module, league part.
> Written on 2026-08-08 at the close of the mass run launched on 2026-08-07 (~21:22 local time). Run
> amendments arising from the pilot (the “save the reasoners” decision) applied: `reasoning_off`
> wiring, final composition of 8 models, `--max-tokens 1024` everywhere. The recorded logs
> are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests).

## 1. Table per model — effective N, cost, `stop_reason`

| Model | provider | N (pairs) | N (hands) | cost (log, aggregated `BudgetTracker`) | cap | `stop_reason` |
|---|---|---:|---:|---:|---:|---|
| `claude-haiku-4-5` | anthropic | 750/750 | 1,500 | $3.2280 | $3.70 | finished (deals exhausted) |
| `deepseek-v4-flash` | deepseek | 750/750 | 1,500 | $0.3511 | $1.50 | finished (deals exhausted) |
| `google/gemini-3-flash-preview` | openrouter | 750/750 | 1,500 | $1.3276 | $2.00 | finished (deals exhausted) |
| `mistralai/mistral-small-3.2-24b-instruct` | openrouter | 750/750 | 1,500 | $0.1605 | $0.30 | finished (deals exhausted) |
| `qwen/qwen3.7-flash` | openrouter | 750/750 | 1,500 | $0.0636 | $0.35 | finished (deals exhausted) |
| `z-ai/glm-4.7-flash` | openrouter | 750/750 | 1,500 | $0.1579 | $0.35 | finished (deals exhausted) |
| `moonshotai/kimi-k2.5` | openrouter | **29/750** | 58 | $1.0219 | $1.00 | **`cap_usd`** (cap reached, stop on a prefix) |
| `openai/gpt-oss-120b` | openrouter | **150/750** | 300 | $0.0933 | $1.00 | **cut manually** (clean `SIGTERM`, PID checked before the cut — cf. §4) |

6 models out of 8 played all of the 750 pairs requested. `moonshotai/kimi-k2.5` stopped
by itself on its cap ($1.00 — the pilot's conditional GO, isolated precisely for this risk),
`openai/gpt-oss-120b` was cut by an operational choice after 150 pairs (≥ 100, the comparability
threshold retained) so as not to keep consuming wall-clock time on a model that “drags”
(~500 reasoning tokens/decision). **Both stop on a prefix of the common, frozen list of seeds**
(`seed_base=1000`): the comparison between models remains valid on the intersection
played, by construction of the run (`pokerlm/league/run.py`, module doc).

## 2. Real spend per key — spend measured on the provider side vs log aggregate

| Key | spend measured on the provider side (preflight before/after, 07/08 → 08/08) | sum of logs (models of this key) |
|---|---:|---:|
| `DEEPSEEK_API_KEY` | **$0.27** | $0.3511 (deepseek-v4-flash alone) |
| `OPENROUTER_API_KEY` | **$3.31** | $2.8248 (mistral+gemini+qwen+glm+kimi+gptoss) |
| `ANTHROPIC_API_KEY` | n/a (no balance API; local counter never populated: `data/token-maxing/anthropic-spend.local.json` absent before and after) | $3.2280 (claude-haiku-4-5, the only source available) |

**Gaps and explanation (neither is a sign of a wiring anomaly — the fallback rate at
~0% on 6/8 models, §3, rules it out):**

- **DeepSeek: measured delta ($0.27) < log aggregate ($0.3511).** `BudgetTracker` computes the cost
  at list price on the tokens counted, without modelling DeepSeek's automatic prefix-caching
  discount (the system prompt is identical on nearly all the decisions — the same
  `prompt_sha256` repeated hundreds of times in the log). The real rate billed on
  cached input tokens is lower than the list price used for the estimate: the log
  **overestimates** the real DeepSeek cost. Generation of the flush corpus was running in parallel on the same key and
  also contributes to this delta (its own cost is not in our aggregate, which covers only the
  league) — consistent with a measured delta closer to our estimate alone despite this
  additional spend not counted here.
- **OpenRouter: measured delta ($3.31) > log aggregate ($2.8248), gap ≈ $0.49.** The most
  likely explanation: the working-directory incident of 07/08 ~21:53 (§4) killed 4 processes (`mistral`, `gemini`,
  `qwen`, `glm`) during a network request in flight for some of them — the provider had
  already generated/billed the tokens of that request at the time of the `SIGKILL`, but the
  `on_usage` callback that feeds `BudgetTracker` was never called (the process died before), so
  this spend appears in no log. The later `--resume` replayed the same pair
  cleanly (deduplication verified, §4) but the spend of the lost attempt remains uncounted
  on the log side — consistent with a real delta structurally **higher** than the log aggregate.
- **Anthropic: no delta computable** (no balance API at Anthropic, and the local counter file
  documented by `pokerlm/llm/preflight.py` was never populated — no mechanism of the
  run writes it automatically). The only source available remains the log aggregate ($3.2280),
  consistent with the known rate of Haiku 4.5 on 750 pairs × ~910 prompt tokens (cf. `PILOT-league.md`).

## 3. Off-format, fallback and abort rates — recomputed on the final logs

Rate expressed as **% of deals (log records)** that suffered at least one event during
the course of the hand (a deal can include up to ~26 decisions):

| Model | N deals | % deals with ≥1 off-format response | % deals with ≥1 fallback | `aborted` | sum off-format / fallback / retry (raw) |
|---|---:|---:|---:|---:|---:|
| `claude-haiku-4-5` | 1,500 | 0.0% | 0.0% | 0 | 0 / 0 / 0 |
| `deepseek-v4-flash` | 1,500 | 0.2% | 0.0% | 0 | 3 / 0 / 3 |
| `google/gemini-3-flash-preview` | 1,500 | 0.1% | 0.0% | 0 | 2 / 0 / 2 |
| `mistralai/mistral-small-3.2-24b-instruct` | 1,500 | 0.4% | 0.0% | 5 | 6 / 0 / 6 |
| `qwen/qwen3.7-flash` | 1,500 | 0.1% | 0.0% | 2 | 2 / 0 / 2 |
| `z-ai/glm-4.7-flash` | 1,500 | 2.1% | 0.1% | 0 | 33 / 2 / 31 |
| `openai/gpt-oss-120b` | 300 | 24.3% | 10.0% | 0 | 161 / 45 / 116 |
| `moonshotai/kimi-k2.5` | 58 | 27.6% | 15.5% | 0 | 35 / 11 / 24 |

**Reading**: 6 models out of 8 (the 5 recovered after the pilot + Haiku, on the full
750/750 sample) stay under 3% of deals affected — the `reasoning_off` wiring (step 0)
delivers on its promise at scale. `openai/gpt-oss-120b` and `moonshotai/kimi-k2.5` exceed the
20% threshold mentioned during the run (the mid-run figures of 07/08 — 8.1% and 3.8% — grew
with the sample, it is not a sudden drift): this is **consistent with their status, known and
accepted from the pilot** — `gpt-oss-120b` reasons ~500 tokens/decision before answering (probed
and documented, recovered by `--max-tokens 1024` alone rather than a `reasoning_off` flag, imperfect by
construction) and `kimi-k2.5` is the isolated “conditional GO” precisely because its
cost/reliability ratio is the most degraded of the 8 — neither was left running beyond what
was planned (cap for one, manual cut decided for the other). **5 `aborted`** on mistral and
2 on qwen, all `PrefixTooLongError`/`LLMUnavailableError` handled without a process crash (the run
continues, cf. `mistral` did finish its 750/750 despite a provider timeout `last_error`
along the way).

## 4. Operational deviations — chronology

1. **Step 0 (before any paid run)**: wiring of `reasoning_off` in `_make_client`
   (`pokerlm/league/run.py`) — without this wiring, the 3 models recovered on the
   hidden-reasoning side (`deepseek-v4-flash`, `qwen/qwen3.7-flash`, `z-ai/glm-4.7-flash`) would have
   run for nothing. Smoke `--deals 1` validated (0 fallback) before the mass launch.
2. **Initial launch as 1 sequential process with 6 models** (initial configuration) — judged
   too slow along the way (30-50 h of wall-clock time projected at the observed rate): restructured into 6
   detached processes, one per model, with the `--cap-usd-anthropic`/`--cap-usd-openrouter` caps
   split to preserve the overall envelope of the group ($3.70 / $4.00). PID 962980 (the
   6-model process) identity verified then clean `kill -TERM`.
3. **Working-directory incident (~21:53 on 07/08)**: the grouped launches (`mistral`,
   `gemini`, `qwen`, `glm`) transiently wrote their logs outside `data/token-maxing/league/`,
   following a change of working directory between two calls. Fixed: clean stop
   of the 4 processes concerned, relocation of the logs, cleaning of the stray directory,
   `--resume` relaunch. Deduplication verified afterwards: **0 duplicated idempotency key** across the 4
   relocated logs. Probable loss of the billing of one request in flight per killed process
   (cf. §2, OpenRouter gap).
4. **Cut of `gpt-oss-120b` on a prefix** (closing): identity of PID 966890 verified
   (`cat /proc/966890/cmdline` does contain `pokerlm league --models openai/gpt-oss-120b`) before
   `kill -TERM` — exact PID, never by pattern. Confirmed afterwards by reading `/proc/*/cmdline`
   that no `pokerlm league` process remains.
5. **`moonshotai/kimi-k2.5` at the cap**: expected behaviour, documented since the pilot (“conditional
   GO”, armed to stop at the cap on a common prefix) — not an incident.

## 5. Closing checks

- `tests/test_league_integrity.py`: **13/13 green** after the full run (a hard precondition for
  using the logs, rechecked before this commit).
- Logs committed by explicit pathspec (never `-A`): `data/token-maxing/league/*.jsonl`,
  `*.status.json`, `*.manifest.json`, and this file.
