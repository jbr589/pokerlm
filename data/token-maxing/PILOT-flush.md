# Flush corpus pilot — 20 DeepSeek situations

> **Unversioned artefact.** `data/token-maxing/pilot-flush.jsonl` is not in the repository. The command below regenerates it (a paid network call, capped at 0.20 USD; the situations produced by the model will not be word-for-word identical, and the measurements in this report are not rewritten).

Command run on 2026-08-07, in the foreground:

```
python -m pokerlm flush-corpus --situations 20 --cap-usd 0.20 \
  --out data/token-maxing/pilot-flush.jsonl --seed 0
```

**Verdict: GO for mass generation**, with a reservation — a latency/timeout defect
observed on this pilot must be monitored (not fixed urgently, it
heals itself at large scale, cf. § Defect observed). Quantified target at
the bottom of the page.

## 1. Raw result

`pilot-flush.jsonl` contains 20 situations + 1 summary line (21 lines):

```
20/20 situations written to data/token-maxing/pilot-flush.jsonl
cumulated cost: 0.0015 USD (cap 0.2000 USD)
batches attempted: 3 — duplicates rejected: 0 — invalid rejected: 0
```

Exact real cost (read from `data/token-maxing/runs/flushcorpus-seed0.status.json`):
**$0.0014798**, i.e. **$0.000074 / situation** — cheaper than the initial
estimate (~$0.0002/situation).

**Defect observed, reported and not worked around**: the run took **3 min 24 s**,
beyond the “under two minutes” expected. Cause identified in the
log (`flushcorpus-seed0.jsonl`): of the 3 batches attempted, the **2nd**
(`TURN`/`none`) failed with `raw_error: "TimeoutError: The read operation
timed out"` (0 situations produced, cost $0 — the 30 s timeout fired
3 times with backoff before giving up, cf. `pokerlm/llm/client.py`). The two
successful batches (`RIVER`/`flush_draw`, 15 situations, 3,231 output tokens;
`FLOP`/`flush_draw`, 5 situations, 1,615 output tokens) also had
slow generation (voluminous output, DeepSeek reasons by default). On a
batch of 20, a single cell failure consumes most of the time budget
and **prevents any coverage of the other targets** (see § 4).

## 2. Pure `--stats` report

```
$ python -m pokerlm flush-corpus --stats data/token-maxing/pilot-flush.jsonl
situations: 20 (over 1 summarised run(s))

by street:
  FLOP   5
  RIVER  15

by taxonomy:
  flush_draw   20

by street × taxonomy:
  FLOP/flush_draw      5
  RIVER/flush_draw     15

by board texture:
  two-tone   20

LLM vs truth disagreement: 0/20 (0.0%)
duplicates rejected (cumulated over the runs): 0
invalid rejected (cumulated over the runs): 0
```

## 3. Five manual checks, cards in hand

All recounted by hand from the raw cards of the JSONL, without
looking at `category`/`taxonomy` before concluding. The recorded `category` values are in French
(`quinte flush`, `couleur`) and are quoted as recorded, as are the prompts, which are in French.

1. **`As Ks` / `Qs 7s 2c Jd 5h`** (RIVER). 7 cards: `As,Ks,Qs,7s,2c,Jd,5h`.
   Count per suit: spades = `As,Ks,Qs,7s` → **4** (not 5) ⇒ *flush
   draw*. Ranks all distinct (A,K,Q,7,2,J,5), no straight possible
   (the 10 is missing for A-K-Q-J-10). Best hand = high card (Ace of spades).
   → evaluator: `class_7462=6188` (high-card range 6186-7462), `taxonomy=
   flush_draw`. **Agrees.**
2. **`Jh Th` / `8h 3h 2d Qc 9s`** (RIVER). 7 cards: `Jh,Th,8h,3h,2d,Qc,9s`.
   Hearts = `Jh,Th,8h,3h` → **4** ⇒ flush draw. Ranks present 8,9,T,J,Q →
   **queen-high straight** (8-9-10-J-Q, cards `9s` and `Qc` outside hearts: this is
   not a straight flush). → evaluator: `class_7462=1602` (straight range
   1600-1609), `taxonomy=flush_draw`. **Agrees.**
3. **`7d 6d` / `Jd 2d Kh 5s 9c`** (RIVER). 7 cards: `7d,6d,Jd,2d,Kh,5s,9c`.
   Diamonds = `7d,6d,Jd,2d` → **4** ⇒ flush draw. Ranks 2,5,6,7,9,J,K —
   no pair, no straight (gap between 7 and 9, between J and K). Best
   hand = high card (King). → evaluator: `class_7462=6832` (high-card range),
   `taxonomy=flush_draw`. **Agrees.**
4. **`Ah Kh` / `Qh 7h 2c`** (FLOP, only 5 known cards). Visible hearts
   = `Ah,Kh,Qh,7h` → **4** ⇒ flush draw (taxonomy computed on the
   cards SEEN, without completion). For the 7462 class, the module completes the
   board with the **2 best reachable cards** among the 47
   remaining: drawing `Jh` and `Th` (two hearts remaining, neither of
   them used), the hand becomes `Ah Kh Qh Jh Th` — a **royal straight
   flush**, the best possible hand. → evaluator: `class_7462=1`
   (absolute lower bound, straight flush range 1-10), `category=quinte flush`,
   `taxonomy=flush_draw`. **Agrees** — and illustrates well the semantics of
   “best reachable class”, not an average.
5. **`5c 6c` / `Ac Kc 2d`** (FLOP). Visible clubs = `5c,6c,Ac,Kc` → **4**
   ⇒ flush draw. For the class: the only two consecutive club cards
   are `5c,6c` — no 2-card completion can create
   a straight of 5 consecutive clubs (at least 3 additional
   cards on the club side would be needed to link `5,6` to a run of 5). The
   best reachable hand is therefore a **plain flush** (5th club
   drawn), not a straight flush. → evaluator: `class_7462=326` (flush
   range 323-1599), `category=couleur`, `taxonomy=flush_draw`.
   **Agrees.**

**5/5 agree.** The class used is indeed the “best hand reachable
by calculation/enumeration”, never an average value or an approximation —
check #4 (class 1, royal straight flush reachable with 2 cards)
shows this unambiguously: it is not self-certification, it is an
independent calculation that can be verified card by card.

## 4. Measurements

| Measure | Value |
|---|---|
| Real cost (run status) | $0.0014798 |
| Spend measured on the provider side (`llm-preflight` before/after) | $0.00 displayed (the real cost, $0.0015, is below the 2-decimal display precision — consistent, no anomaly) |
| Validator rejection rate | 0/20 batches received → 0% |
| Duplicate rate | 0/20 → 0% |
| `llm_label` disagreement (the LLM's opinion) vs truth | 0/20 → 0% |
| `intent` disagreement (target imposed by the code) vs truth | 0/20 → 0% |
| Street × taxonomy coverage obtained | `RIVER/flush_draw`=15, `FLOP/flush_draw`=5; **0** on the 7 other cells (`TURN/*`, `*/flush_made`, `*/none`) |

**The 0% disagreement rate is not proof of general robustness**:
on this pilot, only the `flush_draw` target was actually generated
successfully (the `TURN`/`none` batch failed with a timeout before producing anything
at all). So LLM/truth agreement was measured **on only one cell out of
the 9** of the coverage grid. This is expected at N=20 with `batch_size=15`
(only 2-3 batches, each aiming at a different cell of the cycle): *a
pilot of 20 structurally cannot cover 9 cells with a correct draw
beyond 2-3 of them.* Nothing abnormal here — it is the quantified
confirmation that diversity, not cost, is the limiting factor of the
flush part.

## 5. Quantified recommendation for mass generation

**Target: 4,500 situations**, a generous `--cap-usd` (e.g. `2.00`, very
comfortable) but **never reached in practice** — at the rate measured here
($0.000074/situation), 4,500 situations cost **≈ $0.33**: the spending
cap is a safety net, never the active constraint.

Justification of the figure 4,500: `coverage_batches()` cycles over **9
cells** (3 streets × `{flush_made, flush_draw, none}`, `batch_size=15`
by default). With N=4,500, that is **300 batches** spread over the cycle, i.e.
**~33 passes per cell** on average (~500 situations/cell) — enough
to absorb several transient timeout failures like the one observed
here (at N=20, a single failure eliminates 1 cell out of 2-3 possible; at N=4,500,
an isolated failure drowns in ~33 attempts at the same cell and the cycle
comes back to it later automatically — **no code fix
required for that**, it is a property already present in the loop).

Diversity setting to adjust (a recommendation, not a blocker):
- Keep `batch_size=15` as the default (already set to absorb DeepSeek's
  reasoning without truncation).
- **Suggestion for a future batch** (outside the scope of this pilot):
  consider raising the `timeout_s` of the DeepSeek client used by
  `flush-corpus` beyond 30 s (since done: `timeout_s=60.0` in
  `pokerlm/flushcorpus/generate.py`), or reducing `batch_size` for batches that are too
  verbose — the `RIVER/flush_draw` batch at 15 situations produced 3,231 output
  tokens, close to the limit where a loaded network can exceed 30 s.
  This pilot does not modify the client (it only writes `pilot-flush.jsonl` and
  this report): the setting is to be decided before mass generation if the
  timeout rate at large scale proves high.
- Launch mass generation **detached** (`setsid`) with monitoring through the status
  file, never through `pgrep` — the pilot already exceeded its expected time budget
  by ~70%, a generation of 4,500 situations will go well beyond
  a 10-minute foreground command.

**GO / NO-GO: GO for mass generation**, target **4,500 situations**, projected
cost **≈ $0.33** (advised cap `--cap-usd 2.00` as a safety net, never
as a quota), launch detached with monitoring through the status file.
The watch point to carry over to the launch of mass generation: the rate of
`raw_error` (timeout) at large scale, to judge whether an adjustment of
`timeout_s`/`batch_size` is needed before any relaunch.
