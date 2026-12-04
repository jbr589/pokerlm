# Verdict — the anti-flush-blindness loop

> Recorded figures and command outputs are reproduced as recorded; the narrative is translated from French; the prompts sent to the models were in French (see the run manifests).

> **Unversioned artefacts.** `data/anti-flush-blindness/train-aux.jsonl`, `data/anti-flush-blindness/pretest-aux-sample.jsonl` and the `best.pt` files of `runs-anti-flush-blindness/` (only the `summary.json` files there are versioned) are not in the repository: `*.jsonl` and `*.pt` are ignored by git. They are regenerated from `data/train.jsonl` (`python -m pokerlm build-data`, see `docs/0-the-data.md`): `python -m pokerlm aux-data --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl`, sample: `python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl`, then the two `python -m pokerlm train … --out-dir runs-anti-flush-blindness` commands of step 3 of `VERDICT.md` (the timestamps cited here will then be different; the measurements of this document are not rewritten).

> Independent verification replayed from scratch: none of the previous steps
> (corpus extension, conversion, training, measurements) is taken on trust,
> which is precisely why the verdict rests on this replay. All the measurements cited
> below were **replayed independently** (not read off a report) —
> see "What was replayed" at the end of the document.

## Priority of the pre-registered criterion

`data/anti-flush-blindness/PRE-REGISTERED-CRITERION.md` was committed at
**03:16:18** (2026-08-08), before any retraining: the
first training checkpoint (`runs-anti-flush-blindness/20260808-052220/`)
dates from **05:22:20**, more than two hours later. `git diff HEAD --` on this
file is **empty**: it has not been modified since. **The comparison is
indeed pre-registered** — the verdict below is not retro-adjusted.

## The criterion (reminder, `PRE-REGISTERED-CRITERION.md`)

The treatment (retraining with the augmented corpus) is declared
**effective** if and only if, on **both** contexts `limp` **and**
`raise` together:

1. suit ceases to be a true zero (the 4 diagonal cells of the monotone
   FLUSH grid go in the same direction **and** the magnitude of
   the interaction exceeds the per-suit token bias);
2. the flush interaction made, per equity point, reaches **≥ 0.0068**
   (straight/flush ratio ≤ 10× against ≥ 85× on the reference);
3. the control (same seed/steps/non-augmented corpus) does **not** satisfy
   (1) and (2) — otherwise the effect would only be retraining variance.

## Figures obtained

### Training — the control

The control reproduces the val loss of the reference to **15 decimals**
(`1.24018492102623`, `avg_tokens_per_hand`, `steps` and `n_params` identical
too): for a fixed (seed, data, steps), this training pipeline is
**deterministic**. Treated: LM val loss 1.2505961 (+0.0104 nats, ≈ +0.8%,
measured cost of the auxiliary head), `aux_loss_final` = 0.00012 — the
auxiliary suit-taxonomy task is learned **almost perfectly** by the
trunk.

### Postflop probe — treated and control, two contexts

| checkpoint | context | condition (1) | condition (2) | made flush / equity point |
|---|---|---|---|---|
| control | limp | NOT SATISFIED | NOT SATISFIED | +0.0008 → **+0.0050** |
| control | raise | NOT SATISFIED | NOT SATISFIED | +0.0002 → **+0.0015** |
| **treated** | **limp** | **NOT SATISFIED** (inconsistent signs; token bias 0.0161 > \|interaction\| 0.0090) | SATISFIED | +0.0008 → **+0.0145** |
| **treated** | **raise** | **SATISFIED** (4 positive signs, \|0.0532\| > bias 0.0155) | SATISFIED | +0.0002 → **+0.0863** |

The control satisfies neither (1) nor (2) in any context — condition (3) of the
criterion **fulfilled**, which confirms that the treated − control gap is attributable
to the auxiliary objective alone, not to retraining noise. But the criterion
requires both contexts **together** on the treated model, and `limp` fails on
condition (1): in `limp`, the made straight also collapses from +0.0677 to
+0.0103 (÷6.5). **Replayed independently** on the day, in `raise`,
on the treated checkpoint: reproduced identically (+0.0532 interaction,
+0.0863 per equity point, conditions (1) and (2) SATISFIED) — see "What
was replayed".

### League — what the opponent wins

| instrument | against reference | against treated | direction |
|---|---|---|---|
| `deepseek-v4-flash` | +191.63 [+102.90, +285.27] | +220.10 [+111.70, +335.87] | PokerLM slightly worse (+15%) |
| `z-ai/glm-4.7-flash` | +271.20 [+100.77, +432.40] | +139.83 [−54.30, +332.30] | PokerLM better (−48%) |
| `random-legal` | +137.10 [−115.03, +387.13] | +469.50 [+197.43, +747.07] | PokerLM clearly worse (×3.4) |
| `always-fold` | −70.60 [−71.80, −69.30] | −71.00 [−72.20, −69.80] | almost unchanged |

The three instruments that actually exercise the postflop (`deepseek`,
`glm`, `random-legal`) point in **two opposite directions**, and the
**four** 95% confidence intervals against the treated model **overlap**
their comparison with the reference or the control — none is disjoint. The
control is identical to the reference to the hundredth of a BB/100 (4th confirmation of
the determinism of the pipeline, after the val loss and the probe).

## Verdict: **partial**

The treatment produces a **real internal effect, measured and not attributable to
retraining noise** (condition (3) verified): in the `raise` context,
the made flush interaction per equity point goes from +0.0002 to +0.0863
(×43, both conditions of the criterion satisfied, the straight/flush ratio
going from ≥85× to under 1×). But the criterion requires **both** contexts
together, and in `limp` condition (1) fails while the representation
of the straight **regresses** (÷6.5) — the auxiliary objective shifts the
representation without generalising it to the betting context. On the table side, the league
shows **no** coherent directional signal: three instruments
give opposite directions and no CI is disjoint, which is
**consistent** with an effect that exists in only one of the two betting
contexts (the league aggregates all contexts) — this consistency is noted, not
presented as additional proof.

**This partial verdict, quantified, published as it stands, is a result of this
study — not a failure.** It settles a precise question ("does a targeted data pass fix a measured representation gap, with a
control that isolates the effect of the data from the effect of retraining?") with
a nuanced and verifiable answer: yes for one betting context, no for the
other, with no firm consequence at the table at this sample size.

## Limits (at least four, written in black and white)

**(a) A single seed per arm — but the retraining variance is
measured, not merely assumed to be zero.** The control does not reproduce
the reference "approximately": it equals it to **15 decimals** on the
val loss, **figure for figure** on the two probe instruments, and
**to the hundredth** on the two league controls. For a fixed (seed, data, steps),
this training pipeline is deterministic — retraining variance at a fixed seed is therefore measured
**zero**, not assumed. The limit no longer concerns this variance: it concerns only the
**variability of the effect size from one seed to another** (would another
seed change the magnitude of the flush effect in `raise`, or make
`limp` flip?) — a question that this study, with a single treated arm
and a single control arm, does not answer.

**(b) This bench measures the exploitation of a weak opponent, not strength at
poker.** PokerLM scores 14/52 on its own bench of situations, **below** the
"always fold" baseline (16/52, `docs/7-what-it-learned.md`
§3). A model that exploits mediocre opponents (or deterministic
local controls) differently has demonstrated nothing about its playing strength; the
question asked by the league is only whether retraining changes,
measurably, its way of exploiting these opponents — not whether it becomes
better at poker.

**(c) The probe says nothing outside its 4×4 design.** The instrument covers
a specific flop design (4×4 FLUSH grid monotone/two-tone, 10 STRAIGHT
2×2 designs), two preflop contexts (`limp`, `raise`) and a single street
(flop). No conclusion is drawn about turn, river, other board
textures, other bet sizes or other positions: the probe is a
targeted instrument, not a general measure of the model's perception.

**(d) The size of the model bounds what can be concluded.** The trunk of the
reference model and of the control has **2,737,536 parameters** (the treated one,
2,738,304 — the 768 extra parameters of the auxiliary head, never
consulted by the probe or by the league). At this scale, neither the absence
of effect in `limp`, nor its presence in `raise`, nor the absence of a clear signal at
the table generalises to a larger model: the capacity available
to represent and *use* a flush category may be the limiting factor observed
here, not a property of the approach itself.

**(e) `always-fold` is a non-regression control, not a postflop
instrument.** `AlwaysFoldAgent` (`pokerlm/league/agents.py:212`) folds as soon
as it acts, in the SB as in the BB: the hand can, **by construction of the
code**, never reach the flop. Its BB/100 depends only on a
purely preflop statistic (PokerLM's pot-entry frequency in the SB) —
its narrow interval (2.5 BB) comes from its being nearly deterministic, not
from any power of discrimination on the postflop. It remains useful as proof
that "nothing broke" (control = reference to the hundredth of a BB/100), but
presenting it as the decisive instrument of the study, as the protocol's first
wording did, would have been a framing error.

## What was replayed independently (on the day of the verdict)

- `md5sum data/train.jsonl data/val.jsonl data/test.jsonl`: identical to the
  published figures (`03c75d80…`, `df63660c…`, `4e5cbe43…`).
- The reference run (`checkpoints/pokerlm-reference.*`) is unchanged.
- `git status --short data/token-maxing/league/`: empty.
- `git diff HEAD -- data/anti-flush-blindness/PRE-REGISTERED-CRITERION.md`: empty.
- `pytest tests/` (foreground, 10-minute limit): **587 passed** in
  179.83 s.
- `python -m pokerlm check-docs` (foreground, 10-minute limit, separate
  command): **10 files, 80 commands, 0 divergences**, `check-docs: OK`.
- `python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint
  runs-anti-flush-blindness/20260808-052220/best.pt` (treated checkpoint, `raise`
  context) replayed live: FLUSH interaction made **+0.0532**, per
  equity point **+0.0863**, condition (1) **SATISFIED**, condition (2)
  **SATISFIED** — identical, figure for figure, to `MEASUREMENT-probe-after.md`.
- Severity-graded review of the full diff of the branch (`git diff main...HEAD`,
  50 files, +6174/−9): no writes to `data/{train,val,test}.jsonl`
  nor `runs/` nor `data/token-maxing/league/`; the `try/except` blocks of
  `auxsignal.py`/`auxeval.py` accumulate explicit errors (never a silent
  cast); `aux_targets` on a model without an auxiliary head raises
  an explicit `ValueError` rather than losing the signal silently;
  no API key or secret value in the committed logs and `status.json`;
  the `pytest.skip()` calls of `tests/test_train_aux.py` and
  `tests/test_model_aux.py` are conditional on the local absence of
  large data (never triggered here, the 587 tests passed without
  any skip); no threshold of the pre-registered criterion was touched after
  the criterion was frozen.

## Human recipe — reproduce the result from a clean checkout

All commands are run from the repository root. `data/train.jsonl`,
`data/val.jsonl`, `data/test.jsonl` and `checkpoints/pokerlm-reference.pt` are
**not** versioned (`.pt` and `*.jsonl` outside `data/token-maxing/**` are
ignored): they must already exist on the machine (rebuilt by
`python -m pokerlm build-data` / the original training, outside the scope of this
recipe).

```bash
# 1. Check the starting state (~5 s)
md5sum data/train.jsonl data/val.jsonl data/test.jsonl
ls checkpoints/   # the reference run is unchanged

# 2. Regenerate the augmented corpus (~a few minutes of CPU)
python -m pokerlm aux-data --train-path data/train.jsonl \
  --out data/anti-flush-blindness/train-aux.jsonl

# 3. Retrain treated and control (GPU, ~13 min each on an RTX 3060)
python -m pokerlm train --train-path data/anti-flush-blindness/train-aux.jsonl \
  --val-path data/val.jsonl --out-dir runs-anti-flush-blindness --seed 0 --device cuda
python -m pokerlm train --train-path data/train.jsonl \
  --val-path data/val.jsonl --out-dir runs-anti-flush-blindness --seed 0 --device cuda
# note the two timestamps produced under runs-anti-flush-blindness/<TREATED>/
# and runs-anti-flush-blindness/<CONTROL>/ (aux_active: true/false in summary.json)

# 4. Replay the probe on the three checkpoints (CPU, ~1 min per call)
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint checkpoints/pokerlm-reference.pt
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint runs-anti-flush-blindness/<CONTROL>/best.pt
python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint runs-anti-flush-blindness/<TREATED>/best.pt

# 5. Replay the league, free local controls (~a few minutes, zero network)
python -m pokerlm league --play-witnesses --checkpoint checkpoints/pokerlm-reference.pt \
  --seed-base 1000 --deals 750 --out /tmp/league-reference
python -m pokerlm league --play-witnesses --checkpoint runs-anti-flush-blindness/<CONTROL>/best.pt \
  --seed-base 1000 --deals 750 --out /tmp/league-control
python -m pokerlm league --play-witnesses --checkpoint runs-anti-flush-blindness/<TREATED>/best.pt \
  --seed-base 1000 --deals 750 --out /tmp/league-treated
python -m pokerlm league --report /tmp/league-reference
python -m pokerlm league --report /tmp/league-control
python -m pokerlm league --report /tmp/league-treated

# 6. (optional, paid, ~$0.55, network) bounded subset against the treated model
python -m pokerlm league --models deepseek-v4-flash,z-ai/glm-4.7-flash \
  --seed-base 1000 --deals 750 --checkpoint runs-anti-flush-blindness/<TREATED>/best.pt \
  --out /tmp/league-paid --cap-usd-deepseek 0.50 --cap-usd-openrouter 0.30 \
  --cap-usd-anthropic 0.01

# 7. Gate, in two separate foreground calls (~3 min then <1 min)
pytest tests/
python -m pokerlm check-docs
```

Expected total duration: about **30-40 minutes** (GPU dominant, step 3),
plus the optional paid network step.

## Total spend of the study

**$0.6327** (flush corpus $0.0869 + `deepseek-v4-flash` $0.3532 +
`z-ai/glm-4.7-flash` $0.1926). No cap hit (`stop_reason = null` on the
two trackers used).
