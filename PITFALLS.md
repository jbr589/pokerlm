# Pitfalls — a cross-referenced survey

Every pitfall in this repository is already documented somewhere in the ten
chapters, at the place where it was met and measured. This page tells
nothing new: it **centralises** them, in a symptom → cause → remedy →
reference format, so that nobody has to remember in which chapter a given
pitfall was dealt with before rushing into it a second
time.

Convention: each reference points to the exact section where the pitfall is
measured, not just the chapter.

## `[BOS]` omitted at inference

- **Symptom**: nothing crashes. The validation loss silently climbs
  from 1.2506 to 3.1801 nats (perplexity 3.5 → 24); on the hand-strength
  probe, the Spearman correlation against equity stays “significant”
  (p ≈ 7·10⁻¹⁸) but drops from +0.9100 to +0.5994 — a hurried analyst
  would still conclude that something had emerged, four times weaker than it
  really is.
- **Cause**: the model was trained with `add_special_tokens=True`
  (sequences starting with `[BOS]`), but `PokerTokenizer.encode()` is
  `add_special_tokens=False` **by default**. A prompt encoded without care
  therefore puts the model outside its training distribution.
- **Remedy**: systematically go through `encode_prompt()` and **check**
  that the first identifier is 1 (`BOS_ID`) rather than assuming it — tested
  on the 52 prompts of the bench and the 2,652 of the probe. Do not settle for
  the symmetric `add_special_tokens=True` either: it also adds `[EOS]`
  **at the end** of the sequence, which would make the model predict what
  follows the end of a hand rather than the next action.
- **Reference**: `docs/6-generation.md` §1 (prompt construction,
  systematic `[BOS]`); `docs/7-what-it-learned.md` §2 (measurement of the bug,
  table with/without `[BOS]`).

## Cluster of tokens never seen in training

- **Symptom**: in the embedding space, `r_2.5x` (a raise to 2.5 BB,
  a perfectly legitimate token) has as its nearest neighbours `paired`, `[UNK]`,
  `[6MAX]`, `offsuit` — cosine similarities > +0.91, well above
  everything else. Nothing in common semantically between these tokens.
- **Cause**: `r_2.5x`, `paired` and `[6MAX]` appear **zero times** in the
  training sample used (`r_2.5x`: 0 occurrences in 4,096
  hands, against 2,860 for `r_3x`). Their embedding row therefore
  never receives a gradient on the input side — but through *weight tying*, that same
  row also serves as the output weight, and **there** it receives a gradient at
  every step: “never predict this token”. All the absent tokens
  undergo exactly the same push and converge to the same point. It is
  not a semantic cluster, it is a **shared dead end**.
- **Remedy**: before interpreting a high embedding similarity between rare
  tokens as a semantic signal, check their **frequency** in
  the training corpus actually used — an abnormal similarity
  more often signals a lack of data than a kinship of meaning. This
  dead end disappears by itself on the full corpus (5.76 M hands), where
  `r_2.5x` is abundant: it was not a flaw of the model, but an
  artefact of the demonstration sample (4,096 hands) used to
  illustrate the chapter.
- **Reference**: `docs/2-embeddings.md` §5 (“The trap: the cluster of
  never-seen tokens”).

## Train/val split by hand rather than by file (leak)

- **Potential symptom** (not observed here, precisely because the remedy
  is applied from `_split_files()` onwards): a misleadingly low val loss,
  which measures the recognition of near-identical hands rather than
  generalisation.
- **Cause**: each ACPC source file is a complete match between two
  bots, which often replay the same line of play (the same bot opens on the BTN
  every other hand, the other follows in the BB in the same way). If the split were
  made hand by hand, near-identical hands would end up on either
  side of the train/val boundary — the model would then never really be
  evaluated on a style of play it had not met.
- **Remedy**: `pokerlm/data/build.py::_split_files()` assigns each
  **whole file** (complete match) to a single split (80/10/10, fixed seed),
  never an isolated hand. On the training side, `load_split()` builds two
  **distinct iterators** for train and val, and `check_no_leak()`
  (structural + textual) rechecks the absence of leaks at every start —
  including by deliberately injecting two overlapping splits, to
  prove that the check bites.
- **Reference**: `docs/0-the-data.md` §5 (“Leak no. 1: why the split is made
  by file”); `docs/5-training.md` (summary table,
  “Fix no. 1”).

## Bucket table too short for the real stack depth

- **Symptom**: a real amount (`b 37 x`, common in 200 BB heads-up) is
  silently snapped to the shared all-in token `a`,
  although no literal all-in appears in the source — measured at **3.43%** of
  the sizing (11,167 tokens out of 325,444) with a `BB_BUCKETS` table that
  stopped at `20x`.
- **Cause**: `tokenizer.encode()` snaps every amount to the nearest
  bucket in relative distance, then — beyond 1.5× the **largest tabulated
  bucket** — switches to the shared all-in token. This threshold is relative to the
  table, not to the real stack depth of the corpus: a table
  sized for 100 BB (buckets up to `20x`, implicit threshold at
  `30x`) wrongly switches common bets of a 200 BB corpus, where
  postflop bets naturally climb well beyond 20 BB without being
  all-ins.
- **Remedy**: size the bucket table (`BB_BUCKETS`,
  `POT_BUCKETS`) on the **real** stack depth of the data it
  serves, not in the abstract — `BB_BUCKETS` now goes up to `200x`.
  `tests/test_lang.py::TestAllinFallbackRateRegression` locks the rate of
  fallback to `a`: on 100,000 lines of the current corpus, it must stay
  below 0.1%.
- **Reference**: `docs/1-the-language.md` §4, subsection “A bucket table must
  cover the real stack depth of the corpus”.

## Blindness to flushes, but not to straights

- **This is not a bug** — it is a measured limit of the model, to be known
  before writing a new probe or drawing a conclusion about what the
  model “understands” of poker. Do not propose it again as a discovery: it
  is already established and quantified.
- **Finding**: on the rank dimension, the model has learned a relation
  that works on two levels — token equality (hero/board rank
  pairing, chapter 8 §3) and ordinal adjacency (proximity to a straight,
  chapter 8 §4). On the suit dimension, the measured interaction is
  indistinguishable from noise (+0.0005 made / +0.0003 draw under `limp`,
  +0.0002 / +0.0001 under `raise`) — and this zero is **proven** true, not just
  a drowned signal: per-token suit biases exist (~10× the suit effect
  itself) but change sign from one cell to the next, which
  rules out a real suit effect too small to stand out.
- **In figures**: per point of equity, the model reacts at least **85 times
  more** to a straight than to a flush of comparable strength (rank +0.2092,
  made straight +0.0677, made flush +0.0008).
- **Remedy / practical consequence**: any probe or any downstream exploitation
  that presupposes a notion of suitedness in this model will measure
  noise, not a real signal. The model's relational machinery is
  demonstrated on ranks (equality **and** order), never on suits —
  a specific hole, not a general inability to relate its cards to the
  board.
- **Reference**: `docs/7-what-it-learned.md` §6-7 (preflop verdict);
  `docs/8-what-it-sees-of-the-board.md` §5-7 (postflop measurement, “FLUSH —
  the predicted zero” and “why this zero is a true zero”).

---

To add a new probe (preflop or postflop) on this model, see
[`GUIDE-PROBE.md`](GUIDE-PROBE.md).
