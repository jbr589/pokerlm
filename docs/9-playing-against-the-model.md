# Chapter 9 — Playing against the model

The first eight chapters look at the model from the outside: a frozen prompt,
a distribution printed in a terminal, a probe that compares probabilities.
This chapter changes position — it **plays**. `python -m pokerlm ui` opens a
heads-up 200 BB table, facing `checkpoints/pokerlm-reference.pt`, hand after
hand. Nothing that follows is a new model or a new measurement: it is the same
policy as in chapters 7 and 8, watched while it runs.

The idea to retain before all the rest: **there are not two representations of
the state of a game**, one for the human and one for the model. There is only
one — the CPN sequence — and the UI merely displays it instead of hiding it
behind an ordinary game interface.

## 1. The state of a game IS a CPN sequence

Since chapter 1, a poker hand has been a textual object: a series of tokens
that the model can read and continue. `pokerlm/table/engine.py` takes this
idea literally. There is not, somewhere in the code, a "game state" structure
on one side and a function that serialises it to CPN for the model on the
other — there is the engine on one side, and `Engine.cpn_view(seat)`, which
**reconstructs** at every instant the current CPN prefix from the history of
actions already accepted. When it is the model seat's turn to act, it is
exactly this prefix, encoded by `pokerlm.sample.encode_prefix_ids` (the
`[BOS]` of chapter 6, checked rather than assumed), that is submitted to the
model.

The page renders this prefix **in the clear**, above the table, updated at
each action:

```text
[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 9c [PREFLOP] c c [FLOP] 7d 4s 2c x
```

This is not a layout gimmick: it is the proof, before the reader's eyes, that
playing a hand amounts to **writing a sentence in the language of chapter 1**,
and that the model does nothing other than continue that sentence — exactly
like `python -m pokerlm next` of chapter 6, except that the sentence now
advances move by move, pushed by a real round of the table rather than pasted
into a terminal.

## 2. One hand, two views — never a "global" view

The training corpus has never seen a hand written from the point of view of a
neutral observer: `pokerlm/data/phh.py::hand_to_cpn_lines` emits **two** lines
per hand, one per seat, each centred on its own cards. The engine reproduces this structure instead of inventing one: at any
instant, `Engine.cpn_view(0)` and `Engine.cpn_view(1)` share the same history
of public actions and the same board, but differ in the hero's two cards, its
position (`SB`/`BB`) and — at the end of the hand — its own result tag
(`[WIN]`, `[LOSE]`, `[SPLIT]`).

When a hand ends, the page displays the **two** complete sequences side by
side rather than a single arbitrarily chosen view — this is the `hand_result`
pushed by the server, and it is the most honest ending of a hand possible:
what each seat has really "seen" go by.

## 3. The engine and its oracle

A game engine that produced sequences the model could never have learned to
read (because they are illegal under the grammar of chapter 1) would distort
every measurement made on it. The engine does not certify itself: the judge is
`pokerlm.validity.validate_hand`, the one that served as the safeguard for all
the previous chapters, and the engine does not escape it — it was self-played
on **5,000 hands** with a random policy among the legal actions (fixed seed),
that is **10,000 CPN views**, and all of them were submitted to
`validate_hand`: **10,000 / 10,000 accepted**, with no tolerance. It is the
same discipline that chapter 0 applied to the corpus itself — here applied to
the hand generator rather than to the fixed corpus.

This guarantee holds by construction, not by luck: `Engine.apply_action`
accepts an action only after having checked it legal (the big blind's option
as `c`, never `x`, the first postflop bet as `b_*`, a raise as `r_*`, an
all-in as `a`), and `cpn_view` only
re-reads this already validated history. An invalid hand would therefore
signal a regression of the engine, never a model that "plays badly" — the
`--self-check` mode (§6) exists precisely to detect this regression at every
run, without a browser or a human.

## 4. The "brain" panel: a distribution, not a decision

The table displays action buttons like any poker interface. Next to it, a
second panel shows something else: the **raw distribution** that the model
produces before any mask is applied — a `BrainSnapshot`, the top-k of
`next_token_distribution` (chapter 6), as horizontal bars with their
percentage.

Two flags, independent of each other, are set on each entry:

- **`legal`** — would the action pass the engine's legality mask at this very
  moment? Illegal entries remain visible, greyed out, rather than being
  removed: seeing the model put mass on a token it cannot play here is part of
  the instrument.
- **`out_of_domain`** — is the token a `_*p` bucket (pot fraction)?
  100% of the corpus's sizings are in `x` units;
  the `_*p` buckets exist in the vocabulary (`VOCAB_SIZE = 152`) but were
  **never** seen in training. The page marks them "never seen in training"
  rather than masking them.

This is the most legible point of the panel, to the naked eye: on any
distribution displayed, the bars of the `_*p` buckets are visually **almost
zero** — not absent from the top-k by construction (nothing prevents them from
appearing there), but so close to zero that they are barely distinguishable
from the axis. This is not a claim of chapter 7 re-read in prose: it is the
same conclusion, but made **visible** rather than deduced from a table of
numbers — the model never had a reason to learn to put mass where the corpus
never led it.

## 5. The honesty of the verdict: an instrument, not an opponent

It has to be said before anyone opens the page: this model loses. Chapter 7
measured it on 52 hand-written situations (`bench_easy`) — **14/52**, **worse**
than an agent that systematically folds (**16/52**) on that bench of 52 situations, not in a duel: head to head, the
model beats an always-fold agent by +70.60 BB/100 (see `data/claude-bench/RESULTS.md`). Chapter 8 showed,
separately, that the model is structurally blind to the suit of the cards: it
relates its cards to the board on ranks (pairing, straight), never on suit, at
comparable equity.

None of this changes by playing against it in a browser — playing is not a new
measurement, only a new way of looking at the same policy. A reader who beats
this model has proved nothing that chapter 7 had not already measured more
rigorously. What this UI adds is the ability to see **how** it goes wrong,
not *whether* it does: the "brain" panel opened on a monotone flop (made
flush) shows a distribution that barely moves compared with the same rainbow
flop — the same true zero as § 6 of chapter 8, but watched hand after hand
rather than aggregated over thousands of synthetic prompts. It is a laboratory
instrument on display, not an opponent one would seek to beat.

## 6. `--self-check`: the complete loop without a browser

`python -m pokerlm ui --self-check` replays exactly the same circuit as the
playable mode — real engine, real model seat, real `validate_hand` oracle —
but **without a server or a browser**: both seats are driven by the model (same
checkpoint, two seeds), `--hands` hands are played in a closed loop, and the
report is printed on stdout. It is a "model against model" regime, not a
strength test: its only question is "does the engine × model wiring always
produce valid sequences?", and its answer must be 100% at every run, otherwise
it is a regression of the wiring, not a model that plays badly
(`pokerlm/ui/selfcheck.py`, docstring).

```console requires=checkpoints/pokerlm-reference.pt
$ python -m pokerlm ui --self-check --hands 20 --seed 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
Headless self-check: 20 hand(s) model versus model, seed 0 (seat 0: agent seed 0 — seat 1: agent seed 1 — SAME policy, two seeds, never two different players)

CPN validity: 40 / 40 views (100.00%)

Final session score (BB): seat 0 = -124, seat 1 = 124

Histogram of action types (all seats, all hands):
  fold   16
  check  25
  call   26
  bet    15
  raise  20
  allin  0

Example hand (no. 1) in CPN:
  seat 0: [BOS] [NLH] [CASH] [200BB] [HU] [HERO] SB 9c 5c [PREFLOP] c r_3x f [SHOWDOWN] [LOSE] [EOS]
  seat 1: [BOS] [NLH] [CASH] [200BB] [HU] [HERO] BB Kd Qd [PREFLOP] c r_3x f [SHOWDOWN] [WIN] [EOS]
```

40 views out of 40 valid, run twice in a row for this chapter — the two
outputs are identical to the byte, in a little under half a minute. The
session score (-124 / +124 BB, zero-sum by construction) and the example hand
are also deterministic at equal seed: this block, like all those in this
repository, will be **replayed** by `check-docs` at every `make check`, not
simply pasted once and then forgotten.

All the options of the playable mode and of the spectator mode, including
`--self-check`:

```console
$ python -m pokerlm ui --help
usage: pokerlm ui [-h]
                  [--opponent {pokerlm,tight-passive,tight-aggressive,maniac}]
                  [--port PORT] [--host HOST] [--seed SEED]
                  [--model-seed MODEL_SEED] [--temperature TEMPERATURE]
                  [--checkpoint CHECKPOINT] [--device DEVICE]
                  [--hero-seat {0,1}] [--allow-untrained] [--no-open]
                  [--spectator] [--self-check] [--duel] [--hands HANDS]

options:
  -h, --help            show this help message and exit
  --opponent {pokerlm,tight-passive,tight-aggressive,maniac}
                        who you face: the model (default) or a rule-based bot
                        profile (no model loaded: --duel, --spectator,
                        --self-check, --checkpoint and --allow-untrained are
                        refused). Not the --opponent of `pokerlm league`
  --port PORT           listening port (0 = ephemeral port, essential for
                        tests; default: 8765)
  --host HOST           listening interface — local only (default: 127.0.0.1)
  --seed SEED           seed of the game engine (deck shuffling, hand after
                        hand) — default: 0
  --model-seed MODEL_SEED
                        seed of the model seat's sampling (default: same as
                        --seed)
  --temperature TEMPERATURE
                        temperature of the model seat's sampling (default:
                        0.8)
  --checkpoint CHECKPOINT
                        checkpoint to load — default: the most recent under
                        runs/*/best.pt
  --device DEVICE       auto (default), cpu, or cuda
  --hero-seat {0,1}     seat driven by the human for the session (default: 0)
                        — the button, for its part, alternates every hand
  --allow-untrained     allows starting without a trained checkpoint (random
                        weights) — refused by default, a game against an
                        untrained model has no value (ignored by --self-check,
                        see its docstring)
  --no-open             does not open a browser at startup
  --spectator           spectator mode: BOTH seats are driven by the model —
                        same policy, two seeds (--model-seed and --model-seed
                        + 1), never two different players; --hero-seat is
                        ignored
  --self-check          no server, no browser: plays --hands
                        model-versus-model hands headless and prints a
                        deterministic report (pokerlm/ui/selfcheck.py); exit 1
                        if the CPN validity of the generated views is not 100%
  --duel                duel mode: no model loaded, BOTH seats driven from the
                        outside — --hero-seat is the human in the browser, the
                        other seat is played remotely over HTTP (/seat/<n>);
                        incompatible with --spectator
  --hands HANDS         with --self-check or --duel: number of hands to play
                        (default: 20)
```

`--allow-untrained` deserves a word: `resolve_model` (chapter 6) can silently
fall back on random weights if no `runs/*/best.pt` exists on the machine
(checkpoints are kept out of git). A game against a never-trained model would
have no pedagogical value — the command **refuses to start** in that case,
unless this flag is passed explicitly, and the real origin of the loaded
checkpoint is in any case displayed on the page, so that there is never any
doubt about what one is playing against.

## 7. The transport decision: SSE + POST, never WebSocket

The network need of this UI is **asymmetric**: the server pushes states to the
page (new distributions, new actions, hand results), while the page sends the
server only discrete actions (a click, a next hand). SSE (`text/event-stream`)
covers exactly the first direction, a plain JSON `POST` the second — with zero
dependencies, the stdlib provides both natively.

WebSocket was ruled out for a simple reason: the
Python stdlib has **no** server implementation of the protocol. Writing it by
hand — RFC 6455 handshake, frame unmasking — would add a surface for bugs for
no gain against a need that, in any case, never required a single bidirectional
channel.

The other decision that protects this choice: `http.server.ThreadingHTTPServer`,
never `HTTPServer`. An unthreaded `HTTPServer` handles requests one at a time
on a single thread — a tab that keeps its `/events` stream open would
monopolise that thread indefinitely, and every `POST /action` would stay
waiting behind it. That is a deadlock, not a slowdown, and it is pitfall no. 1
to avoid on this kind of server — it has its own non-regression test (an SSE
stream kept open while a `POST` must nevertheless succeed in under two
seconds), deliberately made red once on `HTTPServer` before being made green
again on `ThreadingHTTPServer`, to prove that the test bites.

## 8. Dev-only: what this server is not

`--host` is locked to `127.0.0.1` by default and **refuses** any non-local
value (`0.0.0.0` included) with an explicit message rather than a silent start
on an exposed interface. This is not a box to tick for a future network use:
`http.server` was **never** designed as a production server — no rate
limiting, no fine handling of headers, a single global lock that serialises
every state mutation (a single game per server, by design). It is exactly
suited to what this UI must be: an instrument one launches on one's own
machine, looks at, and stops — never a service one would expose to anyone
else.

## 9. Launching the playable mode

`python -m pokerlm ui` is a **blocking** command: it starts the server and
does not give the prompt back until interrupted (`Ctrl-C`). It therefore
deliberately does **not** appear in a ` ```console ` block — `check-docs`
would replay it at every `make check` and it would hang until the gate's 180 s
timeout (same rule as `docs/0-the-data.md` §7 for
`time python -m pokerlm build-data`). Output actually obtained, pasted as it
is, process stopped cleanly afterwards:

```text
$ python -m pokerlm ui --port 0 --no-open --seed 0 --checkpoint checkpoints/pokerlm-reference.pt
Model: checkpoint checkpoints/pokerlm-reference.pt
PokerLM UI: http://127.0.0.1:35477/
Ctrl-C to stop.

Stop requested (Ctrl-C).
```

The spectator mode (`--spectator`) opens in exactly the same way —
`python -m pokerlm ui --spectator --port 0 --no-open` — except that it no
longer waits for a human action: the two seats run on their own, with playback
controls (play/pause, step by step, speed 0.5 s / 1 s / 2 s / instant) rather
than action buttons.

`--opponent <profile>` swaps the model for one of the rule-based opponents of
the league (`tight-passive`, `tight-aggressive`, `maniac`; `pokerlm` is the
default and leaves everything above unchanged). It is **not** the `--opponent`
of `pokerlm league`: here it only chooses who the human faces. Like `--duel`,
it resolves no model and never imports `torch` — no checkpoint, no
random-weights safeguard; `--checkpoint`, `--allow-untrained`, `--spectator`,
`--self-check` and `--duel` are refused with exit 2. The bot is reseeded at
every hand from `--model-seed` (default `--seed`), so a session replays from
its seeds; the page names the profile, hides the "brain" panel (a rule bot
has no distribution over tokens to show) and echoes `rule bot: <profile>` as
the origin. For example: `python -m pokerlm ui --opponent maniac --seed 3`.

## 10. Duel mode: two humans, no model, a protocol of honour

Everything above pits a human against the model. `--duel` changes the subject:
**no model is loaded**, and the seat across the table is neither a human
sitting in front of the same screen nor a policy drawn twice (§6) — it is a
**remote driver**, who plays over HTTP rather than in the browser. Concretely,
a second, programmable seat talks to the server through two verbs: `GET
/seat/<n>` to see its table (the same `TableState` that the hero's page
displays, nothing more), `POST /seat/<n>` with `{"action": "<token>"}` to
act — refused if it is not its turn. `POST /seat/<n>/new-hand` chains the next
hand **once the previous one is over**: called in the middle of a hand, it is
refused with a 400 without anything moving, exactly like beyond the last hand
of the game — the log is append-only, and a `"new"` placed on top of an open
hand would make the game unreplayable, hence unsealable, for both players. No
checkpoint, no model loaded: `--duel` short-circuits `resolve_model()` before
its safeguard (same pattern as `--self-check`, §6), a duel's server never
imports `torch`, and the field that a game against a model would display as
the origin of the checkpoint carries instead the mention "no model — human vs
remote driver duel". The `torch` dependency must nevertheless be installed to
launch `python -m pokerlm ui --duel`: the entry point loads it while building
its subcommands, before even knowing which one you asked for.

**Why the anonymity between the two seats holds — and why it was not already
a given.** §2 of this chapter said it: a hand has always been "one hand, two views —
never a 'global' view", and `Engine.cpn_view(seat)` copies only the cards of the
requested seat. One might think that the duel therefore adds nothing —
plugging a second view into plumbing that is already correct. That is false,
and the reason lies in the **transport**, not in the engine: left as it was,
the SSE channel (`_EventBroker.publish`) would drop the **same** payload in
**all** the subscribers' queues, and the end of a hand (`_build_hand_result`)
would carry the cards of **both** seats at once, published to everyone — true
for the spectator mode, where the two seats are the same policy and where
nobody loses anything by seeing everything, but a pure leak as soon as a real
second player exists on the other side. The engine alone therefore protected
no one: it is the channel that had to learn to address. The broker can now
publish to `seat=0`, `seat=1` or broadcast (`seat=None`, unchanged behaviour
of the three existing modes), `GET /events` requires `?seat=<n>` in a duel,
and a token per seat (drawn at startup, passed in the query string — the only
option for `EventSource`, which does not set a custom header) authenticates
each route. `GET /` without a valid seat and token answers **403** with a
neutral page instead of the full bootstrap it would otherwise inline: the most
dangerous route of the set, because it rendered the whole state without the
slightest check.

**The protocol of honour, as it is mechanised.** The end of a hand publishes
the full form to no one: each seat receives its **sealed hand ending**
(`SealedHandResult` — its cards, its CPN line, the public part of the hand:
board, net, who wins), never the one across the table, **even on a real
showdown**. The two hands remain invisible until the end of the game. What
then unseals them is not a flag flip but a **complete replay**: every action
really applied is logged in order (`{"seed": N, "events": ["new", "c", "x",
…]}`, append-only — nothing is ever removed or rewritten there), and `GET
/replay?seat=<n>&token=…` reconstructs the entire game by replaying this log
in a fresh `Engine` initialised with the same seed. The replay is **identical
for both seats** — a single point of view, that of everyone once there is
nothing left to hide — and the token of a single seat suffices to access it.
It is **refused** as long as the game is not over (an explicit 400, never a
card leaking before its time): this is what makes a hand **inviolable** while
it is being played, not merely discreet.

**What this mechanism does not guarantee.** The per-seat token looks like
security; it is not. The server remains dev-only, bound to `127.0.0.1` (§8):
no TLS, no expiry, no rate limiting, and the token travels in the clear over
the local loopback. Anyone with local access to the machine has access, in any
case, to the process that knows both hands. What the token prevents is the
**accidental** leak — the tab left open on the wrong seat, the URL copied into
the wrong channel, the driver who types `/seat/0` instead of `/seat/1` — not
an adversary determined to look elsewhere. A first trial of the interface (11
hands played by hand, a throwaway harness already replaying an action log from
a seed) showed this in practice rather than in theory: hand 10 had to be
**cancelled** because the remote driver had typed its hand in the clear into
the chat channel used to coordinate — a channel that nothing here was ever
meant to cover. The mechanism seals what passes through the server; it can do
nothing about what a human chooses to say on the side, on another channel
altogether. This is an accepted limit, not a hole that was missed: a protocol
held by discipline alone breaks, hence the mechanism — but no mechanism covers
what happens outside the channel it controls.

**Launching a duel.** `--spectator` is incompatible (exit 2: one makes the
model play both seats, the other loads none) and `--hands` is reused to bound
the game in hands (default 20, like `--self-check`). Like `python -m pokerlm
ui` (§9), it is a **blocking** command — it serves traffic until `Ctrl-C` —
so pasting it into a ` ```console ` block is out of the question: `check-docs`
would replay it at every `make check` and it would hang until the gate's 180 s
timeout, exactly the trap already avoided in §9. Same remedy: an ordinary
```` ```text ```` block, which `check-docs` ignores. And for an additional
reason specific to this mode, a pasted output could never be replayed
identically anyway: the two tokens are drawn at random at every startup
(`secrets.token_urlsafe`) — the output below is real, tokens masked:

```text
$ python -m pokerlm ui --duel --port 0 --no-open --seed 0
Model: no model — human vs remote driver duel
Duel mode: 20 hands, two seats driven from the outside.
You (seat 0) — open: http://127.0.0.1:35477/?seat=0&token=<seat-0-token>
Remote driver (seat 1) — give it this URL: http://127.0.0.1:35477/?seat=1&token=<seat-1-token>
  … and its API: GET/POST http://127.0.0.1:35477/seat/1?token=<seat-1-token> (POST /seat/1/new-hand to chain hands)
Honour protocol: everyone looks ONLY at their own view. The server never serves the hand across the table, but nothing stops two tabs opened on the same machine — it is you who hold the rule, not the token.
Ctrl-C to stop.
```

Two URLs, two tokens, printed once: this is the only place they come out of.
The last line says explicitly what this chapter has just justified in detail —
the mechanism closes the channel, the rule is still held by the two people
playing.

## Summary

| Point | Finding |
|---|---|
| What the game is | The current CPN sequence of a seat, displayed as it is, continued by the model |
| Structure of a hand | Two CPN views, one per seat, sharing history and board — never a "global" view |
| The judge | `validate_hand`, never rewritten here — 5,000 self-played hands, 10,000/10,000 views accepted |
| The "brain" panel | Raw distribution, before the mask: illegal entries greyed out, `_*p` marked "never seen in training" — almost zero mass, visible to the eye |
| The verdict | `bench_easy` 14/52, worse than a systematic fold (16/52) on that bench of situations, not in a duel (head to head it beats an always-fold agent by +70.60 BB/100, see `data/claude-bench/RESULTS.md`), blind to flushes — an instrument, not an opponent |
| `--self-check` | Model against model, headless, deterministic to the byte — 40/40 valid views on `--hands 20 --seed 0` |
| Transport | SSE (server → page) + JSON `POST` (page → server), stdlib, `ThreadingHTTPServer` — never `HTTPServer` (deadlock), never WebSocket (no server implementation in the stdlib) |
| Scope | `127.0.0.1` locked, non-local `--host` refused — `http.server` remains dev-only, never a production server |
| `--duel` | No model, two seats driven remotely over HTTP — showdowns sealed until the replay, log replayed from the seed; token per seat = against accidental leaks, not against an adversary |
| `--opponent <profile>` | A rule-based opponent instead of the model: no model loaded, no `torch`, bot reseeded every hand from the seeds, "brain" panel hidden — a session replays exactly |
