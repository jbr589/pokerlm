"""CLI of the `python -m pokerlm ui` subcommand — in the exact style of
`pokerlm/sample.py::add_sample_arguments` (an `add_*_arguments` function that
populates an `argparse.ArgumentParser`, a `run_*` function that executes it).

The server itself (`pokerlm/ui/server.py`) is imported **lazily**,
inside `run_ui()` — same convention as the other subcommands of
`pokerlm/__main__.py` (`torch` and the like are only loaded if the chosen
subcommand needs them).

# `--self-check` — an entirely separate path

`run_ui()` handles `--self-check` first of all, even before the `--host`
check: this path never touches the network (neither server nor browser),
which is its whole point (`pokerlm/ui/selfcheck.py`, see its docstring). It
also switches `--device auto` to `cpu` — never GPU auto-detection, which
would break byte-exact determinism from one machine to another — and ignores
`--allow-untrained`: the CPN validity it measures is guaranteed by
construction by the engine, regardless of the quality of the weights (see
`pokerlm/ui/selfcheck.py`), so the refusal to start on random weights
(designed for a HUMAN game with no pedagogical value) has no place here.

# `--spectator` — both seats driven by the model

No human seat: `pokerlm.ui.mirror.make_mirror_agents` builds both
`ModelAgent`s on the SAME loaded model (`--model-seed` and `--model-seed + 1`
— never two separately entered seeds, see its docstring). `--hero-seat`
is ignored in this mode (no hero). The random-weights safeguard
(`--allow-untrained`) applies here exactly as in "play" mode:
watching a random policy play against itself has no more pedagogical
value than playing it yourself.

# `--duel` — the only mode that resolves NO model

Both seats are driven from the outside: `--hero-seat` is the human in the
browser, the other seat is played remotely over HTTP (`/seat/<n>`). Like
`--self-check`, this mode is handled **before** `resolve_model()` and its
"RANDOM weights" safeguard — for the same reason, in fact: this safeguard
protects a game AGAINST the model, and there is no model here. A duel must
start **without any checkpoint** (`runs/*/best.pt` absent); this is why the
duel branch of `run_ui()` never imports `pokerlm.sample`, and why
building the server never loads `torch` (dedicated test). The `torch`
dependency, for its part, remains required to REACH this mode from the
command line: `python -m pokerlm` imports it while building its sub-parsers,
before any dispatch — it is the entry point that requires it, not the duel.
`TableState.checkpoint` receives `DUEL_CHECKPOINT_LABEL` there, never an
empty string that would suggest a lost checkpoint.

`--spectator` is incompatible (exit 2): one makes the model play both
seats, the other loads none. `--hands` is reused for the number of hands
of the game — two modes bounded in hands, no reason to invent a second
name. At startup, both URLs (the human's and the remote driver's) are
printed with their token: this is the only place they come out of.

# `--opponent <profile>` — a rule bot, no model

`--opponent` picks who the human faces: `pokerlm` (default, the model — the
path described everywhere else in this docstring, unchanged) or one of the
rule-based profiles of `pokerlm.league.rulebots` (`tight-passive`,
`tight-aggressive`, `maniac`). It is NOT the `--opponent` of `pokerlm league`,
which names an opponent of the league's matches. Against a profile, **no
model is resolved**: like `--duel`, this path never imports `pokerlm.sample`
nor `torch`, so it needs no checkpoint and the "RANDOM weights" safeguard
does not apply. The bot is reseeded every hand from `--model-seed` (default
`--seed`); `TableState.checkpoint` is `"rule bot: <profile>"` and `brain` is
always `None` (the page then hides the "brain" panel). The options that
mean "a model is involved" — `--checkpoint`, `--allow-untrained`,
`--spectator`, `--self-check` — and `--duel` (no bot at all) are refused
with exit 2, before anything else.

# The checkpoint safeguard

`pokerlm.sample.resolve_model()` falls back SILENTLY to RANDOM weights if
no `runs/*/best.pt` exists (`*.pt` is outside git — see `.gitignore`): this
is the intended behaviour for `sample`/`next` (inspection commands), but a
game against an untrained model has no pedagogical value and could go
unnoticed. `run_ui()` therefore refuses to start in that case, unless
`--allow-untrained` is explicit — and, in all cases, prints the actual
origin of the model (checkpoint or random weights) before opening the
server, and echoes it in the page (`TableState.checkpoint`).
"""

from __future__ import annotations

import argparse
import textwrap
import sys

from .server import (
    DEFAULT_DUEL_HANDS,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DUEL_CHECKPOINT_LABEL,
    LOCAL_HOSTS,
    rule_bot_label,
)

#: The `--opponent` value that keeps the model as the opposing seat.
MODEL_OPPONENT = "pokerlm"

#: The rule-based profiles accepted by `--opponent`. Duplicated from
#: `pokerlm.league.rulebots.PROFILES` rather than imported (it keeps
#: `--help` free of that import); `tests/test_ui_rule_bot.py` keeps them in sync.
RULE_BOT_OPPONENTS = ("tight-passive", "tight-aggressive", "maniac")

#: Duplicated from `pokerlm.ui.selfcheck.DEFAULT_HANDS` rather than imported:
#: this module stays loadable without `torch` as long as no subcommand needs
#: it (see the docstring) — importing `pokerlm.ui.selfcheck` here, even just
#: for this constant, would break that laziness (it imports
#: `pokerlm.ui.mirror` -> `pokerlm.ui.agent` -> `torch`). A dedicated test
#: (`tests/test_ui_server.py`) keeps the two in sync.
DEFAULT_SELF_CHECK_HANDS = 20

#: Prefix of the origin returned by `pokerlm.sample.resolve_model()` when no
#: checkpoint was found — see its docstring. Closed vocabulary of THIS
#: module: if `resolve_model()` ever changes this prefix without this file
#: being resynchronised, the refusal below would stop triggering silently
#: rather than crashing loudly — hence the dedicated test
#: (`tests/test_ui_server.py`/`tests/test_ui_agent.py`).
UNTRAINED_ORIGIN_PREFIX = "RANDOM weights"


class _HelpFormatter(argparse.HelpFormatter):
    """argparse wraps help text with `textwrap`, which breaks on hyphens by
    default and printed `--self-` / `check`: never break inside a word."""

    def _split_lines(self, text: str, width: int) -> list[str]:
        text = self._whitespace_matcher.sub(" ", text).strip()
        return textwrap.wrap(text, width, break_on_hyphens=False)


def add_ui_arguments(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = _HelpFormatter
    parser.add_argument(
        "--opponent",
        choices=(MODEL_OPPONENT, *RULE_BOT_OPPONENTS),
        default=MODEL_OPPONENT,
        help="who you face: the model (default) or a rule-based bot profile "
        "(no model loaded: --duel, --spectator, --self-check, --checkpoint and "
        "--allow-untrained are refused). Not the --opponent of `pokerlm league`",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"listening port (0 = ephemeral port, essential for tests; default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"listening interface — local only (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of the game engine (deck shuffling, hand after hand) — default: 0",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help="seed of the model seat's sampling (default: same as --seed)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="temperature of the model seat's sampling (default: 0.8)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="checkpoint to load — default: the most recent under runs/*/best.pt",
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="auto (default), cpu, or cuda"
    )
    parser.add_argument(
        "--hero-seat",
        type=int,
        default=0,
        choices=(0, 1),
        help="seat driven by the human for the session (default: 0) — the button, "
        "for its part, alternates every hand",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="allows starting without a trained checkpoint (random weights) — "
        "refused by default, a game against an untrained model has no value "
        "(ignored by --self-check, see its docstring)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="does not open a browser at startup",
    )
    parser.add_argument(
        "--spectator",
        action="store_true",
        help="spectator mode: BOTH seats are driven by the model — "
        "same policy, two seeds (--model-seed and --model-seed + 1), "
        "never two different players; --hero-seat is ignored",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="no server, no browser: plays --hands model-versus-model hands "
        "headless and prints a deterministic report "
        "(pokerlm/ui/selfcheck.py); exit 1 if the CPN validity of the "
        "generated views is not 100%%",
    )
    parser.add_argument(
        "--duel",
        action="store_true",
        help="duel mode: no model loaded, BOTH seats driven from the "
        "outside — --hero-seat is the human in the browser, the other seat "
        "is played remotely over HTTP (/seat/<n>); incompatible with --spectator",
    )
    parser.add_argument(
        "--hands",
        type=int,
        default=DEFAULT_SELF_CHECK_HANDS,
        help="with --self-check or --duel: number of hands to play (default: "
        f"{DEFAULT_SELF_CHECK_HANDS})",
    )


def _run_self_check(args: argparse.Namespace) -> int:
    """No network, no server — see the module docstring. `getattr(...,
    default)` everywhere: this function, like `run_ui()`, must remain
    usable with a partial `argparse.Namespace` (see
    `tests/test_ui_server.py`, which builds one by hand for other
    scenarios without ever setting `hands`/`self_check`)."""
    hands = getattr(args, "hands", DEFAULT_SELF_CHECK_HANDS)
    if hands < 1:
        print(
            f"pokerlm ui --self-check: --hands must be >= 1 (got {hands})",
            file=sys.stderr,
        )
        return 2

    from pokerlm.sample import resolve_device, resolve_model
    from pokerlm.ui.selfcheck import run_self_check

    # Never `auto`: a byte-replayable output must not depend on the
    # presence of a GPU (see the module docstring). Explicit `cpu`/`cuda`
    # go through `resolve_device` unchanged (no-op on an already-resolved
    # value).
    device = "cpu" if args.device == "auto" else resolve_device(args.device)
    model, origin = resolve_model(args.checkpoint, args.seed, device)

    return run_self_check(
        model,
        hands=hands,
        seed=args.seed,
        device=device,
        checkpoint_origin=origin,
        temperature=args.temperature,
    )


def _refuse_rule_bot_options(args: argparse.Namespace, profile: str) -> int:
    """Exit 2 when `--opponent <profile>` is combined with an option that
    needs a model (or no bot at all); 0 when compatible."""
    clashes = [
        flag
        for flag, active in (
            ("--duel", getattr(args, "duel", False)),
            ("--spectator", getattr(args, "spectator", False)),
            ("--self-check", getattr(args, "self_check", False)),
            ("--checkpoint", getattr(args, "checkpoint", None) is not None),
            ("--allow-untrained", getattr(args, "allow_untrained", False)),
        )
        if active
    ]
    if not clashes:
        return 0
    print(
        f"pokerlm ui: --opponent {profile} is incompatible with {', '.join(clashes)} — a rule bot "
        "loads no model (and takes no checkpoint), and it is a seat against the human",
        file=sys.stderr,
    )
    return 2


def run_ui(args: argparse.Namespace) -> int:
    opponent = getattr(args, "opponent", MODEL_OPPONENT)
    rule_bot = opponent if opponent != MODEL_OPPONENT else None
    if rule_bot is not None:
        refused = _refuse_rule_bot_options(args, rule_bot)
        if refused:
            return refused

    if getattr(args, "self_check", False):
        return _run_self_check(args)

    duel = getattr(args, "duel", False)
    spectator = getattr(args, "spectator", False)
    if duel and spectator:
        # Exit 2 (not 1): this is a USAGE error, the same class as those
        # argparse handles itself. They are mutually exclusive by nature —
        # the spectator watches two seats played by the model, the duel
        # loads none.
        print(
            "pokerlm ui: --duel and --spectator are incompatible — spectator "
            "mode makes the MODEL play both seats, duel mode loads none "
            "(both seats are driven from the outside)",
            file=sys.stderr,
        )
        return 2
    if duel:
        hands = getattr(args, "hands", DEFAULT_SELF_CHECK_HANDS)
        if hands < 1:
            print(
                f"pokerlm ui --duel: --hands must be >= 1 (got {hands})",
                file=sys.stderr,
            )
            return 2

    if args.host not in LOCAL_HOSTS:
        print(
            f"pokerlm ui: --host {args.host!r} refused — this server is dev-only and "
            f"only listens on a local interface ({', '.join(sorted(LOCAL_HOSTS))}), "
            "never exposed to the network",
            file=sys.stderr,
        )
        return 1

    if rule_bot is not None:
        # Same shape as the duel: no `pokerlm.sample`, no `torch`, no
        # safeguard — there is no model whose weights could be random.
        model = None
        device = "cpu"  # ignored: the bot is not a neural network
        origin = rule_bot_label(rule_bot)
    elif duel:
        # NO import of `pokerlm.sample` on this path, and therefore no
        # `torch`: a duel loads no model, it must start on a machine that has
        # neither `runs/*/best.pt` nor `torch` installed (see the module
        # docstring). The "RANDOM weights" safeguard below is bypassed for
        # the same reason as in `--self-check`: it protects a game AGAINST
        # the model, and there is no model here.
        model = None
        device = "cpu"  # ignored: no agent is built in a duel
        origin = DUEL_CHECKPOINT_LABEL
    else:
        from pokerlm.sample import resolve_device, resolve_model

        device = resolve_device(args.device)
        model, origin = resolve_model(args.checkpoint, args.seed, device)
        if origin.startswith(UNTRAINED_ORIGIN_PREFIX) and not args.allow_untrained:
            print(
                f"pokerlm ui: {origin} — refusing to start without a trained checkpoint "
                "(a game against an untrained model has no pedagogical value); "
                "re-run with --allow-untrained to force startup on these random "
                "weights (dev/debug only)",
                file=sys.stderr,
            )
            return 1

    from .server import UIServer, seat_url

    model_seed = args.model_seed if args.model_seed is not None else args.seed
    #: The default on the DUEL path is the duel's (`DEFAULT_DUEL_HANDS`), not
    #: the self-check's: `--hands` serves both modes, but a caller that
    #: builds a `Namespace` without `hands` (test, programmatic call) must
    #: fall back on the bound that `DuelGame` documents as its own. The two
    #: constants have the same value, and a dedicated test
    #: (`tests/test_ui_server.py`) keeps that equality — but this is the one
    #: the duel reads.
    duel_hands = getattr(args, "hands", DEFAULT_DUEL_HANDS)
    server = UIServer(
        (args.host, args.port),
        seed=args.seed,
        model=model,
        device=device,
        checkpoint_origin=origin,
        model_seed=model_seed,
        temperature=args.temperature,
        hero_seat=args.hero_seat,
        spectator=spectator,
        duel=duel,
        duel_hands=duel_hands,
        rule_bot=rule_bot,
    )
    try:
        host, port = server.server_address[:2]
        url = f"http://{host}:{port}/"
        print(f"Model: {origin}", flush=True)
        if rule_bot is not None:
            print(
                f"Opponent: rule bot, profile {rule_bot} (no model; reseeded every hand "
                f"from seed {model_seed}).",
                flush=True,
            )
        if spectator:
            print(
                f"Spectator mode: BOTH seats play the SAME policy "
                f"(agent seed {model_seed} and {model_seed + 1}) — this is NOT "
                "two different players.",
                flush=True,
            )
        if duel:
            human = args.hero_seat
            remote = 1 - human
            url = seat_url(host, port, human, server.seat_tokens[human])
            print(f"Duel mode: {duel_hands} hands, two seats driven from the outside.", flush=True)
            print(f"You (seat {human}) — open: {url}", flush=True)
            print(
                f"Remote driver (seat {remote}) — give it this URL: "
                f"{seat_url(host, port, remote, server.seat_tokens[remote])}",
                flush=True,
            )
            print(
                f"  … and its API: GET/POST http://{host}:{port}/seat/{remote}"
                f"?token={server.seat_tokens[remote]} "
                f"(POST /seat/{remote}/new-hand to chain hands)",
                flush=True,
            )
            print(
                "Honour protocol: everyone looks ONLY at their own view. The "
                "server never serves the hand across the table, but nothing stops "
                "two tabs opened on the same machine — it is you who hold the "
                "rule, not the token.",
                flush=True,
            )
        else:
            print(f"PokerLM UI: {url}", flush=True)
        print("Ctrl-C to stop.", flush=True)

        if not args.no_open:
            import webbrowser

            webbrowser.open(url)

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStop requested (Ctrl-C).")
    finally:
        server.server_close()

    return 0
