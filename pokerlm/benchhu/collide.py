"""D1: collisions of bet sizes (contract BC7).

A COLLISION GROUP is a set of at least two decisions whose RAW histories differ and whose tokenised context WITHOUT THE
CARDS is identical (the same seat acts, the same bucketed action sequence per street). The private hands of the members
are free to differ: a condition "same cards" would measure the rarity of a hand, not the loss of information.

Attributes measured per group, on the raw histories: `d_cote` (spread of the odds `to_call / (pot after the raise +
to_call)`), `d_tapis` (spread of the stack left behind the aggressor, in BB) and `d_masque` (the members whose legal
mask differs: a raise to the whole stack leaves no raise to the opponent). A decision is TOUCHED (`coll_info`) when its
group shows `d_cote >= 0.02`, or `d_tapis >= 20` BB, or a non-empty `d_masque`.

The BASE is the same flags recomputed with a table REFINED x2 (a geometric mean inserted between two consecutive tokens
of `BB_BUCKETS`; a table local to this module, `lang/` untouched) on the SAME decisions; `excess = share(current table)
- share(refined table)` is what a finer encoding would buy. Strata are never mixed:

- `S1`: preflop, facing a raise above 30 BB in total;
- `S2`: turn or river, facing a bet `b_*`, pot before the bet from 20 to 80 BB;
- `S4`: the worst case, the decisions of `S1` whose raise is bucketed `200x`.

The corpus holds two perspectives per hand and fwd / rev copies of the same deal: a decision is identified by (match,
deal, decision index) and deduplicated; the duplication factor (lines / decisions) is reported. When the fwd and the
rev copies of a deal hold different raw histories at the same index (the two bots swap seats, so the actions differ),
both are decisions: they stay apart under the key that keeps the source file, and the count is reported (`conflicts`).
The cluster of the bootstrap is the deal.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pokerlm.benchhu import inventory, lots
from pokerlm.lang.buckets import ALLIN_LABEL, ALLIN_RATIO, BB_BUCKETS, closest_bucket

COTE_THRESHOLD = 0.02
STACK_THRESHOLD = 20.0
BIG_RAISE_BB = 30.0
POT_WINDOW = (20.0, 80.0)
STRATA = ("S1", "S2", "S4")
_EPS = 1e-9
_CARD = re.compile(r"^[2-9TJQKA][cdhs]$")
_STREETS = ("[PREFLOP]", "[FLOP]", "[TURN]", "[RIVER]")
_STACK_TAG = re.compile(r"^\[(\d+)BB\]$")
_SMALL_BLIND, _BIG_BLIND = 0.5, 1.0


# ── the odds, the thresholds ─────────────────────────────────────────────────

def cote(to_call: float, pot_before_payment: float) -> float:
    """The price of the call: `to_call / (pot before the payment + to_call)`."""
    return to_call / (pot_before_payment + to_call)


def touched(d_cote: float, d_tapis: float, d_masque) -> bool:
    return d_cote >= COTE_THRESHOLD or d_tapis >= STACK_THRESHOLD or bool(d_masque)


# ── the tables ───────────────────────────────────────────────────────────────

def _refined_table() -> List[float]:
    values = [float(v) for v, _ in BB_BUCKETS]
    out: List[float] = []
    for low, high in zip(values, values[1:]):
        out.append(low)
        out.append(math.sqrt(low * high))
    out.append(values[-1])
    return out


REFINED_TABLE = tuple(_refined_table())


def bucket_id(amount_bb: float) -> str:
    """The label of `closest_bucket(amount, "x")`: `"allin"` from 1.5 times the largest bucket (300 BB)."""
    return closest_bucket(float(amount_bb), "x")


def refined_bucket_id(amount_bb: float) -> str:
    """The same snapping on `REFINED_TABLE` (relative distance, first value wins a tie)."""
    amount = float(amount_bb)
    if amount >= REFINED_TABLE[-1] * ALLIN_RATIO:
        return ALLIN_LABEL
    best = min(REFINED_TABLE, key=lambda value: abs(amount - value) / value)
    return f"{best:.6g}x"


# ── parsing of a corpus line ─────────────────────────────────────────────────

@dataclass(frozen=True)
class Event:
    street: str
    kind: str                    # f c x b r
    amount: Optional[float]      # raw amount (BB) of b / r


def match_of(src: str) -> str:
    """The match, without the fwd / rev orientation of the file."""
    return re.sub(r"(fwd|rev)(\.phhs)?$", "", src)


def hero_of(text: str) -> Tuple[Optional[str], Optional[str]]:
    """`(position, "Ah Kd")` of the line's hero, `(None, None)` when the header is not the corpus one."""
    tokens = text.split()
    if len(tokens) >= 8 and tokens[4] == "[HERO]" and tokens[5] in ("SB", "BB"):
        return tokens[5], f"{tokens[6]} {tokens[7]}"
    return None, None


def parse_line(text: str) -> Optional[Tuple[float, List[Event]]]:
    """`(stack_bb, events)` of a corpus line, or `None` when the line holds a token this module does not model (an
    amount in pot fractions, an all-in token): such a line is counted apart, never guessed."""
    tokens = text.split()
    stack = 200.0
    for tok in tokens:
        m = _STACK_TAG.match(tok)
        if m:
            stack = float(m.group(1))
            break
    if "[PREFLOP]" not in tokens:
        return None
    i = tokens.index("[PREFLOP]")
    street = "PREFLOP"
    events: List[Event] = []
    n = len(tokens)
    i += 1
    while i < n:
        tok = tokens[i]
        if tok == "[SHOWDOWN]":
            break
        if tok in _STREETS:
            street = tok.strip("[]")
            i += 1
            continue
        if _CARD.match(tok):
            i += 1
            continue
        if tok in ("b", "r"):
            if i + 2 >= n:
                return None
            try:
                amount = float(tokens[i + 1])
            except ValueError:
                return None
            if tokens[i + 2] != "x" or amount != amount:
                return None
            events.append(Event(street, tok, amount))
            i += 3
            continue
        if tok in ("f", "c", "x"):
            events.append(Event(street, tok, None))
            i += 1
            continue
        return None
    return stack, events


# ── the decisions ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Decision:
    key: Tuple[str, str, int]
    deal: Tuple[str, str]
    context: tuple
    context_refined: tuple
    raw: tuple
    amount: float
    cote: float
    tapis: float
    can_raise: bool
    bucket: str
    street: str
    strata: Tuple[str, ...]
    response: str = ""
    actor: str = ""
    pot: Optional[float] = None


def _token(event: Event, labeller) -> str:
    if event.kind in ("b", "r"):
        label = labeller(event.amount)
        return "a" if label == ALLIN_LABEL else f"{event.kind}_{label}"
    return event.kind


def _walk(stack: float, events: Sequence[Event]):
    """Yields `(response_index, facing_event_index, state)` for every action that answers a bet or a raise, with the
    accounting needed by the flags. The first preflop actor is the small blind, the first postflop actor the big blind;
    `r R x` is a raise TO `R` BB on the street, `b B x` a bet of `B` BB."""
    total = {"SB": _SMALL_BLIND, "BB": _BIG_BLIND}
    street_commit = {"SB": _SMALL_BLIND, "BB": _BIG_BLIND}
    street = "PREFLOP"
    actor = "SB"
    other = {"SB": "BB", "BB": "SB"}
    for j, event in enumerate(events):
        if event.street != street:
            street = event.street
            street_commit = {"SB": 0.0, "BB": 0.0}
            actor = "BB"
        if j > 0 and events[j - 1].street == street and events[j - 1].kind in ("b", "r"):
            facing = events[j - 1]
            aggressor = other[actor]
            to_call = street_commit[aggressor] - street_commit[actor]
            pot = total["SB"] + total["BB"]
            yield {
                "response": j, "facing": j - 1, "actor": actor, "aggressor": aggressor, "to_call": to_call,
                "pot_after": pot, "pot_before_bet": pot - to_call if facing.kind == "b" else None,
                "tapis": stack - total[aggressor], "street": street, "kind": facing.kind, "amount": facing.amount,
            }
        # apply the action of `actor`
        if event.kind == "c":
            pay = street_commit[other[actor]] - street_commit[actor]
            street_commit[actor] += pay
            total[actor] += pay
        elif event.kind in ("b", "r"):
            pay = min(event.amount, stack - (total[actor] - street_commit[actor])) - street_commit[actor]
            street_commit[actor] += pay
            total[actor] += pay
        actor = other[actor]


def _decisions_of(row: Mapping) -> Optional[List[Tuple[str, dict, Decision]]]:
    parsed = parse_line(row["text"])
    if parsed is None:
        return None
    stack, events = parsed
    match = match_of(row["src"])
    out = []
    for step in _walk(stack, events):
        strata: List[str] = []
        if step["street"] == "PREFLOP" and step["kind"] == "r" and step["amount"] > BIG_RAISE_BB:
            strata.append("S1")
            if bucket_id(step["amount"]) == "200x":
                strata.append("S4")
        elif step["street"] in ("TURN", "RIVER") and step["kind"] == "b":
            if POT_WINDOW[0] <= step["pot_before_bet"] <= POT_WINDOW[1]:
                strata.append("S2")
        if not strata:
            continue
        upto = events[: step["facing"] + 1]
        paths: Dict[str, List[list]] = {"cur": [], "ref": []}
        for name, labeller in (("cur", bucket_id), ("ref", refined_bucket_id)):
            by_street: List[list] = []
            last = None
            for ev in upto:
                if ev.street != last:
                    by_street.append([])
                    last = ev.street
                by_street[-1].append(_token(ev, labeller))
            paths[name] = by_street
        context = (step["actor"], tuple(tuple(s) for s in paths["cur"]))
        context_refined = (step["actor"], tuple(tuple(s) for s in paths["ref"]))
        raw = tuple((ev.street, ev.kind, ev.amount) for ev in upto)
        decision = Decision(
            key=(match, str(row["hand_id"]), step["response"]), deal=(match, str(row["hand_id"])), context=context,
            context_refined=context_refined, raw=raw, amount=step["amount"],
            cote=cote(step["to_call"], step["pot_after"]), tapis=step["tapis"],
            can_raise=step["tapis"] > _EPS, bucket=bucket_id(step["amount"]), street=step["street"],
            strata=tuple(strata), response=events[step["response"]].kind, actor=step["actor"],
            pot=step["pot_before_bet"],
        )
        out.append((row["src"], step, decision))
    return out


@dataclass
class Collected:
    """Decisions deduplicated per stratum, with the counts before deduplication."""
    decisions: Dict[str, Dict[tuple, Decision]] = field(default_factory=lambda: {s: {} for s in STRATA})
    lines: Dict[str, int] = field(default_factory=lambda: {s: 0 for s in STRATA})
    conflicts: Dict[str, int] = field(default_factory=lambda: {s: 0 for s in STRATA})
    cards: Dict[tuple, str] = field(default_factory=dict)
    rows: int = 0
    unsupported: int = 0


def collect(rows: Iterable[Mapping], *, keep=None) -> Collected:
    """One pass over the corpus: every decision of every stratum, deduplicated on (match, deal, index). `keep(row,
    decision)`, when given, drops the decisions it refuses (the duels of the engine keep the reference's own decisions
    only); by default every decision is kept."""
    out = Collected()
    for row in rows:
        out.rows += 1
        found = _decisions_of(row)
        if found is None:
            out.unsupported += 1
            continue
        hero_pos, hero_cards = hero_of(row["text"])
        for src, _, decision in found:
            if keep is not None and not keep(row, decision):
                continue
            used_key = decision.key
            for stratum in decision.strata:
                out.lines[stratum] += 1
                bucket = out.decisions[stratum]
                existing = bucket.get(decision.key)
                if existing is None:
                    bucket[decision.key] = decision
                elif existing.raw != decision.raw:
                    alt_key = (src, decision.key[1], decision.key[2])
                    used_key = alt_key
                    alt = bucket.get(alt_key)
                    if alt is None:
                        bucket[alt_key] = Decision(**{**decision.__dict__, "key": alt_key})
                        out.conflicts[stratum] += 1
            if hero_pos is not None and hero_pos == decision.actor:
                out.cards[used_key] = hero_cards
    return out


def responses(text: str) -> Optional[List[dict]]:
    """Every response to a bet or a raise in a corpus line (all streets, any size): `street`, `facing` (`b` or `r`),
    `amount`, `first` (the facing action is the first action of the hand), `actor` (`SB` or `BB`), `response`
    (`f`, `c`, `b` or `r`). `None` for a line this module does not model."""
    parsed = parse_line(text)
    if parsed is None:
        return None
    stack, events = parsed
    return [
        {
            "street": step["street"], "facing": step["kind"], "amount": step["amount"], "first": step["facing"] == 0,
            "actor": step["actor"], "response": events[step["response"]].kind,
        }
        for step in _walk(stack, events)
    ]


def review_replay(collected: Collected) -> dict:
    """The figures of the adverse review, replayed on the same decisions (stratum `S1`): decisions facing a raise above
    30 BB; those in a collision group whatever the cards (the definition above); those in such a group with a spread of
    the stack left of at least 20 BB; the same two counts when the group also requires the same hole cards of the
    acting hand (the condition the review measured, which mostly measures the rarity of a hand)."""
    decisions = list(collected.decisions["S1"].values())
    groups = _groups(decisions, "context")
    in_group = {k for g in groups for k in g.members}
    in_group_wide = {k for g in groups if g.d_tapis >= STACK_THRESHOLD for k in g.members}
    same_cards: Dict[tuple, List[Decision]] = {}
    for d in decisions:
        cards = collected.cards.get(d.key)
        if cards is not None:
            same_cards.setdefault((d.context, frozenset(cards.split())), []).append(d)
    cards_in, cards_wide = set(), set()
    for members in same_cards.values():
        if len({m.raw for m in members}) < 2:
            continue
        cards_in.update(m.key for m in members)
        if max(m.tapis for m in members) - min(m.tapis for m in members) >= STACK_THRESHOLD:
            cards_wide.update(m.key for m in members)
    return {
        "decisions": len(decisions),
        "in_group": len(in_group),
        "in_group_stack_spread_20": len(in_group_wide),
        "same_cards_in_group": len(cards_in),
        "same_cards_stack_spread_20": len(cards_wide),
        "decisions_with_known_cards": sum(1 for d in decisions if d.key in collected.cards),
    }


# ── the gap with the adverse review ─────────────────────────────────────────

#: The populations of `review_gap`, from the one D1 measures to the one the review counted. They differ in ONE thing:
#: which occurrences of a decision are counted.
#: - `unique-decisions`: every decision of the history of every line, whoever acts, deduplicated on
#:   (match, deal, index) (what D1 measures);
#: - `acting-hand-known`: the same decisions restricted to those whose acting seat is the hero of a line of the corpus
#:   (the cards of the acting hand are known), still deduplicated;
#: - `hero-lines`: one occurrence per corpus line whose hero is the acting seat, no deduplication across lines (the
#:   fwd and rev copies of a deal, and the two perspectives, are counted as they stand).
REVIEW_POPULATIONS = ("unique-decisions", "acting-hand-known", "hero-lines")


def _count_in_groups(items: Sequence[Tuple[tuple, tuple, float]], *, strict: bool = False) -> dict:
    """`items` are `(context, raw, tapis)`, one per occurrence. A group = at least two distinct raw histories under one
    context; every occurrence of a group is counted. `wide` = groups whose stack spread is `>= 20` BB (`> 20` when
    `strict`)."""
    by_context: Dict[tuple, List[Tuple[tuple, float]]] = {}
    for context, raw, tapis in items:
        by_context.setdefault(context, []).append((raw, tapis))
    in_group = wide = groups = 0
    for members in by_context.values():
        if len({raw for raw, _ in members}) < 2:
            continue
        groups += 1
        in_group += len(members)
        spread = max(t for _, t in members) - min(t for _, t in members)
        if spread > STACK_THRESHOLD if strict else spread >= STACK_THRESHOLD:
            wide += len(members)
    return {"decisions": len(items), "in_group": in_group, "in_group_stack_spread_20": wide, "groups": groups}


def review_gap(rows: Sequence[Mapping]) -> dict:
    """The stratum `S1` counted under each population of `REVIEW_POPULATIONS` (the cause of the gap with the review),
    then the other parameters the review could have used, each varied alone on the review's population `hero-lines`
    (a strict threshold on the spread, the fwd copies only, the rev copies only)."""
    rows = list(rows)
    collected = collect(rows)
    decisions = list(collected.decisions["S1"].values())
    populations = {
        "unique-decisions": [(d.context, d.raw, d.tapis) for d in decisions],
        "acting-hand-known": [(d.context, d.raw, d.tapis) for d in decisions if d.key in collected.cards],
    }
    lines: List[Tuple[str, tuple, tuple, float]] = []
    for row in rows:
        found = _decisions_of(row)
        hero_pos, _ = hero_of(row["text"])
        for _, _, d in found or ():
            if "S1" in d.strata and hero_pos is not None and hero_pos == d.actor:
                lines.append((row["src"], d.context, d.raw, d.tapis))
    populations["hero-lines"] = [(c, r, t) for _, c, r, t in lines]
    out = {"populations": {name: _count_in_groups(populations[name]) for name in REVIEW_POPULATIONS}}
    out["populations_order"] = list(REVIEW_POPULATIONS)
    others = {
        "strict-threshold(>20)": _count_in_groups(populations["hero-lines"], strict=True),
        "fwd-copies-only": _count_in_groups([(c, r, t) for s, c, r, t in lines if s.endswith("fwd.phhs")]),
        "rev-copies-only": _count_in_groups([(c, r, t) for s, c, r, t in lines if s.endswith("rev.phhs")]),
        "same-cards-condition": None,
    }
    same: Dict[tuple, List[tuple]] = {}
    for row in rows:
        hero_pos, cards = hero_of(row["text"])
        for _, _, d in _decisions_of(row) or ():
            if "S1" in d.strata and hero_pos is not None and hero_pos == d.actor:
                same.setdefault((d.context, frozenset(cards.split())), []).append((d.raw, d.tapis))
    n = in_group = wide = 0
    for members in same.values():
        n += len(members)
        if len({raw for raw, _ in members}) < 2:
            continue
        in_group += len(members)
        if max(t for _, t in members) - min(t for _, t in members) >= STACK_THRESHOLD:
            wide += len(members)
    others["same-cards-condition"] = {"decisions": n, "in_group": in_group, "in_group_stack_spread_20": wide}
    out["other_parameters_on_hero_lines"] = others
    return out


# ── groups and measure ───────────────────────────────────────────────────────

@dataclass
class Group:
    context: tuple
    members: List[Tuple[str, str, int]]
    d_cote: float
    d_tapis: float
    d_masque: tuple
    touched: bool = False


def _groups(decisions: Sequence[Decision], attr: str) -> List[Group]:
    buckets: Dict[tuple, List[Decision]] = {}
    for decision in decisions:
        buckets.setdefault(getattr(decision, attr), []).append(decision)
    out: List[Group] = []
    for context, members in buckets.items():
        if len({m.raw for m in members}) < 2:
            continue
        members = sorted(members, key=lambda m: (m.amount, repr(m.raw), m.key))
        base_mask = members[0].can_raise
        cotes = [m.cote for m in members]
        tapis = [m.tapis for m in members]
        group = Group(
            context=context, members=[m.key for m in members], d_cote=max(cotes) - min(cotes),
            d_tapis=max(tapis) - min(tapis), d_masque=tuple(m.key for m in members if m.can_raise != base_mask),
        )
        group.touched = touched(group.d_cote, group.d_tapis, group.d_masque)
        out.append(group)
    out.sort(key=lambda g: (g.context, g.members[0]))
    return out


def _touched_keys(groups: Iterable[Group]) -> set:
    keys = set()
    for group in groups:
        if group.touched:
            keys.update(group.members)
    return keys


@dataclass
class Measure:
    stratum: str
    lines: int
    decisions: int
    duplication: Optional[float]
    deals: int
    conflicts: int
    groups: List[Group]
    refined_groups: List[Group]
    coll_info: int
    share: Optional[float]
    refined_share: Optional[float]
    excess: Optional[float]
    excess_ci: Optional[Tuple[float, float]]
    examples: List[dict]


def _example(group: Group, by_key: Mapping[tuple, Decision]) -> dict:
    first, last = by_key[group.members[0]], by_key[group.members[-1]]
    path = group.context[1]
    prefix = " | ".join(" ".join(tokens) for tokens in path)
    return {
        "prefix": prefix, "actor": group.context[0], "cotes": (first.cote, last.cote),
        "tapis": (first.tapis, last.tapis), "amounts": (first.amount, last.amount),
        "d_cote": group.d_cote, "d_tapis": group.d_tapis, "touched": group.touched,
    }


def summarize(collected: Collected, stratum: str, *, n_boot: int = 2000) -> Measure:
    if stratum not in STRATA:
        raise ValueError(f"unknown stratum {stratum!r} (expected among {list(STRATA)})")
    decisions = list(collected.decisions[stratum].values())
    lines = collected.lines[stratum]
    groups = _groups(decisions, "context")
    refined_groups = _groups(decisions, "context_refined")
    touched_now, touched_ref = _touched_keys(groups), _touched_keys(refined_groups)
    n = len(decisions)
    if n == 0:
        return Measure(stratum, lines, 0, None, 0, collected.conflicts[stratum], groups, refined_groups, 0, None, None,
                       None, None, [])
    coll_info = len(touched_now)
    share, refined_share = coll_info / n, len(touched_ref) / n
    values = [float(d.key in touched_now) - float(d.key in touched_ref) for d in decisions]
    samples = lots.cluster_bootstrap(values, [d.deal for d in decisions], n_boot=n_boot, seed=inventory.BENCH_BOOT)
    low, high = lots.percentile_interval(samples)
    excess = share - refined_share
    by_key = {d.key: d for d in decisions}
    ordered = sorted(groups, key=lambda g: (not g.touched, -g.d_cote, -g.d_tapis, g.context))
    return Measure(
        stratum=stratum, lines=lines, decisions=n, duplication=lines / n, deals=len({d.deal for d in decisions}),
        conflicts=collected.conflicts[stratum], groups=groups, refined_groups=refined_groups, coll_info=coll_info,
        share=share, refined_share=refined_share, excess=excess, excess_ci=(low, high),
        examples=[_example(g, by_key) for g in ordered[:3]],
    )


def measure(rows: Iterable[Mapping], stratum: str, *, n_boot: int = 2000) -> Measure:
    """The measure of one stratum on corpus rows `{"text", "src", "hand_id", "seat"}`."""
    if stratum not in STRATA:
        raise ValueError(f"unknown stratum {stratum!r} (expected among {list(STRATA)})")
    return summarize(collect(rows), stratum, n_boot=n_boot)


__all__ = [
    "COTE_THRESHOLD", "Collected", "Decision", "Event", "Group", "Measure", "POT_WINDOW", "REFINED_TABLE", "STACK_THRESHOLD",
    "STRATA", "REVIEW_POPULATIONS", "bucket_id", "collect", "cote", "hero_of", "match_of", "measure", "parse_line", "refined_bucket_id",
    "responses", "review_gap", "review_replay", "summarize", "touched",
]
