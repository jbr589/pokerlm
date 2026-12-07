"""Preflop decision points extracted from the real hands of `test.jsonl`.

The corpus (ACPC 2009, heads-up, 200 BB) is **raw** text: `r 3 x` (raise to 3 BB),
never the bucketed `r_3x`. Each hand appears once per seat (two records, the hero
being the SB then the BB). A *candidate* is a point where the hero has to act
preflop and the betting is still open; its prompt is the prefix of the record up
to that point (`preprocess`-ed, i.e. as the model sees it, cards of the hero
included).

Families (the only candidates of the experiment):

* `FA`  - SB opening: the SB speaks first, no action before it.
* `FB`  - facing a raise: the last action is a raise by the opponent.
* limped pots (`c` then the BB to act) and every other point are not candidates.

This module only extracts; labelling is the oracle's job, selection and
partition are `splits`'.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from pokerlm.lang.tokenizer import preprocess
from pokerlm.equity import canonical_hand_of
from . import legal

CORPUS_ENV = "POKERLM_CORPUS_DIR"
SPLIT_FILES = ("train.jsonl", "val.jsonl", "test.jsonl")


def corpus_dir(path: Optional[str] = None) -> Path:
    d = path or os.environ.get(CORPUS_ENV)
    if not d:
        raise SystemExit(f"{CORPUS_ENV} is not set (directory holding train/val/test.jsonl)")
    return Path(d)


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_corpus(directory: Path, checksums: Dict[str, str]) -> None:
    """Refuse (SystemExit 2) a corpus file whose SHA-256 differs from `checksums`."""
    for name, expected in checksums.items():
        got = file_sha256(Path(directory) / name)
        if got != expected:
            raise SystemExit(f"corpus file {name}: SHA-256 {got} != expected {expected}")


def hand_key(src: str, hand_id: str) -> str:
    """Short, stable, path-free identifier of a hand `(src, hand_id)`."""
    return hashlib.sha256(f"{src}\x00{hand_id}".encode("utf-8")).hexdigest()[:12]


def iter_records(path: Path) -> Iterator[dict]:
    """Yield `{"text","src","hand_id","seat"}` records, in file order."""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def _split_record(text: str) -> Tuple[List[str], List[str]]:
    toks = text.split()
    i = toks.index("[PREFLOP]")
    j = i + 1
    while j < len(toks) and not toks[j].startswith("["):
        j += 1
    return toks[:i], toks[i + 1:j]


def decision_points(text: str) -> List[dict]:
    """Candidate decision points (FA / FB) of one record, in play order."""
    header, action_tokens = _split_record(text)
    pos = header[5]  # [NLH] [CASH] [200BB] [HU] [HERO] <SB|BB> <card> <card>
    cards = f"{header[6]} {header[7]}"
    hero = 0 if pos == "SB" else 1
    if "a" in action_tokens or any(t.startswith("r_") for t in action_tokens):
        raise ValueError("bucketed or all-in token in a raw corpus record")
    actions = legal.parse_actions(action_tokens)
    ends = [0]  # ends[k] = number of raw tokens holding the first k actions
    for act in actions:
        ends.append(ends[-1] + (3 if act[0] == "r" else 1))
    out: List[dict] = []
    for k in range(len(actions) + 1):
        st = legal.replay(actions[:k])
        if st.closed or st.turn != hero:
            continue
        if k == 0:
            family = "FA" if pos == "SB" else None
        elif actions[k - 1][0] == "r":
            family = "FB"
        else:
            family = None  # facing a limp (BB option) or anything else: not a candidate
        if family is None:
            continue
        # the raw prefix of the prompt: header, [PREFLOP], the actions seen so far
        raw_prefix = " ".join(header + ["[PREFLOP]"] + action_tokens[:ends[k]])
        out.append({
            "family": family,
            "position": pos,
            "cards": cards,
            "hand_class": canonical_hand_of(header[6], header[7]),
            "raw_prefix": raw_prefix,
            "prompt": preprocess(raw_prefix),
            "decision_index": k,
            "n_raises": st.n_raises,
            "limped": bool(actions[:1] == [("c",)]),
            "raise_to": st.level,
            "invested": st.street_in[hero],
            "to_call": st.to_call,
        })
    return out


def candidates(path: Path) -> List[dict]:
    """All candidates of a corpus file, grouped per hand.

    Returns a list of `{"hand": key, "points": [candidate, ...]}` sorted by hand
    key (so that the result does not depend on the file order)."""
    by_hand: Dict[str, List[dict]] = {}
    for rec in iter_records(path):
        pts = decision_points(rec["text"])
        if not pts:
            continue
        key = hand_key(rec["src"], rec["hand_id"])
        by_hand.setdefault(key, []).extend(pts)
    return [{"hand": k, "points": by_hand[k]} for k in sorted(by_hand)]
