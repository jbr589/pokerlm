"""Duplicate duel between two agents or two checkpoints (guard G7, and the noise floor).

Every seed is one deal played twice with the seats swapped (`play_duplicate`), so luck of the
cards cancels out. `net_bb100 = 100 * sum(pair net of agent_a) / (2 * pairs)`, the unit of the
league report, and `ci` its 95 percent bootstrap interval over the pairs (the league's own
function). Command line: both checkpoints are explicit, there is no default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Sequence

DEFAULT_SEED_BASE = 1000
DEFAULT_DEALS = 750


def duel_agents(agent_a, agent_b, seeds: Sequence[int]) -> Dict[str, object]:
    from pokerlm.league.match import duplicate_pair_net_bb, play_duplicate
    from pokerlm.league.report import bootstrap_ci_95

    pair_scores = []
    for seed in seeds:
        first, second = play_duplicate(int(seed), agent_a, agent_b)
        pair_scores.append(duplicate_pair_net_bb(first, second))
    pairs = len(pair_scores)
    net = 100.0 * sum(pair_scores) / (2 * pairs) if pairs else 0.0
    low, high = bootstrap_ci_95(pair_scores)
    return {"pairs": pairs, "net_bb100": net, "ci": (low, high), "pair_scores": pair_scores}


def duel(ckpt_a, ckpt_b, seeds: Sequence[int]) -> Dict[str, object]:
    from pokerlm.league.agents import PokerLMAgent
    from pokerlm.model import load_model

    agent_a = PokerLMAgent(load_model(str(ckpt_a)))
    agent_b = PokerLMAgent(load_model(str(ckpt_b)))
    return duel_agents(agent_a, agent_b, seeds)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Duplicate duel of two checkpoints, seen from the first.")
    ap.add_argument("--checkpoint-a", required=True)
    ap.add_argument("--checkpoint-b", required=True)
    ap.add_argument("--expect-sha256-a", default=None)
    ap.add_argument("--expect-sha256-b", default=None)
    ap.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    ap.add_argument("--deals", type=int, default=DEFAULT_DEALS)
    args = ap.parse_args(argv)
    from . import measure

    for path, digest in ((args.checkpoint_a, args.expect_sha256_a), (args.checkpoint_b, args.expect_sha256_b)):
        if digest is None:
            if not Path(path).is_file():
                print("checkpoint not found", file=sys.stderr)
                return 2
        else:
            measure.verify_checkpoint(path, digest)
    seeds = [args.seed_base + i for i in range(args.deals)]
    out = duel(args.checkpoint_a, args.checkpoint_b, seeds)
    out.pop("pair_scores")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
