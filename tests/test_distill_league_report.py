"""Judge of the minimum detectable difference printed by `campaign league-report`.

The pre-registration (`[league]`, AMENDMENT-3 point 3) writes the conservative MDE on the standard deviation of the
PAIR score of the REFERENCE (direct + mirror of one deal), correlation 0 between the arm and the reference. The first
version of the command used the standard deviation of the score of ONE orientation per record, which is about half
as large (the two orientations of a deal are anti-correlated) and understates the MDE.

Law pinned: `sd_pair_reference` is the sample standard deviation (ddof 1) of the pair scores of the reference, and
`mde_bb100_conservative = mde_bb100(sd_pair_reference, n_deals)`.

Mutation caught: `sd` computed over the `net_bb_llm_seat0` of every record (the per-record standard deviation, here
1.7795 instead of 3.5632, MDE 124.64 instead of 249.57), `ddof=0`, the pair score left out of the report.
By hand: the reference pair scores (5, 2, 0, -6, 3, 1, -2, 4) have mean 0.875 and sample sd 3.563204817496262.
"""

import json

import pytest

ADVERSARIES = ("tight-passive", "tight-aggressive", "maniac", "always-fold", "random-legal")
REF_PAIRS = (5.0, 2.0, 0.0, -6.0, 3.0, 1.0, -2.0, 4.0)


def _journal(directory, shift=0.0):
    directory.mkdir(parents=True)
    lines = []
    for adv in ADVERSARIES:
        for i, pair in enumerate(REF_PAIRS):
            pair = pair + shift
            direct, mirror = pair / 2.0 + 1.0, pair / 2.0 - 1.0
            base = {"model": adv, "seed": 20000 + i, "status": "ok"}
            lines.append({**base, "orientation": "direct", "net_bb_llm_seat0": direct, "net_bb_llm_seat1": -direct})
            lines.append({**base, "orientation": "mirror", "net_bb_llm_seat0": -mirror, "net_bb_llm_seat1": mirror})
    (directory / "journal.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")


def _report(tmp_path):
    from pokerlm.distill import campaign

    ref = tmp_path / "ref"
    arms = [tmp_path / f"s{k}" for k in range(3)]
    _journal(ref)
    for a in arms:
        _journal(a)
    out = tmp_path / "report.json"
    assert campaign.main(["league-report", "--arm-dirs", *map(str, arms), "--ref-dir", str(ref), "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))["paired"]


def test_the_league_mde_uses_the_sd_of_the_pair_score_of_the_reference(tmp_path):
    paired = _report(tmp_path)
    for adv in ADVERSARIES:
        assert paired[adv]["n_deals"] == 8
        assert paired[adv]["sd_pair_reference"] == pytest.approx(3.563204817496262, abs=1e-9)
        assert paired[adv]["mde_bb100_conservative"] == pytest.approx(249.56554864516107, abs=1e-6)
        assert paired[adv]["delta_bb100"] == pytest.approx(0.0, abs=1e-9)
        assert paired[adv]["inconclusive_gap"] is True


def test_the_mde_follows_the_reference_not_the_arms(tmp_path):
    """Mutation: the standard deviation taken from the arms' journals. A shift of the arms moves the difference, not the MDE."""
    from pokerlm.distill import campaign

    ref = tmp_path / "ref"
    arms = [tmp_path / f"s{k}" for k in range(3)]
    _journal(ref)
    for a in arms:
        _journal(a, shift=-1.0)
    out = tmp_path / "report.json"
    campaign.main(["league-report", "--arm-dirs", *map(str, arms), "--ref-dir", str(ref), "--out", str(out)])
    paired = json.loads(out.read_text(encoding="utf-8"))["paired"]
    assert paired["maniac"]["sd_pair_reference"] == pytest.approx(3.563204817496262, abs=1e-9)
    assert paired["maniac"]["delta_bb100"] == pytest.approx(50.0, abs=1e-9)
