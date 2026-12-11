"""Tests of the implementation of phase 2 that no judge of phase 1 covers: protocol against code, the freeze manifest,
the replay accessor, the fold-more sampler, and the command line end to end on a tiny checkpoint.

They are additions of the implementer (the judges of `test_benchhu_{seeds,paired,sizing,duels,witness,reads}.py` are the
protocol's own and stay as written).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from pokerlm.benchhu import bots, duels, freeze, inventory, paired, replay, run, witness
from pokerlm.league import bench
from pokerlm.league.agents import RandomLegalAgent
from pokerlm.league.match import play_duplicate
from pokerlm.model import build_model
from pokerlm.table.engine import Engine

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = REPO_ROOT / "data" / "bench-hu-v1" / "protocol.toml"


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# ── the written protocol is the code ─────────────────────────────────────────

def test_protocol_toml_agrees_with_the_code():
    assert freeze.check_protocol(PROTOCOL) == []


def test_protocol_check_detects_a_changed_parameter_a_changed_range_and_a_changed_alpha(tmp_path):
    text = PROTOCOL.read_text(encoding="utf-8")
    mutants = {
        "bluff": text.replace("bluff = 0.30", "bluff = 0.31", 1),
        "range": text.replace("test = [160000, 169999]", "test = [160000, 169998]", 1),
        "alpha": text.replace("alpha = 0.05", "alpha = 0.10", 1),
        "index": text.replace("index = 7", "index = 3", 1),
    }
    for name, mutated in mutants.items():
        assert mutated != text, name
        path = tmp_path / f"{name}.toml"
        path.write_text(mutated, encoding="utf-8")
        assert freeze.check_protocol(path), name


def test_inventory_json_is_the_generated_one():
    on_disk = json.loads((REPO_ROOT / "data" / "bench-hu-v1" / "inventory.json").read_text(encoding="utf-8"))
    assert on_disk == inventory.build_inventory()


# ── the freeze manifest ──────────────────────────────────────────────────────

def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    (root / "data" / "bench-hu-v1").mkdir(parents=True)
    (root / "pokerlm" / "benchhu").mkdir(parents=True)
    (root / "tests").mkdir()
    shutil.copy(PROTOCOL, root / "data" / "bench-hu-v1" / "protocol.toml")
    (root / "data" / "bench-hu-v1" / "PROTOCOL.md").write_text("protocol\n", encoding="utf-8")
    (root / "pokerlm" / "benchhu" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (root / "tests" / "test_benchhu_x.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    return root


def test_freeze_fails_when_an_entry_is_missing(tmp_path):
    """A tree that lacks a required entry (here everything but the protocol) cannot be frozen. Phase 4 made the
    real tree freezable, so the missing entry is shown on a throw-away tree, not on REPO_ROOT."""
    with pytest.raises(freeze.FreezeError, match="missing entries"):
        freeze.build_manifest(_tree(tmp_path))


def test_freeze_manifest_is_deterministic_and_changes_with_any_covered_file(tmp_path):
    root = _tree(tmp_path)
    required = ("PROTOCOL.md", "protocol.toml")
    first = freeze.manifest_text(freeze.build_manifest(root, required=required))
    assert first == freeze.manifest_text(freeze.build_manifest(root, required=required))
    for victim in (
        root / "data" / "bench-hu-v1" / "PROTOCOL.md", root / "pokerlm" / "benchhu" / "mod.py",
        root / "tests" / "test_benchhu_x.py",
    ):
        original = victim.read_text(encoding="utf-8")
        victim.write_text(original + "# changed\n", encoding="utf-8")
        assert freeze.manifest_text(freeze.build_manifest(root, required=required)) != first, victim.name
        victim.write_text(original, encoding="utf-8")
    assert freeze.manifest_text(freeze.build_manifest(root, required=required)) == first


# ── the replay accessor ──────────────────────────────────────────────────────

def _rows(n_pairs=4):
    rows = []
    for seed in range(70000, 70000 + n_pairs):
        for deal in play_duplicate(seed, RandomLegalAgent(seed), RandomLegalAgent(seed + 1)):
            rows.append({
                "seed": deal.seed, "orientation": deal.orientation, "status": "ok", "model": "witness",
                "actions": [[e.seat, e.token] for e in deal.action_log],
                "net_bb_llm_seat0": deal.net_bb[0], "net_bb_llm_seat1": deal.net_bb[1],
            })
    return rows


def test_replay_matches_the_league_replay_and_reads_the_state_before_each_action():
    for row in _rows():
        assert tuple(replay.replay_row(row).net_bb) == tuple(bench.replay_deal(row))
        engine = Engine(seed=row["seed"])
        engine.start_new_hand()
        for seen, (seat, token) in zip(replay.iter_decisions(row), row["actions"]):
            assert (seen["seat"], seen["token"], seen["street"]) == (seat, token, engine.street)
            assert seen["legal"] == engine.legal_actions(seat)
            assert seen["pot_bb"] == engine.snapshot(seat).pot_bb
            assert seen["to_call_bb"] == engine.snapshot(seat).to_call_bb
            assert seen["cpn_view"] == engine.cpn_view(seat)
            engine.apply_action(token)


def test_replay_refuses_a_bad_line_a_wrong_net_and_an_unfinished_hand():
    row = _rows(1)[0]
    with pytest.raises(bench.ReplayError):
        list(replay.iter_decisions(dict(row, actions=[[row["actions"][0][0], "zz"]])))
    with pytest.raises(bench.ReplayError):
        replay.replay_row(dict(row, net_bb_llm_seat0=row["net_bb_llm_seat0"] + 1.0))
    with pytest.raises(bench.ReplayError):
        replay.replay_row(dict(row, actions=row["actions"][:-1]))
    with pytest.raises(bench.ReplayError):
        replay.replay_row(dict(row, status="aborted"))
    assert "_play_actions" not in Path(replay.__file__).read_text(encoding="utf-8")


# ── the fold-more sampler and the situation it reads ─────────────────────────

def _tiny_model():
    model = build_model(seed=0, context_len=512, dim=32, n_layers=2, n_heads=2)
    model.eval()
    return model


def test_the_fold_more_sampler_follows_the_bias_only_facing_a_big_preflop_raise():
    from pokerlm.lang.vocab import VOCAB_SIZE

    agent = witness._fold_model_agent_class()(_tiny_model(), device="cpu", seed=1, temperature=0.8)
    probs = torch.full((VOCAB_SIZE,), 1.0 / VOCAB_SIZE)
    legal = ["f", "c", "r_3x"]
    agent.situation = ("PREFLOP", 40.0)
    agent.delta = 50.0
    assert {agent._sample_legal(probs, legal) for _ in range(20)} == {"f"}
    agent.delta = -50.0
    assert "f" not in {agent._sample_legal(probs, legal) for _ in range(20)}
    agent.delta = 50.0
    agent.situation = ("PREFLOP", 10.0)
    assert {agent._sample_legal(probs, legal) for _ in range(60)} != {"f"}
    agent.situation = ("FLOP", 80.0)
    assert {agent._sample_legal(probs, legal) for _ in range(60)} != {"f"}


def test_facing_raise_total_is_none_for_the_blind_and_the_total_for_a_raise():
    engine = Engine(seed=3)
    engine.start_new_hand()
    seat = engine.to_act
    assert witness.facing_raise_total_bb(engine, seat) is None
    big = [t for t in engine.legal_actions(seat) if t.startswith("r_")][-1]
    engine.apply_action(big)
    total = witness.facing_raise_total_bb(engine, engine.to_act)
    assert total is not None and total > 1.0


def test_a_fold_more_agent_plays_whole_deals_and_unknown_proxies_are_refused():
    model = _tiny_model()
    agent = witness.make_proxy("fold-more-2", model, deltas=(1.0, 4.0))
    for seed in range(70000, 70004):
        first, second = play_duplicate(seed, bots.make_opponent("maniac"), agent)
        assert first.status == second.status == "ok"
    with pytest.raises(ValueError):
        witness.make_proxy("fold-more-1", model)


# ── the command line, end to end on a tiny checkpoint ────────────────────────

@pytest.fixture()
def checkpoint(tmp_path):
    model = _tiny_model()
    path = tmp_path / "tiny.pt"
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    import hashlib

    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _cli(tmp_path, ckpt, *argv):
    path, digest = ckpt
    return run.main([
        *argv, "--checkpoint", str(path), "--checkpoint-sha256", digest, "--out", str(tmp_path / "out"),
        "--reads", str(tmp_path / "reads.jsonl"), "--repo-root", str(tmp_path),
    ])


def test_run_plays_a_cell_journals_it_and_the_audit_replays_it(tmp_path, checkpoint, capsys):
    assert _cli(tmp_path, checkpoint, "run", "--role", "pilot", "--pairs", "3",
                "--bots", "tight-aggressive", "bluff-hi") == 0
    for cell in ("tight-aggressive", "bluff-hi"):
        folder = tmp_path / "out" / f"vs-pilot-reference-{cell}"
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert meta["pairs"] == 3 and meta["bot"] == cell and meta["role"] == "pilot"
        scores = paired.read_pairs_tsv(folder / "pairs.tsv")
        assert sorted(scores) == [70000, 70001, 70002]
    assert run.main(["verify", "--dir", str(tmp_path / "out")]) == 0
    assert "PASSED" in capsys.readouterr().out


def test_run_resumes_without_replaying_and_a_candidate_pairs_with_the_reference(tmp_path, checkpoint):
    args = ("--role", "pilot", "--pairs", "3", "--bots", "maniac")
    assert _cli(tmp_path, checkpoint, "run", *args) == 0
    assert _cli(tmp_path, checkpoint, "run", *args, "--candidate", "null") == 0
    folder = tmp_path / "out" / "vs-pilot-reference-maniac"
    before = (folder / "pilot-reference-maniac.jsonl").read_text(encoding="utf-8")
    assert _cli(tmp_path, checkpoint, "run", *args, "--resume") == 0
    assert (folder / "pilot-reference-maniac.jsonl").read_text(encoding="utf-8") == before
    reference = paired.read_pairs_tsv(folder / "pairs.tsv")
    null = paired.read_pairs_tsv(tmp_path / "out" / "vs-pilot-null-maniac" / "pairs.tsv")
    result = paired.paired_from_maps(null, reference)
    assert result.n_pairs == 3 and result.excluded == 0
    assert run.main(["verify", "--dir", str(tmp_path / "out")]) == 0


def test_follow_run_is_registered_and_the_test_role_is_refused_without_the_seal(tmp_path, checkpoint, capsys):
    assert _cli(tmp_path, checkpoint, "run", "--role", "follow", "--pairs", "2", "--bots", "maniac") == 0
    log = json.loads((tmp_path / "reads.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert log["kind"] == "follow" and log["seeds"] == [71000, 71001] and log["candidate"] == "reference"
    assert _cli(tmp_path, checkpoint, "run", "--role", "test", "--pairs", "2", "--bots", "maniac") == 2
    assert "not frozen" in capsys.readouterr().err
    assert not (tmp_path / "out" / "vs-test-reference-maniac").exists()


def test_the_cli_refuses_a_wrong_checkpoint_digest_a_foreign_seed_the_reserved_bot_and_unready_phases(tmp_path, checkpoint, capsys):
    path, _ = checkpoint
    with pytest.raises(SystemExit) as raised:
        run.main(["run", "--role", "pilot", "--pairs", "1", "--checkpoint", str(path), "--checkpoint-sha256", "0" * 64,
                  "--out", str(tmp_path / "o"), "--reads", str(tmp_path / "r.jsonl")])
    assert raised.value.code == 2
    assert _cli(tmp_path, checkpoint, "run", "--role", "pilot", "--pairs", "1", "--seed-base", "71000") == 2
    assert _cli(tmp_path, checkpoint, "run", "--role", "pilot", "--pairs", "1", "--bots", "overbet-polar") == 2
    with pytest.raises(SystemExit) as roots_without_inputs:  # `roots` exists since phase 3: its own options are required
        run.main(["roots"])
    assert roots_without_inputs.value.code == 2 and "--ranked" in capsys.readouterr().err
    assert run.main(["freeze", "--dry-run", "--repo-root", str(_tree(tmp_path))]) == 2  # an entry is missing


def test_the_pilot_plan_lists_the_reference_and_the_five_proxies_against_the_four_opponents(capsys):
    plan = run.pilot_plan()
    assert len(plan["cells"]) == 6 * 4
    assert {c["bot"] for c in plan["cells"]} == set(bots.DEVELOPMENT_OPPONENTS)
    assert {c["candidate"] for c in plan["cells"]} == {"reference", *witness.PROXIES}
    assert run.main(["pilot", "--list", "--only", "duels"]) == 0
    assert '"control-b"' in capsys.readouterr().out


# ── control (a) refuses aborted deals ────────────────────────────────────────

def test_control_a_is_not_ok_when_the_deals_abort_even_though_aborted_pairs_score_zero():
    from pokerlm.ui.agent import PrefixTooLongError

    class Aborting:
        def reset_for_deal(self, seed):
            pass

        def decide(self, engine, seat):
            raise PrefixTooLongError("context too short")

    result = duels.control_a(Aborting(), Aborting(), [70000, 70001])
    assert result.exact_zero and result.logs_identical
    assert result.aborted == 4 and result.ok is False
