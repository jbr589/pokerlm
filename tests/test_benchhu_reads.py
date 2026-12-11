"""Judge BJ8 (registry of reads, registry of versions, audit-of-sources schema, completed journal verification) of
`pokerlm.benchhu.reads`, `pokerlm.benchhu.inventory`, `pokerlm.benchhu.duels` and `pokerlm.benchhu.verify`.

Contract BC2 / BC10 / BC9. `bench-reads.jsonl` is an append-only journal of the reads: the reserved test is read ONCE
per candidate; a change made after a read DECLASSIFIES the lot (`reads declassify`) and the spare lot takes over; each
duel between model versions leaves a `kind: duel` line (the registry of the versions compared). The audit of the
sources has a closed vocabulary: a value outside it is never cast silently, it is replaced by the documented fallback
and a WARN is raised; no external sample, only identifiers, fingerprints and at most three quoted lines per source.

API pinned by these judges:

- `pokerlm.benchhu.reads.ReadRefused(RuntimeError)`; `ReadsLog(path)` (state is re-read from the file, nothing is kept
  only in memory):
  - `record_follow_read(candidate, *, seeds, n, date)` (any number of times), `record_test_read(candidate, *, seeds,
    n, date)` (once per candidate and active lot, else `ReadRefused`), where `seeds` is `(first, last)`;
  - `active_lot("test")` -> `"test"` or, after a declassification, `"spare"`;
  - `modify_after_read("test", note=...)`: declassifies the lot when at least one test read exists (journals a
    `kind: declassify` line and returns `"spare"`), otherwise does nothing and returns `"test"`;
  - `record_duel(sha256_a, sha256_b, *, temperature_a, temperature_b, offset_a, offset_b, seeds, n, role, date)`
    appends a `kind: duel` line; `versions()` returns the `kind: duel` lines in order;
  - every line is one JSON object with `kind` in `follow`, `test`, `declassify`, `duel`; `lines()` returns them.
- `pokerlm.benchhu.duels.duel(ckpt_a, ckpt_b, seeds, *, expect_sha256_a, expect_sha256_b)`: both digests are
  mandatory (no default); a checkpoint whose SHA-256 differs raises `SystemExit(2)` BEFORE anything is loaded
  (`weightedit.measure.verify_checkpoint`).
- `pokerlm.benchhu.inventory.DECISIONS == ("integrate", "reserve-for-test", "duplicate", "to-clarify")`,
  `inventory.SchemaError(ValueError)` and `inventory.validate_sources_audit(doc)` -> object with `sources` (the
  cleaned entries) and `warnings` (strings starting with `WARN`). `doc` is `{"sources": [...], "transfer_mb": x}`; a
  source holds `id`, `license_version`, `revision`, `decision` (required) and optionally `provenance`,
  `duplicate_of`, `separation_unit`, `f1`, `notes`, `quotes` (at most 3 lines), `sample_mb` (at most 5),
  `used_for_tuning` (bool); any other key, a `transfer_mb` above 100, or `used_for_tuning` on a source reserved for
  the test raises `SchemaError`; a `decision` outside `DECISIONS` becomes `to-clarify` with a WARN.
- `pokerlm.benchhu.verify.audit_directory(root)` -> object with `passed`, `folders` (name -> `ok`, `ko`, `pairs`) and
  `failures`, the same contract as `pokerlm.exploit.audit.audit_directory`, with the opponents of the benchmark
  (`bluff-lo`, `bluff-hi`, `overbet-polar`) replayed decision by decision and any other `model` outside the profiles
  and the benchmark table a KO.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from pokerlm.benchhu import duels, inventory, verify
from pokerlm.benchhu import bots as bench_bots
from pokerlm.benchhu.inventory import DECISIONS, SchemaError, validate_sources_audit
from pokerlm.benchhu.reads import ReadRefused, ReadsLog
from pokerlm.league.agents import RandomLegalAgent
from pokerlm.league.match import play_duplicate
from pokerlm.league.rulebots import RuleBotAgent

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture()
def log(tmp_path) -> ReadsLog:
    return ReadsLog(tmp_path / "bench-reads.jsonl")


# ══════════════════════════════════════════════════════════════════════════
# BJ8 - one reading of the reserved test per candidate
# ══════════════════════════════════════════════════════════════════════════


def test_bj8_a_test_read_is_journalled_and_the_second_one_of_the_same_candidate_is_refused(log, tmp_path):
    """BJ8. Mutation caught: a read that leaves no trace, a second read of the same candidate accepted, a refusal
    that is only in memory (a fresh process must refuse as well)."""
    log.record_test_read("cand-A", seeds=(160000, 169999), n=10000, date="2026-12-20")
    lines = log.lines()
    assert len(lines) == 1 and lines[0]["kind"] == "test" and lines[0]["candidate"] == "cand-A"
    with pytest.raises(ReadRefused):
        log.record_test_read("cand-A", seeds=(160000, 169999), n=10000, date="2026-12-21")
    again = ReadsLog(tmp_path / "bench-reads.jsonl")
    with pytest.raises(ReadRefused):
        again.record_test_read("cand-A", seeds=(160000, 169999), n=10000, date="2026-12-22")
    assert len(log.lines()) == 1
    for raw in (tmp_path / "bench-reads.jsonl").read_text(encoding="utf-8").splitlines():
        assert isinstance(json.loads(raw), dict)


def test_bj8_another_candidate_may_read_the_test_and_follow_reads_are_unlimited(log):
    """BJ8. Mutation caught: a global one-read rule (the second candidate refused), a limit on the follow-up reads
    (every checkpoint of T2 is read there)."""
    log.record_test_read("cand-A", seeds=(160000, 169999), n=10000, date="2026-12-20")
    log.record_test_read("cand-B", seeds=(160000, 169999), n=10000, date="2026-12-21")
    for _ in range(3):
        log.record_follow_read("cand-A", seeds=(71000, 79999), n=9000, date="2026-12-15")
    kinds = [line["kind"] for line in log.lines()]
    assert kinds == ["test", "test", "follow", "follow", "follow"]


def test_bj8_a_change_after_a_read_declassifies_the_lot_and_the_spare_takes_over(log, tmp_path):
    """BJ8. Mutation caught: a threshold changed after a read without a trace, a lot that stays active, a spare lot
    that does not open. After the declassification the same candidate may be read on the spare lot, once."""
    assert log.active_lot("test") == "test"
    log.record_test_read("cand-A", seeds=(160000, 169999), n=10000, date="2026-12-20")
    assert log.modify_after_read("test", note="margin changed after the read") == "spare"
    assert log.active_lot("test") == "spare"
    assert ReadsLog(tmp_path / "bench-reads.jsonl").active_lot("test") == "spare"
    assert [line["kind"] for line in log.lines()] == ["test", "declassify"]
    log.record_test_read("cand-A", seeds=(170000, 179999), n=10000, date="2026-12-22")
    with pytest.raises(ReadRefused):
        log.record_test_read("cand-A", seeds=(170000, 179999), n=10000, date="2026-12-23")


def test_bj8_a_change_before_any_read_declassifies_nothing(log):
    """BJ8. Mutation caught: a declassification without a read (the spare lot burnt for nothing)."""
    assert log.modify_after_read("test", note="threshold written before the freeze") == "test"
    assert log.active_lot("test") == "test"
    assert log.lines() == []


# ══════════════════════════════════════════════════════════════════════════
# BJ8 - the registry of the versions compared
# ══════════════════════════════════════════════════════════════════════════


def test_bj8_a_duel_line_carries_both_digests_temperatures_offsets_range_and_date(log):
    """BJ8. Mutation caught: a duel registered without the checkpoint it compared, a missing temperature or draw
    offset (the comparison could not be reproduced), a range or a size lost."""
    log.record_duel(
        SHA_A, SHA_B, temperature_a=0.8, temperature_b=0.8, offset_a=0, offset_b=20270108,
        seeds=(71000, 79999), n=9000, role="follow", date="2026-12-15",
    )
    (line,) = log.versions()
    assert line["kind"] == "duel"
    assert (line["sha256_a"], line["sha256_b"]) == (SHA_A, SHA_B)
    assert (line["temperature_a"], line["temperature_b"]) == (0.8, 0.8)
    assert (line["offset_a"], line["offset_b"]) == (0, 20270108)
    assert line["n"] == 9000 and line["role"] == "follow" and line["date"] == "2026-12-15"
    assert list(line["seeds"]) == [71000, 79999]


def test_bj8_a_duel_with_a_malformed_digest_or_an_unknown_role_is_refused(log):
    """BJ8. Mutation caught: a digest that is not 64 hexadecimal characters, a role outside pilot / follow / test."""
    common = {"temperature_a": 0.8, "temperature_b": 0.8, "offset_a": 0, "offset_b": 0,
              "seeds": (70000, 70999), "n": 1000, "date": "2026-12-12"}
    with pytest.raises(ValueError):
        log.record_duel("abc", SHA_B, role="pilot", **common)
    with pytest.raises(ValueError):
        log.record_duel(SHA_A, "g" * 64, role="pilot", **common)
    with pytest.raises(ValueError):
        log.record_duel(SHA_A, SHA_B, role="dev", **common)
    assert log.versions() == []


def test_bj8_a_checkpoint_with_an_unexpected_digest_is_refused_before_loading(tmp_path):
    """BJ8. Mutation caught: a duel that loads a checkpoint before checking its digest (here the files are not
    checkpoints: loading them would fail differently), a default digest. Exit code 2."""
    first, second = tmp_path / "a.pt", tmp_path / "b.pt"
    first.write_bytes(b"first checkpoint")
    second.write_bytes(b"second checkpoint")
    good_a = hashlib.sha256(b"first checkpoint").hexdigest()
    good_b = hashlib.sha256(b"second checkpoint").hexdigest()
    for expect_a, expect_b in ((good_a, "0" * 64), ("0" * 64, good_b)):
        with pytest.raises(SystemExit) as raised:
            duels.duel(first, second, [70000], expect_sha256_a=expect_a, expect_sha256_b=expect_b)
        assert raised.value.code == 2
    with pytest.raises(TypeError):
        duels.duel(first, second, [70000])


# ══════════════════════════════════════════════════════════════════════════
# BJ8 - the schema of the audit of the sources
# ══════════════════════════════════════════════════════════════════════════


def source(**changes) -> dict:
    base = {
        "id": "phh-zenodo-17136841-v2", "license_version": "cc-by-4.0", "revision": "v2",
        "decision": "reserve-for-test", "provenance": "zenodo record 17136841 version 2",
        "separation_unit": "match", "f1": 1.0, "notes": "one file per year read", "quotes": ["line one"],
        "sample_mb": 2.5, "used_for_tuning": False,
    }
    base.update(changes)
    return base


def doc(*sources, transfer_mb=12.0) -> dict:
    return {"sources": list(sources), "transfer_mb": transfer_mb}


def test_bj8_the_decision_vocabulary_is_closed():
    """BJ8. Mutation caught: a decision added or renamed (the vocabulary is a closed table)."""
    assert DECISIONS == ("integrate", "reserve-for-test", "duplicate", "to-clarify")


def test_bj8_a_valid_audit_passes_without_a_warning():
    """BJ8. Mutation caught: a validator that refuses a correct document or warns without cause."""
    checked = validate_sources_audit(doc(source(), source(id="other", decision="duplicate", used_for_tuning=True)))
    assert [s["id"] for s in checked.sources] == ["phh-zenodo-17136841-v2", "other"]
    assert checked.warnings == []


def test_bj8_a_decision_outside_the_table_is_never_cast_it_falls_back_with_a_warning():
    """BJ8. Mutation caught: a silent cast of an unknown decision (a typo propagating to the report), a fallback
    without a WARN. The bad value never survives; the entry becomes `to-clarify` (or is dropped) and a WARN names the
    value and the source."""
    checked = validate_sources_audit(doc(source(id="typo-source", decision="integrat")))
    assert "integrat" not in [s.get("decision") for s in checked.sources]
    kept = [s for s in checked.sources if s["id"] == "typo-source"]
    assert kept == [] or kept[0]["decision"] == "to-clarify"
    assert len(checked.warnings) == 1
    assert checked.warnings[0].startswith("WARN")
    assert "integrat" in checked.warnings[0] and "typo-source" in checked.warnings[0]


@pytest.mark.parametrize("missing", ["license_version", "revision", "decision", "id"])
def test_bj8_the_required_fields_must_be_present(missing):
    """BJ8. Mutation caught: a source without the license OF THE EXACT VERSION, or without its revision, accepted."""
    entry = source()
    del entry[missing]
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(entry))
    assert issubclass(SchemaError, ValueError)


def test_bj8_no_external_sample_can_enter_the_audit():
    """BJ8. Mutation caught: an unknown key that smuggles content (a `sample`, a `content`), more than three quoted
    lines, a sample above 5 MB, a transfer above 100 MB, a source reserved for the test used for tuning."""
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(source(sample="a hand history ...")))
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(source(content="x" * 10)))
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(source(quotes=["1", "2", "3", "4"])))
    validate_sources_audit(doc(source(quotes=["1", "2", "3"])))
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(source(sample_mb=5.01)))
    validate_sources_audit(doc(source(sample_mb=5.0)))
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(source(), transfer_mb=100.01))
    validate_sources_audit(doc(source(), transfer_mb=100.0))
    with pytest.raises(SchemaError):
        validate_sources_audit(doc(source(decision="reserve-for-test", used_for_tuning=True)))


def test_bj8_the_validator_does_not_modify_its_input():
    """BJ8. Mutation caught: a document cleaned in place (the caller's copy silently changed)."""
    original = doc(source(decision="integrat"))
    snapshot = copy.deepcopy(original)
    validate_sources_audit(original)
    assert original == snapshot


# ══════════════════════════════════════════════════════════════════════════
# BJ8 - verify_journals completed for the opponents outside PROFILES
# ══════════════════════════════════════════════════════════════════════════


def row_of(model: str, deal) -> dict:
    return {
        "idempotency_key": f"{model}|{deal.seed}|{deal.orientation}",
        "model": model,
        "opponent": "maniac",
        "seed": deal.seed,
        "orientation": deal.orientation,
        "status": "ok",
        "actions": [[e.seat, e.token] for e in deal.action_log],
        "net_bb_llm_seat0": deal.net_bb[0],
        "net_bb_llm_seat1": deal.net_bb[1],
    }


def write_folder(root: Path, name: str, rows: list, *, pairs: int, evaluator: str, bot: str) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "run.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({"pairs": pairs, "evaluator": evaluator, "bot": bot}), encoding="utf-8")


def played(bot, label: str, seeds):
    rows = []
    for seed in seeds:
        first, second = play_duplicate(seed, bot, RuleBotAgent("maniac"))
        rows += [row_of(label, first), row_of(label, second)]
    return rows


#: Seeds on which `bluff-lo` and `bluff-hi` decide differently against `maniac` (found once, then written here).
DIVERGENT_SEEDS = (70007, 70013)


def test_bj8_a_line_of_a_benchmark_bot_is_replayed_decision_by_decision(tmp_path):
    """BJ8. Mutation caught: a replay that only checks legality for the bots outside `PROFILES` (as the league's own
    does). A genuine `bluff-hi` journal passes: 2 pairs, 4 lines OK, 0 KO."""
    bot = bench_bots.make_bot("bluff-hi")
    rows = played(bot, "bluff-hi", DIVERGENT_SEEDS)
    write_folder(tmp_path, "vs-pilot-bluff-hi", rows, pairs=2, evaluator=bot.evaluator, bot="bluff-hi")
    result = verify.audit_directory(tmp_path)
    assert result.passed, result.failures
    assert (result.folders["vs-pilot-bluff-hi"].ok, result.folders["vs-pilot-bluff-hi"].ko) == (4, 0)


def test_bj8_a_line_played_by_another_bot_under_the_wrong_label_is_a_ko(tmp_path):
    """BJ8. Mutation caught: a replay that accepts any legal action sequence. The deals of `bluff-lo` on seeds where
    it differs from `bluff-hi`, labelled `bluff-hi`: at least one decision does not replay, so the audit fails."""
    lo = bench_bots.make_bot("bluff-lo")
    rows = played(lo, "bluff-hi", DIVERGENT_SEEDS)
    write_folder(tmp_path, "vs-pilot-bluff-hi", rows, pairs=2, evaluator=lo.evaluator, bot="bluff-hi")
    result = verify.audit_directory(tmp_path)
    assert result.passed is False
    assert result.folders["vs-pilot-bluff-hi"].ko >= 1


def test_bj8_a_model_outside_the_profiles_and_the_benchmark_table_is_a_ko(tmp_path):
    """BJ8. Mutation caught: an unknown bot name replayed as a profile or skipped. The lines name `mystery-bot`."""
    bot = RuleBotAgent("tight-passive")
    rows = []
    for seed in (70001, 70002):
        first, second = play_duplicate(seed, bot, RandomLegalAgent(seed))
        rows += [row_of("mystery-bot", first), row_of("mystery-bot", second)]
    write_folder(tmp_path, "vs-pilot-mystery-bot", rows, pairs=2, evaluator="c", bot="mystery-bot")
    result = verify.audit_directory(tmp_path)
    assert result.passed is False
    assert result.folders["vs-pilot-mystery-bot"].ko == 4


def test_bj8_a_profile_journal_still_passes_through_the_league_replay(tmp_path):
    """BJ8. Mutation caught: a completed verification that rejects the profiles the league already replays."""
    bot = RuleBotAgent("tight-passive")
    rows = []
    for seed in (70001, 70002):
        first, second = play_duplicate(seed, bot, RandomLegalAgent(seed))
        rows += [row_of("tight-passive", first), row_of("tight-passive", second)]
    write_folder(tmp_path, "vs-pilot-tight-passive", rows, pairs=2, evaluator=bot.evaluator, bot="tight-passive")
    result = verify.audit_directory(tmp_path)
    assert result.passed, result.failures
    assert result.folders["vs-pilot-tight-passive"].ok == 4
