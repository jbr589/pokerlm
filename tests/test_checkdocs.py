"""Tests for the anti-drift gate `python -m pokerlm check-docs` (`pokerlm/checkdocs.py`).

Bug covered first: `format_divergence()` used to call `d.command.doc.relative_to(
REPO_ROOT)` with no safety net — an absolute path outside the repository (exactly
what `--docs-dir` pointing elsewhere produces, a supported and documented use)
raised `ValueError`, and this uncaught exception replaced the expected diff with a
Python traceback, with an exit code of 1 obtained by accident (a crash), not through
the intended `return 1`.

These tests build their own mini `docs/` directories with `tmp_path` — never any
dependency on `/tmp/gatetest` or on the repository's real chapters (which are
covered by the repository's own `make check`).
"""

from __future__ import annotations

import argparse

import pytest

from pokerlm.checkdocs import (
    REPO_ROOT,
    ConsoleCommand,
    Divergence,
    DocSyntaxError,
    add_check_docs_arguments,
    check_command,
    extract_commands,
    format_divergence,
    missing_requirements,
    run,
)


def _parse_args(docs_dir, *extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_check_docs_arguments(parser)
    return parser.parse_args(["--docs-dir", str(docs_dir), *extra])


def _write_divergent_doc(docs_dir) -> None:
    """A minimal chapter with a ```console``` block whose pasted output no
    longer matches the real output — a guaranteed and fast divergence (no
    dependency on `pokerlm`/torch: just `echo`)."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "0-chapter.md").write_text(
        "# Test chapter\n\n"
        "```console\n"
        '$ echo "expected value"\n'
        "stale value\n"
        "```\n",
        encoding="utf-8",
    )


# ── (a) a divergence is detected and formatted without a crash ──────────────


def test_format_divergence_detected_and_formatted_without_crash(tmp_path):
    doc = tmp_path / "0-chapter.md"
    doc.write_text("# never mind\n", encoding="utf-8")
    cmd = ConsoleCommand(doc=doc, line_no=1, command='echo "expected value"', expected="stale value")
    divergence = check_command(cmd)
    assert divergence is not None

    lines = format_divergence(divergence)  # must not raise any exception

    text = "\n".join(lines)
    assert "DIVERGENCE" in text
    assert "stale value" in text  # "expected (doc)" side of the diff
    assert "expected value" in text  # "actual (replayed)" side of the diff


def test_format_divergence_falls_back_to_absolute_path_outside_repo_root():
    """Direct reproduction of the bug: an absolute `doc` that is NOT under
    `REPO_ROOT` (what a `--docs-dir` outside the repository produces) must
    never make `relative_to()` raise — fall back to the absolute path as is."""
    outside_doc = REPO_ROOT.parent / "elsewhere" / "a-chapter.md"
    assert not str(outside_doc).startswith(str(REPO_ROOT))

    cmd = ConsoleCommand(doc=outside_doc, line_no=42, command="echo x", expected="y")
    divergence = Divergence(command=cmd, actual="x")

    lines = format_divergence(divergence)  # must NOT raise ValueError

    assert f"--- DIVERGENCE {outside_doc}:42 ---" in lines[0]


# ── (b) --docs-dir outside the repository works and exits 1 with a readable diff ─


def test_run_with_docs_dir_outside_repo_detects_divergence_exits_1_no_crash(tmp_path, capsys):
    docs_dir = tmp_path / "docs"  # tmp_path is guaranteed to be outside REPO_ROOT
    assert not str(docs_dir).startswith(str(REPO_ROOT))
    _write_divergent_doc(docs_dir)

    args = _parse_args(docs_dir)
    exit_code = run(args)  # must not raise any exception (before the fix: ValueError)

    assert exit_code == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out
    assert "DIVERGENCE" in out
    assert "stale value" in out and "expected value" in out
    assert "check-docs: FAIL" in out


# ── (c) a directory without any .md does not crash ──────────────────────────


def test_run_with_no_markdown_files_returns_1_without_crashing(tmp_path, capsys):
    empty_dir = tmp_path / "docs-empty"
    empty_dir.mkdir()

    args = _parse_args(empty_dir)
    exit_code = run(args)

    assert exit_code == 1
    out, err = capsys.readouterr()
    assert "no *.md file found" in err


# ── Bonus: a chapter without divergence returns 0 (nominal path) ─────────


def test_run_with_matching_output_returns_0(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "0-chapter.md").write_text(
        "# Test chapter\n\n"
        "```console\n"
        '$ echo "stable value"\n'
        "stable value\n"
        "```\n",
        encoding="utf-8",
    )

    args = _parse_args(docs_dir)
    assert run(args) == 0


# ── ```console requires=…``` blocks: skipped with a message, or replayed ─────


def _write_requires_doc(docs_dir, requires: str, *, expected: str = "stable value") -> None:
    docs_dir.mkdir()
    (docs_dir / "0-chapter.md").write_text(
        "# Test chapter\n\n"
        f"```console requires={requires}\n"
        '$ echo "stable value"\n'
        f"{expected}\n"
        "```\n",
        encoding="utf-8",
    )


def test_extract_commands_reads_requires_attribute(tmp_path):
    docs_dir = tmp_path / "docs"
    _write_requires_doc(docs_dir, "checkpoints/a.pt,data/train.jsonl")
    (cmd,) = extract_commands(docs_dir / "0-chapter.md")
    assert cmd.requires == ("checkpoints/a.pt", "data/train.jsonl")
    assert cmd.command == 'echo "stable value"'


def test_extract_commands_plain_fence_has_no_requirement(tmp_path):
    doc = tmp_path / "0.md"
    doc.write_text("```console\n$ echo x\nx\n```\n", encoding="utf-8")
    (cmd,) = extract_commands(doc)
    assert cmd.requires == ()


@pytest.mark.parametrize("fence", ["```console fast", "```console requires="])
def test_unknown_or_empty_attribute_is_a_syntax_error(tmp_path, fence):
    doc = tmp_path / "0.md"
    doc.write_text(f"{fence}\n$ echo x\nx\n```\n", encoding="utf-8")
    with pytest.raises(DocSyntaxError):
        extract_commands(doc)


def test_missing_requirements_lists_only_absent_files(tmp_path):
    (tmp_path / "present.pt").write_text("x")
    cmd = ConsoleCommand(
        doc=tmp_path / "d.md", line_no=1, command="true", expected="",
        requires=("present.pt", "absent.pt"),
    )
    assert missing_requirements(cmd, tmp_path) == ["absent.pt"]


def test_block_is_skipped_with_explicit_message_when_file_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("pokerlm.checkdocs.REPO_ROOT", tmp_path)
    docs_dir = tmp_path / "docs"
    # Deliberately wrong output: if the block were replayed, it would be a divergence.
    _write_requires_doc(docs_dir, "checkpoints/absent.pt", expected="WRONG value")

    assert run(_parse_args(docs_dir)) == 0
    out = capsys.readouterr().out
    assert "SKIP 0-chapter.md:" in out
    assert "missing prerequisite: checkpoints/absent.pt" in out
    assert "1 skipped" in out
    assert "check-docs: OK" in out


def test_block_is_replayed_when_required_file_exists(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("pokerlm.checkdocs.REPO_ROOT", tmp_path)
    (tmp_path / "present.pt").write_text("x")
    docs_dir = tmp_path / "docs"
    _write_requires_doc(docs_dir, "present.pt", expected="WRONG value")

    assert run(_parse_args(docs_dir)) == 1  # replayed, hence a divergence
    out = capsys.readouterr().out
    assert "SKIP" not in out
    assert "DIVERGENCE" in out


def test_replayed_block_that_matches_passes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("pokerlm.checkdocs.REPO_ROOT", tmp_path)
    (tmp_path / "present.pt").write_text("x")
    docs_dir = tmp_path / "docs"
    _write_requires_doc(docs_dir, "present.pt")

    assert run(_parse_args(docs_dir)) == 0
    assert "1 command(s) verified, 0 divergences" in capsys.readouterr().out


def test_skip_requires_skips_even_when_file_exists(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("pokerlm.checkdocs.REPO_ROOT", tmp_path)
    (tmp_path / "present.pt").write_text("x")
    docs_dir = tmp_path / "docs"
    _write_requires_doc(docs_dir, "present.pt", expected="WRONG value")

    assert run(_parse_args(docs_dir, "--skip-requires")) == 0
    out = capsys.readouterr().out
    assert "SKIP 0-chapter.md:" in out and "--skip-requires" in out


def test_plain_blocks_still_replayed_with_skip_requires(tmp_path, monkeypatch):
    monkeypatch.setattr("pokerlm.checkdocs.REPO_ROOT", tmp_path)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "0.md").write_text(
        '```console\n$ echo "a"\nb\n```\n', encoding="utf-8"
    )
    assert run(_parse_args(docs_dir, "--skip-requires")) == 1


def test_cuda_requirement_is_a_capability_not_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr("pokerlm.checkdocs._has_capability", lambda name: name == "cuda" and False)
    cmd = ConsoleCommand(doc=tmp_path / "d.md", line_no=1, command="true", expected="", requires=("cuda",))
    assert missing_requirements(cmd, tmp_path) == ["cuda"]
    monkeypatch.setattr("pokerlm.checkdocs._has_capability", lambda name: True)
    assert missing_requirements(cmd, tmp_path) == []


def test_normalize_hides_machine_specific_pytest_header_lines():
    from pokerlm.checkdocs import _normalize

    header = (
        "============================= test session starts ==============================\n"
        "platform {plat}\n"
        "cachedir: .pytest_cache\n"
        "rootdir: {root}\n"
        "configfile: pyproject.toml\n"
        "{plugins}"
        "collecting ... collected 1 item\n"
    )
    here = header.format(
        plat="linux -- Python 3.14.4, pytest-9.1.0, pluggy-1.6.0 -- /a/bin/python",
        root="/srv/clone-a",
        plugins="plugins: anyio-4.14.2\n",
    )
    elsewhere = header.format(
        plat="darwin -- Python 3.12.1, pytest-9.0.0, pluggy-1.5.0 -- /b/python3",
        root="/srv/clone-b",
        plugins="",
    )
    assert _normalize(here) == _normalize(elsewhere)
    assert "collected 1 item" in _normalize(here)
