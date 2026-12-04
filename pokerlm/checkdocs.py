"""`python -m pokerlm check-docs` — the gate that makes `docs/*.md` impossible
to verify by hand but verified by a command.

**The convention.** In a chapter, every block of command output is a
```` ```console ```` block, each segment of which starts with a `$ <the
command>` line followed by its **expected** output, pasted as is. A block may
contain several segments (several commands, each with its own output) — see
`docs/5-training.md` §8 for an example with two commands.

**What this command does**: it re-reads every ```console``` block of
`docs/*.md`, re-runs each command in the repository, and compares its output
**byte for byte** (to within three normalisations, below) with the one pasted
into the chapter. The slightest divergence prints a readable diff and makes
the command fail (exit 1) — this is the mechanism that stops the docs from
drifting away from the code without anyone noticing.

**Non-determinism, handled explicitly, not ignored.** Two categories:

1. **Random draws** — generation, sampling: the command MUST set `--seed` to
   be admissible in a ```console``` block. This is not checked mechanically
   here (an unseeded command would produce a divergence on the second attempt
   anyway — the gate itself would punish it); it is a writing discipline,
   documented in `docs/5-training.md` §9.
2. **Clock and environment non-determinism** — run time, the absolute path of
   the interpreter in a `pytest -v` header, the width of `pytest`'s `=` banner
   (set by the detected terminal width, not fixed), a trailing blank line
   trimmed by a Markdown editor. None of this can be seeded. The convention,
   established in `docs/5-training.md` before this command and taken over here
   as is (not reinvented), is to normalise these known patterns before
   comparing — `_normalize()` below — rather than exclude every `pytest -v`
   block from the check. A command whose output varies for **another** reason
   (an unexpected interpreter path, a duration anywhere other than in a pytest
   summary, an unseeded draw) is NOT covered by this normalisation and will
   make the gate fail — this is deliberate: `docs/0-the-data.md` §7 shows the
   counter-example (`time python -m pokerlm build-data`, whose output is both
   slow to obtain and carries a duration) deliberately moved out of a
   ```console``` block into an ordinary ```text``` block, ignored by this
   module.

**Blocks that require a file absent from the repository.** Some blocks can
only be replayed with a file that the repository does not version: the
reference checkpoint (exported weights, `checkpoints/pokerlm-reference.pt`), a
built corpus (`data/train.jsonl`) or the raw sources (`data/acpc/2009`). Such
a block declares its prerequisites on its opening line, as an attribute of the
fence:

    ```console requires=checkpoints/pokerlm-reference.pt
    ```console requires=data/train.jsonl,data/val.jsonl

(paths relative to the repository root, separated by commas; the reserved
word `cuda` (with no `/` or extension) is not a file but a capability: "a CUDA
GPU is available", for blocks whose output comes from training on a GPU; the
block remains an ordinary ```console``` block for any Markdown engine, which
ignores the attribute). When one of the required files is missing,
`check-docs` **skips** the block, printing an explicit message
(`SKIP <doc>:<line> — missing prerequisite: <path>`) and counting the skips
in the total; when all are present, the block is replayed like the others.
`--skip-requires` skips all these blocks even if the files exist (the
`make check-ci` target, reproducible on a machine without a checkpoint or
corpus).
"""

from __future__ import annotations

import difflib
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"

FENCE_OPEN = "```console"
FENCE_CLOSE = "```"
REQUIRES_ATTR = "requires="

# A single command may take longer than an `inspect` or a
# `pytest tests/test_train.py` (the longest admissible block runs in
# ~15 s); 180 s leaves a wide margin without letting a silent hang freeze
# `make check` indefinitely.
COMMAND_TIMEOUT_S = 180


class DocSyntaxError(ValueError):
    """The ```console``` convention (see the module docstring) is not respected."""


@dataclass
class ConsoleCommand:
    doc: Path
    line_no: int  # 1-based, line of the "$ " that opens this segment
    command: str
    expected: str
    # Files (relative to the repository root) without which the block is not
    # replayed; empty = block always replayed.
    requires: Tuple[str, ...] = ()


# ── Extraction ───────────────────────────────────────────────────────────────


def _is_shell_complete(text: str) -> bool:
    """`True` if `text` is a syntactically complete shell program — in the
    sense that bash would stop showing its `>` continuation prompt and would
    run the command. `shlex` in POSIX mode follows the same quoting rules as
    bash (a single quote is inert inside a double quote, etc.), which makes it
    possible to recognise the end of a multi-line `python3 -c "..."` without
    ever running it before its quotes are balanced."""
    try:
        shlex.split(text, posix=True)
    except ValueError:
        return False
    return True


def _parse_fence_open(line: str) -> Optional[Tuple[str, ...]]:
    """`None` if `line` does not open a ```console``` block; otherwise the
    tuple of required files (empty without a `requires=` attribute)."""
    stripped = line.strip()
    if stripped == FENCE_OPEN:
        return ()
    if not stripped.startswith(FENCE_OPEN + " "):
        return None
    attrs = stripped[len(FENCE_OPEN) :].split()
    requires: Tuple[str, ...] = ()
    for attr in attrs:
        if not attr.startswith(REQUIRES_ATTR):
            raise DocSyntaxError(
                f"unknown attribute {attr!r} on the ```console``` opening line "
                f"(expected: {REQUIRES_ATTR}<path>[,<path>…])"
            )
        paths = tuple(p for p in attr[len(REQUIRES_ATTR) :].split(",") if p)
        if not paths:
            raise DocSyntaxError(f"{attr!r}: no path after {REQUIRES_ATTR}")
        requires += paths
    return requires


def _parse_block(
    doc: Path, fence_line: int, block: List[str], requires: Tuple[str, ...] = ()
) -> List[ConsoleCommand]:
    """`fence_line`: 0-based index of the ```` ```console ```` line in the
    file. `block`: the lines strictly between the opening and the closing of
    the fence."""
    out: List[ConsoleCommand] = []
    j = 0
    m = len(block)
    while j < m:
        line = block[j]
        if not line.startswith("$ "):
            raise DocSyntaxError(
                f"{doc}:{fence_line + 2 + j}: a segment of a ```console``` block must "
                f"start with '$ <command>' — found {line!r}"
            )
        prompt_line_no = fence_line + 2 + j
        cmd_lines = [line[2:]]
        j += 1
        while j < m and not _is_shell_complete("\n".join(cmd_lines)):
            cmd_lines.append(block[j])
            j += 1
        if not _is_shell_complete("\n".join(cmd_lines)):
            raise DocSyntaxError(
                f"{doc}:{prompt_line_no}: command never syntactically complete before "
                "the end of the block (unclosed quote?)"
            )
        command = "\n".join(cmd_lines)

        out_lines: List[str] = []
        while j < m and not block[j].startswith("$ "):
            out_lines.append(block[j])
            j += 1
        expected = "\n".join(out_lines)

        out.append(
            ConsoleCommand(
                doc=doc,
                line_no=prompt_line_no,
                command=command,
                expected=expected,
                requires=requires,
            )
        )
    return out


def extract_commands(doc: Path) -> List[ConsoleCommand]:
    """All the ```console``` commands of a file, in order."""
    lines = doc.read_text(encoding="utf-8").splitlines()
    commands: List[ConsoleCommand] = []
    i = 0
    n = len(lines)
    while i < n:
        try:
            requires = _parse_fence_open(lines[i])
        except DocSyntaxError as exc:
            raise DocSyntaxError(f"{doc}:{i + 1}: {exc}") from exc
        if requires is not None:
            fence_line = i
            i += 1
            block: List[str] = []
            while i < n and lines[i].strip() != FENCE_CLOSE:
                block.append(lines[i])
                i += 1
            if i >= n:
                raise DocSyntaxError(f"{doc}:{fence_line + 1}: ```console``` never closed")
            i += 1  # consumes the closing fence
            commands.extend(_parse_block(doc, fence_line, block, requires))
        else:
            i += 1
    return commands


# ── Normalisation of clock non-determinism (docstring, point 2) ──────

# `platform linux -- Python 3.14.4, pytest-9.1.0, pluggy-1.6.0 -- <interpreter>`
# — the system, the Python/pytest/pluggy versions and the interpreter path
# vary from one machine or venv to another. The whole line is normalised, on
# both sides (expected AND replayed), to the same token.
_PYTEST_PLATFORM_RE = re.compile(r"^platform .*$", re.MULTILINE)

# `rootdir: <repository path>`: depends on where the repository is cloned.
_PYTEST_ROOTDIR_RE = re.compile(r"^rootdir: .*$", re.MULTILINE)

# `plugins: anyio-4.14.2, …`: depends on the packages installed in the venv;
# the line is removed (it is absent when no plugin is installed).
_PYTEST_PLUGINS_RE = re.compile(r"^plugins: .*\n", re.MULTILINE)

# `===== 4 passed in 3.13s =====`, `2 passed, 34 deselected in 14.63s` — the
# pytest duration, never the rest of the line.
_PYTEST_DURATION_RE = re.compile(r"in \d+\.\d+s")

# The `pytest` banners ("test session starts", the final summary) pad their
# line with `=` up to the terminal width detected by
# `shutil.get_terminal_size()` — 80 columns by default outside a tty, but not
# necessarily the width of the terminal where the output was originally
# pasted. The number of `=` therefore varies with the execution environment,
# unrelated to the content being checked: only their presence matters, not
# their count.
_PYTEST_BANNER_RE = re.compile(r"={3,}")


def _normalize(text: str) -> str:
    text = _PYTEST_PLATFORM_RE.sub("platform ...", text)
    text = _PYTEST_ROOTDIR_RE.sub("rootdir: ...", text)
    text = _PYTEST_PLUGINS_RE.sub("", text)
    text = _PYTEST_DURATION_RE.sub("in X.XXs", text)
    text = _PYTEST_BANNER_RE.sub("====", text)
    # Third normalisation, not seedable either: trailing newlines. Some
    # commands print a trailing blank line (a bare `print()` as the last
    # statement); a Markdown editor systematically trims these blank lines at
    # the end of a block when pasting. Without this symmetric trimming, a
    # perfectly reproducible command would be flagged as divergent over a single
    # blank line that nobody changed.
    return text.rstrip("\n")


# ── Execution ────────────────────────────────────────────────────────────────


def _run(command: str) -> str:
    """Runs `command` as if it had been typed into a shell, from the
    repository root. Returns the standard output as is — stripping the
    trailing newlines (some commands print a trailing blank line, which a
    Markdown editor systematically trims when pasting) is the responsibility
    of `_normalize()`, applied symmetrically to both sides of the
    comparison."""
    proc = subprocess.run(
        command,
        shell=True,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_S,
    )
    return proc.stdout


#: Prerequisites that are not files: reserved word -> probe.
CAPABILITIES = ("cuda",)


def _has_capability(name: str) -> bool:
    if name == "cuda":
        import torch

        return bool(torch.cuda.is_available())
    raise ValueError(name)  # pragma: no cover - reserved for the names in CAPABILITIES


def missing_requirements(cmd: ConsoleCommand, root: Optional[Path] = None) -> List[str]:
    """Prerequisites declared by `requires=` that are missing: files absent
    under `root` (default: the repository root), or an unavailable capability
    (`cuda`)."""
    base = root if root is not None else REPO_ROOT
    return [
        p
        for p in cmd.requires
        if (not _has_capability(p) if p in CAPABILITIES else not (base / p).exists())
    ]


@dataclass
class Divergence:
    command: ConsoleCommand
    actual: str
    error: str | None = None


def check_command(cmd: ConsoleCommand) -> Divergence | None:
    try:
        actual = _run(cmd.command)
    except subprocess.TimeoutExpired:
        return Divergence(cmd, actual="", error=f"timeout after {COMMAND_TIMEOUT_S}s")
    if _normalize(actual) == _normalize(cmd.expected):
        return None
    return Divergence(cmd, actual=actual)


def format_divergence(d: Divergence) -> List[str]:
    # `--docs-dir` (see below) explicitly accepts a directory outside the
    # repository: in that case `d.command.doc` is not under `REPO_ROOT` and
    # `relative_to()` raises `ValueError`. Never let this exception bubble up
    # to the caller — it would replace the diff with a Python traceback and
    # make the process exit by accident rather than through the intended
    # `return 1`. Fallback: the absolute path as is.
    doc = d.command.doc
    if doc.is_absolute():
        try:
            rel = doc.relative_to(REPO_ROOT)
        except ValueError:
            rel = doc
    else:
        rel = doc
    lines = [
        f"--- DIVERGENCE {rel}:{d.command.line_no} ---",
        f"$ {d.command.command}",
    ]
    if d.error:
        lines.append(f"(execution failed: {d.error})")
        return lines
    # Diff on the normalised versions: without that, a real divergence
    # elsewhere in the block would drown in the noise (interpreter path,
    # duration) that `check_command` has already ruled out of the verdict.
    diff = difflib.unified_diff(
        _normalize(d.command.expected).splitlines(),
        _normalize(d.actual).splitlines(),
        fromfile="expected (doc)",
        tofile="actual (replayed)",
        lineterm="",
    )
    lines.extend(diff)
    return lines


# ── CLI ─────────────────────────────────────────────────────────────────────


def add_check_docs_arguments(parser) -> None:
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DOCS_DIR,
        help=f"directory to scan for *.md files (default: {DOCS_DIR})",
    )
    parser.add_argument(
        "--skip-requires",
        action="store_true",
        help="skips all ```console requires=…``` blocks even if the required "
        "files exist (the `make check-ci` target)",
    )


def run(args) -> int:
    docs_dir: Path = args.docs_dir
    docs = sorted(docs_dir.glob("*.md"))
    if not docs:
        print(f"check-docs: no *.md file found in {docs_dir}", file=sys.stderr)
        return 1

    try:
        shown_dir = docs_dir.resolve().relative_to(REPO_ROOT)  # no machine-specific path
    except ValueError:
        shown_dir = docs_dir
    print(f"Checking the ```console``` blocks of {shown_dir}/*.md")
    print()

    skip_all = bool(getattr(args, "skip_requires", False))
    total_commands = 0
    skipped: List[str] = []
    divergences: List[Divergence] = []
    for doc in docs:
        try:
            commands = extract_commands(doc)
        except DocSyntaxError as exc:
            print(f"{doc.name}: SYNTAX ERROR — {exc}")
            divergences.append(Divergence(ConsoleCommand(doc, 0, "", ""), "", error=str(exc)))
            continue
        file_divergences: List[Divergence] = []
        n_run = 0
        n_skip = 0
        for cmd in commands:
            absent = missing_requirements(cmd)
            if cmd.requires and (skip_all or absent):
                why = "--skip-requires" if skip_all and not absent else "missing prerequisite: " + ", ".join(absent)
                skipped.append(f"SKIP {doc.name}:{cmd.line_no} — {why}")
                n_skip += 1
                continue
            n_run += 1
            if (d := check_command(cmd)) is not None:
                file_divergences.append(d)
        total_commands += n_run
        divergences.extend(file_divergences)
        status = "OK" if not file_divergences else f"{len(file_divergences)} DIVERGENCE(S)"
        suffix = f", {n_skip} skipped" if n_skip else ""
        print(f"{doc.name}: {n_run} command(s){suffix} — {status}")

    print()
    for line in skipped:
        print(line)
    if skipped:
        print()
    skip_note = f", {len(skipped)} skipped" if skipped else ""
    if not divergences:
        print(
            f"TOTAL: {len(docs)} file(s), {total_commands} command(s) verified"
            f"{skip_note}, 0 divergences"
        )
        print("check-docs: OK")
        return 0

    for d in divergences:
        print()
        for line in format_divergence(d):
            print(line)

    print()
    print(
        f"TOTAL: {len(docs)} file(s), {total_commands} command(s) verified"
        f"{skip_note}, {len(divergences)} divergence(s)"
    )
    print("check-docs: FAIL — the documentation has drifted from the code (or vice versa)")
    return 1


def main(argv: List[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m pokerlm.checkdocs")
    add_check_docs_arguments(parser)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
