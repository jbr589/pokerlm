"""Resolution of the token-maxing experiment's API keys — three keys, a
single rule: the code only ever knows an environment variable **NAME**
(`apiKeyEnvVar`, the pattern of an API loop), never a hard-coded value. A
missing key is a normal state (the command stops and tells the user), never an exception that
bubbles up with the value in it.

Two guarantees held by this module:

1. **`load_dotenv()` never overwrites a variable already present in
   `os.environ`** — the shell environment (CI, an already exported session)
   keeps priority over `.env`, like nearly all `.env` loaders in the
   ecosystem.
2. **No function here ever returns a key value.** `describe_key`
   / `format_key_report` only return `"present (N chars, ****abcd)"` or
   `"MISSING"`. A `repr()`, a log, an exception message that contained a key
   would be a defect of THIS module, not of its caller — so the key never
   travels beyond `os.environ` in a readable form.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, NamedTuple, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_env_path() -> Path:
    """Default `.env` file: `./.env` (current directory) first; otherwise,
    when running from a clone of the repository (the package sits next to
    its `pyproject.toml`), `.env` at the repository root; otherwise `./.env`
    (non-existent, hence ignored by `load_dotenv`). An installation
    (`pip install`) has no repository root: the current directory alone
    counts, never a folder next to `site-packages`."""
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        return cwd_env
    if (REPO_ROOT / "pyproject.toml").is_file():
        repo_env = REPO_ROOT / ".env"
        if repo_env.is_file():
            return repo_env
    return cwd_env

# Closed vocabulary of the league's 3 keys — in the display order of the
# preflight table.
KEY_NAMES = ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")


def load_dotenv(path: Path | str | None = None) -> int:
    """Parses a local `.env` file (`KEY=VALUE`, one pair per line) and
    sets each variable in `os.environ` **if and only if it is not already
    there** — the shell environment always takes precedence over the file.
    Without `path`, the file is that of `default_env_path()` (current
    directory first, then the repository root from a clone).
    Never raises if the file is missing (returns 0): `.env` is optional, the
    environment can carry the keys directly (CI).

    Supported format, deliberately minimal (no dependency):
    - blank lines and lines starting with `#` are ignored;
    - `KEY=value`, `value` optionally wrapped in single or double quotes
      (removed);
    - no interpolation, no multi-line export.

    Returns the number of variables actually set in the environment by this
    call (0 if the file is missing, empty, or if all the keys it carries were
    already present in the environment).
    """
    env_path = default_env_path() if path is None else Path(path)
    if not env_path.is_file():
        return 0

    applied = 0
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        if not name:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if name in os.environ:
            continue
        os.environ[name] = value
        applied += 1
    return applied


class KeyStatus(NamedTuple):
    """State of a key — never its value. `masked` is `None` when `present`
    is `False`."""

    name: str
    present: bool
    length: int
    masked: Optional[str]


def _mask(value: str) -> str:
    """`****abcd` — the last 4 characters, never more. A key of fewer than 4
    characters (should not happen in practice) is masked entirely: never a
    fragment of fewer than 4 real characters revealed."""
    if len(value) <= 4:
        return "*" * len(value)
    return "****" + value[-4:]


def get_key(name: str, *, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Reads the key `name` from the environment (or `env` if given, for
    tests). Does NO file I/O — call `load_dotenv()` first if `.env` is meant
    to feed the environment. Returns `None` if missing or empty (a variable
    set to an empty string counts as missing)."""
    source = env if env is not None else os.environ
    value = source.get(name)
    if not value:
        return None
    return value


def describe_key(name: str, *, env: Optional[Dict[str, str]] = None) -> KeyStatus:
    """Displayable state of the key `name` — never its value in clear."""
    value = get_key(name, env=env)
    if value is None:
        return KeyStatus(name=name, present=False, length=0, masked=None)
    return KeyStatus(name=name, present=True, length=len(value), masked=_mask(value))


def describe_all_keys(*, env: Optional[Dict[str, str]] = None) -> Dict[str, KeyStatus]:
    """`describe_key` for the league's 3 keys, in `KEY_NAMES` order."""
    return {name: describe_key(name, env=env) for name in KEY_NAMES}


def format_key_status(status: KeyStatus) -> str:
    """`"present (12 chars, ****abcd)"` or `"MISSING"` — never the key."""
    if not status.present:
        return "MISSING"
    return f"present ({status.length} chars, {status.masked})"


__all__ = [
    "KEY_NAMES",
    "default_env_path",
    "load_dotenv",
    "KeyStatus",
    "get_key",
    "describe_key",
    "describe_all_keys",
    "format_key_status",
]
