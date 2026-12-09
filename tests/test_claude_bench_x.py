"""Guards of the exploratory extension of the Claude bench (`data/claude-bench-x/`).

- The extension configuration is valid and matches the original cell on every
  setting except the seeds, the sample size and the caps (PRE-REGISTERED.md).
- Its seeds are disjoint from the original campaign.
- The original campaign is untouched by the extension: its configuration still has
  its seeds and its four primary comparisons.
- Leak judge: nothing under `data/claude-bench-x/` carries a key pattern, an absolute
  path, a URL, this machine's host name, a secret-store command or a private forge
  path. A witness proves the scanner bites.
"""

import re
import socket
import tomllib
from pathlib import Path

import pytest

from pokerlm.league.campaign import validate_config

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT / "data" / "claude-bench"
EXTENSION = ROOT / "data" / "claude-bench-x"

# The source distribution carries `tests/` but not `data/`: there, the guards
# that read the recorded campaign have nothing to read and are skipped, never
# failed. In a clone `data/` is always present and they run.
needs_data = pytest.mark.skipif(
    not (ORIGINAL.is_dir() and EXTENSION.is_dir()),
    reason="data/claude-bench and data/claude-bench-x are not in the source distribution",
)


def _load(directory: Path) -> dict:
    return tomllib.loads((directory / "campaign.toml").read_text(encoding="utf-8"))


@needs_data
def test_extension_config_is_valid_and_matches_the_original_cell():
    original, extension = _load(ORIGINAL), _load(EXTENSION)
    validate_config(extension)
    validate_config(original)
    for key, value in original["campaign"].items():
        if key in ("seed_base", "pairs"):
            continue
        assert extension["campaign"][key] == value, key
    assert set(extension["campaign"]) == set(original["campaign"])
    (model,) = extension["models"]
    (opus,) = [m for m in original["models"] if m["id"] == "claude-opus-4-8"]
    for key, value in opus.items():
        if key == "cell_cap_usd":
            continue
        assert model[key] == value, key
    assert model["cell_cap_usd"] == 45.0
    assert model["reservation_pair_usd"] == 0.07


@needs_data
def test_extension_seeds_are_disjoint_and_fixed():
    original, extension = _load(ORIGINAL)["campaign"], _load(EXTENSION)["campaign"]
    assert (extension["seed_base"], extension["pairs"]) == (1750, 1500)
    seeds_o = set(range(original["seed_base"], original["seed_base"] + original["pairs"]))
    seeds_x = set(range(extension["seed_base"], extension["seed_base"] + extension["pairs"]))
    assert not seeds_o & seeds_x
    assert min(seeds_x) == max(seeds_o) + 1


@needs_data
def test_original_campaign_is_untouched():
    original = _load(ORIGINAL)
    assert (original["campaign"]["seed_base"], original["campaign"]["pairs"]) == (1000, 750)
    assert original["analysis"]["primary"] == ["C1", "C2", "C3", "C4"]


@needs_data
def test_pre_registration_is_present_and_says_exploratory():
    text = (EXTENSION / "PRE-REGISTERED.md").read_text(encoding="utf-8")
    assert "exploratory" in text and "decided after" in text
    assert "not corrected again" in text
    assert "1750 to 3249" in text


# ── Leak judge ────────────────────────────────────────────────────────────────

_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ANTHROPIC_API_KEY\s*="),
    re.compile(r"(?<![A-Za-z0-9_.])/(home|Users|root|mnt|tmp)/"),
    re.compile(r"[A-Za-z]:\\\\"),
    re.compile(r"://"),
    re.compile(r"pass" r" show"),
    re.compile(r"jbr/"),
    re.compile(r"\.env\b"),
]


def _leaks(text: str) -> list:
    hits = [p.pattern for p in _PATTERNS if p.search(text)]
    host = socket.gethostname()
    if host and len(host) >= 3 and host.lower() in text.lower():
        hits.append("hostname")
    return hits


def test_leak_judge_bites():
    host = socket.gethostname()
    for bad in ('{"k": "sk-ant-api03-abcdefghijkl"}', "/home/someone/x", "scheme ://",
                "pass" " show entry", "ANTHROPIC_API_KEY=abc"):
        assert _leaks(bad), bad
    if host and len(host) >= 3:
        assert _leaks(f"ran on {host}")
    assert not _leaks('{"seed": 1750, "net_bb_llm_seat0": -1.5, "raw_text": "r_3x"}')


@pytest.mark.parametrize("path", sorted(p for p in EXTENSION.rglob("*") if p.is_file()),
                         ids=lambda p: str(p.relative_to(EXTENSION)))
def test_no_leak_in_extension_data(path):
    assert not _leaks(path.read_text(encoding="utf-8", errors="replace")), path.name
