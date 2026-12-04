"""Self-containment of `docs/atlas.html` (`pokerlm/atlas.py`): a page that opens
over `file://` and works offline.

The contract rests on three properties that can be checked on the committed
file: no `http(s)://` URL (even in a comment), no `src=` (no external script
or image), and only `href="#..."` (internal anchors).
"""

from __future__ import annotations

import re
from pathlib import Path

ATLAS_HTML = Path(__file__).resolve().parents[1] / "docs" / "atlas.html"


def _html() -> str:
    return ATLAS_HTML.read_text(encoding="utf-8")


def test_atlas_contains_no_network_url():
    urls = re.findall(r"https?://\S+", _html(), flags=re.IGNORECASE)
    assert urls == []


def test_atlas_loads_no_external_resource():
    html = _html()
    assert re.findall(r"""\bsrc\s*=""", html, flags=re.IGNORECASE) == []
    hrefs = re.findall(r"""\bhref\s*=\s*["']([^"']*)["']""", html, flags=re.IGNORECASE)
    assert hrefs, "the internal navigation anchors must exist"
    assert all(href.startswith("#") for href in hrefs), hrefs
