"""The freeze manifest and the mechanical check of the written protocol.

`build_manifest(root)` is deterministic and recomputable: the SHA-256 of every protocol file, of the code of the
package and of the judges, plus the constants that decide what is played (seed ranges, bot fingerprint). It FAILS when a
required entry is missing (nothing is frozen half-way). `check_manifest(root)` recomputes it and compares it with the
committed `manifest.json`. `check_protocol(path)` compares `protocol.toml` with the constants of the code, key by
key (the diff of "the protocol is the code" is mechanical, not by eye).
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

DATA_DIR = "data/bench-hu-v1"
MANIFEST_NAME = "manifest.json"

#: Entries without which the benchmark is not frozen (under `data/bench-hu-v1/`).
REQUIRED = (
    "PROTOCOL.md", "protocol.toml", "AMENDMENT-1.md", "inventory.json", "decision-table.toml", "liveness.json", "sizes.toml",
    "roots-manifest.json", "DECISION-STAGE0.md", "diagnostics/D1-acpc.json", "diagnostics/D2.json",
    "diagnostics/D4.json", "diagnostics/D1-duel.json", "diagnostics/coverage.json", "audit/sources-audit.json",
)


class FreezeError(RuntimeError):
    """The benchmark cannot be frozen, or the committed manifest does not match the tree."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_files(root: Path) -> List[Path]:
    return sorted((root / "pokerlm" / "benchhu").glob("*.py"))


def _judge_files(root: Path) -> List[Path]:
    return sorted((root / "tests").glob("test_benchhu_*.py"))


def build_manifest(root, *, required: Sequence[str] = REQUIRED) -> dict:
    root = Path(root)
    base = root / DATA_DIR
    missing = [name for name in required if not (base / name).is_file()]
    if missing:
        raise FreezeError(f"cannot freeze: missing entries under {DATA_DIR}/: {missing}")
    discrepancies = check_protocol(base / "protocol.toml")
    if discrepancies:
        raise FreezeError(f"cannot freeze: protocol.toml differs from the code: {discrepancies}")
    from pokerlm.benchhu import bots, inventory

    judges = _judge_files(root)
    if not judges:
        raise FreezeError("cannot freeze: no judge under tests/")
    return {
        "version": 1,
        "protocol_files": {name: sha256_file(base / name) for name in sorted(required)},
        "code": {p.name: sha256_file(p) for p in _code_files(root)},
        "judges": {p.name: sha256_file(p) for p in judges},
        "ranges": {k: list(v) for k, v in sorted(inventory.new_ranges().items())},
        "constants": {
            "BENCH_BOOT": inventory.BENCH_BOOT, "BENCH_HASH": inventory.BENCH_HASH, "BENCH_DRAW": inventory.BENCH_DRAW,
        },
        "bots_params_sha256": bots.bots_params_sha256(),
    }


def manifest_text(manifest: dict) -> str:
    return json.dumps(manifest, sort_keys=True, indent=2) + "\n"


def write_manifest(root) -> Path:
    path = Path(root) / DATA_DIR / MANIFEST_NAME
    path.write_text(manifest_text(build_manifest(root)), encoding="utf-8")
    return path


def check_manifest(root) -> None:
    path = Path(root) / DATA_DIR / MANIFEST_NAME
    if not path.is_file():
        raise FreezeError(f"{path}: no manifest")
    if path.read_text(encoding="utf-8") != manifest_text(build_manifest(root)):
        raise FreezeError(f"{path} differs from the recomputed manifest: the frozen tree changed")


def check_protocol(path) -> List[str]:
    """What `protocol.toml` says that the code does not (an empty list when they agree)."""
    from pokerlm.benchhu import bots, inventory, paired, sizes, sizing

    try:
        doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{path}: unreadable ({exc})"]
    out: List[str] = []

    def expect(what: str, written, coded) -> None:
        if written != coded:
            out.append(f"{what}: protocol {written!r}, code {coded!r}")

    seeds = doc.get("seeds", {})
    for name, bounds in inventory.new_ranges().items():
        expect(f"seeds.{name.replace('-', '_')}", seeds.get(name.replace("-", "_")), list(bounds))
    expect("seeds.control_a", seeds.get("control_a"), [70000, 70019])
    consts = doc.get("constants", {})
    for key in ("BENCH_BOOT", "BENCH_HASH", "BENCH_DRAW"):
        expect(f"constants.{key}", consts.get(key), getattr(inventory, key))
    expect("constants.seal_tag", consts.get("seal_tag"), inventory.SEAL_TAG)
    expect("constants.protocol_tag", consts.get("protocol_tag"), inventory.PROTOCOL_TAG)
    family = doc.get("primary_family", {})
    expect("primary_family.cells", family.get("cells"), list(paired.PRIMARY_CELLS))
    expect("primary_family.alpha", family.get("alpha"), paired.PRIMARY_ALPHA)
    expect("primary_family.mde_alpha", family.get("mde_alpha"), paired.MDE_ALPHA)
    size = doc.get("sizing", {})
    for key, coded in (
        ("delta_util", sizing.DELTA_UTILE), ("sizing_alpha", sizing.SIZING_ALPHA), ("follow_cap", sizing.FOLLOW_CAP),
        ("test_cap", sizing.TEST_CAP), ("floor", sizing.FLOOR), ("reduction_floor", sizing.REDUCTION_FLOOR),
        ("extension_cap", sizing.EXT_CAP), ("roots_alpha", sizes.ROOTS_ALPHA),
    ):
        expect(f"sizing.{key}", size.get(key), coded)
    bot_doc = doc.get("bots", {})
    expect("bots.params_sha256", bot_doc.get("params_sha256"), bots.bots_params_sha256())
    expect("bots.development", bot_doc.get("development"), list(bots.DEVELOPMENT_OPPONENTS))
    expect("bots.reserved", bot_doc.get("reserved"), bots.RESERVED_OPPONENT)
    written = bot_doc.get("params", {})
    expect("bots.params names", sorted(written), sorted(bots.BOT_PARAMS))
    for name, coded in bots.BOT_PARAMS.items():
        entry = dict(written.get(name, {}))
        expect(f"bots.params.{name}.index", entry.pop("index", None), bots.BOT_INDEX[name])
        expect(f"bots.params.{name}", entry, coded)
    base = Path(path).parent
    thresholds = doc.get("thresholds", {})
    table_path = base / "decision-table.toml"
    if table_path.is_file():
        from pokerlm.benchhu import decide

        for key, coded in decide.load_table(table_path).items():
            expect(f"thresholds.{key}", thresholds.get(key), coded)
    for key, name in (
        ("decision_table_sha256", "decision-table.toml"), ("liveness_sha256", "liveness.json"),
        ("d1_acpc_sha256", "diagnostics/D1-acpc.json"), ("d2_sha256", "diagnostics/D2.json"),
        ("doses_sha256", "diagnostics/doses.json"),
    ):
        if (base / name).is_file():
            expect(f"thresholds.{key}", thresholds.get(key), sha256_file(base / name))
    doses_path = base / "diagnostics" / "doses.json"
    if doses_path.is_file():
        written_doses = json.loads(doses_path.read_text(encoding="utf-8"))
        for key in ("delta1", "delta2"):
            expect(f"witnesses.{key}", doc.get("witnesses", {}).get(key), written_doses[key])
    witnesses = doc.get("witnesses", {})
    from pokerlm.benchhu import duels

    expect("witnesses.amendment_1_family_level", witnesses.get("amendment_1_family_level"), duels.NULL_FAMILY_LEVEL)
    expect("witnesses.amendment_1_file", witnesses.get("amendment_1_file"), "AMENDMENT-1.md")
    expect("hours.margin", doc.get("hours", {}).get("margin"), 0.25)
    expect("sources_audit.decisions", doc.get("sources_audit", {}).get("decisions"), list(inventory.DECISIONS))
    expect("sources_audit.sample_cap_mb", doc.get("sources_audit", {}).get("sample_cap_mb"), inventory.MAX_SAMPLE_MB)
    expect("sources_audit.transfer_cap_mb", doc.get("sources_audit", {}).get("transfer_cap_mb"), inventory.MAX_TRANSFER_MB)
    return out


__all__ = [
    "FreezeError", "MANIFEST_NAME", "REQUIRED", "build_manifest", "check_manifest", "check_protocol", "manifest_text",
    "write_manifest",
]
