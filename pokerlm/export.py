"""`python -m pokerlm export-weights` — extracts the **weights only** from a checkpoint.

A training checkpoint (`runs/<timestamp>/best.pt`, written by
`pokerlm/train.py`) also embeds the AdamW optimiser state (two moment tensors
per parameter), which weighs twice as much as the model and is only useful to
**resume** a training run. To share or replay a model (the commands in
`docs/`, inference, the atlas), only `config` and `model` are
needed: this is exactly what `pokerlm.model.load_model` reads.

The exported file has the form `{"config": <dict>, "model": <state_dict>}` — the
same as the one written by `pokerlm/ablation.py` — so `load_model` reads it back
as is, and so does `python -m pokerlm inspect --checkpoint <file>`. The
command is deterministic: two exports of the same checkpoint give two
files that are identical byte for byte (same SHA-256 fingerprint), whatever
the name of the output file.

Usage:

    python -m pokerlm export-weights --checkpoint runs/<timestamp>/best.pt \\
        --out checkpoints/pokerlm-reference.pt
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Dict

import torch

#: Stable path (ignored by git) where the documentation expects the reference
#: checkpoint: the chapters of `docs/` use it via `--checkpoint`.
DEFAULT_OUT = Path("checkpoints") / "pokerlm-reference.pt"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_weights(checkpoint: Path, out: Path) -> Dict[str, object]:
    """Writes `{"config", "model"}` (without the optimiser or the training counters)
    to `out` and returns a summary (sizes, fingerprint, number of parameters).

    Then reloads the file with `load_model`: an export that does not
    reload is an error, not a file to publish.
    """
    from .model import load_checkpoint_payload, load_model

    payload = load_checkpoint_payload(checkpoint, "cpu")
    if "config" not in payload or "model" not in payload:
        raise ValueError(
            f"{checkpoint}: `config` and `model` keys expected, found {sorted(payload)}"
        )
    config = payload["config"]
    if is_dataclass(config):
        config = asdict(config)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in payload["model"].items()}

    # In-memory serialisation: `torch.save` to a path stores the archive
    # under a folder named after the file, which would make the fingerprint
    # vary with the output name. Through a buffer, the archive name is fixed.
    buffer = io.BytesIO()
    torch.save({"config": dict(config), "model": state}, buffer)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buffer.getvalue())

    model = load_model(out)  # reloading is the proof of validity
    return {
        "source_bytes": checkpoint.stat().st_size,
        "out_bytes": out.stat().st_size,
        "sha256": sha256_of(out),
        "n_params": model.num_params(),
        "dropped": sorted(set(payload) - {"config", "model"}),
    }


def add_export_weights_arguments(parser) -> None:
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="training checkpoint to read (e.g. runs/<timestamp>/best.pt)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"weights file to write (default: {DEFAULT_OUT})",
    )


def run(args) -> int:
    if not args.checkpoint.is_file():
        print(f"export-weights: checkpoint not found: {args.checkpoint}")
        return 1
    summary = export_weights(args.checkpoint, args.out)
    print(f"Source:          {args.checkpoint} ({summary['source_bytes']} bytes)")
    print(f"Dropped:         {', '.join(summary['dropped']) or '(nothing)'}")
    print(f"Weights written: {args.out} ({summary['out_bytes']} bytes)")
    print(f"Parameters:      {summary['n_params']}")
    print(f"SHA-256:         {summary['sha256']}")
    return 0
