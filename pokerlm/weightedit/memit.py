"""Closed-form low-rank edit of one MLP output matrix (the edit arm, step 3).

    delta_W_full = R K^T (K K^T + n C + lam n mu I)^-1,      mu = trace(C) / hidden size

`K` (hidden, n) holds one key per column (post-GELU activations at the last prompt position), `R`
(d_model, n) the residual shift wanted for each key, `C` (hidden, hidden) the covariance of the keys
over corpus positions, `lam` a multiple of `n * mu` (the mean eigenvalue of `n C`). The update is solved
in float64, truncated to rank `rank` by SVD, and added to `blocks[layer].mlp.fc2.weight`: **no other
tensor changes**, bit for bit. The input model is never touched; the result is a new model in `eval()`
mode with float32 parameters.
"""

from __future__ import annotations

import torch

from ._common import clone_eval


def full_update(keys: torch.Tensor, targets: torch.Tensor, cov: torch.Tensor, lam: float) -> torch.Tensor:
    """`delta_W_full` (d_model, hidden), float64."""
    k = keys.to(torch.float64)
    r = targets.to(torch.float64)
    c = cov.to(torch.float64)
    hidden, n = k.shape
    mu = torch.trace(c) / hidden
    a = k @ k.T + n * c + lam * n * mu * torch.eye(hidden, dtype=torch.float64)
    # A is symmetric: delta_W^T = A^-1 K R^T
    return torch.linalg.solve(a, k @ r.T).T


def truncate(delta: torch.Tensor, rank) -> torch.Tensor:
    """Best rank-`rank` approximation (truncated SVD); `None` keeps the full matrix."""
    if rank is None or rank >= min(delta.shape):
        return delta
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank]


def svd_flops(shape) -> int:
    """Rough FLOPs of a thin SVD of an (m, n) matrix, m <= n (not seen by the FLOP counter)."""
    m, n = sorted(shape)
    return 4 * m * m * n + 8 * m**3


def edit(model, layer: int, keys, targets, cov, lam: float, rank=None):
    n_layers = len(model.blocks)
    if not 0 <= layer < n_layers:
        raise IndexError(f"layer {layer} out of range for a model of {n_layers} blocks")
    new = clone_eval(model)
    weight = new.blocks[layer].mlp.fc2.weight
    delta = truncate(full_update(keys, targets, cov, lam), rank)
    if delta.shape != weight.shape:
        raise ValueError(f"update of shape {tuple(delta.shape)} does not fit fc2 {tuple(weight.shape)}")
    with torch.no_grad():
        weight.copy_((weight.double() + delta).to(weight.dtype))
    return new
