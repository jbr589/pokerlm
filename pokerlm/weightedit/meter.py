"""FLOP meter of the experiment: one counter, one cap, shared by both arms.

The count is **measured** with `torch.utils.flop_counter.FlopCounterMode` (matrix
products, attention, convolutions: everything the counter knows) while a section runs
inside `Meter.measure`; dense float64 linear solves are not seen by the counter and are
added by formula (`solve_flops`). The cap is inclusive: reaching it exactly is allowed,
the first FLOP above it raises `BudgetExceeded`, a `SystemExit` with code 2 (the exit
code of a command line), so that a campaign command stops with the failure code.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Iterator


class BudgetExceeded(SystemExit):
    """Raised as soon as the total exceeds the cap; `code` is 2."""

    def __init__(self, message: str = "FLOP budget exceeded") -> None:
        super().__init__(2)
        self.message = message

    def __str__(self) -> str:
        return self.message


def solve_flops(n: int, nrhs: int) -> int:
    """FLOPs of a dense float64 linear solve of `n` unknowns with `nrhs` right-hand sides:
    factorisation 2/3 n^3 plus two triangular solves 2 n^2 per right-hand side."""
    return (2 * n**3) // 3 + 2 * n**2 * nrhs


class Meter:
    def __init__(self, cap_flops: int) -> None:
        self.cap_flops = int(cap_flops)
        self._by_name: Dict[str, int] = {}

    @property
    def total(self) -> int:
        return sum(self._by_name.values())

    def add(self, name: str, flops: int) -> None:
        self._by_name[name] = self._by_name.get(name, 0) + int(flops)
        self._check()

    def _check(self) -> None:
        if self.total > self.cap_flops:
            raise BudgetExceeded(f"FLOP budget exceeded: {self.total} > {self.cap_flops}")

    @contextlib.contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """Count the FLOPs of the torch operations run inside the block under `name`."""
        from torch.utils.flop_counter import FlopCounterMode

        counter = FlopCounterMode(display=False)
        try:
            with counter:
                yield
        finally:
            # charged even when the block fails, so that the total never under-reports
            self._by_name[name] = self._by_name.get(name, 0) + int(counter.get_total_flops())
        self._check()

    def report(self) -> dict:
        return {
            "cap_flops": self.cap_flops,
            "total_flops": self.total,
            "by_name": dict(self._by_name),
        }
