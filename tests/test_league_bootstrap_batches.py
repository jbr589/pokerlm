"""`bootstrap_bb100_samples` by batches: the same samples, to the bit, in bounded memory.

The one-shot draw of `(resamples, n_pairs)` indices held about 21 GB at 130,000 pairs. The batched draw must give the
samples of the one-shot draw exactly: checked against the one-shot code itself (kept below as the oracle), against
digests of the samples written by the one-shot code of the previous release (numpy 2.5.5 of `uv.lock`) on a frozen
synthetic set, and on the pairs of `data/rule-bots`.
"""

from __future__ import annotations

import hashlib
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from pokerlm.league import report
from pokerlm.league.report import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, bootstrap_bb100_samples, compute_stat

REPO_ROOT = Path(__file__).resolve().parents[1]


def one_shot(pair_scores, *, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """The code of `bootstrap_bb100_samples` before the batches, verbatim."""
    n_pairs = len(pair_scores)
    if n_pairs < 2:
        return None
    pairs_array = np.asarray(pair_scores, dtype=np.float64)
    n_hands = 2 * n_pairs
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_pairs, size=(resamples, n_pairs))
    resampled_sums = pairs_array[indices].sum(axis=1)
    return 100.0 * resampled_sums / n_hands


def synthetic(n: int) -> list:
    """A frozen heavy-tailed set of pair scores on the half-big-blind grid."""
    g = np.random.default_rng(424242)
    return (np.round(g.standard_t(3, size=n) * 8.0 * 2) / 2).tolist()


#: sha256 of `bootstrap_bb100_samples(synthetic(n)).tobytes()` written by the one-shot code of the previous release.
GOLDEN = {
    2: "10809cd3b0ee1107bbffd60d4c0d65ae0ded07fd8cb7e37bcc049b50eefc0f38",
    3: "dad65a2a5323c20ad9ef824dd1fc40618630cf2dff78cf2ea7edd75aa5aba34f",
    1001: "1438b53de677ab51ea9fea223a73ac25d15d00d2d9ceecc5987919c8e2014946",
    4099: "27fe027cd7fab9ee73cf98fd5dc5e519d54a36a12cd10f11fd3e4818daa21c78",
    50_000: "d7e8f2e06529b30bda41f656d83797f44d664e7959322d6767f1e6485e8a0c69",
}


@pytest.mark.parametrize("n", sorted(GOLDEN))
def test_the_samples_are_the_ones_of_the_one_shot_code_of_main(n):
    """Mutation caught: a second generator per batch, a seed per batch, batches drawn column-wise, a batch dropped or
    repeated. n = 50,000 needs several batches (83 rows each); 2, 3, 1001 and 4099 end on a partial batch."""
    samples = bootstrap_bb100_samples(synthetic(n))
    assert samples.dtype == np.float64 and samples.shape == (BOOTSTRAP_RESAMPLES,)
    assert hashlib.sha256(samples.tobytes()).hexdigest() == GOLDEN[n]


@pytest.mark.parametrize("batch", [1, 7, 1000, 4099, 1 << 22])
@pytest.mark.parametrize("n", [2, 3, 1001, 4099])
def test_any_batch_size_gives_the_one_shot_samples(monkeypatch, n, batch):
    """Mutation caught: a batch boundary that shifts the stream (one row per batch when the batch is smaller than a row,
    a last batch that is not cut at `resamples`)."""
    monkeypatch.setattr(report, "BOOTSTRAP_BATCH_ELEMENTS", batch)
    scores = synthetic(n)
    assert np.array_equal(bootstrap_bb100_samples(scores, resamples=997), one_shot(scores, resamples=997))


@pytest.mark.skipif(not (REPO_ROOT / "data" / "rule-bots").is_dir(), reason="data/rule-bots is not in the sdist")
def test_the_pairs_of_the_rule_bots_give_the_one_shot_samples_and_stats():
    """The recorded pairs of the repository (2000 per adversary): samples and `compute_stat` unchanged to the bit."""
    cells, _ = report.load_cells(REPO_ROOT / "data" / "rule-bots")
    assert cells
    for key, cell in sorted(cells.items()):
        scores = cell.pair_scores()
        assert len(scores) >= 2, key
        assert np.array_equal(bootstrap_bb100_samples(scores), one_shot(scores)), key
        stat = compute_stat(scores, alpha=0.025)
        samples = one_shot(scores)
        assert (stat.ci_low, stat.ci_high) == (float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5)))


def test_memory_is_bounded_by_the_batch_not_by_resamples_times_pairs(monkeypatch):
    """Mutation caught: the `(resamples, n_pairs)` draw made in one piece again. 200 resamples of 50,000 pairs: the
    one-shot draw holds 10 M indices and 10 M gathered scores (160 MB); one row per batch holds well under 16 MB."""
    monkeypatch.setattr(report, "BOOTSTRAP_BATCH_ELEMENTS", 1 << 16)
    scores = synthetic(50_000)
    tracemalloc.start()
    try:
        bootstrap_bb100_samples(scores, resamples=200)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16 * 1024 * 1024
