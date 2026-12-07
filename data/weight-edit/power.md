# Power calculation

delta = 0.20 (smallest gain in target score worth a verdict), alpha = 0.05 two-sided, power = 80%, correlation between arms = 0.0 (conservative).

MDE(C3) = (z_alpha/2 + z_power) * sqrt(2 * sigma^2 * deff / n), deff = 1 + (n/K - 1) * ICC, sigma and ICC measured on S (reference, family items), n and K = items and distinct clusters of the family in E (counts only).

| quantity | value |
|---|---|
| family | FB-l |
| sigma_item (S) | 0.2516 |
| ICC (S, clamped to [0,1]) | 1.0000 |
| items / clusters in E | 257 / 133 |
| **MDE(C3)** | **0.0864** |
| delta / 2 | 0.1000 |
| MDE(C3) <= delta/2 | yes |
| items in T (target) | 390 (3 disjoint draws of n_target = 120 need 360) |
| n per draw | 160 = 120 target + 40 contrast (25.0% contrast) |
| minimum clusters in E for delta/2 (ICC = 1) | 100 |

Worst-case spread (announced in advance, not a gate): sigma = 0.35 gives MDE(C3) = 0.1202 and sigma = 0.50 gives 0.1718 (above delta / 2). The reference scores sit near zero, so sigma measured on S may understate the spread of an arm that succeeds on part of the items. Phase 3 recomputes the MDE with the spread actually measured; if it exceeds delta / 2 = 0.1000 the work **stops** and the experimenter decides (adjust delta or N) before any read of E.

Why delta = 0.20: it is a practical effect, independent of power. The reference mean target score on the family is about 0.08, i.e. it folds a priced-out hand against a raise of more than 30 BB about 8% of the time; delta = 0.20 asks for the fold rate to reach about 28%, a change large enough to matter in play.

The choice of the defect does not depend on delta: FB-l is eligible for every delta >= 0.173 (twice its MDE) and its error mass interval does not overlap the next one, so any delta >= 0.173 selects the same family; below 0.173 no family is eligible.

Why n = 160, for two separate reasons. (1) The MDE depends on the size of E (257 items in 133 clusters) and on the correlation inside clusters, not on n: intra-cluster correlation is close to 1 (a hand class in a history shape gets almost the same answer), so the effective sample is the number of clusters. (2) The training ceiling is the supply of distinct prompts: the whole corpus holds 947 distinct prompts of the family, T holds 390 of them and three disjoint draws need 3 x n_target, so n_target = 120 (the 2000 starting value is out of reach); n = 160 adds 40 contrast items.
