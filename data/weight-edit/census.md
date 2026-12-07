# Census of preflop defects of the reference (set S only)

Reference model alone, set S, temperature 0.8, error mass = 1 - mean P_T(oracle class | legal).
Oracle = equity against a random hand, preflop: **not a solver**. Intervals: hierarchical bootstrap (clusters, then items), 2000 resamples.

| family | label class | n (S) | clusters (S) | error mass | 95% interval | mass at T = 1 | eligible |
|---|---|---|---|---|---|---|---|
| FA | continue | 267 | 123 | 0.047 | [0.024, 0.074] | 0.046 | no |
| FB | fold | 144 | 109 | 0.664 | [0.575, 0.749] | 0.670 | no |
| FB-s | fold | 14 | 9 | 0.108 | [0.066, 0.160] | 0.149 | no |
| FB-m | fold | 29 | 26 | 0.043 | [0.034, 0.052] | 0.075 | no |
| FB-l | fold | 101 | 74 | 0.920 | [0.858, 0.966] | 0.913 | yes |

Eligibility (all mechanical): error mass >= 0.25, MDE(C3) <= delta/2 = 0.100 on the items and clusters available in E, |T family| >= 3 * n_target = 360, a contrast set of the opposite class exists.

| family | n (E) | clusters (E) | n (T) | contrast items (T + C) | sigma_item (S) | ICC (S) | MDE(C3) | power ok | supply ok |
|---|---|---|---|---|---|---|---|---|---|
| FA | 813 | 163 | 1058 | 594 | 0.129 | 0.999 | 0.0399 | yes | yes |
| FB | 386 | 206 | 530 | 1205 | 0.447 | 0.999 | 0.1233 | no | yes |
| FB-s | 61 | 24 | 67 | 1205 | 0.081 | 0.780 | 0.0607 | yes | no |
| FB-m | 68 | 49 | 73 | 1205 | 0.025 | 0.222 | 0.0124 | yes | no |
| FB-l | 257 | 133 | 390 | 1205 | 0.252 | 1.000 | 0.0864 | yes | yes |

Facts used by the pre-registration text (all counted on the committed sets, no model output):

* Limped pots: the only excluded decision point is the hero facing a limp (a call is not a raise). A raise that follows a limp **is** a candidate: 655 of 1333 FB items (49.1%) have a limp as the first action of the hand.
* Oracle FA is inert: the lowest equity of any of the 169 classes is 0.3233, above the threshold 0.30 (required 0.25 + margin 0.05), so every SB opening hand is labelled `continue` and no FA item is ever dropped by the oracle.
* Overlap of E with T for the family FB-l: 106 of the 133 clusters of E (79.7%) also appear in T; 220 of the 257 items of E (85.6%) are in such a cluster. Training sees these clusters (other prompts, same hand class and history shape), so part of the measured gain is generalisation to a seen cluster, not to a new one.
* The conservative bound behind the `fold` labels is checked on S only (the sample above); it is not re-checked on T, V, E.

**Chosen default: FB-l** (error mass 0.920, interval [0.858, 0.966]; intervals overlapping with it: none).

Hypotheses read against the census (none of them was a result beforehand):
* over-calling facing a large raise (FB-l): **confirmed**, error mass 0.920.
* over-folding at the SB opening (FA): **not confirmed**, error mass 0.047; the Claude-bench logs agree: pokerlm folded its first SB move 176 times in 3000 deals (5.9%).


Conservative bound behind the FB `fold` labels, checked on all 144 FB items of S: equity re-estimated against hands drawn from the best 68 of 169 classes (40 percent, ranked by equity against random), 20000 deals each: the equity against that range is at most the equity against a random hand and at most the equity the call requires for **144 of 144** items (mean equity against the range 0.326).

Command: the `power` module of the weightedit package, options `--census --checkpoint <reference checkpoint>` (reads only S, T, V, E and C prompts and counts; never a model output on E).
