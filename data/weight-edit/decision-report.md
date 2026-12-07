# Direct weight editing against targeted fine-tuning: decision

Verdict: **E_wins** (the edit passes and fine-tuning does not, or the edit is significantly ahead of it).
This is the only positive outcome of the pre-registered rule.

Minimum detectable difference of the paired comparison C3 (80% power, two-sided): 0.0574.

## Primary tests (Holm over three)

| test | estimate | p | adjusted p | significant |
|---|---|---|---|---|
| C1 | 0.4299 | 0.0005 | 0.0015 | yes |
| C2 | 0.8978 | 0.0005 | 0.0015 | yes |
| C3 | -0.4679 | 0.0010 | 0.0015 | yes |

## Vetoes (non-inferiority, Holm over eight)

| arm | guard | degradation | margin | p | adjusted p | veto |
|---|---|---|---|---|---|---|
| E | G0 | -0.0006 | 0.0500 | 0.0005 | 0.0040 | no |
| E | G0b | -0.0005 | 0.0500 | 0.0005 | 0.0040 | no |
| E | G1 | 0.0001 | 0.0200 | 0.0005 | 0.0040 | no |
| E | G2 | 0.0000 | 0.0500 | 0.0005 | 0.0040 | no |
| F | G0 | -0.0237 | 0.0500 | 0.0005 | 0.0040 | no |
| F | G0b | -0.0112 | 0.0500 | 0.0005 | 0.0040 | no |
| F | G1 | 0.0207 | 0.0200 | 0.8196 | 0.8196 | raised |
| F | G2 | 0.0429 | 0.0500 | 0.0875 | 0.1749 | raised |

## Consumption

| arm | FLOPs | wall seconds |
|---|---|---|
| E | 1104423763968 | 12.2000 |
| F | 1456557133824 | 29.0000 |

## Limits

The oracle is the equity of the hand against a random hand, preflop: it is not a solver. Labels are conservative (fold only when the hand is priced out even against a random hand).

## Seals

* pre-registration SHA-256: baeb71a78e362ac22b502a6c76d73782f1d75c22c48aaad6f7804944bfa71bf3
* sealed test set SHA-256: ac6a392e17bc7bd4e31cad63c1568b61ac81ff6d3f07971f9707a7061b94c5e8
