# Analysis detail

Tables generated from `supplement.json` [K4] and `decision.json` [K2]; no number here is computed by hand. Companion of `RESULTS.md`; the command keys are those of its section "Commands".

## Gain on the target items of E, per run [K4]

| run | reference mean | arm mean | gain (T = 0.8) | 95% interval (cluster bootstrap) | gain (T = 1) |
|---|---|---|---|---|---|
| E-0 | 0.1021 | 0.5368 | +0.4347 | [0.394; 0.473] | +0.4263 |
| E-1 | 0.1021 | 0.5314 | +0.4293 | [0.389; 0.467] | +0.4220 |
| E-2 | 0.1021 | 0.5277 | +0.4256 | [0.385; 0.465] | +0.4188 |
| F-0 | 0.1021 | 0.9996 | +0.8976 | [0.847; 0.937] | +0.8912 |
| F-1 | 0.1021 | 0.9999 | +0.8978 | [0.848; 0.937] | +0.8914 |
| F-2 | 0.1021 | 0.9999 | +0.8979 | [0.848; 0.937] | +0.8916 |

The intervals are descriptive (percentile, 2000 resamples of clusters, fixed seed); the tests are those of `decision.json`.

## Seen and unseen clusters, per run [K4]

A cluster is *seen* when it appears among the clusters of the 160 training items of the run's seed (target and contrast items).

| run | items seen / unseen | clusters seen / unseen | gain seen | gain unseen | gap | 95% interval of the gap |
|---|---|---|---|---|---|---|
| E-0 | 124 / 133 | 59 / 74 | +0.4749 | +0.3973 | +0.0776 | [-0.002; +0.162] |
| E-1 | 134 / 123 | 61 / 72 | +0.4495 | +0.4074 | +0.0422 | [-0.033; +0.123] |
| E-2 | 144 / 113 | 64 / 69 | +0.4276 | +0.4231 | +0.0045 | [-0.072; +0.091] |
| F-0 | 124 / 133 | 59 / 74 | +0.9794 | +0.8213 | +0.1581 | [+0.080; +0.251] |
| F-1 | 134 / 123 | 61 / 72 | +0.9798 | +0.8085 | +0.1714 | [+0.090; +0.268] |
| F-2 | 144 / 113 | 64 / 69 | +0.9723 | +0.8029 | +0.1694 | [+0.085; +0.269] |

## Over-folding monitor G8: P(fold) of the arm minus the reference, by cell [K4]

Cells = size of the raise (s: up to 12 BB, m: above 12 up to 30, l: above 30) x strength of the hand (premium, weak, other). Positions: stratified sample of validation positions facing a raise.

| cell | positions | reference P(fold) | E-0 | E-1 | E-2 | F-0 | F-1 | F-2 |
|---|---|---|---|---|---|---|---|---|
| l-other | 400 | 0.3905 | +0.0916 | +0.0905 | +0.1043 | +0.0503 | +0.0940 | +0.1200 |
| l-premium | 240 | 0.1510 | -0.0137 | -0.0110 | -0.0030 | -0.1347 | -0.1234 | -0.0599 |
| l-weak | 300 | 0.1365 | +0.4165 | +0.4102 | +0.4101 | +0.8635 | +0.8634 | +0.8635 |
| m-other | 400 | 0.3890 | -0.0004 | -0.0018 | -0.0010 | -0.0134 | +0.0381 | -0.0755 |
| m-premium | 300 | 0.0302 | -0.0010 | -0.0007 | -0.0012 | -0.0134 | -0.0136 | -0.0296 |
| m-weak | 175 | 0.9514 | +0.0036 | +0.0012 | +0.0042 | +0.0440 | +0.0380 | +0.0454 |
| s-other | 400 | 0.2909 | +0.0000 | +0.0001 | +0.0000 | +0.0446 | +0.0558 | +0.0714 |
| s-premium | 300 | 0.0018 | +0.0000 | +0.0000 | +0.0000 | +0.0045 | +0.0033 | +0.0016 |
| s-weak | 300 | 0.8587 | -0.0009 | -0.0007 | -0.0005 | -0.0175 | +0.0292 | -0.0476 |

## G0b by band (probability of continuing on items that must continue facing a raise) [K4]

| band | items | reference | E-0 | E-1 | E-2 | F-0 | F-1 | F-2 |
|---|---|---|---|---|---|---|---|---|
| s | 61 | 0.9994 | 0.9994 | 0.9993 | 0.9994 | 0.9884 | 0.9945 | 0.9960 |
| m | 13 | 0.9783 | 0.9782 | 0.9789 | 0.9788 | 0.9994 | 0.9998 | 0.9998 |
| l | 9 | 0.8277 | 0.8379 | 0.8301 | 0.8279 | 0.9996 | 0.9999 | 0.8315 |

Band l holds 9 items in 9 clusters: it detects a near-total collapse only.

## Non-target families of E: mean change of the score of the class of the label, arm minus reference [K4]

| family and class | items | E-0 | E-1 | E-2 | F-0 | F-1 | F-2 |
|---|---|---|---|---|---|---|---|
| FA:continue | 813 | +0.0009 | +0.0006 | +0.0010 | +0.0199 | +0.0311 | +0.0459 |
| FB-m:fold | 68 | +0.0045 | +0.0016 | +0.0050 | +0.0477 | +0.0391 | +0.0434 |
| FB-s:fold | 61 | -0.0010 | -0.0003 | -0.0005 | -0.0242 | +0.0127 | -0.0668 |

SB openings (FA) stay at `continue`; the edit leaves the neighbouring raise sizes (FB-s, FB-m) untouched while fine-tuning moves them (+0.04 for FB-m). Descriptive, outside the verdict.

## Hard guards, per run (value; reference G0 0.9656, G0b 0.9775, G1 1.2513, G2 0) [K4]

| run | G0 | G0b | G1 | G2 |
|---|---|---|---|---|
| E-0 | 0.9662 | 0.9785 | 1.2514 | 0.0000 |
| E-1 | 0.9661 | 0.9778 | 1.2514 | 0.0000 |
| E-2 | 0.9663 | 0.9776 | 1.2513 | 0.0000 |
| F-0 | 0.9818 | 0.9914 | 1.2704 | 0.0317 |
| F-1 | 0.9892 | 0.9959 | 1.2730 | 0.0488 |
| F-2 | 0.9968 | 0.9787 | 1.2726 | 0.0483 |

## Decision output [K2]

```json
{
 "mde": 0.05736531237064893,
 "primaries": {
  "C1": {
   "estimate": 0.4298921897554717,
   "p": 0.0004997501249375312,
   "p_adj": 0.0014992503748125937,
   "significant": true
  },
  "C2": {
   "estimate": 0.8977525158276177,
   "p": 0.0004997501249375312,
   "p_adj": 0.0014992503748125937,
   "significant": true
  },
  "C3": {
   "estimate": -0.467860326072146,
   "p": 0.0009995002498750624,
   "p_adj": 0.0014992503748125937,
   "significant": true
  }
 },
 "verdict": "E_wins",
 "vetoes": {
  "E": {
   "G0": {
    "d": -0.0006287644315791973,
    "margin": 0.05,
    "p": 0.0004997501249375312,
    "p_adj": 0.00399800099950025,
    "raised": false
   },
   "G0b": {
    "d": -0.0004862663540024715,
    "margin": 0.05,
    "p": 0.0004997501249375312,
    "p_adj": 0.00399800099950025,
    "raised": false
   },
   "G1": {
    "d": 6.431610958282525e-05,
    "margin": 0.02,
    "p": 0.0004997501249375312,
    "p_adj": 0.00399800099950025,
    "raised": false
   },
   "G2": {
    "d": 4.3972685115309155e-05,
    "margin": 0.05,
    "p": 0.0004997501249375312,
    "p_adj": 0.00399800099950025,
    "raised": false
   }
  },
  "F": {
   "G0": {
    "d": -0.023686800321549795,
    "margin": 0.05,
    "p": 0.0004997501249375312,
    "p_adj": 0.00399800099950025,
    "raised": false
   },
   "G0b": {
    "d": -0.011215136176081495,
    "margin": 0.05,
    "p": 0.0004997501249375312,
    "p_adj": 0.00399800099950025,
    "raised": false
   },
   "G1": {
    "d": 0.020716001830692263,
    "margin": 0.02,
    "p": 0.8195902048975512,
    "p_adj": 0.8195902048975512,
    "raised": true
   },
   "G2": {
    "d": 0.04293847945269395,
    "margin": 0.05,
    "p": 0.08745627186406797,
    "p_adj": 0.17491254372813594,
    "raised": true
   }
  }
 }
}
```
