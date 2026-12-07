# Material for an article (facts, one by one, each with its command)

Nothing here is a draft of prose: each line is a fact that may be quoted, with the command that produces it. Command keys
are defined in `RESULTS.md` (section "Commands"). Nothing is written to any other repository.

1. The pre-registered rule returns `E_wins` through its first branch, defined as "the edit passes and fine-tuning does not", not as "the edit beats fine-tuning". [K2]
2. Mean gain in target score over three seeds: edit +0.430, fine-tuning +0.898; the paired difference is -0.468 in favour of fine-tuning (adjusted p 0.0015). [K2]
3. Fine-tuning is set aside by two vetoes: validation loss degraded by 0.0207 nats per token (margin 0.0200) and KL to the reference 0.0429 (margin 0.05, non-inferiority not shown, adjusted p 0.175). [K2]
4. On the selection set V the same fine-tuning degraded the loss by 0.0191 for the same margin: it passed by point estimate there and failed the stricter test on E; two other F configurations also passed on V with a collateral damage four times smaller (0.0049), and the rule picked the one with the highest target score by 0.0001. [`arms/grid-F.csv`, K2]
5. The reference model folds a priced-out weak hand against a raise of more than 30 BB with probability 0.136 (monitor) and scores 0.102 on the target items. [K4]
6. The edit moves the fold probability of weak hands facing more than 30 BB by +0.41, fine-tuning by +0.86; neither raises the fold probability of premium hands materially (the largest rise is +0.003, fine-tuning, band up to 12 BB). [K4]
7. The edit changes one matrix (`fc2` of block 0, rank 32) and leaves every other tensor identical to the bit; it uses 1.10e12 FLOPs and 12.2 s per seed against 1.46e12 and 29.0 s for fine-tuning. [K2; `runs/*/meta.json`]
8. Selection of the edit's layer by activation patching: patching block 0 restores the target score to 0.827 from a baseline of 0.098; blocks 1 to 5 restore 0.31, 0.13, 0.11, 0.10, 0.09. [`arms/grid-E.json`]
9. Seen versus unseen training clusters: edit gap +0.041 (each per-seed interval contains 0), fine-tuning gap +0.166 (each excludes 0); fine-tuning still gains 0.811 on unseen clusters. [K4]
10. The edit leaves the validation loss at 1.2514 against 1.2513, the KL to the reference at 0.0000, the 52-situation bench at 14/52 and 9/52 exact, and the probe at 0.911. [K4]
11. Full fine-tuning lowers the strength probe correlation from 0.910 to 0.772-0.847 and costs 24 to 34 BB/100 in a duel against the reference in two of three seeds (intervals include 0). [K4]
12. Exploratory: fine-tuning only `fc2` of block 0 gains +0.895 with a loss degradation of 0.0048, and the neighbouring block does as well (+0.892): the vetoes on fine-tuning are a property of fully fine-tuning every parameter. [K6, `exploratory.json`]
13. The pre-registration was amended once, before any arm code and before any model output on the sealed test set, because its contrast could not stop an arm that folds every large raise; hashes before and after are in `RESULTS.md`. [K7]
14. The sealed set was read 7 times for the campaign (3 seeds x 2 arms + the reference) and 9 times afterwards for exploratory variants. [K8, `e-reads.jsonl`]
15. Limits to carry with any quote: one defect, preflop heads-up 200 BB, oracle = equity against a random hand (not a solver), 2.7 million parameters, three seeds, 52-situation bench out of distribution. [`RESULTS.md`, section "Limits"]
