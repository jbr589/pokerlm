"""Pure modules of the solver-distillation experiment (pre-registration: `data/distill/`).

Everything here is a pure function of its arguments: no network, no clock, no global state. The only
disk reads are explicit (`ranges.load_reference`, which reads the reference checkpoint it is given,
and `guard`, which runs `git` on the repository it is given).

* `splits`      board classes, the T / V / Tr split, training tiers, halves of the validation hands,
                river anti-leak
* `abstraction` the betting abstraction and the exact tree of the three frozen lines
* `prompts`     the prompt of a node, byte for byte the one the league feeds the model
* `ranges`      ranges derived from the reference model
* `projection`  projection of a solved node onto the token vocabulary
* `items`       the draw of the items of a tree, their category and their fields
* `metrics`     KL, TV, coarse KL, the marginal base
* `power`       minimum detectable effect and the cluster bootstrap
* `guard`       the seal of the test set T
* `tiers`       the choice of the training tier from the solver bench

Not pure (they run a process or read and write files, only where they are told to):

* `solver_io`   configuration of the console solver and streaming reader of its JSON dump
* `generate`    resumable generation of the targets, one atomic file per tree
* `bench`       the measures of the solver on 20 trees beyond the last tier
* `report`      fingerprints, statistics of the Contract, non-committing feasibility
* `__main__`    `python -m pokerlm.distill {generate,bench,tiers,manifest,stats,feasibility}`
"""
