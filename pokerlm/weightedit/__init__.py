"""Direct weight editing of pokerlm versus targeted fine-tuning (pre-registration).

This package holds the **generators** of the experiment (corpus extraction, the
legal-action adapter, the oracle, the data splits, the power calculation) and the
**measuring harness** (meter, metrics, guards, duel, decision rule, report,
calibration) and the **two arms** (direct edit of one weight matrix, targeted fine-tuning) with
their grids, their selection on `V` and the campaign script. The pre-registration
(`data/weight-edit/preregistration.toml`) and the calibration
(`data/weight-edit/calibration.toml`) were committed before any arm code existed.

Modules (each one runnable as `python -m pokerlm.weightedit.<module>`):

* `corpus`  - preflop decision points extracted from real hands of `test.jsonl`
* `legal`   - `legal_from_prefix`: legal tokens at a decision point, cross-checked
              against `pokerlm.table.engine.Engine.legal_actions`
* `oracle`  - equity-against-random labels (`fold` / `continue`) with margins
* `splits`  - deterministic, hand-partitioned data sets S, T, V, E, C, O
* `power`   - variance, intra-cluster correlation and minimum detectable effect

Harness modules:

* `meter`     - FLOP budget counter (`Meter`, `BudgetExceeded`)
* `metrics`   - target score, contrast, hierarchical cluster bootstrap
* `scores`    - item scores, the sealed test set reader `read_E`, CSV helpers
* `measure`   - the guards G0-G8 of one checkpoint (`measure_all`)
* `duel`      - duplicate duel of two agents or checkpoints
* `decide`    - the pre-registered decision rule (pure)
* `report`    - text of the decision (pure, no torch)
* `calibrate` - margins, budget cross-check and recomputed MDE from the reference
* `bounds`  - amendment: the table of 169 lower bounds of the equity against a strong range
* `raise_sets` - amendment: facing-a-raise `continue` sets T2, V2, C2, the three draws,
              the sampled validation hands (G1, G2) and the G8 positions

Arm modules (the sealed test set `E` is never opened by any of them but the campaign, through `scores.read_E`):

* `locate`   - activation patching: the layer `l*` whose MLP output restores the target score most
* `memit`    - the closed-form low-rank edit of `blocks[l*].mlp.fc2.weight` (no other tensor changes)
* `finetune` - AdamW on the class loss, dropout on, optional corpus replay, seeded and deterministic
* `arms`     - the draw of `N` items, the grids of six configurations on `V`, `select`, `freeze`
* `campaign` - three seeds x two arms + the reference, measured on `E`, resumable
"""
