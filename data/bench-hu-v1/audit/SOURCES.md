# Audit of the candidate sources (BC9)

Written in phase 3 of the bench, from samples only: metadata, byte ranges of a few hundred kilobytes, never a full
archive. Nothing was downloaded to the repository: the samples live outside git, the machine-readable result is
`sources-audit.json` (identifiers, revisions, counts, decisions). No key, no account, no sign-up was used.

Transfer: 6.4 MB in total (the cap is 100 MB; the cap per source is 5 MB). No network failure occurred.

Decisions are provisional until the human reads this page: a license that cannot be read is `to-clarify`, never
assumed.

| Source | Revision | License as read | Decision |
| --- | --- | --- | --- |
| ACPC 2014, heads-up no-limit logs (PHH conversion) | record 17136841, version 2 | CC-BY-4.0 (record metadata) | reserve-for-test |
| ACPC 2016, same | same record | same | reserve-for-test |
| ACPC 2017, same | same record | same | reserve-for-test |
| `jevonmao-nolimit-hu-2017` | `ca19785bb6581e4cd71b1c31d05b4b6a0e92c983` | none stated (null, no dataset card) | duplicate, license to clarify |
| `pokerbench` | `7ac61f961c81a50fc0f667820b2fb0e432dfec0d` | apache-2.0 (dataset card) | to-clarify |

## PHH conversion of the competition logs (record 17136841)

Why this record and not the first version (record 13997158): the first version is a 1.9 GB archive, marked as not the
last version of its concept; the second (record 17136841, published 2025-09-16) is one 20.3 GB archive holding the
competition years 2009 to 2017 and the other families (WSOP, HandHQ). The third version (record 24632964, 2026-11-28)
is a single 13.9 GB 7z archive: a different container, left out of v1 because a Range read of a 7z archive does not give
a member without reading its solid block. The three versions carry the same license field.

What was read, by Range requests on the archive: the end of the central directory (1 MiB), about 98 KB of directory
entries to find one match file per year, then one complete compressed member per year (78 to 88 KB).

* Announced in the record description for the heads-up no-limit series: 2014, 48 048 000 hands (24 024 000 unique);
  2016, 65 458 631 (16 965 000 unique); 2017, 91 499 594 (45 750 000 unique). The files come in two copies suffixed 0
  and 1 and every deal is duplicated: a split must follow the match index (separation unit: the deal), never the line
  or the file copy.
* Format: 3 000 hands per file, 200 BB (stacks 20 000, blinds 50 / 100), `d dh` entries for both private hands on every
  hand read.
* F1 (both private hands visible on fold-ended hands), one file per year: 2014, 2 338 of 2 338; 2016, 2 542 of 2 542;
  2017, 2 374 of 2 374; no masked hand. One file per year is a probe, not a proof for the year. The 2014 file chosen
  had no listed counterpart copy within the directory window read, so the pair check was not made.
* License: CC-BY-4.0 on the record. The terms of the original competition logs are not stated in the record.

Decision: 2016 and 2017 are `reserve-for-test` as provisioned. 2014 was provisionally `to-clarify` until F1; F1 holds
on the file read, so it is `reserve-for-test` too, with the one-file caveat above. None of the three was used for
tuning.

## `jevonmao-nolimit-hu-2017`

A derived dataset: the 2017 heads-up no-limit logs, one copy of each pair, filtered (at least 4 actions, a flop
required, stacks at least 50 BB, a history required, a short list of allowed bots), written as 190 train shards and
4 validation shards (0.75 GB) with a manifest. The head of the manifest (1 MiB) lists 3 273 files, 9 819 000 hands and
34 992 247 examples; on the first file the examples (10 748) equal the train lines (10 521) plus the validation lines
(227). The separation unit is the line (val_frac 0.02), no hand identifier is present: a separation by deal is
impossible from this source. The repository states no license and has no card.

Decision: `duplicate` of the ACPC 2017 source above (same competition files), license to clarify before any use.

## `pokerbench`

Prompts and labels for 6-handed no-limit decisions, 100 chips deep: 60 000 preflop and 500 000 postflop training
examples, 1 000 and 10 000 test examples. Read: the card, and the first 256 KB of each of two test files (100 lines
each). All 200 lines are 6-handed with 100-chip stacks; 35 of the 100 preflop lines and 17 of the 100 postflop lines
involve the blinds only. The bench model was trained on heads-up 200 BB text with no 6-max or 100 BB token: the lines
are not convertible faithfully. The provisional decision (an out-of-domain control reserved for the test) is not
confirmed.

Decision: `to-clarify`, outside v1.

## Limits

* One file per year for F1, one head of manifest, 200 lines of the third source.
* The competition families other than 2014, 2016 and 2017 were not audited in this phase.
* The license of the logs behind the PHH record is that of the record; the terms of the competition are not read.
