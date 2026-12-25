# Datasets

Four frozen qualification sets, pulled 2026-12-22. `CHECKSUMS.txt` holds the
SHA-256 of all four as used in the study.

## What is in this repository

| Set | Source | Shipped here |
| --- | --- | --- |
| `C_minimum_age.jsonl` | ClinicalTrials.gov API v2 | yes |
| `D_boxed_warning.jsonl` | openFDA `drug/label` | yes |
| `A_seriousness.jsonl` | openFDA `drug/event` (FAERS) | no, rebuild it |
| `B_expectedness.jsonl` | openFDA `drug/label` + a FAERS reaction term | no, rebuild it |

`data/raw/faers_probe.json`, the raw FAERS pull, is not included either. Nothing
in `results/` is affected: the call log records a prompt hash, never prompt text.

## Rebuilding A and B

    python3 src/build_datasets.py --n 25 --out data/tasks

This calls openFDA directly and needs no key for the volumes used here. The
builder is seeded (`SEED = 20261222`) and the FAERS window is fixed in the
source (`[20240101 TO 20241231]`), so the selection procedure is reproducible.
The *selection* may not be, because openFDA's FAERS corpus is updated quarterly
and the pool a query returns in 2027 is not the pool it returned in December
2026. Check the rebuilt files against `CHECKSUMS.txt`: a match means you have
the exact sets used in the study, and a mismatch means the corpus has moved and
your flip rates are measured on a different, equally valid sample.

The exact files are available from the author on request.
