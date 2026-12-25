# Decision stability of generative models in GxP tasks

Code, frozen datasets and the analysis for a study of whether a generative model
can satisfy the "consistent intended performance" expectation of 21 CFR 11.10(a),
and what acceptance criteria a quality unit could sign.

Everything here is built from public regulatory data. No proprietary or
company-internal data is used.

## What is in here

```
src/build_datasets.py   builds the four task sets from the public APIs
src/tasks.py            prompts, constrained outputs, parsers, cost weights
src/harness.py          the runner: one appended log row per model call
src/analyze.py          flip rates, confidence intervals, sample size table
src/stratify_C.py       task C split by whether the answer is in the source
arms.json               model and serving configurations under test
data/tasks/*.jsonl      the frozen qualification sets
results/raw/*.jsonl     the raw call log (append only)
```

The manuscript and the qualification protocol appendix are not in this
repository. References below to a section number are to the manuscript, which is
available from the author.

## The four tasks

| Task | Decision | Reference answer | Criticality |
| --- | --- | --- | --- |
| `A_seriousness` | SERIOUS / NONSERIOUS | FAERS `serious` field | high |
| `B_expectedness` | EXPECTED / UNEXPECTED / UNDETERMINED | term present in the label's adverse reactions section | high |
| `C_minimum_age` | integer years | registry `minimumAge` field | medium |
| `D_boxed_warning` | YES / NO | presence of a `boxed_warning` section | low |

Outputs are constrained to a single token on purpose. The acceptance question is
about the decision, and a constrained output is also the condition under which
earlier work reported near-perfect agreement, so it is the hard case.

Task D is a floor task. The boxed warning text is present in the input, so any
instability there is a property of the serving stack rather than of the problem.

## Reproducing

```bash
pip install requests torch transformers accelerate

# 1. rebuild the datasets (or use the frozen copies in data/tasks)
python3 src/build_datasets.py --n 50

# 2. the open-weights arms, which need no credentials
python3 src/harness.py --arm local-bs1       --cases 25 --repeats 20
python3 src/harness.py --arm local-bs8       --cases 25 --repeats 2
python3 src/harness.py --arm local-threads1  --cases 25 --repeats 1

# 3. the commercial arms, which need your own key
export OPENAI_API_KEY=...
python3 src/harness.py --arm openai-luna  --cases 25 --repeats 20
python3 src/harness.py --arm openai-terra --cases 25 --repeats 20

# 4. results
python3 src/analyze.py --out results/summary.json
python3 src/stratify_C.py
```

The runner appends and never overwrites, and skips any
(task, case, arm, repeat) already in the log, so a run can be stopped with
Ctrl-C and resumed. `--minutes N` stops cleanly after N minutes.

Set the model identifiers in `arms.json` to the versions you actually intend to
test. A determinism study must pin the exact version it ran. Note that neither
commercial model used here publishes a dated snapshot, and neither returned a
`system_fingerprint` on any of 4,000 calls, so the recorded version is the bare
name and nothing more. That is a finding, not an oversight, and the manuscript
treats it as a supplier qualification finding rather than a footnote.

`gpt-4.1` was the first choice and was dropped: its API shutdown is announced for
14 January 2027, which would make the study unreproducible within weeks.
`reasoning_effort: "none"` is required on the current families, because
`temperature` is rejected otherwise and temperature 0 is the condition under
test.

No credential is ever written to the log or to disk. Keys are read from the
environment at run time only.

## Reading the output

Each row of `results/raw/*.jsonl` is one model call:

```json
{"ts": "...", "arm": "local-bs1", "task": "A_seriousness",
 "case_id": "A-23353582", "source_id": "23353582", "repeat": 0,
 "batch_size": 1, "prompt_sha256": "...", "raw": "NONSERIOUS",
 "decision": "non-serious", "reference": "non-serious",
 "latency_s": 0.479, "config": {...}}
```

The primary endpoint is the **flip rate**: the proportion of within-case pairs of
runs whose decisions differ. Confidence intervals are computed two ways, Wilson
over pairs and a cluster bootstrap over cases, because runs within a case are not
independent and the Wilson interval alone is too narrow.

## Data provenance

| Source | Endpoint | Pulled |
| --- | --- | --- |
| FAERS | `api.fda.gov/drug/event.json`, received 2024 | 2026-12-22 |
| Drug labels | `api.fda.gov/drug/label.json` | 2026-12-22 |
| Trial registry | `clinicaltrials.gov/api/v2/studies` | 2026-12-22 |

Known limitation: the public FAERS extract has narrative text stripped to a
single `CASE EVENT DATE` line, so the seriousness task is built from structured
fields rather than from a case narrative. Real intake works from narrative text,
so the task is a simplification of the process step it stands for.

## Where the results are

`results/raw/` holds all five arms: the three local ones (2,363 rows) and the two
commercial ones (4,000 rows), 6,363 rows in total. The commercial arms were run
on the author's own machine with his own API key and are shipped as logged rather
than regenerated, since rerunning them costs money and cannot reproduce the same
served model version. `src/analyze.py` de-duplicates to 6,324 unique calls, a
retried call superseding the failed attempt it replaced.

The shipped `local-bs8.jsonl` holds more than two executions for task A: the arm
was run again during harness debugging, so task A has three per record (one
record has two) and B, C and D have two. The log is what was actually run. The
command above reproduces the intended plan, not the shipped file.

Reading the numbers: where flips were observed, the interval to quote is the
cluster bootstrap over records. Where none were observed, quote
`unstable_record_fraction_upper95` instead and say what it is — an upper bound on
the share of unstable records, not a flip rate. A zero in the flip rate column is
an observation, not a demonstration of determinism: with 25 records at 20
executions and no flips, what is bounded is the share of unstable records, at
11.3%, and not the flip rate itself.

## What the repository ships

Tasks C and D ship as frozen files, built from ClinicalTrials.gov and FDA label
text. Tasks A and B do not: `src/build_datasets.py` regenerates them from
openFDA, and `data/CHECKSUMS.txt` verifies a rebuild. See `data/README.md`,
including why a rebuild may not match the checksums.

## Licence

Code under the MIT licence. The underlying records are US federal public data.
Check the terms attaching to any terminology in a derived dataset before
redistributing it.
