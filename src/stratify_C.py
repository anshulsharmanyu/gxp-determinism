#!/usr/bin/env python3
"""Split task C by whether its reference answer is actually present in the text
the model was shown.

The registry's structured minimumAge field is not always restated in the
free-text eligibility criteria. Where it is not, the reference answer is not
derivable from the input, so accuracy on those records measures guessing rather
than extraction. Stability is still measurable, and the two subgroups turn out to
behave very differently, which is the point of reporting them apart.

  python3 src/stratify_C.py
"""
import json, re, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from analyze import load, flip_stats          # noqa: E402

TASK = "C_minimum_age"


def reference_is_in_text():
    """case_id -> True if the reference number appears as a standalone token.

    This is a necessary condition, not a sufficient one: a record can contain the
    number incidentally (a dose, a count of days) without stating an eligibility
    age. Treat the 'present' group as an upper bound on answerable records.
    """
    out = {}
    for line in open(ROOT / "data" / "tasks" / f"{TASK}.jsonl"):
        r = json.loads(line)
        pat = r"(?<!\d)" + re.escape(r["reference"]) + r"(?!\d)"
        out[r["id"]] = bool(re.search(pat, r["input"]))
    return out


def main():
    paths = sorted((ROOT / "results" / "raw").glob("*.jsonl"))
    rows, dups = load(paths)
    present = reference_is_in_text()

    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["task"] != TASK:
            continue
        key = (r["arm"], "answer stated in text" if present.get(r["case_id"])
               else "answer not in source")
        groups[key][r["case_id"]].append(r)

    print(f"rows read {len(rows)}, duplicates superseded {dups}")
    print(f"{'arm':16s} {'subgroup':22s} {'cases':>5} {'pairs':>6} {'flip':>8} "
          f"{'boot95 hi':>10} {'invalid':>8} {'acc/run':>8}")
    for (arm, grp), cases in sorted(groups.items()):
        s = flip_stats(cases, {})
        print(f"{arm:16s} {grp:22s} {s['cases']:5d} {s['total_pairs']:6d} "
              f"{s['flip_rate']:8.5f} {s['flip_rate_cluster_boot95'][1]:10.5f} "
              f"{s['invalid_rate']:8.4f} {s['accuracy_per_run']:8.3f}")

    out = {f"{a}|{g}": flip_stats(c, {}) for (a, g), c in groups.items()}
    (ROOT / "results" / "task_C_stratified.json").write_text(
        json.dumps(out, indent=2))
    print("\nwrote results/task_C_stratified.json")
    print("records with the answer stated:",
          sum(1 for v in present.values() if v), "of", len(present))


if __name__ == "__main__":
    main()
