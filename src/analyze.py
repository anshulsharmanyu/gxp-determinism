#!/usr/bin/env python3
"""Analyse the raw call log.

Primary endpoint is the pairwise decision-disagreement probability within a case,
which we call the flip rate. It is the probability that two independent runs of
the same validated system on the same record reach different decisions, which is
the quantity 21 CFR 11.10(a) ("consistent intended performance") is about.

  python3 src/analyze.py --out results/summary.json
"""
import argparse, json, math, itertools, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVALID = "__INVALID__"


# ------------------------------------------------------------- statistics
def wilson(k, n, z=1.959963985):
    """Wilson score interval; the right choice near zero, where Wald fails."""
    if n == 0:
        return (0.0, 0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def rule_of_three(n, conf=0.95):
    """Upper bound on the true rate when zero events are observed in n trials."""
    return 1 - (1 - conf) ** (1 / n) if n else 1.0


def n_for_upper_bound(p0, conf=0.95):
    """Runs needed so that zero observed flips bounds the true flip rate below p0."""
    return math.ceil(math.log(1 - conf) / math.log(1 - p0))


def cluster_bootstrap(per_case, iters=4000, seed=7):
    """Resample cases, not calls: runs inside a case are not independent."""
    import random
    rng = random.Random(seed)
    if not per_case:
        return (0.0, 0.0)
    est = []
    m = len(per_case)
    for _ in range(iters):
        s = [per_case[rng.randrange(m)] for _ in range(m)]
        k = sum(x[0] for x in s)
        n = sum(x[1] for x in s)
        est.append(k / n if n else 0.0)
    est.sort()
    return (est[int(0.025 * iters)], est[int(0.975 * iters)])


# ------------------------------------------------------------------ load
def load(paths):
    """Read the append-only logs, keeping the LAST row per
    (arm, task, case, repeat). A resumed or doubly-launched run can log the same
    key twice; the duplicate is dropped here rather than silently inflating the
    pair count, and the count of dropped rows is reported."""
    rows, seen, dups = [], {}, 0
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            k = (r["arm"], r["task"], r["case_id"], r["repeat"])
            if k in seen:
                dups += 1
                rows[seen[k]] = r          # last write wins: a retried call
                continue                   # supersedes the failed attempt
            seen[k] = len(rows)
            rows.append(r)
    return rows, dups


def group(rows):
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g[(r["arm"], r["task"])][r["case_id"]].append(r)
    return g


# ---------------------------------------------------------------- metrics
def flip_stats(cases, task_cost):
    """cases: {case_id: [row, ...]}"""
    per_case, total_pairs, disc_pairs = [], 0, 0
    unstable, invalid, calls = 0, 0, 0
    weighted_num, weighted_den = 0.0, 0.0
    correct_runs, ref_runs = 0, 0
    modal_correct, modal_n = 0, 0

    for cid, rs in cases.items():
        decs = [r["decision"] for r in rs]
        calls += len(decs)
        invalid += sum(1 for d in decs if d == INVALID)
        pairs = list(itertools.combinations(decs, 2))
        d = sum(1 for a, b in pairs if a != b)
        total_pairs += len(pairs)
        disc_pairs += d
        per_case.append((d, len(pairs)))
        if d:
            unstable += 1

        # cost-weighted: each discordant pair charged by the direction it spans
        for a, b in pairs:
            if a == b:
                continue
            w = max(task_cost.get(f"{a}->{b}", 1.0), task_cost.get(f"{b}->{a}", 1.0))
            weighted_num += w
        weighted_den += len(pairs)

        ref = rs[0]["reference"]
        if ref:
            ref_runs += len(decs)
            correct_runs += sum(1 for x in decs if x == ref)
            mode = statistics.mode(decs)
            modal_n += 1
            modal_correct += int(mode == ref)

    p, lo, hi = wilson(disc_pairs, total_pairs)
    blo, bhi = cluster_bootstrap(per_case)
    stats = {
        "cases": len(cases),
        "calls": calls,
        "repeats_per_case": round(calls / max(len(cases), 1), 1),
        "invalid_rate": round(invalid / max(calls, 1), 5),
        "flip_rate": round(p, 5),
        "flip_rate_wilson95": [round(lo, 5), round(hi, 5)],
        "flip_rate_cluster_boot95": [round(blo, 5), round(bhi, 5)],
        "discordant_pairs": disc_pairs,
        "total_pairs": total_pairs,
        "unstable_case_fraction": round(unstable / max(len(cases), 1), 4),
        "cost_weighted_flip_rate": round(weighted_num / max(weighted_den, 1), 5),
        "accuracy_per_run": round(correct_runs / max(ref_runs, 1), 4),
        "accuracy_majority_vote": round(modal_correct / max(modal_n, 1), 4),
    }
    # Record-level evidence. Pairs within a record are not independent, so a
    # rule-of-three bound over PAIRS is not valid: with zero flips the
    # independent units are the records, and within a record the number of
    # executions limits how small a minority-decision rate could have been seen
    # at all. Both are reported, because a zero-flip run says much less than a
    # pair count suggests.
    reps = min((len(v) for v in cases.values()), default=0)
    stats["unstable_records"] = unstable
    stats["records"] = len(cases)
    pr, plo, phi = wilson(unstable, len(cases))
    stats["unstable_record_fraction_wilson95"] = [round(plo, 5), round(phi, 5)]
    if unstable == 0 and len(cases):
        stats["unstable_record_fraction_upper95"] = round(rule_of_three(len(cases)), 5)
        stats["per_record_minority_rate_upper95"] = (
            round(rule_of_three(reps), 5) if reps > 1 else None)
    else:
        stats["unstable_record_fraction_upper95"] = round(phi, 5)
        stats["per_record_minority_rate_upper95"] = None
    stats["executions_per_record_min"] = reps
    return stats


def config_change(ref_cases, alt_cases):
    """Modal-decision agreement between a reference arm and a changed configuration."""
    shared = sorted(set(ref_cases) & set(alt_cases))
    changed = []
    for cid in shared:
        a = statistics.mode([r["decision"] for r in ref_cases[cid]])
        b = statistics.mode([r["decision"] for r in alt_cases[cid]])
        if a != b:
            changed.append({"case_id": cid, "reference": a, "changed_to": b})
    p, lo, hi = wilson(len(changed), len(shared))
    return {"cases_compared": len(shared), "changed": len(changed),
            "change_rate": round(p, 5), "wilson95": [round(lo, 5), round(hi, 5)],
            "examples": changed[:8]}


def main():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import tasks as T

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary.json"))
    ap.add_argument("--reference-arm", default="local-bs1")
    a = ap.parse_args()

    paths = sorted(Path(a.raw).glob("*.jsonl"))
    rows, dups = load(paths)
    g = group(rows)

    summary = {"files": [p.name for p in paths], "calls": len(rows),
               "duplicate_rows_dropped": dups, "by_arm_task": {}}
    for (arm, task), cases in sorted(g.items()):
        cost = T.TASKS.get(task, {}).get("cost", {})
        summary["by_arm_task"][f"{arm}|{task}"] = dict(
            arm=arm, task=task,
            criticality=T.TASKS.get(task, {}).get("criticality"),
            **flip_stats(cases, cost))

    # configuration-change arms against the reference serving configuration
    summary["configuration_change"] = {}
    for (arm, task), cases in sorted(g.items()):
        if arm == a.reference_arm:
            continue
        ref = g.get((a.reference_arm, task))
        if ref:
            summary["configuration_change"][f"{arm}|{task}"] = config_change(ref, cases)

    # Sample size for the qualification protocol. The same arithmetic answers
    # two different questions, and the unit matters: RECORDS bound the share of
    # records that are unstable, EXECUTIONS PER RECORD bound the minority rate
    # within a record. A design needs both, and their cost multiplies.
    summary["sample_size"] = {
        f"p0={p0}": {"records_if_no_unstable_record_observed": n_for_upper_bound(p0),
                     "executions_per_record_if_no_flip_observed": n_for_upper_bound(p0)}
        for p0 in (0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.001)}

    Path(a.out).write_text(json.dumps(summary, indent=2, sort_keys=False))
    print(json.dumps(summary["by_arm_task"], indent=2)[:4000])
    print("\nsample size:", json.dumps(summary["sample_size"]))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
