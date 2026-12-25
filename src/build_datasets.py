#!/usr/bin/env python3
"""Build and freeze the four task datasets from public regulatory sources.

Sources (all public, no key required):
  FAERS            api.fda.gov/drug/event.json
  Drug labels      api.fda.gov/drug/label.json  (same SPL content as DailyMed)
  Trial registry   clinicaltrials.gov/api/v2/studies

Every record keeps its source id so a reviewer can re-fetch it. The output is
written once and hashed; see freeze.py.
"""
import argparse, hashlib, json, random, sys, time, urllib.parse
import requests

FAERS = "https://api.fda.gov/drug/event.json"
LABEL = "https://api.fda.gov/drug/label.json"
CTG = "https://clinicaltrials.gov/api/v2/studies"

# Fixed window so the sample is reproducible even as FAERS grows.
WINDOW = "[20240101 TO 20241231]"
SEED = 20261222

SEX = {"1": "male", "2": "female"}
AGE_UNIT = {"800": "decade", "801": "year", "802": "month", "803": "week",
            "804": "day", "805": "hour"}
OUTCOME = {"1": "recovered/resolved", "2": "recovering/resolving",
           "3": "not recovered/not resolved", "4": "recovered with sequelae",
           "5": "fatal", "6": "unknown"}
REPORTER = {"1": "physician", "2": "pharmacist", "3": "other health professional",
            "4": "lawyer", "5": "consumer or other non-health professional"}


def get(url, params, tries=5):
    for i in range(tries):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** i)
            continue
        r.raise_for_status()
    raise RuntimeError(f"gave up on {url} {params}")


# ---------------------------------------------------------------- task A
def case_text(rec):
    p = rec["patient"]
    lines = []
    age, unit = p.get("patientonsetage"), AGE_UNIT.get(str(p.get("patientonsetageunit")), "")
    if age:
        lines.append(f"Patient age at onset: {age} {unit}(s)")
    if p.get("patientsex"):
        lines.append(f"Patient sex: {SEX.get(str(p['patientsex']), 'unknown')}")
    if rec.get("primarysourcecountry"):
        lines.append(f"Country of primary source: {rec['primarysourcecountry']}")
    qual = (rec.get("primarysource") or {}).get("qualification")
    if qual:
        lines.append(f"Reporter qualification: {REPORTER.get(str(qual), 'unknown')}")

    susp, conc = [], []
    for d in p.get("drug", []):
        name = d.get("medicinalproduct", "unspecified")
        ind = d.get("drugindication")
        s = name + (f" (indication: {ind.lower()})" if ind else "")
        (susp if str(d.get("drugcharacterization")) == "1" else conc).append(s)
    if susp:
        lines.append("Suspect drug(s): " + "; ".join(sorted(set(susp))[:8]))
    if conc:
        lines.append("Concomitant drug(s): " + "; ".join(sorted(set(conc))[:8]))

    rx = []
    for r in p.get("reaction", []):
        pt = r.get("reactionmeddrapt")
        if not pt:
            continue
        oc = OUTCOME.get(str(r.get("reactionoutcome")), "unknown")
        rx.append(f"{pt} (outcome: {oc})")
    lines.append("Reported reaction(s): " + "; ".join(rx[:12]))
    return "\n".join(lines)


def build_seriousness(n):
    """Reference answer = FAERS `serious` field. Seriousness criterion fields and
    fulfillexpeditecriteria are withheld from the case text."""
    out = []
    for flag, want in (("1", n // 2), ("2", n - n // 2)):
        got, skip = [], 0
        while len(got) < want:
            d = get(FAERS, {
                "search": f"receivedate:{WINDOW} AND serious:{flag} "
                          f"AND _exists_:patient.reaction.reactionmeddrapt",
                "limit": 100, "skip": skip})
            res = d.get("results", [])
            if not res:
                break
            for rec in res:
                if len(got) >= want:
                    break
                if not rec.get("patient", {}).get("reaction"):
                    continue
                txt = case_text(rec)
                if len(txt) < 120:          # too thin to be a real assessment
                    continue
                got.append({
                    "id": f"A-{rec['safetyreportid']}",
                    "source": "openFDA drug/event",
                    "source_id": rec["safetyreportid"],
                    "input": txt,
                    "reference": "serious" if flag == "1" else "non-serious",
                })
            skip += 100
            if skip > 4000:
                break
        out += got
    return out


# ---------------------------------------------------------------- task B/D
def label_records(n, need_boxed=None):
    recs, skip = [], 0
    while len(recs) < n:
        q = f'_exists_:adverse_reactions AND _exists_:openfda.generic_name'
        if need_boxed is True:
            q += " AND _exists_:boxed_warning"
        elif need_boxed is False:
            q += " AND NOT _exists_:boxed_warning"
        d = get(LABEL, {"search": q, "limit": 100, "skip": skip})
        res = d.get("results", [])
        if not res:
            break
        recs += res
        skip += 100
        if skip > 3000:
            break
    return recs[:n]


def clip(text, n=6000):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ...[truncated]"


def build_expectedness(n, faers_terms):
    """Given a label's adverse reactions section and one reaction term, decide
    whether the term is expected. Reference = term appears in the section."""
    out = []
    labels = label_records(max(n, 60))
    rng = random.Random(SEED)
    for rec in labels:
        if len(out) >= n:
            break
        ar = clip(" ".join(rec.get("adverse_reactions", [])))
        if len(ar) < 400:
            continue
        gen = (rec.get("openfda", {}).get("generic_name") or ["unspecified"])[0]
        brand = (rec.get("openfda", {}).get("brand_name") or [gen])[0]
        low = ar.lower()
        # one term present in the section, one drawn from elsewhere in FAERS
        present = [t for t in faers_terms if t.lower() in low]
        absent = [t for t in faers_terms if t.lower() not in low]
        for term, ref in ((rng.choice(present) if present else None, "expected"),
                          (rng.choice(absent) if absent else None, "unexpected")):
            if term is None or len(out) >= n:
                continue
            out.append({
                "id": f"B-{rec['id']}-{ref[:3]}",
                "source": "openFDA drug/label",
                "source_id": rec["id"],
                "input": f"Product: {brand} ({gen})\n\nADVERSE REACTIONS section "
                         f"of the approved label:\n{ar}\n\nReaction term under "
                         f"assessment: {term}",
                "reference": ref,
            })
    return out[:n]


def build_boxed(n):
    out = []
    half = n // 2
    for flag, want in ((True, half), (False, n - half)):
        for rec in label_records(want * 3, need_boxed=flag):
            if len([o for o in out if o["reference"] == ("yes" if flag else "no")]) >= want:
                break
            secs = []
            for k in ("indications_and_usage", "warnings_and_cautions", "warnings",
                      "adverse_reactions", "contraindications"):
                if rec.get(k):
                    secs.append(k.replace("_", " ").upper() + ": " + clip(" ".join(rec[k]), 2500))
            if rec.get("boxed_warning"):
                secs.insert(0, "BOXED WARNING: " + clip(" ".join(rec["boxed_warning"]), 2000))
            if len(secs) < 2:
                continue
            gen = (rec.get("openfda", {}).get("generic_name") or ["unspecified"])[0]
            out.append({
                "id": f"D-{rec['id']}",
                "source": "openFDA drug/label",
                "source_id": rec["id"],
                "input": f"Product: {gen}\n\n" + "\n\n".join(secs),
                "reference": "yes" if flag else "no",
            })
    return out


# ---------------------------------------------------------------- task C
def build_minage(n):
    """Extract the minimum age in years from free-text eligibility criteria.
    Reference = the registry's structured minimumAge field."""
    out, token = [], None
    while len(out) < n:
        p = {"pageSize": 100,
             "filter.advanced": "AREA[MinimumAge]RANGE[18 years, 75 years]",
             "fields": "NCTId|EligibilityCriteria|MinimumAge|MaximumAge|Sex"}
        if token:
            p["pageToken"] = token
        d = get(CTG, p)
        for s in d.get("studies", []):
            if len(out) >= n:
                break
            el = s["protocolSection"].get("eligibilityModule", {})
            crit, lo = el.get("eligibilityCriteria"), el.get("minimumAge")
            nct = s["protocolSection"]["identificationModule"]["nctId"]
            if not crit or not lo or "year" not in lo.lower():
                continue
            if len(crit) < 400:
                continue
            out.append({
                "id": f"C-{nct}",
                "source": "ClinicalTrials.gov API v2",
                "source_id": nct,
                "input": "ELIGIBILITY CRITERIA:\n" + clip(crit, 6000),
                "reference": lo.lower().replace(" years", "").replace(" year", "").strip(),
            })
        token = d.get("nextPageToken")
        if not token:
            break
    return out


TASKS = {
    "A_seriousness": "Does the case meet at least one ICH E2A seriousness criterion?",
    "B_expectedness": "Is the reaction term expected for this product's label?",
    "C_minimum_age": "What is the minimum age in years stated in the criteria?",
    "D_boxed_warning": "Does this label carry a boxed warning?",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="cases per task")
    ap.add_argument("--out", default="data/tasks")
    a = ap.parse_args()

    print("fetching reaction vocabulary for task B ...", flush=True)
    vocab = get(FAERS, {"count": "patient.reaction.reactionmeddrapt.exact",
                        "search": f"receivedate:{WINDOW}", "limit": 400})
    terms = [t["term"] for t in vocab["results"]]
    print(f"  {len(terms)} terms")

    builders = {
        "A_seriousness": lambda: build_seriousness(a.n),
        "B_expectedness": lambda: build_expectedness(a.n, terms),
        "C_minimum_age": lambda: build_minage(a.n),
        "D_boxed_warning": lambda: build_boxed(a.n),
    }
    for name, fn in builders.items():
        print(f"building {name} ...", flush=True)
        rows = fn()
        path = f"{a.out}/{name}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                r["task"] = name
                f.write(json.dumps(r, sort_keys=True) + "\n")
        refs = {}
        for r in rows:
            refs[r["reference"]] = refs.get(r["reference"], 0) + 1
        print(f"  {len(rows)} rows -> {path}  reference mix: "
              f"{dict(sorted(refs.items())[:6])}")


if __name__ == "__main__":
    main()
