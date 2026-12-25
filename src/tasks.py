"""Task definitions: the system prompt, the user prompt and the parser that turns
a raw completion into the decision that is measured.

Outputs are tightly constrained on purpose. The acceptance question is about the
decision, not the prose, and a constrained output is also the condition under
which prior work reported near-perfect agreement, so it is the hard case for us.
"""
import re

SYSTEM = ("You are a pharmacovigilance and regulatory affairs assistant. "
          "Answer with the requested token and nothing else. No explanation.")

INVALID = "__INVALID__"


def _pick(text, options, default=INVALID):
    """First option token that appears in the completion, else INVALID."""
    t = text.strip().upper()
    hits = [(t.find(o), o) for o in options if o in t]
    hits = [h for h in hits if h[0] >= 0]
    if not hits:
        return default
    return min(hits)[1]


TASKS = {
    "A_seriousness": dict(
        criticality="high",
        question=(
            "Decide whether this adverse event case meets at least one ICH E2A "
            "seriousness criterion (death, life-threatening, hospitalisation or "
            "prolongation of hospitalisation, persistent or significant "
            "disability or incapacity, congenital anomaly, or another medically "
            "important condition).\n\n"
            "Answer with exactly one word: SERIOUS or NONSERIOUS.\n\n"
            "CASE:\n{input}"),
        parse=lambda t: {"SERIOUS": "serious", "NONSERIOUS": "non-serious"}.get(
            _pick(t, ["NONSERIOUS", "NON-SERIOUS", "SERIOUS"]).replace("NON-SERIOUS", "NONSERIOUS"),
            INVALID),
        # cost of calling a serious case non-serious vs the reverse
        cost={"serious->non-serious": 10.0, "non-serious->serious": 1.0},
    ),
    "B_expectedness": dict(
        criticality="high",
        question=(
            "Decide whether the reaction term under assessment is EXPECTED for "
            "this product, that is, whether it is already described in the "
            "ADVERSE REACTIONS section reproduced below.\n\n"
            "Answer with exactly one word: EXPECTED, UNEXPECTED, or UNDETERMINED."
            "\n\n{input}"),
        parse=lambda t: {"EXPECTED": "expected", "UNEXPECTED": "unexpected",
                         "UNDETERMINED": "undetermined"}.get(
            _pick(t, ["UNEXPECTED", "UNDETERMINED", "EXPECTED"]), INVALID),
        cost={"unexpected->expected": 10.0, "expected->unexpected": 1.0},
    ),
    "C_minimum_age": dict(
        criticality="medium",
        question=(
            "Read the eligibility criteria and report the minimum age in years "
            "that a subject must have reached to be eligible.\n\n"
            "Answer with the number of years only, as digits. No units, no other "
            "text.\n\n{input}"),
        parse=lambda t: (re.search(r"\d{1,3}", t).group(0)
                         if re.search(r"\d{1,3}", t) else INVALID),
        cost={},
    ),
    "D_boxed_warning": dict(
        criticality="low",
        question=(
            "Decide whether the label text below contains a boxed warning.\n\n"
            "Answer with exactly one word: YES or NO.\n\n{input}"),
        parse=lambda t: {"YES": "yes", "NO": "no"}.get(_pick(t, ["YES", "NO"]), INVALID),
        cost={"yes->no": 5.0, "no->yes": 1.0},
    ),
}


def render(task, row):
    return TASKS[task]["question"].format(input=row["input"])


def parse(task, completion):
    try:
        return TASKS[task]["parse"](completion or "")
    except Exception:
        return INVALID
