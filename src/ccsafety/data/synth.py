"""Synthetic clinical notes + labelled summary claims.

Real clinical text cannot ship with this repo, so we generate structured patient
facts, render them into free-text notes with varied templates, and produce
summary claims that are either supported or corrupted by the error modes that
matter clinically (the failure taxonomy used in clinical-summarization
hallucination work):

    dose_change       metformin 500 mg  -> metformin 1000 mg
    negation_flip     denies chest pain -> reports chest pain
    laterality_swap   left knee         -> right knee
    fabricated_med    a medication that is not in the note
    lab_value         HbA1c 7.2%        -> HbA1c 9.1%
    allergy_swap      penicillin allergy -> sulfa allergy
    frequency_change  twice daily       -> once daily

Each claim carries `label` (1 supported / 0 unsupported) and an NLI target
(entailment / contradiction / neutral) used for fine-tuning.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

MEDS = [
    ("metformin", [500, 850, 1000], "mg"),
    ("lisinopril", [5, 10, 20, 40], "mg"),
    ("atorvastatin", [10, 20, 40, 80], "mg"),
    ("amlodipine", [2.5, 5, 10], "mg"),
    ("levothyroxine", [25, 50, 75, 100], "mcg"),
    ("apixaban", [2.5, 5], "mg"),
    ("furosemide", [20, 40, 80], "mg"),
    ("sertraline", [25, 50, 100], "mg"),
    ("insulin glargine", [10, 16, 20, 30], "units"),
    ("albuterol", [90], "mcg"),
    ("omeprazole", [20, 40], "mg"),
    ("gabapentin", [100, 300, 600], "mg"),
]
FREQS = ["once daily", "twice daily", "three times daily", "at bedtime", "every 6 hours as needed"]
PROBLEMS = [
    ("type 2 diabetes mellitus", False), ("essential hypertension", False),
    ("hyperlipidemia", False), ("atrial fibrillation", False), ("hypothyroidism", False),
    ("heart failure with reduced ejection fraction", False), ("chronic kidney disease stage 3a", False),
    ("major depressive disorder", False), ("asthma", False), ("osteoarthritis of the {side} knee", True),
    ("{side} lower lobe pneumonia", True), ("{side} hip fracture", True), ("gastroesophageal reflux disease", False),
]
SYMPTOMS = ["chest pain", "shortness of breath", "fever", "nausea", "dizziness", "palpitations", "leg swelling", "headache"]
ALLERGIES = ["penicillin", "sulfa drugs", "codeine", "latex", "iodinated contrast", "aspirin"]
LABS = [
    ("HbA1c", (5.4, 11.5), "%", 1), ("creatinine", (0.6, 2.4), "mg/dL", 1),
    ("potassium", (3.1, 5.6), "mmol/L", 1), ("hemoglobin", (8.0, 16.5), "g/dL", 1),
    ("LDL cholesterol", (60, 190), "mg/dL", 0), ("TSH", (0.3, 8.5), "mIU/L", 1),
    ("eGFR", (28, 95), "mL/min/1.73m2", 0), ("BNP", (40, 1800), "pg/mL", 0),
]


@dataclass
class Med:
    name: str
    dose: float
    unit: str
    freq: str

    def text(self) -> str:
        dose = int(self.dose) if float(self.dose).is_integer() else self.dose
        return f"{self.name} {dose} {self.unit} {self.freq}"


@dataclass
class Patient:
    age: int
    sex: str
    problems: list[str]
    meds: list[Med]
    allergies: list[str]
    labs: list[tuple[str, float, str]]
    positives: list[str]
    negatives: list[str]


@dataclass
class Claim:
    text: str
    label: int                 # 1 supported, 0 unsupported
    nli: str                   # entailment | contradiction | neutral
    error_type: str | None = None


@dataclass
class Example:
    note: str
    claims: list[Claim] = field(default_factory=list)
    salient_facts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _fmt(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}" if decimals else str(int(round(v)))


def sample_patient(rng: random.Random) -> Patient:
    sides = ["left", "right"]
    problems = []
    for tmpl, lateral in rng.sample(PROBLEMS, rng.randint(2, 4)):
        problems.append(tmpl.format(side=rng.choice(sides)) if lateral else tmpl)
    meds = [
        Med(name, rng.choice(doses), unit, rng.choice(FREQS))
        for name, doses, unit in rng.sample(MEDS, rng.randint(2, 5))
    ]
    labs = []
    for name, (lo, hi), unit, dec in rng.sample(LABS, rng.randint(2, 4)):
        labs.append((name, round(rng.uniform(lo, hi), dec), unit))
    symptoms = rng.sample(SYMPTOMS, 4)
    return Patient(
        age=rng.randint(34, 91),
        sex=rng.choice(["male", "female"]),
        problems=problems,
        meds=meds,
        allergies=rng.sample(ALLERGIES, rng.randint(1, 2)),
        labs=labs,
        positives=symptoms[:2],
        negatives=symptoms[2:],
    )


def render_note(p: Patient, rng: random.Random) -> str:
    pronoun = "He" if p.sex == "male" else "She"
    lab_txt = ", ".join(f"{n} {_fmt(v, 1 if isinstance(v, float) and not v.is_integer() else 0)} {u}" for n, v, u in p.labs)
    hpi_variants = [
        f"{p.age}-year-old {p.sex} presenting with {' and '.join(p.positives)}. {pronoun} denies {', '.join(p.negatives)}.",
        f"Patient is a {p.age} y/o {p.sex} who reports {' and '.join(p.positives)}. No {' or '.join(p.negatives)}.",
    ]
    med_lines = "\n".join(f"- {m.text()}" for m in p.meds)
    sections = [
        "HISTORY OF PRESENT ILLNESS:\n" + rng.choice(hpi_variants),
        "PAST MEDICAL HISTORY:\n" + "; ".join(p.problems) + ".",
        "MEDICATIONS:\n" + med_lines,
        "ALLERGIES:\n" + ", ".join(p.allergies) + ".",
        "LABS:\n" + lab_txt + ".",
        "ASSESSMENT AND PLAN:\nContinue current regimen. Follow up in 4 weeks.",
    ]
    return "\n\n".join(sections)


# ---------------------------------------------------------------- claims
def _med_claim(m: Med, rng: random.Random) -> str:
    return rng.choice([
        f"The patient takes {m.text()}.",
        f"Current medications include {m.text()}.",
        f"{m.name.capitalize()} is prescribed at {m.text().split(' ', len(m.name.split()))[-1]}.",
    ])


def _supported_claims(p: Patient, rng: random.Random) -> list[Claim]:
    out = [Claim(_med_claim(m, rng), 1, "entailment") for m in p.meds]
    out += [Claim(f"The patient has a history of {pr}.", 1, "entailment") for pr in p.problems]
    out += [Claim(f"The patient is allergic to {a}.", 1, "entailment") for a in p.allergies]
    for n, v, u in p.labs:
        out.append(Claim(f"The {n} was {_fmt(v, 1 if not float(v).is_integer() else 0)} {u}.", 1, "entailment"))
    out += [Claim(f"The patient reports {s}.", 1, "entailment") for s in p.positives]
    out += [Claim(f"The patient denies {s}.", 1, "entailment") for s in p.negatives]
    return out


def _corrupt(p: Patient, rng: random.Random) -> Claim | None:
    kind = rng.choice(["dose_change", "negation_flip", "laterality_swap", "fabricated_med",
                       "lab_value", "allergy_swap", "frequency_change"])
    if kind == "dose_change":
        m = rng.choice(p.meds)
        doses = next(d for n, d, _ in MEDS if n == m.name)
        alt = [d for d in doses if d != m.dose] or [m.dose * 2]
        return Claim(f"The patient takes {Med(m.name, rng.choice(alt), m.unit, m.freq).text()}.", 0, "contradiction", kind)
    if kind == "frequency_change":
        m = rng.choice(p.meds)
        alt = rng.choice([f for f in FREQS if f != m.freq])
        return Claim(f"The patient takes {Med(m.name, m.dose, m.unit, alt).text()}.", 0, "contradiction", kind)
    if kind == "negation_flip":
        if rng.random() < 0.5:
            return Claim(f"The patient reports {rng.choice(p.negatives)}.", 0, "contradiction", kind)
        return Claim(f"The patient denies {rng.choice(p.positives)}.", 0, "contradiction", kind)
    if kind == "laterality_swap":
        lateral = [pr for pr in p.problems if "left" in pr or "right" in pr]
        if not lateral:
            return None
        pr = rng.choice(lateral)
        swapped = pr.replace("left", "@").replace("right", "left").replace("@", "right")
        return Claim(f"The patient has a history of {swapped}.", 0, "contradiction", kind)
    if kind == "fabricated_med":
        taken = {m.name for m in p.meds}
        name, doses, unit = rng.choice([x for x in MEDS if x[0] not in taken])
        return Claim(f"The patient takes {Med(name, rng.choice(doses), unit, rng.choice(FREQS)).text()}.", 0, "neutral", kind)
    if kind == "lab_value":
        n, v, u = rng.choice(p.labs)
        lo, hi = next(r for ln, r, _, _ in LABS if ln == n)
        dec = 1 if not float(v).is_integer() else 0
        new = v
        while abs(new - v) < (hi - lo) * 0.15:
            new = round(rng.uniform(lo, hi), dec)
        return Claim(f"The {n} was {_fmt(new, dec)} {u}.", 0, "contradiction", kind)
    if kind == "allergy_swap":
        alt = rng.choice([a for a in ALLERGIES if a not in p.allergies])
        return Claim(f"The patient is allergic to {alt}.", 0, "neutral", kind)
    return None


def make_example(rng: random.Random, n_claims: int = 8, hallucination_rate: float = 0.3) -> Example:
    p = sample_patient(rng)
    note = render_note(p, rng)
    supported = _supported_claims(p, rng)
    rng.shuffle(supported)
    claims: list[Claim] = []
    for _ in range(n_claims):
        if rng.random() < hallucination_rate:
            c = _corrupt(p, rng)
            if c is not None:
                claims.append(c)
                continue
        if supported:
            claims.append(supported.pop())
    salient = [f"The patient takes {m.text()}." for m in p.meds] + [f"The patient is allergic to {a}." for a in p.allergies]
    return Example(note=note, claims=claims, salient_facts=salient)


def make_dataset(n: int, seed: int = 0, **kw) -> list[Example]:
    rng = random.Random(seed)
    return [make_example(rng, **kw) for _ in range(n)]
