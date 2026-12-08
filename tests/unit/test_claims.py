from ccsafety.claims.categorize import categorize
from ccsafety.claims.decompose import decompose


def test_splits_coordinated_medications():
    out = decompose("The patient takes metformin 500 mg twice daily and lisinopril 10 mg once daily. She denies chest pain.")
    assert out == [
        "The patient takes metformin 500 mg twice daily.",
        "The patient takes lisinopril 10 mg once daily.",
        "She denies chest pain.",
    ]


def test_splits_short_finding_lists():
    assert decompose("Patient denies fever, nausea and headache.") == [
        "Patient denies fever.", "Patient denies nausea.", "Patient denies headache."]


def test_splits_distinct_diagnoses():
    s = "The patient has a history of heart failure with reduced ejection fraction and chronic kidney disease stage 3a."
    assert len(decompose(s)) == 2


def test_keeps_long_clauses_whole():
    s = "The patient reports that the pain started after lifting a heavy box and worsens at night."
    assert decompose(s) == [s]


def test_categories():
    assert categorize("The patient takes apixaban 5 mg twice daily.") == "medication"
    assert categorize("The HbA1c was 7.2 %.") == "lab"
    assert categorize("The patient is allergic to penicillin.") == "allergy"
    assert categorize("The patient denies fever.") == "finding"
    assert categorize("The patient has a history of asthma.") == "history"
