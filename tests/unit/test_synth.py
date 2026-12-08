import random
from collections import Counter

from ccsafety.data.synth import make_dataset, make_example


def test_deterministic():
    a = make_dataset(5, seed=3)
    b = make_dataset(5, seed=3)
    assert [x.note for x in a] == [x.note for x in b]


def test_labels_and_error_types_consistent():
    ex = make_dataset(300, seed=0, hallucination_rate=0.4)
    claims = [c for e in ex for c in e.claims]
    assert all((c.label == 1) == (c.error_type is None) for c in claims)
    assert all(c.nli == "entailment" for c in claims if c.label == 1)
    types = Counter(c.error_type for c in claims if c.error_type)
    assert len(types) == 7 and min(types.values()) > 10


def test_supported_claims_are_grounded():
    ex = make_example(random.Random(1), n_claims=12, hallucination_rate=0.0)
    for c in ex.claims:
        if "takes" in c.text:
            assert c.text.split("takes ")[1].rstrip(".") in ex.note
