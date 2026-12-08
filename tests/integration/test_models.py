"""Real Hugging Face model tests (RUN_MODEL_TESTS=1)."""
import pytest

from ccsafety.data.synth import make_dataset

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def verifier():
    from ccsafety.models.verifier import NLIVerifier

    return NLIVerifier("cross-encoder/nli-deberta-v3-xsmall")


def test_supported_beats_corrupted(verifier):
    note = "MEDICATIONS:\n- metformin 500 mg twice daily\n\nHISTORY:\nShe denies chest pain."
    s = verifier.score(note, ["The patient takes metformin 500 mg twice daily.", "The patient reports chest pain."])
    assert s[0].score > s[1].score


def test_scores_in_unit_interval(verifier):
    ex = make_dataset(2, seed=0)
    for e in ex:
        for r in verifier.score(e.note, [c.text for c in e.claims]):
            assert 0 <= r.score <= 1
