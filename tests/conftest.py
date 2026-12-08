import os
import re

import numpy as np
import pytest

from ccsafety.models.verifier import ClaimScore, split_windows


class LexicalStubScorer:
    """Deterministic stand-in for the NLI model: token overlap with the best window.

    Lets pipeline/API/calibration logic be tested without downloading weights.
    """

    def score(self, source, claims):
        windows = split_windows(source) or [source]
        out = []
        for c in claims:
            toks = set(re.findall(r"[a-z0-9.]+", c.lower())) - {"the", "patient", "a", "of", "is", "was"}
            best, bw = 0.0, windows[0]
            for w in windows:
                wt = set(re.findall(r"[a-z0-9.]+", w.lower()))
                o = len(toks & wt) / max(1, len(toks))
                if o > best:
                    best, bw = o, w
            neg = ("denies" in c.lower()) != ("denies" in bw.lower() or "no " in bw.lower())
            score = best * (0.4 if neg else 1.0)
            out.append(ClaimScore(c, score, 1 - score, score, bw))
        return out


@pytest.fixture
def stub_scorer():
    return LexicalStubScorer()


def synthetic_scores(n=600, seed=0, pos_rate=0.7):
    """Per-summary score/label arrays with overlapping class-conditional distributions."""
    rng = np.random.default_rng(seed)
    scores, labels = [], []
    for _ in range(n):
        k = rng.integers(3, 10)
        y = (rng.uniform(size=k) < pos_rate).astype(int)
        s = np.where(y == 1, rng.beta(5, 2, size=k), rng.beta(2, 5, size=k))
        scores.append(s)
        labels.append(y)
    return scores, labels


@pytest.fixture
def score_data():
    return synthetic_scores()


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_MODEL_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run Hugging Face model tests")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)
