from ccsafety.data.synth import make_dataset
from ccsafety.pipeline import SafetyLayer, salient_facts


def test_calibrate_verify_save_load(stub_scorer, tmp_path):
    layer = SafetyLayer(stub_scorer)
    rep = layer.calibrate_synthetic(150, alpha=0.1, method="crc")
    assert rep["calibration"]["feasible"]
    assert rep["validity"]["mean_test_risk"] <= 0.1 + 0.01
    ex = make_dataset(1, seed=99)[0]
    summary = " ".join(c.text for c in ex.claims)
    out = layer.verify(ex.note, summary)
    assert out["n_claims"] >= len(ex.claims) - 1
    assert "drift" in out and out["guarantee"]
    layer.save(tmp_path / "c.json")
    again = SafetyLayer.load(stub_scorer, tmp_path / "c.json")
    assert again.calibration.lam == layer.calibration.lam
    assert again.mondrian.group_lam == layer.mondrian.group_lam


def test_omission_detection(stub_scorer):
    ex = make_dataset(1, seed=5)[0]
    facts = salient_facts(ex.note)
    assert facts and all(f.startswith("The patient") for f in facts)
    out = SafetyLayer(stub_scorer).verify(ex.note, "The patient is stable.")
    assert len(out["omissions"]) == len(facts)


def test_uncalibrated_layer_uses_default_threshold(stub_scorer):
    out = SafetyLayer(stub_scorer).verify("MEDICATIONS:\n- aspirin 81 mg once daily", "The patient takes aspirin 81 mg once daily.")
    assert out["guarantee"] is None and out["claims"][0]["threshold"] == 0.5
