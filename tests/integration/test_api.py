import os

os.environ["CCS_EAGER_LOAD"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from ccsafety.api import main  # noqa: E402
from ccsafety.data.synth import make_dataset  # noqa: E402
from ccsafety.pipeline import SafetyLayer  # noqa: E402


def _client(stub_scorer, tmp_path, monkeypatch):
    monkeypatch.setenv("CCS_REGISTRY_DIR", str(tmp_path / "reg"))
    main.get_settings.cache_clear()
    main._state.clear()
    main._state["calibration_path"] = str(tmp_path / "calib.json")
    main.set_layer(SafetyLayer(stub_scorer))
    return TestClient(main.app)


def test_health_verify_calibrate_drift(stub_scorer, tmp_path, monkeypatch):
    c = _client(stub_scorer, tmp_path, monkeypatch)
    assert c.get("/health").json()["calibrated"] is False
    r = c.post("/v1/calibrate", json={"alpha": 0.1, "n_summaries": 120})
    assert r.status_code == 200 and (tmp_path / "calib.json").exists()
    ex = make_dataset(1, seed=4)[0]
    v = c.post("/v1/verify", json={"source": ex.note, "summary": " ".join(x.text for x in ex.claims)}).json()
    assert v["n_claims"] > 0 and {"claim", "category", "kept", "threshold"} <= set(v["claims"][0])
    assert c.get("/v1/drift").json()["n_seen"] == v["n_claims"]
    assert "ccs_claims_scored_total" in c.get("/metrics").text
    assert c.get("/v1/registry").json()["current"] is None


def test_infeasible_alpha_returns_422(stub_scorer, tmp_path, monkeypatch):
    c = _client(stub_scorer, tmp_path, monkeypatch)
    assert c.post("/v1/calibrate", json={"alpha": 0.001, "n_summaries": 50}).status_code == 422


def test_validation(stub_scorer, tmp_path, monkeypatch):
    c = _client(stub_scorer, tmp_path, monkeypatch)
    assert c.post("/v1/verify", json={"source": "", "summary": "x"}).status_code == 422
