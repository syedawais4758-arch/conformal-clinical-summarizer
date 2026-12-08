from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..config import get_settings
from ..models.registry import ModelRegistry
from ..pipeline import SafetyLayer
from .schemas import CalibrateRequest, SummarizeRequest, SummarizeResponse, VerifyRequest, VerifyResponse

_state: dict = {}
_lock = threading.Lock()


def _resolve_adapter_and_calibration() -> tuple[str | None, str]:
    s = get_settings()
    current = ModelRegistry(s.registry_dir).current()
    if current is not None:  # registry wins: adapter + calibration were promoted together
        return str(current), str(current / "calibration.json")
    return s.adapter_dir, s.calibration_path


def get_layer() -> SafetyLayer:
    with _lock:
        if "layer" not in _state:
            from ..models.verifier import NLIVerifier

            adapter, calib = _resolve_adapter_and_calibration()
            _state["layer"] = SafetyLayer.load(NLIVerifier(get_settings().base_model, adapter), calib)
            _state["calibration_path"] = calib
        return _state["layer"]


def set_layer(layer: SafetyLayer) -> None:
    """Dependency-injection hook for tests and alternative scorers."""
    _state["layer"] = layer


def get_summarizer():
    if "summarizer" not in _state:
        from ..generation.summarizer import build_summarizer

        _state["summarizer"] = build_summarizer(get_settings().summarizer)
    return _state["summarizer"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if get_settings().eager_load and "layer" not in _state:
        get_layer()
    yield


app = FastAPI(
    title="Conformal Clinical Summary Safety Layer",
    description="Claim-level verification of clinical summaries with distribution-free hallucination-rate guarantees.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    layer = _state.get("layer")
    return {
        "status": "ok",
        "model_loaded": layer is not None,
        "calibrated": bool(layer and layer.calibration and layer.calibration.feasible),
        "guarantee": layer.guarantee_text() if layer else None,
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/verify", response_model=VerifyResponse)
def verify(req: VerifyRequest):
    return get_layer().verify(req.source, req.summary, req.check_omissions)


@app.post("/v1/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest):
    raw = get_summarizer().summarize(req.source, max_new_tokens=req.max_new_tokens)
    return {**get_layer().verify(req.source, raw), "raw_summary": raw}


@app.post("/v1/calibrate")
def calibrate(req: CalibrateRequest):
    layer = get_layer()
    report = layer.calibrate_synthetic(req.n_summaries, req.alpha, req.method, req.delta,
                                       group_conditional=req.group_conditional)
    if not report["calibration"]["feasible"]:
        raise HTTPException(422, {"error": f"alpha={req.alpha} not attainable", "report": report})
    layer.save(_state.get("calibration_path", get_settings().calibration_path))
    return report


@app.get("/v1/calibration")
def calibration():
    layer = get_layer()
    return {
        "calibration": layer.calibration.to_dict() if layer.calibration else None,
        "mondrian": layer.mondrian.to_dict() if layer.mondrian else None,
    }


@app.get("/v1/drift")
def drift():
    layer = get_layer()
    if not layer.monitor:
        raise HTTPException(404, "no calibration reference; calibrate first")
    return asdict(layer.monitor.state())


@app.post("/v1/drift/reset")
def drift_reset():
    layer = get_layer()
    if layer.monitor:
        layer.monitor.reset()
    return {"reset": True}


@app.get("/v1/registry")
def registry():
    reg = ModelRegistry(get_settings().registry_dir)
    cur = reg.current()
    return {"current": cur.name if cur else None, "versions": reg.versions()}
