import pytest

from ccsafety.models.registry import ModelRegistry


def _adapter(tmp_path, content=b"w"):
    d = tmp_path / "adapter"
    d.mkdir(exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(content)
    return d


def test_register_calibrate_promote(tmp_path):
    reg = ModelRegistry(tmp_path / "reg")
    v = reg.register(_adapter(tmp_path), "base", {"auroc": 0.9})
    with pytest.raises(RuntimeError, match="no calibration"):
        reg.promote(v)
    reg.attach_calibration(v, {"lam": 0.4})
    reg.promote(v)
    assert reg.current().name == v == "v0001"


def test_tampered_adapter_cannot_be_calibrated(tmp_path):
    reg = ModelRegistry(tmp_path / "reg")
    v = reg.register(_adapter(tmp_path), "base")
    (tmp_path / "reg" / v / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed after registration"):
        reg.attach_calibration(v, {})
