"""Filesystem model registry: verifier adapters + their calibration as one unit.

A conformal threshold is only valid for the exact scorer it was calibrated on,
so adapter weights and calibration are versioned together and promoted
atomically. Layout:

    registry/
      v0001/  adapter files, report.json, calibration.json, meta.json
      v0002/
      CURRENT -> "v0002"
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path


class ModelRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[dict]:
        out = []
        for d in sorted(self.root.glob("v*")):
            meta = d / "meta.json"
            if meta.exists():
                out.append(json.loads(meta.read_text()))
        return out

    def register(self, adapter_dir: str | Path, base_model: str, metrics: dict | None = None) -> str:
        n = len(list(self.root.glob("v*"))) + 1
        version = f"v{n:04d}"
        dest = self.root / version
        shutil.copytree(adapter_dir, dest)
        meta = {
            "version": version, "base_model": base_model, "created_at": time.time(),
            "adapter_sha256": _dir_hash(dest), "metrics": metrics or {}, "calibrated": False,
        }
        (dest / "meta.json").write_text(json.dumps(meta, indent=2))
        return version

    def attach_calibration(self, version: str, calibration: dict) -> None:
        d = self.root / version
        meta = json.loads((d / "meta.json").read_text())
        if meta["adapter_sha256"] != _dir_hash(d, exclude={"meta.json", "calibration.json"}):
            raise RuntimeError(f"{version}: adapter changed after registration; recalibrate from scratch")
        (d / "calibration.json").write_text(json.dumps(calibration, indent=2))
        meta["calibrated"] = True
        (d / "meta.json").write_text(json.dumps(meta, indent=2))

    def promote(self, version: str) -> None:
        meta = json.loads((self.root / version / "meta.json").read_text())
        if not meta["calibrated"]:
            raise RuntimeError(f"refusing to promote {version}: no calibration attached")
        tmp = self.root / "CURRENT.tmp"
        tmp.write_text(version)
        tmp.replace(self.root / "CURRENT")

    def current(self) -> Path | None:
        p = self.root / "CURRENT"
        return self.root / p.read_text().strip() if p.exists() else None


def _dir_hash(d: Path, exclude: set[str] = frozenset({"meta.json", "calibration.json"})) -> str:
    h = hashlib.sha256()
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.name not in exclude:
            h.update(f.relative_to(d).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()
