"""ccs - command line for the full model lifecycle.

    ccs train        LoRA fine-tune the NLI verifier on clinical hard negatives
    ccs calibrate    CRC / LTT / Mondrian calibration + validity experiment
    ccs pipeline     train -> register -> calibrate -> attach -> promote (one shot)
    ccs summarize    generate a summary with an HF model and audit it
    ccs registry     list / promote verifier versions
    ccs serve        run the FastAPI service
"""
from __future__ import annotations

import json
from pathlib import Path

import typer

from .config import get_settings

app = typer.Typer(add_completion=False, help=__doc__)
reg_app = typer.Typer(help="Model registry")
app.add_typer(reg_app, name="registry")


def _print(obj) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@app.command()
def train(base: str = typer.Option(None), out: str = "artifacts/nli-lora", n_train: int = 1200,
          epochs: int = 2, rank: int = 16, lr: float = 3e-4):
    from .models.train_lora import train as _train

    _print(_train(base or get_settings().base_model, out, n_train=n_train, epochs=epochs, rank=rank, lr=lr))


@app.command()
def calibrate(alpha: float = 0.05, method: str = "crc", delta: float = 0.1, n: int = 400,
              adapter: str = typer.Option(None), out: str = typer.Option(None), group_conditional: bool = True):
    from .models.verifier import NLIVerifier
    from .pipeline import SafetyLayer

    s = get_settings()
    layer = SafetyLayer(NLIVerifier(s.base_model, adapter or s.adapter_dir))
    report = layer.calibrate_synthetic(n, alpha, method, delta, group_conditional=group_conditional)
    layer.save(out or s.calibration_path)
    _print(report)


@app.command()
def pipeline(alpha: float = 0.05, n_train: int = 1200, n_calib: int = 400, epochs: int = 2, rank: int = 16,
             report_path: str = "artifacts/pipeline_report.json",
             resume: str = typer.Option(None, help="Registered version to calibrate+promote, skipping training")):
    """End-to-end: fine-tune, version, calibrate on held-out data, attach, promote.

    Training is the expensive stage; with --resume vNNNN an interrupted run continues from the
    registered (hash-pinned) adapter instead of retraining.
    """
    from .models.registry import ModelRegistry
    from .models.train_lora import train as _train
    from .models.verifier import NLIVerifier
    from .pipeline import SafetyLayer

    s = get_settings()
    reg = ModelRegistry(s.registry_dir)
    if resume:
        version, vdir = resume, Path(s.registry_dir) / resume
        if not (vdir / "adapter_config.json").exists():
            raise typer.BadParameter(f"{resume} is not a registered adapter in {s.registry_dir}")
        train_report = json.loads((vdir / "report.json").read_text())
    else:
        tmp = "artifacts/_staging_adapter"
        train_report = _train(s.base_model, tmp, n_train=n_train, epochs=epochs, rank=rank)
        version = reg.register(tmp, s.base_model, metrics={"auroc": train_report["after"]["auroc"]})
        vdir = Path(s.registry_dir) / version
    layer = SafetyLayer(NLIVerifier(s.base_model, str(vdir)))
    calib = layer.calibrate_synthetic(n_calib, alpha, "crc", group_conditional=True)
    layer.save(vdir / "calibration.json")
    reg.attach_calibration(version, json.loads((vdir / "calibration.json").read_text()))
    reg.promote(version)
    report = {"version": version, "train": train_report, "calibration": calib}
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2))
    _print(report)


@app.command()
def summarize(note_file: Path, summarizer: str = "hf"):
    from .generation.summarizer import build_summarizer
    from .models.verifier import NLIVerifier
    from .pipeline import SafetyLayer

    s = get_settings()
    note = note_file.read_text()
    raw = build_summarizer(summarizer).summarize(note)
    layer = SafetyLayer.load(NLIVerifier(s.base_model, s.adapter_dir), s.calibration_path)
    _print({"raw_summary": raw, **layer.verify(note, raw)})


@reg_app.command("list")
def reg_list():
    from .models.registry import ModelRegistry

    reg = ModelRegistry(get_settings().registry_dir)
    cur = reg.current()
    _print({"current": cur.name if cur else None, "versions": reg.versions()})


@reg_app.command("promote")
def reg_promote(version: str):
    from .models.registry import ModelRegistry

    ModelRegistry(get_settings().registry_dir).promote(version)
    typer.echo(f"promoted {version}")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run("ccsafety.api.main:app", host=host, port=port)


if __name__ == "__main__":
    app()
