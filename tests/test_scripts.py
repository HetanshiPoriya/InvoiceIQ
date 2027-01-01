"""The helper scripts are documented entry points, so their arguments matter."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_datasets_accepts_the_documented_default_invocation(monkeypatch, tmp_path):
    """Regression: `choices` included a bare [] so argparse validated the list
    default against it and no-argument runs exited 2 - the exact command in
    README.md and docs/DATA.md."""
    module = load("download_datasets")
    called: list[str] = []
    monkeypatch.setattr(module, "download", lambda name, out: called.append(name) or 0)
    monkeypatch.setattr("sys.argv", ["download_datasets.py", "--out", str(tmp_path)])

    assert module.main() == 0
    assert called == ["cord", "sroie"]


def test_download_datasets_accepts_an_explicit_dataset(monkeypatch, tmp_path):
    module = load("download_datasets")
    called: list[str] = []
    monkeypatch.setattr(module, "download", lambda name, out: called.append(name) or 0)
    monkeypatch.setattr("sys.argv", ["download_datasets.py", "funsd", "--out", str(tmp_path)])

    assert module.main() == 0
    assert called == ["funsd"]


def test_download_datasets_rejects_an_unknown_name(monkeypatch, tmp_path):
    module = load("download_datasets")
    monkeypatch.setattr(module, "download", lambda name, out: 0)
    monkeypatch.setattr("sys.argv", ["download_datasets.py", "nosuchset", "--out", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
