"""Extraction engines, chosen by name.

Engines are cached per process because loading a checkpoint costs seconds;
Celery workers warm them up at startup (see ``worker.celery_app``).
"""

from __future__ import annotations

from invoiceiq.config import get_settings
from invoiceiq.engines.base import EngineUnavailable, ExtractionEngine
from invoiceiq.engines.rules import RulesEngine

__all__ = [
    "ENGINE_NAMES",
    "EngineUnavailable",
    "ExtractionEngine",
    "RulesEngine",
    "get_engine",
    "available_engines",
]

ENGINE_NAMES = ("rules", "layoutlmv3", "donut", "vlm")

_CACHE: dict[str, ExtractionEngine] = {}


def _build(name: str) -> ExtractionEngine:
    if name == "rules":
        return RulesEngine()
    if name == "layoutlmv3":
        from invoiceiq.engines.layoutlmv3 import LayoutLMv3Engine

        return LayoutLMv3Engine()
    if name == "donut":
        from invoiceiq.engines.donut import DonutEngine

        return DonutEngine()
    if name == "vlm":
        from invoiceiq.engines.vlm import VlmEngine

        return VlmEngine()
    raise ValueError(f"unknown engine {name!r} (expected one of {', '.join(ENGINE_NAMES)})")


def get_engine(name: str | None = None) -> ExtractionEngine:
    name = (name or get_settings().engine).lower()
    if name not in _CACHE:
        _CACHE[name] = _build(name)
    return _CACHE[name]


def available_engines() -> dict[str, bool]:
    """Which engines could run right now - powers ``GET /health``."""
    status: dict[str, bool] = {}
    for name in ENGINE_NAMES:
        try:
            status[name] = get_engine(name).is_available
        except Exception:
            status[name] = False
    return status
