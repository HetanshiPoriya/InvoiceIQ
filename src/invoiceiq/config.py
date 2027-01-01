"""Configuration loading.

Layering, lowest priority first:

1. ``configs/*.yaml`` checked into the repo
2. environment variables prefixed ``INVOICEIQ_`` (see ``.env.example``)

GST rates, tolerances and state codes live in ``configs/gst.yaml`` and are never
hard-coded in code - rate slabs change (they did in 2025) and a config file is
the only honest place for them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
CONFIG_DIR = Path(os.environ.get("INVOICEIQ_CONFIG_DIR", PROJECT_ROOT / "configs"))


def _read_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _env(key: str, default: Any = None) -> Any:
    return os.environ.get(f"INVOICEIQ_{key.upper()}", default)


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = _env(key)
    return default if raw is None else float(raw)


def _env_int(key: str, default: int) -> int:
    raw = _env(key)
    return default if raw is None else int(raw)


@dataclass(frozen=True)
class Thresholds:
    auto_approve: float = 0.90
    field_review: float = 0.70
    vlm_fallback: float = 0.50


@dataclass(frozen=True)
class IngestSettings:
    render_dpi: int = 200
    max_pages: int = 20
    max_file_mb: int = 20
    digital_text_min_words: int = 10


@dataclass(frozen=True)
class PreprocessSettings:
    enabled: bool = True
    detect_page: bool = True
    deskew: bool = True
    denoise: bool = True
    clahe: bool = True
    min_page_area_ratio: float = 0.30


@dataclass(frozen=True)
class Settings:
    engine: str = "rules"
    ocr_engine: str = "paddle"
    thresholds: Thresholds = field(default_factory=Thresholds)
    ingest: IngestSettings = field(default_factory=IngestSettings)
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    max_seq_length: int = 512
    window_stride: int = 128
    storage_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage")
    database_url: str = "sqlite:///./invoiceiq.db"
    broker_url: str = "redis://localhost:6379/0"
    result_backend: str = "redis://localhost:6379/1"
    eager: bool = True
    layoutlmv3_path: str = "models/layoutlmv3-invoice"
    donut_path: str = "models/donut-invoice"
    vlm_model: str = "claude-sonnet-5-6"
    vlm_max_retries: int = 1
    # Off by default: the fallback sends the page to a hosted model, which is a
    # decision about data leaving the machine, not a tuning knob.
    vlm_fallback_enabled: bool = False

    @property
    def max_file_bytes(self) -> int:
        return self.ingest.max_file_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    raw = _read_yaml("settings.yaml")
    th = raw.get("thresholds", {})
    ing = raw.get("ingest", {})
    pre = raw.get("preprocess", {})
    ext = raw.get("extraction", {})
    vlm = raw.get("vlm", {})

    return Settings(
        engine=str(_env("engine", raw.get("engine", "rules"))).lower(),
        ocr_engine=str(_env("ocr_engine", raw.get("ocr_engine", "paddle"))).lower(),
        thresholds=Thresholds(
            auto_approve=_env_float("auto_approve", float(th.get("auto_approve", 0.90))),
            field_review=_env_float("field_review", float(th.get("field_review", 0.70))),
            vlm_fallback=_env_float("vlm_fallback", float(th.get("vlm_fallback", 0.50))),
        ),
        ingest=IngestSettings(
            render_dpi=_env_int("render_dpi", int(ing.get("render_dpi", 200))),
            max_pages=_env_int("max_pages", int(ing.get("max_pages", 20))),
            max_file_mb=_env_int("max_file_mb", int(ing.get("max_file_mb", 20))),
            digital_text_min_words=int(ing.get("digital_text_min_words", 10)),
        ),
        preprocess=PreprocessSettings(
            enabled=_env_bool("preprocess", bool(pre.get("enabled", True))),
            detect_page=bool(pre.get("detect_page", True)),
            deskew=bool(pre.get("deskew", True)),
            denoise=bool(pre.get("denoise", True)),
            clahe=bool(pre.get("clahe", True)),
            min_page_area_ratio=float(pre.get("min_page_area_ratio", 0.30)),
        ),
        max_seq_length=int(ext.get("max_seq_length", 512)),
        window_stride=int(ext.get("window_stride", 128)),
        storage_dir=Path(_env("storage_dir", PROJECT_ROOT / "storage")),
        database_url=str(_env("database_url", "sqlite:///./invoiceiq.db")),
        broker_url=str(_env("broker_url", "redis://localhost:6379/0")),
        result_backend=str(_env("result_backend", "redis://localhost:6379/1")),
        eager=_env_bool("eager", True),
        layoutlmv3_path=str(_env("layoutlmv3_path", "models/layoutlmv3-invoice")),
        donut_path=str(_env("donut_path", "models/donut-invoice")),
        vlm_model=str(_env("vlm_model", vlm.get("model", "claude-sonnet-5-6"))),
        vlm_max_retries=int(vlm.get("max_retries", 1)),
        vlm_fallback_enabled=_env_bool("vlm_fallback_enabled", bool(vlm.get("fallback", False))),
    )


@dataclass(frozen=True)
class GstConfig:
    rates: tuple[Decimal, ...]
    tolerance: dict[str, Decimal]
    state_codes: dict[str, str]
    max_age_days: int
    allow_future_days: int

    def tol(self, name: str, default: str = "1.00") -> Decimal:
        return self.tolerance.get(name, Decimal(default))

    def state_name(self, code: str | None) -> str | None:
        return self.state_codes.get(code) if code else None


@lru_cache(maxsize=1)
def get_gst_config() -> GstConfig:
    raw = _read_yaml("gst.yaml")
    date_cfg = raw.get("date", {})
    return GstConfig(
        rates=tuple(Decimal(str(r)) for r in raw.get("rates", [0, 5, 12, 18, 28])),
        tolerance={k: Decimal(str(v)) for k, v in (raw.get("tolerance") or {}).items()},
        state_codes={str(k).zfill(2): str(v) for k, v in (raw.get("state_codes") or {}).items()},
        max_age_days=int(date_cfg.get("max_age_days", 1095)),
        allow_future_days=int(date_cfg.get("allow_future_days", 1)),
    )


@dataclass(frozen=True)
class LabelConfig:
    header_fields: tuple[dict[str, Any], ...]
    item_fields: tuple[dict[str, Any], ...]
    key_fields: tuple[str, ...]
    money_fields: tuple[str, ...]
    date_fields: tuple[str, ...]

    @property
    def bio_labels(self) -> list[str]:
        """The BIO label set for LayoutLMv3 token classification."""
        labels = ["O"]
        for spec in (*self.header_fields, *self.item_fields):
            labels.append(f"B-{spec['label']}")
            if spec.get("multiword", True):
                labels.append(f"I-{spec['label']}")
        return labels

    @property
    def id2label(self) -> dict[int, str]:
        return dict(enumerate(self.bio_labels))

    @property
    def label2id(self) -> dict[str, int]:
        return {v: k for k, v in self.id2label.items()}

    @property
    def donut_tokens(self) -> list[str]:
        """Special tokens Donut generates, e.g. ``<s_total>`` / ``</s_total>``."""
        tokens = ["<s_invoice>", "</s_invoice>", "<s_line_items>", "</s_line_items>", "<sep/>"]
        for spec in (*self.header_fields, *self.item_fields):
            tokens.append(f"<s_{spec['name']}>")
            tokens.append(f"</s_{spec['name']}>")
        return tokens

    def colour(self, field_name: str) -> str:
        for spec in (*self.header_fields, *self.item_fields):
            if spec["name"] == field_name:
                return spec.get("colour", "#f59e0b")
        return "#f59e0b"

    def label_to_field(self, bio_label: str) -> str | None:
        """``B-TOTAL`` -> ``total``; ``ITEM_AMOUNT`` -> ``amount``."""
        bare = bio_label[2:] if bio_label[:2] in {"B-", "I-"} else bio_label
        for spec in (*self.header_fields, *self.item_fields):
            if spec["label"] == bare:
                return spec["name"]
        return None

    def is_item_label(self, bio_label: str) -> bool:
        bare = bio_label[2:] if bio_label[:2] in {"B-", "I-"} else bio_label
        return any(spec["label"] == bare for spec in self.item_fields)


@lru_cache(maxsize=1)
def get_labels() -> LabelConfig:
    raw = _read_yaml("labels.yaml")
    return LabelConfig(
        header_fields=tuple(raw.get("header_fields", [])),
        item_fields=tuple(raw.get("item_fields", [])),
        key_fields=tuple(raw.get("key_fields", [])),
        money_fields=tuple(raw.get("money_fields", [])),
        date_fields=tuple(raw.get("date_fields", [])),
    )


@dataclass(frozen=True)
class CategoryConfig:
    """Expense taxonomy from ``categories.yaml``.

    ``hsn_prefixes`` maps a code prefix to every category claiming it. A
    prefix with two owners is ambiguous on purpose - 9971 really is both bank
    charges and insurance - and the categoriser falls back to the description
    for those.
    """

    default: str
    keywords: dict[str, tuple[str, ...]]
    hsn_prefixes: dict[str, tuple[str, ...]]

    @property
    def names(self) -> tuple[str, ...]:
        """Every category name, plus the default, in configuration order."""
        return (*self.keywords.keys(), self.default)


@lru_cache(maxsize=1)
def get_categories() -> CategoryConfig:
    raw = _read_yaml("categories.yaml")
    categories = raw.get("categories", {}) or {}
    keywords: dict[str, tuple[str, ...]] = {}
    prefixes: dict[str, list[str]] = {}
    for name, spec in categories.items():
        spec = spec or {}
        keywords[name] = tuple(str(k).lower() for k in spec.get("keywords", []) or [])
        for code in spec.get("hsn", []) or []:
            prefixes.setdefault(str(code), []).append(name)
    return CategoryConfig(
        default=raw.get("default", "Uncategorised"),
        keywords=keywords,
        hsn_prefixes={code: tuple(owners) for code, owners in prefixes.items()},
    )
