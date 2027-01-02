"""LayoutLMv3 engine: token classification over text + layout + image.

The model sees three things at once for every word - the token itself, its box
normalised to a 0-1000 grid, and the page's image patches - and emits a BIO tag
per word. Position is what regex lacks: "3304.00" at the bottom right next to
"TOTAL" is a total; the same string in a phone number is not.

Two practical constraints shape this file:

* **512 tokens.** A dense invoice overflows it, so long pages are processed as
  overlapping windows (stride from config) and the per-word predictions are
  merged, keeping the most confident vote for each word.
* **Sub-word tokenisation.** One word becomes several tokens; only the first
  carries the label, which is why predictions are read back via ``word_ids``.

Licence: ``microsoft/layoutlmv3-base`` weights are CC BY-NC-SA 4.0, i.e.
non-commercial. Fine for a learning project - use LiLT or Donut commercially.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from invoiceiq.config import get_labels, get_settings
from invoiceiq.document import Page, Word
from invoiceiq.engines.base import EngineUnavailable, ExtractionEngine
from invoiceiq.postprocess.bio_grouping import Entity, best_entity, group_entities
from invoiceiq.postprocess.line_items import extract_line_items
from invoiceiq.schema import ExtractedField, InvoiceExtraction, Source


class LayoutLMv3Engine(ExtractionEngine):
    name = "layoutlmv3"
    needs_ocr = True

    def __init__(self, model_path: str | None = None, device: str | None = None) -> None:
        self.model_path = model_path or get_settings().layoutlmv3_path
        self.device = device
        # Built on first use so importing this module never loads torch.
        self._model: Any = None
        self._processor: Any = None

    # -- loading --------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return Path(self.model_path).exists()

    def warmup(self) -> None:
        self._load()

    def _load(self):
        if self._model is not None:
            return self._model, self._processor
        try:
            import torch
            from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
        except ImportError as exc:  # pragma: no cover - optional extra
            raise EngineUnavailable(
                "LayoutLMv3 needs the 'ml' extra: pip install 'invoiceiq[ml]'"
            ) from exc
        if not self.is_available:
            raise EngineUnavailable(
                f"no checkpoint at {self.model_path!r}; run training/train_layoutlm.py "
                "or python scripts/download_models.py"
            )

        # apply_ocr=False: we pass our own words and boxes, because the same OCR
        # output also feeds the rules baseline and the review UI.
        self._processor = LayoutLMv3Processor.from_pretrained(self.model_path, apply_ocr=False)
        self._model = LayoutLMv3ForTokenClassification.from_pretrained(self.model_path)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self.device).eval()
        return self._model, self._processor

    # -- inference ------------------------------------------------------------

    def extract(self, pages: list[Page]) -> InvoiceExtraction:
        labels = get_labels()
        entities: list[Entity] = []
        for page in pages:
            if not page.words:
                continue
            tags, probs = self.predict_page(page)
            entities.extend(group_entities(page.words, tags, probs, bridge_gap=1))
        return self._assemble(entities, labels)

    def predict_page(self, page: Page) -> tuple[list[str], list[float]]:
        """Per-word BIO tags and confidences for one page."""
        import torch

        model, processor = self._load()
        settings = get_settings()
        words = page.words or []
        if not words:
            return [], []

        id2label = model.config.id2label
        windows = self._windows(words, settings.max_seq_length, settings.window_stride)
        votes: dict[int, tuple[str, float]] = {}

        for start, window in windows:
            encoding = processor(
                page.image,
                [w.text for w in window],
                boxes=[w.normalized_bbox(page.width, page.height) for w in window],
                truncation=True,
                max_length=settings.max_seq_length,
                padding="max_length",
                return_tensors="pt",
            )
            word_ids = encoding.word_ids(0)
            encoding = {k: v.to(self.device) for k, v in encoding.items()}
            with torch.no_grad():
                logits = model(**encoding).logits[0]
            probs = logits.softmax(-1)

            seen: set[int] = set()
            for token_index, word_id in enumerate(word_ids):
                # Label only the first sub-token of each word; the rest repeat it.
                if word_id is None or word_id in seen:
                    continue
                seen.add(word_id)
                confidence, label_id = probs[token_index].max(-1)
                tag = id2label[int(label_id)]
                score = float(confidence)
                global_index = start + word_id
                # Overlapping windows see the same word twice: keep the more
                # confident prediction, which is usually the one with more
                # context around the word.
                if global_index not in votes or score > votes[global_index][1]:
                    votes[global_index] = (tag, score)

        tags = [votes.get(i, ("O", 0.0))[0] for i in range(len(words))]
        confidences = [votes.get(i, ("O", 0.0))[1] for i in range(len(words))]
        return tags, confidences

    @staticmethod
    def _windows(words: list[Word], max_length: int, stride: int) -> list[tuple[int, list[Word]]]:
        """Split a long page into overlapping word windows.

        Budget ~2 sub-tokens per word plus the special tokens, so a window
        rarely hits truncation and loses its tail.
        """
        budget = max(int((max_length - 2) / 2), 64)
        if len(words) <= budget:
            return [(0, words)]
        step = max(budget - stride, 32)
        return [(start, words[start : start + budget]) for start in range(0, len(words), step)]

    # -- assembly -------------------------------------------------------------

    def _assemble(self, entities: list[Entity], labels) -> InvoiceExtraction:
        extraction = InvoiceExtraction()

        for spec in labels.header_fields:
            entity = best_entity(entities, spec["label"])
            if entity is None:
                continue
            field = ExtractedField(
                value=entity.text,
                confidence=entity.confidence,
                bbox=entity.bbox,
                page=entity.page,
                source=Source.MODEL,
            )
            extraction.set_field(spec["name"], field)

        extraction.line_items = extract_line_items(entities)
        return extraction
