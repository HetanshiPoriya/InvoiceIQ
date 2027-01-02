"""Donut engine: OCR-free image-to-JSON generation.

Donut skips OCR entirely. A Swin vision encoder reads the page and a BART
decoder writes a token sequence that *is* the JSON:

    <s_invoice><s_vendor_name>Shree Ganesh Traders</s_vendor_name>
    <s_total>3304.00</s_total></s_invoice>

The trade is clear. There are no OCR errors to inherit and nested line items
come out naturally, but generation is slower, the model can hallucinate a
plausible-looking value, and it returns no coordinates - so boxes for the review
UI are recovered afterwards by fuzzy-matching values against OCR words
(``postprocess.bbox_match``).

Confidence is the mean token probability over a field's generated tokens, which
is the closest thing a generative model has to a per-field score.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from invoiceiq.config import get_labels, get_settings
from invoiceiq.document import Page
from invoiceiq.engines.base import EngineUnavailable, ExtractionEngine
from invoiceiq.schema import ExtractedField, InvoiceExtraction, LineItem, Source

ITEM_KEYS = ("line_items", "items", "menu")


class DonutEngine(ExtractionEngine):
    name = "donut"
    needs_ocr = False  # reads pixels; OCR only helps recover boxes afterwards

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        max_length: int = 768,
    ) -> None:
        self.model_path = model_path or get_settings().donut_path
        self.device = device
        self.max_length = max_length
        # Built on first use so importing this module never loads torch.
        self._model: Any = None
        self._processor: Any = None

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
            from transformers import DonutProcessor, VisionEncoderDecoderModel
        except ImportError as exc:  # pragma: no cover - optional extra
            raise EngineUnavailable(
                "Donut needs the 'ml' extra: pip install 'invoiceiq[ml]'"
            ) from exc
        if not self.is_available:
            raise EngineUnavailable(
                f"no checkpoint at {self.model_path!r}; run training/train_donut.py "
                "or python scripts/download_models.py"
            )
        self._processor = DonutProcessor.from_pretrained(self.model_path)
        self._model = VisionEncoderDecoderModel.from_pretrained(self.model_path)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self.device).eval()
        return self._model, self._processor

    # -- inference ------------------------------------------------------------

    def extract(self, pages: list[Page]) -> InvoiceExtraction:
        """Run on page 1 and merge anything extra the later pages add.

        Header fields live on the first page; multi-page invoices continue the
        item table, so later pages contribute only line items.
        """
        if not pages:
            return InvoiceExtraction()

        parsed, confidence = self.generate(pages[0])
        extraction = self.to_extraction(parsed, confidence)

        for page in pages[1:]:
            extra, extra_conf = self.generate(page)
            extraction.line_items.extend(
                self.to_extraction(extra, extra_conf, page=page.index).line_items
            )
        return extraction

    def generate(self, page: Page) -> tuple[dict[str, Any], float]:
        """Generate the JSON for one page plus a mean token confidence."""
        import torch

        model, processor = self._load()
        pixel_values = processor(page.image, return_tensors="pt").pixel_values.to(self.device)
        start_token = "<s_invoice>"
        decoder_input_ids = processor.tokenizer(
            start_token, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        with torch.no_grad():
            output = model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=self.max_length,
                num_beams=1,  # greedy: beam search rarely helps structured output
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                # Never emit <unk>: it produces unusable values.
                bad_words_ids=[[processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
                output_scores=True,
            )

        sequence = processor.batch_decode(output.sequences)[0]
        sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(
            processor.tokenizer.pad_token, ""
        )
        parsed = processor.token2json(sequence)
        confidence = self._mean_token_probability(output, model)
        return (parsed if isinstance(parsed, dict) else {}), confidence

    @staticmethod
    def _mean_token_probability(output, model) -> float:
        """Average probability of the tokens actually generated."""
        import torch

        if not getattr(output, "scores", None):
            return 0.0
        try:
            transition = model.compute_transition_scores(
                output.sequences, output.scores, normalize_logits=True
            )
            probs = transition.exp()
            probs = probs[torch.isfinite(probs)]
            return float(probs.mean()) if probs.numel() else 0.0
        except Exception:  # older transformers, or beam output shapes
            per_step = [float(step.softmax(-1).max()) for step in output.scores]
            return sum(per_step) / len(per_step) if per_step else 0.0

    # -- JSON -> schema --------------------------------------------------------

    def to_extraction(
        self, parsed: dict[str, Any], confidence: float, page: int = 0
    ) -> InvoiceExtraction:
        """Map Donut's dict onto the shared schema.

        Unknown keys are ignored rather than rejected: a generative model will
        occasionally invent a field name, and that should cost nothing.
        """
        labels = get_labels()
        extraction = InvoiceExtraction()
        known = {spec["name"] for spec in labels.header_fields}

        for key, value in parsed.items():
            if key in known and isinstance(value, str | int | float):
                extraction.set_field(
                    key,
                    ExtractedField(
                        value=str(value),
                        confidence=confidence,
                        page=page,
                        source=Source.MODEL,
                    ),
                )

        raw_items: Any = next((parsed[k] for k in ITEM_KEYS if k in parsed), [])
        if isinstance(raw_items, dict):
            raw_items = [raw_items]  # a single item is emitted unwrapped
        item_names = {spec["name"] for spec in labels.item_fields}

        for raw in raw_items or []:
            if not isinstance(raw, dict):
                continue
            fields = {
                key: ExtractedField(
                    value=str(value), confidence=confidence, page=page, source=Source.MODEL
                )
                for key, value in raw.items()
                if key in item_names and isinstance(value, str | int | float)
            }
            if not fields:
                continue
            extraction.line_items.append(
                LineItem(
                    description=fields.get("description", ExtractedField.empty()),
                    hsn_sac=fields.get("hsn_sac"),
                    quantity=fields.get("quantity"),
                    unit_price=fields.get("unit_price"),
                    tax_rate=fields.get("tax_rate"),
                    amount=fields.get("amount", ExtractedField.empty()),
                )
            )
        return extraction

    @staticmethod
    def _sequence_value(value: Any) -> str:
        """Render one ground-truth value as the model should learn to emit it.

        Dates are the reason this exists. The synthetic generator stores them
        as ``[2025, 1, 18]``, and interpolating that straight into the target
        would train the model to emit a Python list repr - brackets, commas and
        all - for a page that reads "18-Jan-2025". The downstream parser is
        lenient enough to cope, so nothing visibly broke, but it is a strictly
        harder generation task for no benefit and it spends tokens on
        punctuation. ISO is unambiguous, fixed-length, and what normalised
        Donut targets conventionally use.
        """
        if isinstance(value, (list, tuple)) and len(value) == 3:
            try:
                return f"{int(value[0]):04d}-{int(value[1]):02d}-{int(value[2]):02d}"
            except (TypeError, ValueError):
                return str(value)
        return str(value)

    @staticmethod
    def to_sequence(record: dict[str, Any]) -> str:
        """Ground-truth JSON -> Donut target sequence (used by training)."""
        labels = get_labels()
        item_names = [spec["name"] for spec in labels.item_fields]
        parts = ["<s_invoice>"]

        for spec in labels.header_fields:
            name = spec["name"]
            value = record.get(name)
            if value not in (None, ""):
                rendered = DonutEngine._sequence_value(value)
                parts.append(f"<s_{name}>{rendered}</s_{name}>")

        items = record.get("line_items") or []
        if items:
            parts.append("<s_line_items>")
            for index, item in enumerate(items):
                if index:
                    parts.append("<sep/>")
                for name in item_names:
                    value = item.get(name)
                    if value not in (None, ""):
                        rendered = DonutEngine._sequence_value(value)
                        parts.append(f"<s_{name}>{rendered}</s_{name}>")
            parts.append("</s_line_items>")

        parts.append("</s_invoice>")
        return "".join(parts)
