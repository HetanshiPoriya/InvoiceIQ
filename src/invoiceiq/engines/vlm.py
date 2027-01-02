"""Vision-language model engine: the zero-shot baseline (and optional fallback).

A general VLM reads an invoice from a prompt alone, with no training data and
no labelling. That makes it the honest modern comparison point: if a prompt
matches a fine-tuned LayoutLMv3, the fine-tuning was not worth the effort, and
if it does not, the comparison table says by how much.

What it costs, and must be reported alongside accuracy:

* latency per page (seconds, not milliseconds)
* money per 1,000 invoices
* **privacy** - the document leaves the machine. Only ever send synthetic or
  public invoices here; never a real business document without permission.

It can also act as a fallback for documents the main engine is unsure about
(see ``thresholds.vlm_fallback``).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any

from invoiceiq.config import get_labels, get_settings
from invoiceiq.document import Page
from invoiceiq.engines.base import EngineUnavailable, ExtractionEngine
from invoiceiq.schema import ExtractedField, InvoiceExtraction, LineItem, Source

SYSTEM_PROMPT = """You extract structured data from Indian GST invoices.
Return ONLY a JSON object, no prose and no markdown fence."""

USER_PROMPT = """Extract these fields from the invoice image.

Schema:
{schema}

Rules:
- amounts: plain numbers with 2 decimals, no currency symbol or thousands separators
- dates: YYYY-MM-DD (the invoice is Indian, so DD/MM/YYYY on the page)
- GSTIN: exactly 15 characters, uppercase
- use null for anything not printed on the invoice; never guess a value
- line_items: one object per row of the item table
Return ONLY the JSON object."""

#: Confidence assigned to VLM output. The API returns no per-field probability,
#: so this is a calibrated constant - measure it on the validation set and set
#: it to the observed accuracy rather than trusting the model's fluency.
DEFAULT_CONFIDENCE = 0.75


class VlmEngine(ExtractionEngine):
    name = "vlm"
    needs_ocr = False

    def __init__(self, model: str | None = None, confidence: float = DEFAULT_CONFIDENCE) -> None:
        settings = get_settings()
        self.model = model or settings.vlm_model
        self.max_retries = settings.vlm_max_retries
        self.confidence = confidence
        # Built on first use so importing this module never needs the SDK.
        self._client: Any = None

    @property
    def is_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def _get_client(self):
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError as exc:  # pragma: no cover - optional extra
                raise EngineUnavailable(
                    "The VLM engine needs the 'vlm' extra: pip install 'invoiceiq[vlm]'"
                ) from exc
            if not self.is_available:
                raise EngineUnavailable("ANTHROPIC_API_KEY is not set")
            self._client = Anthropic()
        return self._client

    # -- prompt ---------------------------------------------------------------

    @staticmethod
    def schema_hint() -> str:
        """A compact schema description, generated from configs/labels.yaml."""
        labels = get_labels()
        header: dict[str, Any] = {spec["name"]: "string | null" for spec in labels.header_fields}
        header["line_items"] = [{spec["name"]: "string | null" for spec in labels.item_fields}]
        return json.dumps(header, indent=2)

    @staticmethod
    def _encode(image) -> str:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return base64.standard_b64encode(buffer.getvalue()).decode("ascii")

    # -- inference ------------------------------------------------------------

    def extract(self, pages: list[Page]) -> InvoiceExtraction:
        if not pages:
            return InvoiceExtraction()
        parsed = self.query(pages[0])
        return self.to_extraction(parsed)

    def query(self, page: Page) -> dict:
        """Ask the model for one page's JSON, retrying once on unparseable output."""
        client = self._get_client()
        message = {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": self._encode(page.image),
                    },
                },
                {"type": "text", "text": USER_PROMPT.format(schema=self.schema_hint())},
            ],
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            response = client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=[message],
            )
            text = "".join(block.text for block in response.content if block.type == "text")
            try:
                return self._parse_json(text)
            except ValueError as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
        raise EngineUnavailable(f"VLM returned unparseable JSON: {last_error}")

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Recover the JSON object even if the model wrapped it in a fence."""
        text = text.strip()
        fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object in response")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(parsed, dict):
            raise ValueError("response JSON is not an object")
        return parsed

    # -- JSON -> schema --------------------------------------------------------

    def to_extraction(self, parsed: dict) -> InvoiceExtraction:
        labels = get_labels()
        extraction = InvoiceExtraction()
        known = {spec["name"] for spec in labels.header_fields}
        item_names = {spec["name"] for spec in labels.item_fields}

        for key, value in parsed.items():
            if key in known and value not in (None, "", "null"):
                extraction.set_field(
                    key,
                    ExtractedField(value=str(value), confidence=self.confidence, source=Source.VLM),
                )

        for raw in parsed.get("line_items") or []:
            if not isinstance(raw, dict):
                continue
            fields = {
                key: ExtractedField(value=str(value), confidence=self.confidence, source=Source.VLM)
                for key, value in raw.items()
                if key in item_names and value not in (None, "", "null")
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
