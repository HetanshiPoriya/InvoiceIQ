"""BIO tag sequences -> entities.

LayoutLMv3 labels every word independently, so the raw output is a tag per
word: ``B-VENDOR_NAME I-VENDOR_NAME I-VENDOR_NAME O B-TOTAL``. Turning that
back into fields means walking the sequence and cutting a new entity whenever a
``B-`` appears or the label changes.

Real model output is messier than the textbook version: an ``I-`` can appear
without a preceding ``B-`` (the first word was mislabelled), and a field can be
split by one stray ``O``. Both are handled here rather than in the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from invoiceiq.document import Word
from invoiceiq.schema import union_box


@dataclass
class Entity:
    """A run of words that share one field label."""

    label: str  # bare label, e.g. "TOTAL" (no B-/I- prefix)
    words: list[Word] = field(default_factory=list)
    probs: list[float] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def bbox(self) -> list[int] | None:
        boxes = [w.bbox for w in self.words if w.bbox]
        return union_box(boxes) if boxes else None

    @property
    def confidence(self) -> float:
        return sum(self.probs) / len(self.probs) if self.probs else 0.0

    @property
    def page(self) -> int:
        return self.words[0].page if self.words else 0

    @property
    def cy(self) -> float:
        return sum(w.cy for w in self.words) / len(self.words) if self.words else 0.0


def _bare(tag: str) -> str:
    return tag[2:] if tag[:2] in {"B-", "I-"} else tag


def group_entities(
    words: list[Word],
    tags: list[str],
    probs: list[float] | None = None,
    *,
    bridge_gap: int = 0,
) -> list[Entity]:
    """Collapse a tag sequence into entities.

    ``bridge_gap`` allows up to N ``O``-tagged words inside an entity, which
    stitches back together fields broken by a single mislabelled token (set it
    to 0 for strict BIO decoding, as the evaluation harness does).
    """
    if probs is None:
        probs = [1.0] * len(words)
    entities: list[Entity] = []
    current: Entity | None = None
    # Words tagged O while an entity is open: kept aside, and folded in only if
    # the entity turns out to continue past them.
    bridged: list[tuple[Word, float]] = []

    def close() -> None:
        nonlocal current, bridged
        if current is not None:
            entities.append(current)
        current = None
        bridged = []

    for word, tag, prob in zip(words, tags, probs, strict=False):
        label = _bare(tag)

        if tag.startswith("B-"):
            close()
            current = Entity(label=label, words=[word], probs=[prob])
        elif tag.startswith("I-"):
            if current is not None and current.label == label:
                for bridged_word, bridged_prob in bridged:
                    current.words.append(bridged_word)
                    current.probs.append(bridged_prob)
                bridged = []
                current.words.append(word)
                current.probs.append(prob)
            else:
                # I- without a matching B-: treat it as the start of an entity
                # rather than dropping a word the model was confident about.
                close()
                current = Entity(label=label, words=[word], probs=[prob])
        else:  # "O"
            if current is None:
                continue
            if len(bridged) >= bridge_gap:
                close()
            else:
                bridged.append((word, prob))

    close()
    return entities


def best_entity(entities: list[Entity], label: str) -> Entity | None:
    """Pick one entity for a field that the model tagged more than once."""
    candidates = [e for e in entities if e.label == label]
    if not candidates:
        return None
    return max(candidates, key=lambda e: e.confidence)


def candidates_for(entities: list[Entity], label: str, top_k: int = 3) -> list[Entity]:
    """Top-k candidates for a label, most confident first.

    Used by constraint-based correction: when the totals do not add up, the
    runner-up for TOTAL is often the right answer.
    """
    ranked = sorted((e for e in entities if e.label == label), key=lambda e: -e.confidence)
    return ranked[:top_k]


def lowest_on_page(entities: list[Entity]) -> Entity | None:
    """The entity furthest down the page - a useful tiebreak for TOTAL.

    On nearly every invoice the grand total is the last amount printed.
    """
    return max(entities, key=lambda e: e.cy) if entities else None
