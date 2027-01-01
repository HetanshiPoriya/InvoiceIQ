"""Reading order and line/word splitting.

OCR engines return boxes in whatever order their detector found them. Layout
models and the rules baseline both need them top-to-bottom, left-to-right, so
everything passes through here first.
"""

from __future__ import annotations

from invoiceiq.document import Word


def group_into_lines(words: list[Word], tolerance: float = 0.6) -> list[list[Word]]:
    """Group words into visual lines by vertical overlap.

    Two words belong to the same line when their vertical centres are within
    ``tolerance`` x the median word height. A ratio rather than a fixed pixel
    count keeps this working at any DPI.
    """
    if not words:
        return []
    heights = sorted(w.height for w in words if w.height > 0)
    median_height = heights[len(heights) // 2] if heights else 10.0
    threshold = max(median_height * tolerance, 2.0)

    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.cy, w.bbox[0])):
        for line in lines:
            if abs(line[0].cy - word.cy) <= threshold:
                line.append(word)
                break
        else:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda w: w.bbox[0])
    lines.sort(key=lambda line: min(w.bbox[1] for w in line))
    return lines


def sort_reading_order(words: list[Word], tolerance: float = 0.6) -> list[Word]:
    """Flatten words into reading order."""
    return [w for line in group_into_lines(words, tolerance) for w in line]


def split_line_into_words(text: str, bbox: list[int], conf: float, page: int = 0) -> list[Word]:
    """Split a recognised *line* into words with proportional boxes.

    PaddleOCR and docTR often return a whole line ("Invoice No: SGT/2026/0142")
    as one detection. LayoutLMv3 wants word-level boxes, so the line box is
    divided horizontally in proportion to character counts - approximate, but
    close enough for a layout model that reasons about relative position, and
    far better than giving every word the same full-line box.
    """
    tokens = text.split()
    if not tokens:
        return []
    if len(tokens) == 1:
        return [Word(text=tokens[0], bbox=list(bbox), conf=conf, page=page)]

    x1, y1, x2, y2 = bbox
    span = max(x2 - x1, 1)
    total_chars = sum(len(t) for t in tokens) + (len(tokens) - 1)  # count the spaces
    words: list[Word] = []
    cursor = 0
    for token in tokens:
        start = x1 + round(span * cursor / total_chars)
        cursor += len(token)
        end = x1 + round(span * cursor / total_chars)
        cursor += 1  # the space after this token
        words.append(
            Word(
                text=token,
                bbox=[int(start), int(y1), int(max(end, start + 1)), int(y2)],
                conf=conf,
                page=page,
            )
        )
    return words


def words_in_region(words: list[Word], region: list[int]) -> list[Word]:
    """Words whose centre falls inside ``region`` ([x1, y1, x2, y2])."""
    x1, y1, x2, y2 = region
    return [w for w in words if x1 <= w.cx <= x2 and y1 <= w.cy <= y2]


def line_text(line: list[Word]) -> str:
    return " ".join(w.text for w in line)
