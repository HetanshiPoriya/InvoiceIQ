"""Reading order and line/word splitting.

OCR engines return boxes in whatever order their detector found them. Layout
models and the rules baseline both need them top-to-bottom, left-to-right, so
everything passes through here first.
"""

from __future__ import annotations

from invoiceiq.document import Word


def group_into_lines(words: list[Word], tolerance: float = 0.6) -> list[list[Word]]:
    """Group words into visual lines by vertical overlap, within each page.

    Two words belong to the same line when their vertical centres are within
    ``tolerance`` x the median word height *and they are on the same page*. A
    ratio rather than a fixed pixel count keeps this working at any DPI.

    The page term is not a detail. Callers pass the words of a whole document,
    and coordinates restart at the top of every page, so grouping on the
    vertical centre alone laid every page on top of the first: on a two-page
    invoice the item rows of page two were interleaved word by word with the
    supplier's name on page one, which corrupted every field that reads a line.
    No synthetic invoice has more than one page, so nothing caught it.
    """
    if not words:
        return []
    heights = sorted(w.height for w in words if w.height > 0)
    median_height = heights[len(heights) // 2] if heights else 10.0
    threshold = max(median_height * tolerance, 2.0)

    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.page, w.cy, w.bbox[0])):
        for line in lines:
            if line[0].page == word.page and abs(line[0].cy - word.cy) <= threshold:
                line.append(word)
                break
        else:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda w: w.bbox[0])
    lines.sort(key=lambda line: (line[0].page, min(w.bbox[1] for w in line)))
    return lines


def split_into_columns(words: list[Word]) -> list[list[Word]]:
    """Split one visual line into its columns, on a measured gap.

    Gaps inside a phrase run 6-13px on a rendered page while the gap between
    columns runs several hundred, so the split is reliable without a guessed
    threshold. The cut is relative to the text size, so it holds at any DPI.
    """
    if len(words) < 2:
        return [list(words)] if words else []
    ordered = sorted(words, key=lambda w: w.bbox[0])
    gaps = [ordered[i + 1].bbox[0] - ordered[i].bbox[2] for i in range(len(ordered) - 1)]
    heights = [w.bbox[3] - w.bbox[1] for w in ordered] or [1]
    line_height = sorted(heights)[len(heights) // 2]
    ordinary = sorted(g for g in gaps if g > 0)
    median_gap = ordinary[len(ordinary) // 2] if ordinary else 0
    threshold = max(3 * median_gap, 2.5 * line_height, 12)

    groups: list[list[Word]] = [[ordered[0]]]
    for index, gap in enumerate(gaps):
        if gap > threshold:
            groups.append([])
        groups[-1].append(ordered[index + 1])
    return groups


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
