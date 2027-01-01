"""Image augmentation presets.

These transforms shape what a model learns about scanned pages, and they fail
quietly: Albumentations warns about an unknown argument and then uses its own
default, so a severity can be silently ignored for as long as nobody looks.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synth"))

pytest.importorskip("albumentations")
pytest.importorskip("numpy")

from augment import PRESETS, augment_sample, build_pipeline  # noqa: E402

BOXES = [[40, 50, 300, 75], [380, 50, 560, 75], [40, 700, 200, 725]]
LABELS = ["B-VENDOR_NAME", "B-INVOICE_NO", "B-TOTAL"]


def page():
    import numpy as np

    image = np.full((842, 595, 3), 255, dtype="uint8")
    image[50:75, 40:300] = 30  # some "text"
    return image


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_runs_and_keeps_boxes_in_step(preset):
    image, boxes, labels = augment_sample(page(), BOXES, LABELS, preset=preset, seed=7)

    assert image.dtype.name == "uint8"
    assert image.ndim == 3
    assert len(boxes) == len(labels)
    assert all(len(box) == 4 for box in boxes)
    assert all(x2 > x1 and y2 > y1 for x1, y1, x2, y2 in boxes)


@pytest.mark.parametrize("preset", PRESETS)
def test_no_preset_passes_an_argument_albumentations_ignores(preset, recwarn):
    """Regression: `quality_lower`, `var_limit`, `value` and
    `num_shadows_lower` were all renamed in Albumentations 2.x. Passing the old
    names is not an error - the library warns and falls back to its defaults -
    so every severity in every preset was being silently ignored."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build_pipeline(preset, seed=7)  # must not raise


@pytest.mark.parametrize("preset", [p for p in PRESETS if p != "clean"])
def test_rotation_fills_the_margin_white_not_black(preset):
    """The defect this guards: `value=(255, 255, 255)` was dropped, so rotated
    pages were filled BLACK - teaching a document model exactly the wrong thing
    about margins."""
    import albumentations as A

    rotates = [t for t in build_pipeline(preset).transforms if isinstance(t, A.Rotate)]
    assert rotates, f"{preset} should rotate"
    for rotate in rotates:
        fill = getattr(rotate, "fill", None)
        assert fill is not None, "rotation must specify a fill colour"
        values = fill if isinstance(fill, (tuple, list)) else (fill,)
        assert all(v >= 250 for v in values), f"{preset} fills margins with {fill}"


def test_rotation_really_produces_white_corners():
    """Checked on pixels, not on the parameter: the argument could be accepted
    and still not applied."""
    import albumentations as A
    import numpy as np

    sheet = np.full((400, 300, 3), 255, dtype="uint8")
    sheet[150:250, 80:220] = 0
    rotated = A.Compose([A.Rotate(limit=(20, 20), border_mode=0, fill=(255, 255, 255), p=1.0)])(
        image=sheet
    )["image"]

    assert rotated[0:12, 0:12].mean() > 200


def test_nothing_is_ever_flipped():
    """A mirrored invoice does not exist in the wild and training on one
    actively hurts - the module says so, so it should be enforced."""
    import albumentations as A

    for preset in PRESETS:
        for transform in build_pipeline(preset).transforms:
            assert not isinstance(transform, (A.HorizontalFlip, A.VerticalFlip, A.Transpose)), (
                f"{preset} contains a flip"
            )


def test_clean_preset_leaves_the_page_alone():
    import numpy as np

    original = page()
    image, boxes, labels = augment_sample(original, BOXES, LABELS, preset="clean", seed=7)

    assert np.array_equal(image, original)
    assert labels == LABELS
    # Boxes round-trip through Albumentations' 0-1 normalisation even for a
    # no-op, so a coordinate can come back one pixel out. That is harmless for
    # a word box; silently shifting further would not be.
    for got, expected in zip(boxes, BOXES, strict=True):
        assert all(abs(a - b) <= 1 for a, b in zip(got, expected, strict=True)), (got, expected)


def test_boxes_outside_the_frame_are_dropped_with_their_labels():
    """Boxes and labels must stay aligned, or every label shifts by one."""
    boxes = [[40, 50, 300, 75], [10_000, 10_000, 10_050, 10_075]]
    labels = ["B-VENDOR_NAME", "B-TOTAL"]
    _, out_boxes, out_labels = augment_sample(page(), boxes, labels, preset="clean", seed=1)

    assert len(out_boxes) == len(out_labels)
    assert "B-VENDOR_NAME" in out_labels


def test_mismatched_boxes_and_labels_are_refused():
    """Silently zipping them short would misalign every label after the gap."""
    with pytest.raises(ValueError):
        augment_sample(page(), BOXES, LABELS[:1], preset="clean", seed=1)


def test_same_seed_gives_the_same_result():
    import numpy as np

    first = augment_sample(page(), BOXES, LABELS, preset="photo", seed=42)[0]
    second = augment_sample(page(), BOXES, LABELS, preset="photo", seed=42)[0]
    assert np.array_equal(first, second)
