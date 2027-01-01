"""Image augmentation: turning clean renders into documents that look scanned.

A perfectly rendered PDF page teaches the model nothing about the photograph a
user will actually upload. These transforms close part of that gap - rotation,
perspective, blur, shadow, noise, JPEG artefacts - and Albumentations keeps the
bounding boxes in step with the geometry.

One rule: **never flip**. A horizontally flipped invoice is mirrored text,
which does not exist in the wild, and training on it actively hurts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

#: Severity presets. "scan" imitates a flatbed; "photo" imitates a phone in a
#: badly lit office, which is the hard case.
PRESETS = ("clean", "scan", "photo", "thermal")


def build_pipeline(preset: str = "photo", seed: int | None = None):
    """Albumentations pipeline for one severity preset."""
    try:
        import albumentations as A
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "Augmentation needs the 'cv' extra: pip install 'invoiceiq[cv]'"
        ) from exc

    common = {
        "bbox_params": A.BboxParams(
            format="pascal_voc", label_fields=["labels"], min_visibility=0.3
        ),
        # Albumentations 2.x draws from a generator owned by Compose. Seeding
        # `random` or `numpy.random` does not touch it, so the seed has to be
        # handed over here or it does nothing whatsoever.
        "seed": seed,
    }

    if preset == "clean":
        return A.Compose([A.NoOp()], **common)

    if preset == "scan":
        return A.Compose(
            [
                A.Rotate(limit=2, border_mode=0, fill=(255, 255, 255), p=0.7),
                A.RandomBrightnessContrast(0.12, 0.12, p=0.5),
                A.GaussNoise(std_range=(0.009, 0.020), p=0.4),
                A.ImageCompression(quality_range=(70, 95), p=0.5),
            ],
            **common,
        )

    if preset == "thermal":
        # Faded thermal receipts: low contrast, vertical streaks, heavy blur.
        return A.Compose(
            [
                A.Rotate(limit=3, border_mode=0, fill=(255, 255, 255), p=0.6),
                A.RandomBrightnessContrast(brightness_limit=(-0.1, 0.35),
                                           contrast_limit=(-0.45, -0.1), p=0.9),
                A.MotionBlur(blur_limit=(3, 9), p=0.6),
                A.GaussNoise(std_range=(0.012, 0.028), p=0.5),
                A.ImageCompression(quality_range=(40, 75), p=0.7),
            ],
            **common,
        )

    # "photo": the full set. Perspective and shadow are what the preprocessing
    # stage is built to undo, so they must appear in training.
    return A.Compose(
        [
            A.Perspective(scale=(0.02, 0.06), keep_size=True, fill=(255, 255, 255), p=0.7),
            A.Rotate(limit=5, border_mode=0, fill=(255, 255, 255), p=0.8),
            A.RandomBrightnessContrast(0.25, 0.25, p=0.8),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2),
                           shadow_dimension=5, p=0.5),
            A.OneOf([A.MotionBlur(blur_limit=7), A.GaussianBlur(blur_limit=(3, 7))], p=0.6),
            A.GaussNoise(std_range=(0.012, 0.030), p=0.5),
            A.ImageCompression(quality_range=(45, 90), p=0.8),
        ],
        **common,
    )


def augment_sample(
    image, boxes: list[list[int]], labels: list[str], preset: str = "photo", seed: int | None = None
):
    """Augment one page and its word boxes together.

    ``image`` is an RGB numpy array, ``boxes`` are pascal_voc
    ``[x1, y1, x2, y2]``. Returns ``(image, boxes, labels)`` - boxes that fall
    outside the frame are dropped, with their labels, which is why the labels
    come back too.
    """

    pipeline = build_pipeline(preset, seed)

    clipped: list[list[int]] = []
    kept_labels: list[str] = []
    height, width = image.shape[:2]
    for box, label in zip(boxes, labels, strict=True):
        x1, y1, x2, y2 = box
        x1, x2 = max(0, min(x1, width - 1)), max(1, min(x2, width))
        y1, y2 = max(0, min(y1, height - 1)), max(1, min(y2, height))
        if x2 > x1 and y2 > y1:
            clipped.append([x1, y1, x2, y2])
            kept_labels.append(label)

    result = pipeline(image=image, bboxes=clipped, labels=kept_labels)
    return (
        result["image"],
        [[int(v) for v in box] for box in result["bboxes"]],
        list(result["labels"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="directory of page images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=PRESETS, default="photo")
    parser.add_argument("--copies", type=int, default=1, help="augmented copies per page")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    import numpy as np
    from PIL import Image

    args.output.mkdir(parents=True, exist_ok=True)
    pages = sorted(p for p in args.input.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    written = 0

    for page in pages:
        array = np.array(Image.open(page).convert("RGB"))
        for copy in range(args.copies):
            augmented, _, _ = augment_sample(
                array, [], [], preset=args.preset, seed=args.seed + copy
            )
            out_path = args.output / f"{page.stem}_{args.preset}{copy}.jpg"
            Image.fromarray(augmented).save(out_path, quality=88)
            written += 1

    print(f"Wrote {written} augmented pages to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
