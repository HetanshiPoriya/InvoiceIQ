"""Image preprocessing for scans and phone photos.

A photo of an invoice on a desk is a perspective-distorted, unevenly lit,
slightly rotated picture of a page. OCR hates all three. In order:

1. find the sheet of paper and warp it flat (perspective transform)
2. straighten the small residual rotation (deskew) - 2 degrees of skew costs
   real accuracy because recognition models read horizontal strips
3. denoise, then CLAHE to even out shadows and phone-flash hotspots

The *original* image is kept: the review UI shows what the user uploaded, while
OCR reads the cleaned-up version.
"""

from __future__ import annotations

from invoiceiq.config import PreprocessSettings, get_settings
from invoiceiq.document import Page


def _require_cv():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "Preprocessing needs the 'cv' extra: pip install 'invoiceiq[cv]'"
        ) from exc
    return cv2, np


def pil_to_bgr(image):
    cv2, np = _require_cv()
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(array):
    cv2, _ = _require_cv()
    from PIL import Image

    return Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))


def order_corners(pts):
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    _, np = _require_cv()
    pts = np.asarray(pts, dtype="float32")
    ordered = np.zeros((4, 2), dtype="float32")
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    ordered[0] = pts[np.argmin(s)]  # smallest x+y
    ordered[2] = pts[np.argmax(s)]  # largest x+y
    ordered[1] = pts[np.argmin(d)]  # smallest y-x
    ordered[3] = pts[np.argmax(d)]
    return ordered


def four_point_transform(img_bgr, pts):
    """Map the four corners of the page onto a flat rectangle."""
    cv2, np = _require_cv()
    tl, tr, br, bl = order_corners(pts)
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 10 or height < 10:
        return img_bgr
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32"
    )
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype="float32"), dst)
    return cv2.warpPerspective(img_bgr, matrix, (width, height))


def find_page_quad(img_bgr, min_area_ratio: float = 0.30):
    """Largest four-sided contour that plausibly is the sheet of paper."""
    cv2, np = _require_cv()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = img_bgr.shape[0] * img_bgr.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > min_area_ratio * frame_area:
            return approx.reshape(4, 2)
    return None


def estimate_skew(gray, max_angle: float = 15.0) -> float:
    """Skew in degrees, from the minimum-area rectangle around the text pixels."""
    cv2, np = _require_cv()
    inverted = cv2.bitwise_not(gray)
    _, binary = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if coords.shape[0] < 50:
        return 0.0
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    # OpenCV reports the angle in (-90, 0]; fold it into a small correction.
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    return 0.0 if abs(angle) > max_angle else float(angle)


def rotate(img, angle: float):
    cv2, _ = _require_cv()
    if abs(angle) < 0.1:
        return img
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def enhance(img_bgr, cfg: PreprocessSettings):
    """Denoise + even out the lighting, returning a BGR image and the skew used."""
    cv2, np = _require_cv()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    angle = estimate_skew(gray) if cfg.deskew else 0.0
    if angle:
        gray = rotate(gray, angle)
    if cfg.denoise:
        gray = cv2.fastNlMeansDenoising(gray, h=10)
    if cfg.clahe:
        # CLAHE (local histogram equalisation) rescues shadowed corners without
        # blowing out the rest of the page the way global equalisation does.
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), angle


def preprocess_page(page: Page) -> Page:
    """Clean one page in place, keeping the original image for display.

    Digital PDF pages are already flat and clean, so they are left alone.
    """
    settings = get_settings()
    cfg = settings.preprocess
    if not cfg.enabled or page.has_text_layer:
        return page

    try:
        cv2, _ = _require_cv()
    except ImportError:
        return page  # degrade gracefully: OCR on the raw render still works

    page.original_image = page.image
    img = pil_to_bgr(page.image)

    if cfg.detect_page and page.source == "photo":
        quad = find_page_quad(img, cfg.min_page_area_ratio)
        if quad is not None:
            img = four_point_transform(img, quad)
            page.warped = True

    img, angle = enhance(img, cfg)
    page.rotation = angle
    page.image_bgr = img
    page.image = bgr_to_pil(img)
    page.width, page.height = page.image.width, page.image.height
    return page


def preprocess(pages: list[Page]) -> list[Page]:
    return [preprocess_page(p) for p in pages]
