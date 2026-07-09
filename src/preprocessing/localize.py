import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_TURBO_LIB = Path(__file__).resolve().parents[2] / "libs" / "libturbojpeg.so.0"

_ID1_RATIO = 85.60 / 53.98
_RATIO_TOL = 0.25


def _patch_turbojpeg() -> None:
    """Point turbojpeg at the bundled .so so no system install is needed."""
    try:
        import turbojpeg  # noqa: PLC0415

        _orig = turbojpeg.TurboJPEG.__init__

        def _patched(self, lib_path=None):  # noqa: ANN001
            _orig(self, str(_TURBO_LIB))

        turbojpeg.TurboJPEG.__init__ = _patched
    except ImportError:
        pass


_patch_turbojpeg()

_ALIGNER = None


def _get_aligner():
    """Lazily build and cache one DocAligner (avoids per-frame model reload)."""
    global _ALIGNER
    if _ALIGNER is None:
        try:
            from docaligner import DocAligner  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError("DocAligner yok: pip install docaligner-docsaid") from exc
        _ALIGNER = DocAligner()
    return _ALIGNER


def detect_corners(image: np.ndarray) -> np.ndarray:
    """Detect the card's 4 corners [TL, TR, BR, BL] via multi-scale DocAligner retry."""
    aligner = _get_aligner()
    candidates: list[tuple[tuple, np.ndarray, str, int]] = []

    for view, offset, scale in _iter_views(image):
        label = f"offset={offset} scale={scale:.2f}"
        result = aligner(view)
        if result is None:
            continue

        pts_raw = np.array(result, dtype=np.float32).flatten()
        n = pts_raw.size // 2
        if n < 2:
            continue

        pts = pts_raw.reshape(n, 2)
        pts_orig = pts / scale + np.array(offset, dtype=np.float32)

        quad: Optional[np.ndarray] = None
        if n == 4:
            quad = _order_corners(pts_orig)
        elif n == 3:
            quad = _recover_fourth_corner(pts_orig)
        elif n == 2:
            quad = _recover_from_two_corners(pts_orig, image.shape)

        if quad is None or not _is_plausible_quad(quad, image.shape):
            continue

        area = _quad_area(quad)
        src_penalty = 0 if n == 4 else (1 if n == 3 else 2)
        rank = (src_penalty, -area)
        candidates.append((rank, quad, label, n))

    if not candidates:
        raise RuntimeError("Kart tespit edilemedi")

    candidates.sort(key=lambda x: x[0])
    _, best_corners, best_label, best_n = candidates[0]

    logger.info(
        "Localize OK — en iyi strateji: %s | kaynak=%d nokta (toplam %d aday)",
        best_label, best_n, len(candidates),
    )
    return best_corners


def _iter_views(image: np.ndarray):
    """Yield (view, offset, scale): original, center 80/60% crops, resized 900/700px."""
    h, w = image.shape[:2]

    yield image, (0, 0), 1.0

    for ratio in (0.80, 0.60):
        ch, cw = int(h * ratio), int(w * ratio)
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        crop = image[y0:y0 + ch, x0:x0 + cw]
        yield crop, (x0, y0), 1.0

    for max_dim in (900, 700):
        s = min(1.0, max_dim / max(h, w))
        if s >= 1.0:
            continue
        resized = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        yield resized, (0, 0), s


def _quad_area(corners: np.ndarray) -> float:
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * abs(
        np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    )


def _is_plausible_quad(corners: np.ndarray, image_shape: tuple) -> bool:
    """Perspective-tolerant card check: convexity + min area + bounds (no ratio)."""
    img_h, img_w = image_shape[:2]

    signs = []
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        c = corners[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross)
    signs = np.array(signs)
    if not (np.all(signs > 0) or np.all(signs < 0)):
        return False

    if _quad_area(corners) < 0.005 * (img_w * img_h):
        return False

    margin = 0.10 * max(img_w, img_h)
    if (
        corners[:, 0].min() < -margin or corners[:, 0].max() > img_w + margin
        or corners[:, 1].min() < -margin or corners[:, 1].max() > img_h + margin
    ):
        return False

    return True


def _recover_fourth_corner(pts: np.ndarray) -> Optional[np.ndarray]:
    """Recover the 4th corner (D = A + C - B), picking the ID-1-ratio best fit."""
    best_pts = None
    best_score = float("inf")

    for i in range(3):
        b = pts[i]
        others = pts[[j for j in range(3) if j != i]]
        a, c = others[0], others[1]
        d = a + c - b

        quad = np.array([a, b, c, d], dtype=np.float32)
        ordered = _order_corners(quad)

        tl, tr, br, bl = ordered
        w = float(np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
        h = float(np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
        if h < 1e-3:
            continue

        ratio = w / h
        score = min(abs(ratio - _ID1_RATIO), abs(ratio - 1.0 / _ID1_RATIO))
        if score < best_score:
            best_score = score
            best_pts = ordered

    if best_score > _RATIO_TOL:
        return None

    return best_pts


def _recover_from_two_corners(
    pts: np.ndarray, image_shape: tuple
) -> Optional[np.ndarray]:
    """Estimate 4 corners from 2 using the ID-1 ratio and image bounds."""
    img_h, img_w = image_shape[:2]
    p0, p1 = pts[0], pts[1]

    center = (p0 + p1) / 2.0
    diag = float(np.linalg.norm(p1 - p0))
    if diag < 10:
        return None

    diag_vec = p1 - p0
    diag_angle = np.arctan2(diag_vec[1], diag_vec[0])

    for ratio in (_ID1_RATIO, 1.0 / _ID1_RATIO):
        h_card = diag / np.sqrt(1 + ratio ** 2)
        w_card = h_card * ratio
        card_angle = diag_angle - np.arctan2(h_card, w_card)

        cos_a, sin_a = np.cos(card_angle), np.sin(card_angle)
        hw, hh = w_card / 2, h_card / 2

        tl = center + np.array([-hw * cos_a + hh * sin_a, -hw * sin_a - hh * cos_a])
        tr = center + np.array([ hw * cos_a + hh * sin_a,  hw * sin_a - hh * cos_a])
        br = center + np.array([ hw * cos_a - hh * sin_a,  hw * sin_a + hh * cos_a])
        bl = center + np.array([-hw * cos_a - hh * sin_a, -hw * sin_a + hh * cos_a])

        quad = np.array([tl, tr, br, bl], dtype=np.float32)
        margin = 20
        if (
            quad[:, 0].min() > -margin and quad[:, 0].max() < img_w + margin
            and quad[:, 1].min() > -margin and quad[:, 1].max() < img_h + margin
        ):
            return _order_corners(quad)

    return None


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points into [TL, TR, BR, BL]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect
