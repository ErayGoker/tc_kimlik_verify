from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


class QualityStatus(str, Enum):
    OK = "OK"
    RETRY = "RETRY"


@dataclass
class QualityResult:
    status: QualityStatus
    laplacian_variance: float
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == QualityStatus.OK


def check_sharpness(
    image: np.ndarray,
    min_laplacian_variance: float = 80.0,
) -> QualityResult:
    """RETRY if Laplacian variance is below the blur threshold."""
    gray = _to_gray(image)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if lap_var < min_laplacian_variance:
        return QualityResult(
            status=QualityStatus.RETRY,
            laplacian_variance=lap_var,
            reason=(
                f"Görüntü çok bulanık (Laplacian varyansı={lap_var:.1f} < "
                f"eşik={min_laplacian_variance}). Daha yakın veya daha sabit çekin."
            ),
        )

    return QualityResult(status=QualityStatus.OK, laplacian_variance=lap_var)


def check_card_size(
    corners: np.ndarray,
    min_card_width_px: float = 400.0,
) -> QualityResult:
    """RETRY if the detected card's top-edge width is below the threshold."""
    width = float(np.linalg.norm(corners[1] - corners[0]))

    if width < min_card_width_px:
        return QualityResult(
            status=QualityStatus.RETRY,
            laplacian_variance=-1.0,
            reason=(
                f"Kart çok küçük görünüyor ({width:.0f}px < "
                f"min={min_card_width_px}px). Kamerayı yaklaştırın."
            ),
        )

    return QualityResult(status=QualityStatus.OK, laplacian_variance=-1.0)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
