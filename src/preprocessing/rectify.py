import cv2
import numpy as np


def rectify(
    image: np.ndarray,
    corners: np.ndarray,
    out_width: int = 1012,
    out_height: int = 638,
) -> np.ndarray:
    """Perspective-warp a card ([TL, TR, BR, BL] corners) to a fixed size."""
    dst = np.array(
        [
            [0, 0],
            [out_width - 1, 0],
            [out_width - 1, out_height - 1],
            [0, out_height - 1],
        ],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    warped = cv2.warpPerspective(image, M, (out_width, out_height))
    return warped
