import cv2
import numpy as np


def normalize_crop(
    crop: np.ndarray,
    out_size: tuple[int, int] = (256, 256),
    apply_clahe: bool = True,
    to_float: bool = False,
) -> np.ndarray:
    """Grayscale + resize + optional CLAHE; to_float=True returns [0,1] float32."""
    gray = _to_gray(crop)
    resized = cv2.resize(gray, out_size, interpolation=cv2.INTER_LANCZOS4)

    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        resized = clahe.apply(resized)

    if to_float:
        return (resized / 255.0).astype(np.float32)

    return resized


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
