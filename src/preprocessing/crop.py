import numpy as np


def crop_region(image: np.ndarray, region: dict) -> np.ndarray:
    """Crop an {x, y, w, h} region; raises ValueError if out of bounds."""
    x, y, w, h = int(region["x"]), int(region["y"]), int(region["w"]), int(region["h"])

    img_h, img_w = image.shape[:2]
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
        raise ValueError(f"ROI ({x}, {y}, {w}, {h}) out of bounds ({img_w}x{img_h})")
    if w == 0 or h == 0:
        raise ValueError("ROI size is zero")

    return image[y : y + h, x : x + w].copy()


def crop_named(image: np.ndarray, layout: dict, name: str) -> np.ndarray:
    """Crop a named region from the layout; raises KeyError if missing."""
    regions = layout.get("regions", {})
    if name not in regions:
        raise KeyError(f"region '{name}' not in layout: {sorted(regions)}")
    return crop_region(image, regions[name])


def crop_guilloche(image: np.ndarray, layout: dict) -> np.ndarray:
    return crop_named(image, layout, "guilloche")
