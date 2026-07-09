from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from src.preprocessing.crop import crop_named
from src.preprocessing.localize import detect_corners
from src.preprocessing.normalize import normalize_crop
from src.preprocessing.quality import (
    QualityStatus,
    check_card_size,
    check_sharpness,
)
from src.preprocessing.rectify import rectify


@dataclass
class PipelineResult:
    status: QualityStatus
    reason: str = ""

    crop: Optional[np.ndarray] = None
    region: str = "guilloche"
    rectified: Optional[np.ndarray] = None
    corners: Optional[np.ndarray] = None

    laplacian_variance: float = -1.0

    @property
    def ok(self) -> bool:
        return self.status == QualityStatus.OK

    @property
    def guilloche_crop(self) -> Optional[np.ndarray]:
        return self.crop


def run(
    image_path: str | Path,
    layout_path: str | Path = "configs/layouts/tur.yaml",
    region: str = "guilloche",
    normalize_size: tuple[int, int] = (256, 256),
    save_debug: bool = False,
    debug_dir: str | Path = "data/interim",
) -> PipelineResult:
    """Run the full preprocessing pipeline on a single image for one region."""
    image_path = Path(image_path)
    debug_dir = Path(debug_dir)
    stem = image_path.stem

    def _save(name: str, img: np.ndarray) -> None:
        if not save_debug:
            return
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"{stem}_{name}.jpg"), img)

    image = cv2.imread(str(image_path))
    if image is None:
        return PipelineResult(
            status=QualityStatus.RETRY,
            reason=f"Görüntü okunamadı: {image_path}",
        )

    with open(layout_path, "r", encoding="utf-8") as f:
        layout = yaml.safe_load(f)

    qcfg = layout.get("quality", {})
    card_cfg = layout.get("card", {})

    out_w = card_cfg.get("width_px", 1012)
    out_h = card_cfg.get("height_px", 638)
    min_lap = qcfg.get("min_laplacian_variance", 80.0)
    min_card_w = qcfg.get("min_card_width_px", 400.0)

    try:
        corners = detect_corners(image)
    except RuntimeError as e:
        return PipelineResult(
            status=QualityStatus.RETRY,
            reason=str(e),
        )

    size_check = check_card_size(corners, min_card_width_px=min_card_w)
    if not size_check.ok:
        return PipelineResult(
            status=size_check.status,
            reason=size_check.reason,
            corners=corners,
        )

    warped = rectify(image, corners, out_width=out_w, out_height=out_h)
    _save("2_rectified", warped)

    try:
        g_crop = crop_named(warped, layout, region)
    except (ValueError, KeyError) as e:
        return PipelineResult(
            status=QualityStatus.RETRY,
            reason=str(e),
            region=region,
            corners=corners,
            rectified=warped,
        )

    _save("3_crop_raw", g_crop)

    region_cfg = layout["regions"][region]
    do_quality = bool(region_cfg.get("quality_gate", True))
    do_normalize = bool(region_cfg.get("normalize", True))

    laplacian_var = -1.0
    if do_quality:
        sharp_check = check_sharpness(g_crop, min_laplacian_variance=min_lap)
        laplacian_var = sharp_check.laplacian_variance
        if not sharp_check.ok:
            return PipelineResult(
                status=sharp_check.status,
                reason=sharp_check.reason,
                region=region,
                corners=corners,
                rectified=warped,
                laplacian_variance=laplacian_var,
            )

    if do_normalize:
        out_crop = normalize_crop(g_crop, out_size=normalize_size)
        _save("4_normalized", out_crop)
    else:
        out_crop = g_crop

    return PipelineResult(
        status=QualityStatus.OK,
        crop=out_crop,
        region=region,
        rectified=warped,
        corners=corners,
        laplacian_variance=laplacian_var,
    )
