from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from src.preprocessing.card_pipeline import iter_region_crops as _iter_rectified_frames

SHARP_MIN = 15.0
CENTER_FRAC = 0.5


@dataclass
class OVIResult:
    score: float
    verdict: str
    n_frames_used: int = 0
    sat_mean: float = 0.0
    per_frame_sat: list[float] = field(default_factory=list)


def _center_band(crop_bgr: np.ndarray) -> np.ndarray:
    h = crop_bgr.shape[0]
    y0 = int(h * (1 - CENTER_FRAC) / 2)
    y1 = int(h * (1 + CENTER_FRAC) / 2)
    return crop_bgr[y0:y1]


def _mean_saturation(band_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


def score_frames(
    crops: Iterable[np.ndarray],
    *,
    genuine_th: float = 20.0,
    min_frames: int = 5,
    sharp_min: float = SHARP_MIN,
) -> OVIResult:
    """Mean center-band saturation over sharp OVI crops; score >= genuine_th -> genuine."""
    sats: list[float] = []
    for k, crop in enumerate(crops):
        if k < min_frames:
            continue
        if crop is None or crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < sharp_min:
            continue
        sats.append(_mean_saturation(_center_band(crop)))

    if not sats:
        return OVIResult(score=0.0, verdict="fake", n_frames_used=0)

    score = float(np.mean(sats))
    verdict = "genuine" if score >= genuine_th else "fake"

    return OVIResult(
        score=score,
        verdict=verdict,
        n_frames_used=len(sats),
        sat_mean=score,
        per_frame_sat=sats,
    )


def score_video(
    video_path: str | Path,
    layout: dict,
    *,
    region: str = "ovi",
    frame_stride: int = 2,
    out_size: tuple[int, int] = (1012, 638),
    genuine_th: float = 20.0,
    min_frames: int = 5,
) -> OVIResult:
    """Score a card video (video -> ROI crops -> score_frames)."""
    crops = _iter_rectified_frames(video_path, layout, region, frame_stride, out_size)
    return score_frames(crops, genuine_th=genuine_th, min_frames=min_frames)
