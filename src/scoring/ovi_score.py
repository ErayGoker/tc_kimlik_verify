from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.preprocessing.card_pipeline import iter_region_crops as _iter_rectified_frames

SHARP_MIN = 15.0
CENTER_FRAC = 0.5
S_MIN = 40            # renkli piksel doygunluk tabanı
V_LO, V_HI = 40, 235  # aşırı karanlık/patlamış piksel elenir
MIN_COLORED_PX = 30
MIN_COLORED_FRAMES = 20  # az renkli kare -> güvenilmez hue_std (gerçekte >>60 kare olur)


@dataclass
class OVIResult:
    score: float          # temporal hue kayması (circular std, derece)
    verdict: str
    n_frames_used: int = 0
    hue_std: float = 0.0
    sat_mean: float = 0.0
    per_frame_hue: list[float] = field(default_factory=list)


def _center_band(crop_bgr: np.ndarray) -> np.ndarray:
    h = crop_bgr.shape[0]
    y0 = int(h * (1 - CENTER_FRAC) / 2)
    y1 = int(h * (1 + CENTER_FRAC) / 2)
    return crop_bgr[y0:y1]


def _frame_color(band_bgr: np.ndarray) -> "tuple[float, float] | None":
    """Weighted dominant hue (deg) and mean saturation over colored pixels; None if too few."""
    hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
    H = hsv[:, :, 0].astype(np.float64)
    S = hsv[:, :, 1].astype(np.float64)
    V = hsv[:, :, 2].astype(np.float64)
    mask = (S > S_MIN) & (V > V_LO) & (V < V_HI)
    if int(mask.sum()) < MIN_COLORED_PX:
        return None
    theta = np.deg2rad(H[mask] * 2.0)
    w = S[mask]
    vec = np.sum(w * np.exp(1j * theta)) / np.sum(w)
    hue = float(np.rad2deg(np.angle(vec)) % 360.0)
    return hue, float(S[mask].mean())


def _circular_std_deg(hues: list[float]) -> float:
    theta = np.deg2rad(np.asarray(hues))
    R = float(np.abs(np.mean(np.exp(1j * theta))))
    R = min(max(R, 1e-9), 1.0)
    return float(np.rad2deg(np.sqrt(-2.0 * np.log(R))))


def score_frames(
    crops: Iterable[np.ndarray],
    *,
    genuine_th: float = 6.0,
    min_frames: int = 5,
    sharp_min: float = SHARP_MIN,
) -> OVIResult:
    """Temporal hue shift of the OVI band; shift >= genuine_th -> genuine.

    Genuine OVI shifts hue as the card tilts (high spread). A print has no colour
    (few colored pixels -> fake); a screen replay shows a constant colour
    (saturated but near-zero hue spread -> fake).
    """
    hues: list[float] = []
    sats: list[float] = []
    for k, crop in enumerate(crops):
        if k < min_frames:
            continue
        if crop is None or crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < sharp_min:
            continue
        fc = _frame_color(_center_band(crop))
        if fc is None:
            continue
        hues.append(fc[0])
        sats.append(fc[1])

    if len(hues) < MIN_COLORED_FRAMES:
        return OVIResult(score=0.0, verdict="fake", n_frames_used=len(hues))

    hue_std = _circular_std_deg(hues)
    verdict = "genuine" if hue_std >= genuine_th else "fake"

    return OVIResult(
        score=hue_std,
        verdict=verdict,
        n_frames_used=len(hues),
        hue_std=hue_std,
        sat_mean=float(np.mean(sats)),
        per_frame_hue=hues,
    )


def score_video(
    video_path: str | Path,
    layout: dict,
    *,
    region: str = "ovi",
    frame_stride: int = 2,
    out_size: tuple[int, int] = (1012, 638),
    genuine_th: float = 6.0,
    min_frames: int = 5,
) -> OVIResult:
    """Score a card video (video -> ROI crops -> score_frames)."""
    crops = _iter_rectified_frames(video_path, layout, region, frame_stride, out_size)
    return score_frames(crops, genuine_th=genuine_th, min_frames=min_frames)
