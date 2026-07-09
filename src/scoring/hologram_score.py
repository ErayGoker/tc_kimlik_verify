from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from src.preprocessing.card_pipeline import iter_region_crops as _iter_rectified_frames


class HologramChromaAccumulator:
    """Accumulate per-pixel chroma consistency across frames (MIDV-Holo baseline)."""

    def __init__(
        self,
        white_threshold: int = 240,
        s_t: float = 50.0,
        T: float = 100.0,
    ) -> None:
        self.white_threshold = white_threshold
        self.s_t = s_t
        self.T = T
        self.reset()

    def reset(self) -> None:
        self.C: Optional[np.ndarray] = None
        self.smax: Optional[np.ndarray] = None
        self.n: Optional[np.ndarray] = None
        self.i = -1
        self.h_percent = 0.0
        self.holo_map: Optional[np.ndarray] = None

    def _normalize_gray_world(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = img.astype(np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = gray <= self.white_threshold

        if mask.sum() == 0:
            return np.zeros_like(img), mask

        b_mean = np.mean(arr[:, :, 0][mask])
        g_mean = np.mean(arr[:, :, 1][mask])
        r_mean = np.mean(arr[:, :, 2][mask])
        global_mean = np.mean([b_mean, g_mean, r_mean])

        for c, m in enumerate((b_mean, g_mean, r_mean)):
            if m > 1e-6:
                arr[:, :, c] *= global_mean / m

        arr = np.clip(arr, 0, 255)
        arr[~mask] = 0
        return arr.astype(np.uint8), mask

    def apply(self, img: np.ndarray) -> float:
        """Process one frame; return the running hologram-presence ratio."""
        self.i += 1
        if self.C is None:
            h, w = img.shape[:2]
            self.C = np.zeros((h, w, 2), dtype=np.float64)
            self.smax = np.zeros((h, w), dtype=np.float64)
            self.n = np.zeros((h, w), dtype=np.float64)

        img_n, mask = self._normalize_gray_world(img)

        hsv_h = cv2.cvtColor(img_n, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.float64)
        s = (img_n.max(axis=2).astype(np.float64) - img_n.min(axis=2).astype(np.float64))

        self.smax = np.maximum(self.smax, s)
        self.smax[~mask] = 0

        ang = np.deg2rad(hsv_h * 2.0)
        self.C[:, :, 0][mask] += s[mask] * np.cos(ang[mask])
        self.C[:, :, 1][mask] += s[mask] * np.sin(ang[mask])
        self.n += mask

        n_min = self.i // 2
        valid = self.n > n_min

        C_f = self.C.copy()
        C_f[:, :, 0][valid] /= self.n[valid]
        C_f[:, :, 1][valid] /= self.n[valid]
        c_map = np.linalg.norm(C_f, axis=-1)

        smax_tmp = self.smax.copy()
        smax_tmp[~valid] = 0
        strong = smax_tmp > self.s_t

        I_no = np.full(strong.shape, 255.0)
        I_no[strong] = (c_map[strong] / smax_tmp[strong]) * 255.0
        no_holo_bin = I_no > self.T

        self.holo_map = strong & (~no_holo_bin)

        self.h_percent = no_holo_bin.sum() / no_holo_bin.size
        return 1.0 - self.h_percent


@dataclass
class HologramResult:
    score: float
    verdict: str
    n_frames_used: int
    per_frame: list[float] = field(default_factory=list)
    heatmap: Optional[np.ndarray] = None


def score_frames(
    crops: Iterable[np.ndarray],
    *,
    white_threshold: int = 240,
    s_t: float = 50.0,
    T: float = 100.0,
    genuine_th: float = 0.15,
    min_frames: int = 5,
) -> HologramResult:
    """Score a sequence of ROI crops; score >= genuine_th -> genuine."""
    acc = HologramChromaAccumulator(white_threshold=white_threshold, s_t=s_t, T=T)
    per_frame: list[float] = []
    heat: Optional[np.ndarray] = None

    for crop in crops:
        val = acc.apply(crop)
        if len(per_frame) >= min_frames and acc.holo_map is not None:
            m = acc.holo_map.astype(np.float64)
            heat = m if heat is None else heat + m
        per_frame.append(val)

    used = [v for k, v in enumerate(per_frame) if k >= min_frames]
    score = float(max(used)) if used else 0.0

    verdict = "genuine" if score >= genuine_th else "fake"

    heatmap_img = None
    if heat is not None and heat.max() > 0:
        heatmap_img = (heat / heat.max() * 255).astype(np.uint8)

    return HologramResult(
        score=score,
        verdict=verdict,
        n_frames_used=len(used),
        per_frame=per_frame,
        heatmap=heatmap_img,
    )


def score_video(
    video_path: str | Path,
    layout: dict,
    *,
    region: Optional[str] = None,
    frame_stride: int = 2,
    out_size: tuple[int, int] = (1012, 638),
    white_threshold: int = 240,
    s_t: float = 50.0,
    T: float = 100.0,
    genuine_th: float = 0.15,
    min_frames: int = 5,
) -> HologramResult:
    """Score a card video (video -> ROI crops -> score_frames)."""
    crops = _iter_rectified_frames(video_path, layout, region, frame_stride, out_size)
    return score_frames(
        crops, white_threshold=white_threshold, s_t=s_t, T=T,
        genuine_th=genuine_th, min_frames=min_frames,
    )
