from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from src.preprocessing.crop import crop_named
from src.preprocessing.localize import detect_corners
from src.preprocessing.rectify import rectify
from src.preprocessing.video import iter_video_frames


@dataclass
class RectifiedFrame:
    index: int
    image: np.ndarray
    corners: np.ndarray


def detect_and_rectify(
    frame: np.ndarray,
    out_size: tuple[int, int] = (1012, 638),
) -> Optional[RectifiedFrame]:
    """Locate and rectify a card in one frame; None if not found."""
    try:
        corners = detect_corners(frame)
    except RuntimeError:
        return None
    warped = rectify(frame, corners, out_width=out_size[0], out_height=out_size[1])
    return RectifiedFrame(index=0, image=warped, corners=corners)


def iter_rectified_frames(
    video_path: str | Path,
    frame_stride: int = 2,
    out_size: tuple[int, int] = (1012, 638),
) -> Iterator[RectifiedFrame]:
    """Yield rectified full-card frames from a video (undetected frames skipped)."""
    for idx, frame in iter_video_frames(video_path, frame_stride):
        rf = detect_and_rectify(frame, out_size)
        if rf is not None:
            rf.index = idx
            yield rf


def iter_region_crops(
    video_path: str | Path,
    layout: dict,
    region: Optional[str],
    frame_stride: int = 2,
    out_size: tuple[int, int] = (1012, 638),
) -> Iterator[np.ndarray]:
    """Yield ROI crops from a video (region=None yields the full card)."""
    for rf in iter_rectified_frames(video_path, frame_stride, out_size):
        if region:
            try:
                yield crop_named(rf.image, layout, region)
            except (ValueError, KeyError):
                continue
        else:
            yield rf.image
