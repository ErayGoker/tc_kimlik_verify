from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def iter_video_frames(
    video_path: str | Path,
    frame_stride: int = 1,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) taking every Nth frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    idx = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % frame_stride != 0:
                continue
            yield idx, frame
    finally:
        cap.release()


def video_info(video_path: str | Path) -> dict:
    """Return video metadata (fps, frame count, size)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    info = {
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info
