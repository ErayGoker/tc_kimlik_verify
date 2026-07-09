
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import yaml

from src.preprocessing.layout import resolve_layout_path
from src.scoring.hologram_score import score_video

_VID_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _save_debug(video: Path, res, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if res.heatmap is not None:
        heat_color = cv2.applyColorMap(res.heatmap, cv2.COLORMAP_JET)
        cv2.imwrite(str(out_dir / f"{video.stem}_holo_heatmap.png"), heat_color)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 3))
        plt.plot(res.per_frame)
        plt.axhline(res.score, color="r", ls="--", label=f"max={res.score:.3f}")
        plt.xlabel("kare"); plt.ylabel("holo oranı"); plt.legend()
        plt.title(f"{video.stem} — {res.verdict}")
        plt.tight_layout()
        plt.savefig(str(out_dir / f"{video.stem}_holo_scores.png"), dpi=110)
        plt.close()
    except ImportError:
        pass


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hologram baseline skorlama")
    g = p.add_argument_group("girdi")
    g.add_argument("--video")
    g.add_argument("--video-dir")

    p.add_argument("--region", default=None, help="ROI adı; boşsa tüm kart (fulldoc)")
    p.add_argument("--layout", default=None)
    p.add_argument("--layouts-dir", default="configs/layouts")
    p.add_argument("--stride", type=int, default=2, help="her N. kare işlenir")
    p.add_argument("--genuine-th", type=float, default=0.15, help="gerçek eşiği (ön_gerçek/ön_sahte üstünden kalibre)")
    p.add_argument("--debug-dir", default="data/interim/holo")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.video:
        jobs = [Path(args.video)]
    elif args.video_dir:
        jobs = [f for f in sorted(Path(args.video_dir).iterdir())
                if f.suffix.lower() in _VID_EXTS]
    else:
        print("! Girdi yok: --video / --video-dir")
        sys.exit(1)

    for video in jobs:
        layout_path = resolve_layout_path(video, layouts_dir=args.layouts_dir, explicit=args.layout)
        layout = yaml.safe_load(open(layout_path))
        res = score_video(
            video, layout, region=args.region,
            frame_stride=args.stride, genuine_th=args.genuine_th,
        )
        _save_debug(video, res, Path(args.debug_dir))
        print(f"{video.stem:24s} | skor={res.score:.4f} | {res.verdict.upper():9s} "
              f"| {res.n_frames_used} kare | debug→{args.debug_dir}")


if __name__ == "__main__":
    main()
