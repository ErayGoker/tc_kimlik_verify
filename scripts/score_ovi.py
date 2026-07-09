
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.preprocessing.layout import resolve_layout_path
from src.scoring.ovi_score import score_video

_VID_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _debug_plot(video: Path, res, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 3))
    plt.plot(res.per_frame_sat, label="orta-bant doygunluk")
    plt.axhline(res.score, color="r", ls="--", label=f"ort={res.score:.1f}")
    plt.xlabel("kare"); plt.ylabel("doygunluk (S)"); plt.legend()
    plt.title(f"{video.stem} — {res.verdict} (sat_mean={res.score:.1f})")
    plt.tight_layout()
    plt.savefig(str(out_dir / f"{video.stem}_ovi_sat.png"), dpi=110)
    plt.close()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OVI renk-kayması skorlama")
    g = p.add_argument_group("girdi")
    g.add_argument("--video")
    g.add_argument("--video-dir")

    p.add_argument("--region", default="ovi", help="ROI adı; boşsa tüm kart")
    p.add_argument("--layout", default=None)
    p.add_argument("--layouts-dir", default="configs/layouts")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--genuine-th", type=float, default=20.0, help="ortalama doygunluk eşiği (gerçek≈31 / sahte≈9)")
    p.add_argument("--debug-dir", default="data/interim/ovi")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    region = args.region or None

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
        res = score_video(video, layout, region=region,
                          frame_stride=args.stride, genuine_th=args.genuine_th)
        _debug_plot(video, res, Path(args.debug_dir))
        print(f"{video.stem:20s} | doygunluk(sat_mean)={res.score:6.1f} "
              f"| {res.verdict.upper():9s} | {res.n_frames_used} net kare")


if __name__ == "__main__":
    main()
