
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src.scoring.microprint_vlm import (
    DEFAULT_MODEL,
    score_against_reference,
)

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _suspect_crop(args: argparse.Namespace, path: Path, is_crop: bool):
    if is_crop:
        img = cv2.imread(str(path))
        if img is None:
            print(f"  ! Crop okunamadı: {path}")
        return img
    from src.preprocessing.layout import resolve_layout_path
    from src.preprocessing.pipeline import run

    layout_path = resolve_layout_path(path, layouts_dir=args.layouts_dir, explicit=args.layout)
    result = run(image_path=path, layout_path=layout_path, region=args.region)
    if not result.ok:
        print(f"  ! Pipeline crop üretemedi ({path.name}): {result.reason}")
        return None
    return result.crop


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mikro yazı doğrulama (referans-tabanlı VLM)")
    g = p.add_argument_group("girdi (biri gerekli)")
    g.add_argument("--image", help="Ham kart fotoğrafı")
    g.add_argument("--image-dir", help="Ham kart klasörü")
    g.add_argument("--crop", help="Hazır mikro yazı crop'u")

    p.add_argument("--reference", default="configs/references/microprint_tur.png",
                   help="Gerçek referans crop (native)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF vision modeli")
    p.add_argument("--upscale", type=int, default=6, help="VLM'e vermeden önce büyütme katı")
    p.add_argument("--region", default="microprint", help="--image ile kullanılacak bölge")
    p.add_argument("--layout", default=None)
    p.add_argument("--layouts-dir", default="configs/layouts")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    reference = cv2.imread(args.reference)
    if reference is None:
        print(f"! Referans okunamadı: {args.reference}")
        sys.exit(1)

    jobs: list[tuple[Path, bool]] = []
    if args.crop:
        jobs.append((Path(args.crop), True))
    elif args.image:
        jobs.append((Path(args.image), False))
    elif args.image_dir:
        jobs = [(f, False) for f in sorted(Path(args.image_dir).iterdir())
                if f.suffix.lower() in _IMG_EXTS]
    else:
        print("! Girdi yok: --image / --image-dir / --crop")
        sys.exit(1)

    for path, is_crop in jobs:
        crop = _suspect_crop(args, path, is_crop)
        if crop is None:
            continue
        res = score_against_reference(
            crop, reference, model=args.model, upscale=args.upscale,
        )
        pct = "-" if res.resemblance_percent is None else f"{res.resemblance_percent:3d}"
        print(f"{path.stem:24s} | benzerlik={pct}% | {res.verdict.upper():10s} | {res.reason}")


if __name__ == "__main__":
    main()
