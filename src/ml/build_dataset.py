import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from src.preprocessing.crop import crop_named
from src.preprocessing.layout import load_layout, resolve_layout_path
from src.preprocessing.localize import detect_corners
from src.preprocessing.normalize import normalize_crop
from src.preprocessing.rectify import rectify

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_dataset")

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _person_of(stem: str) -> str:
    return stem.split("_", 1)[0]


def process_country(
    country_dir: Path,
    crops_root: Path,
    region: str,
    per_person: int,
    floor: float,
    norm_size: tuple[int, int],
) -> tuple[int, int]:
    """Process one country folder; return (saved, total_frames)."""
    files = sorted(p for p in country_dir.iterdir()
                   if p.suffix.lower() in _IMG_EXTS)
    if not files:
        return 0, 0

    layout_path = resolve_layout_path(files[0])
    layout = load_layout(layout_path)
    card = layout.get("card", {})
    out_w = card.get("width_px", 1012)
    out_h = card.get("height_px", 638)

    per: dict[str, list] = defaultdict(list)
    localized = 0

    for f in files:
        image = cv2.imread(str(f))
        if image is None:
            continue
        try:
            corners = detect_corners(image)
        except RuntimeError:
            continue
        localized += 1
        warped = rectify(image, corners, out_width=out_w, out_height=out_h)
        try:
            g = crop_named(warped, layout, region)
        except (ValueError, KeyError):
            continue

        gray = g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        lap = _laplacian_var(gray)
        normalized = normalize_crop(g, out_size=norm_size)
        per[_person_of(f.stem)].append((lap, normalized, f.stem))

    out_dir = crops_root / country_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for person, items in sorted(per.items()):
        items.sort(key=lambda t: t[0], reverse=True)
        kept = [it for it in items if it[0] >= floor][:per_person]
        for lap, crop, stem in kept:
            cv2.imwrite(str(out_dir / f"{stem}_{region}.png"), crop)
            saved += 1
        logger.info(
            "  %s/kişi %s: %d kare → %d tutuldu (en keskin lap=%.0f)",
            country_dir.name, person, len(items), len(kept),
            items[0][0] if items else 0.0,
        )

    logger.info(
        "%s: %d/%d localize | %d crop kaydedildi (layout=%s)",
        country_dir.name, localized, len(files), saved, Path(layout_path).name,
    )
    return saved, len(files)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kişi bazlı en keskin giyoş crop dataset üretici")
    p.add_argument("--raw-dir", default="data/raw", help="Ham veri kökü")
    p.add_argument("--crops-dir", default="data/crops", help="Çıktı kökü")
    p.add_argument("--countries", nargs="*", default=None,
                   help="Sadece bu ülkeler (klasör adları). Boşsa hepsi.")
    p.add_argument("--region", default="guilloche",
                   help="Kırpılacak bölge: guilloche | microprint | hologram | ovi")
    p.add_argument("--per-person", type=int, default=15,
                   help="Kişi başına tutulacak en keskin kare sayısı (default 15)")
    p.add_argument("--floor", type=float, default=15.0,
                   help="Minimum Laplacian varyansı tabanı — altı elenir (default 15)")
    p.add_argument("--norm-size", nargs=2, type=int, metavar=("W", "H"),
                   default=[256, 256])
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    raw_dir = Path(args.raw_dir)
    crops_root = Path(args.crops_dir)

    country_dirs = sorted(d for d in raw_dir.iterdir() if d.is_dir())
    if args.countries:
        wanted = set(args.countries)
        country_dirs = [d for d in country_dirs if d.name in wanted]
    if not country_dirs:
        logger.error("İşlenecek ülke klasörü yok: %s", raw_dir)
        sys.exit(1)

    total_saved = total_frames = 0
    for d in country_dirs:
        saved, frames = process_country(
            d, crops_root, args.region, args.per_person, args.floor,
            tuple(args.norm_size),
        )
        total_saved += saved
        total_frames += frames

    logger.info("TAMAMLANDI: %d crop / %d ham kare (%d ülke)",
                total_saved, total_frames, len(country_dirs))


if __name__ == "__main__":
    main()
