
import argparse
import logging
import sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.layout import resolve_layout_path
from src.preprocessing.pipeline import run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_pipeline")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TC Kimlik Kartı Guilloche Preprocessing Pipeline")
    p.add_argument("input", help="Görüntü dosyası veya klasör yolu")
    p.add_argument("--layout", default=None,
                   help="Layout config'ini elle zorla (default: klasör adından otomatik çöz)")
    p.add_argument("--layouts-dir", default="configs/layouts",
                   help="Ülke bazlı layout klasörü (default: configs/layouts)")
    p.add_argument("--region", default="guilloche",
                   help="Kırpılacak bölge: guilloche | microprint | hologram | ovi")
    p.add_argument("--norm-size", nargs=2, type=int, metavar=("W", "H"), default=[256, 256],
                   help="Normalize edilmiş crop boyutu (default: 256 256)")
    p.add_argument("--debug", action="store_true", help="Ara adım görüntülerini kaydet")
    p.add_argument("--debug-dir", default="data/interim", help="Debug görüntü çıktı klasörü")
    p.add_argument("--crops-dir", default="data/crops", help="Normalize crop çıktı klasörü")
    return p.parse_args()


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _process_single(path: Path, root: Path, args: argparse.Namespace) -> bool:
    """Process one image; True on success. Layout resolved from folder name."""

    layout_path = resolve_layout_path(
        path, layouts_dir=args.layouts_dir, explicit=args.layout
    )
    logger.info("İşleniyor: %s  (layout=%s)", path, Path(layout_path).name)

    result = run(
        image_path=path,
        layout_path=layout_path,
        region=args.region,
        normalize_size=tuple(args.norm_size),
        save_debug=args.debug,
        debug_dir=args.debug_dir,
    )

    if result.ok:
        rel_parent = path.parent.relative_to(root) if root in path.parents else Path()
        crops_dir = Path(args.crops_dir) / rel_parent
        crops_dir.mkdir(parents=True, exist_ok=True)
        out_path = crops_dir / f"{path.stem}_{args.region}.png"
        cv2.imwrite(str(out_path), result.crop)
        logger.info("OK  | Laplacian=%.1f | Crop → %s", result.laplacian_variance, out_path)
        return True
    else:
        logger.warning("RETRY | %s | Sebep: %s", path.name, result.reason)
        return False


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)

    if input_path.is_file():
        paths = [input_path]
        root = input_path.parent
    elif input_path.is_dir():
        paths = sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in _IMG_EXTS
        )
        root = input_path
        if not paths:
            logger.error("Klasörde görüntü bulunamadı: %s", input_path)
            sys.exit(1)
    else:
        logger.error("Geçersiz input yolu: %s", input_path)
        sys.exit(1)

    ok_count = sum(_process_single(p, root, args) for p in paths)
    total = len(paths)
    logger.info("Tamamlandı: %d/%d başarılı", ok_count, total)

    if ok_count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
