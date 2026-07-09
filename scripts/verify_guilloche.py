import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from PIL import Image

from src.ml.dataset import build_transform
from src.ml.model import SiameseEmbedder
from src.preprocessing.crop import crop_named
from src.preprocessing.layout import load_layout, resolve_layout_path
from src.preprocessing.localize import detect_corners
from src.preprocessing.normalize import normalize_crop
from src.preprocessing.rectify import rectify

_IMG_EXTS = {".jpg", ".jpeg", ".png"}


def raw_to_crop(path: Path, region: str = "guilloche",
                save_dir: Path | None = None) -> np.ndarray | None:
    """Raw photo -> training-matched grayscale+CLAHE 256 crop (None if no card)."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    layout = load_layout(resolve_layout_path(path))
    card = layout.get("card", {})
    try:
        corners = detect_corners(img)
    except RuntimeError:
        return None
    warped = rectify(img, corners, card.get("width_px", 1012), card.get("height_px", 638))
    try:
        g = crop_named(warped, layout, region)
    except (ValueError, KeyError):
        return None
    crop = normalize_crop(g, out_size=(256, 256))
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f"{path.stem}_guilloche.png"), crop)
    return crop


def embed(model, crop_gray: np.ndarray, tf, device: str) -> torch.Tensor:
    pil = Image.fromarray(crop_gray).convert("RGB")
    x = tf(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(x).cpu().squeeze(0)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Giyoş doğrulama (referans mesafesi)")
    p.add_argument("--reference", required=True, help="Gerçek referans ham foto")
    p.add_argument("--image", action="append", default=[], help="Test ham foto (çoklu)")
    p.add_argument("--image-dir", default=None, help="Test klasörü")
    p.add_argument("--model", default="models/guilloche_siamese.pt")
    p.add_argument("--region", default="guilloche")
    p.add_argument("--save-dir", default="data/interim/guilloche_tr")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    model = SiameseEmbedder(embedding_dim=ckpt.get("embedding_dim", 128)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tf = build_transform(train=False)
    save_dir = Path(args.save_dir)

    ref_path = Path(args.reference)
    ref_crop = raw_to_crop(ref_path, args.region, save_dir)
    if ref_crop is None:
        print(f"! Referans crop üretilemedi: {ref_path}")
        sys.exit(1)
    ref_emb = embed(model, ref_crop, tf, device)

    jobs: list[Path] = [Path(p) for p in args.image]
    if args.image_dir:
        jobs += [f for f in sorted(Path(args.image_dir).iterdir())
                 if f.suffix.lower() in _IMG_EXTS]
    jobs = [j for j in jobs if j.resolve() != ref_path.resolve()]

    print(f"referans: {ref_path.name}  (model={Path(args.model).name}, holdout={ckpt.get('holdout')})")
    print(f"{'foto':24s} | benzerlik(cos) | crop?")
    for path in jobs:
        crop = raw_to_crop(path, args.region, save_dir)
        if crop is None:
            print(f"{path.stem:24s} |       -        | crop YOK (kart bulunamadı)")
            continue
        sim = float(ref_emb @ embed(model, crop, tf, device))
        print(f"{path.stem:24s} |     {sim:+.3f}     | ok")


if __name__ == "__main__":
    main()
