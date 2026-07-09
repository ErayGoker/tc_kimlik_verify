
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.localize import _patch_turbojpeg  # noqa: F401

import cv2
import numpy as np

_COLORS = [
    (0,   255,   0),
    (0,   0,   255),
    (255, 165,   0),
    (255,   0, 255),
]
_LABELS = ["P0", "P1", "P2", "P3"]


def inspect_image(path: Path) -> None:
    from docaligner import DocAligner

    img = cv2.imread(str(path))
    if img is None:
        print(f"[HATA] Okunamadı: {path}")
        return

    aligner = DocAligner()
    result = aligner(img)

    overlay = img.copy()

    if result is None:
        n_pts = 0
        pts = []
        print(f"\n{path.name}: 0 nokta — kart hiç tespit edilemedi")
    else:
        raw = np.array(result, dtype=np.float32).flatten()
        n_pts = raw.size // 2
        pts = raw.reshape(n_pts, 2)
        print(f"\n{path.name}: {n_pts} nokta tespit edildi")
        for i, (x, y) in enumerate(pts):
            print(f"  P{i}: ({x:.1f}, {y:.1f})")

    if n_pts >= 2:
        poly = pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [poly], isClosed=(n_pts == 4), color=(0, 255, 0), thickness=3)

    for i, (x, y) in enumerate(pts):
        color = _COLORS[i % len(_COLORS)]
        cv2.circle(overlay, (int(x), int(y)), 12, color, -1)
        cv2.putText(overlay, _LABELS[i], (int(x) + 14, int(y) + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    h, w = overlay.shape[:2]
    scale = min(1.0, 1000 / max(h, w))
    thumb = cv2.resize(overlay, (int(w * scale), int(h * scale)))

    out_dir = Path("data/interim/inspect")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_pts{n_pts}.jpg"
    cv2.imwrite(str(out_path), thumb)
    print(f"  → {out_path}")


def main() -> None:
    if len(sys.argv) > 1:
        paths = [Path(sys.argv[1])]
    else:
        raw_dir = Path("data/raw")
        paths = sorted(
            p for p in raw_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

    if not paths:
        print("Görüntü bulunamadı.")
        return

    for p in paths:
        inspect_image(p)

    print("\nTüm overlay'ler data/interim/inspect/ altına kaydedildi.")


if __name__ == "__main__":
    main()
