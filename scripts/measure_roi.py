#!/usr/bin/env python
"""Interactive ROI tool: drag a box on a rectified card, print x/y/w/h for the layout yaml.

Keys: drag = select, 'r' = reset, 'c' = print coords, 'q' = quit.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_drawing = False
_start = (-1, -1)
_rect = (0, 0, 0, 0)
_clone = None


def _mouse_cb(event, x, y, flags, param):
    global _drawing, _start, _rect, _clone, _img

    if event == cv2.EVENT_LBUTTONDOWN:
        _drawing = True
        _start = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and _drawing:
        _img = _clone.copy()
        cv2.rectangle(_img, _start, (x, y), (0, 255, 255), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        _drawing = False
        x0, y0 = min(_start[0], x), min(_start[1], y)
        x1, y1 = max(_start[0], x), max(_start[1], y)
        _rect = (x0, y0, x1 - x0, y1 - y0)
        cv2.rectangle(_img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        print(f"\n  x: {x0}\n  y: {y0}\n  w: {x1 - x0}\n  h: {y1 - y0}")
        print("  ↑ tur.yaml'a kopyalayabilirsin\n")


def main():
    global _clone, _img

    if len(sys.argv) < 2:
        print("Kullanım: python scripts/measure_roi.py <rectified_image>")
        sys.exit(1)

    path = sys.argv[1]
    _img = cv2.imread(path)
    if _img is None:
        print(f"Görüntü okunamadı: {path}")
        sys.exit(1)

    _clone = _img.copy()

    cv2.namedWindow("ROI Seç", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("ROI Seç", _mouse_cb)
    print("\nSol tık + sürükle ile bölgeyi seç. 'q' ile çık.\n")

    while True:
        cv2.imshow("ROI Seç", _img)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            _img = _clone.copy()
            print("Seçim sıfırlandı.")
        elif key == ord("c"):
            x, y, w, h = _rect
            print(f"\n  x: {x}\n  y: {y}\n  w: {w}\n  h: {h}\n")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
