import argparse
import logging
from pathlib import Path

from src.pipeline.verify import verify_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Birleşik belge doğrulama (ön/arka foto + ön/arka video)")
    p.add_argument("--front-image", help="Ön yüz foto (Giyoş)")
    p.add_argument("--back-image", help="Arka yüz foto (Mikro Yazı)")
    p.add_argument("--front-video", help="Ön yüz video (Hologram)")
    p.add_argument("--back-video", help="Arka yüz video (OVI)")
    p.add_argument("--name", default="document", help="Debug klasörü adı")
    p.add_argument("--layout", default="configs/layouts/tur.yaml")
    p.add_argument("--stride", type=int, default=2, help="Video'da her N. kare işlenir")
    p.add_argument("--skip-microprint", action="store_true",
                   help="Mikro yazı VLM adımını atla (ücretsiz/hızlı çalışma)")
    p.add_argument("--guilloche-model", default="models/guilloche_siamese.pt")
    p.add_argument("--guilloche-reference", default="configs/references/guilloche_tur.png")
    p.add_argument("--guilloche-th", type=float, default=0.55)
    p.add_argument("--microprint-reference", default="configs/references/microprint_tur.png")
    p.add_argument("--hologram-th", type=float, default=0.15)
    p.add_argument("--ovi-th", type=float, default=20.0)
    p.add_argument("--debug-dir", default=None,
                   help="Kesilen giyoş/mikro yazı crop'larını buraya kaydet "
                        "(varsayılan: data/interim/<name>)")
    p.add_argument("--no-debug", action="store_true", help="Debug crop kaydetmeyi kapat")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if not any([args.front_image, args.back_image, args.front_video, args.back_video]):
        raise SystemExit("En az bir girdi verin: --front-image/--back-image/--front-video/--back-video")

    if args.no_debug:
        debug_dir = None
    elif args.debug_dir:
        debug_dir = args.debug_dir
    else:
        debug_dir = Path("data/interim") / args.name

    report = verify_document(
        front_image=args.front_image,
        back_image=args.back_image,
        front_video=args.front_video,
        back_video=args.back_video,
        layout_path=args.layout,
        frame_stride=args.stride,
        guilloche_model_path=args.guilloche_model,
        guilloche_reference_path=args.guilloche_reference,
        guilloche_genuine_th=args.guilloche_th,
        microprint_reference_path=args.microprint_reference,
        run_microprint_vlm=not args.skip_microprint,
        hologram_genuine_th=args.hologram_th,
        ovi_genuine_th=args.ovi_th,
        debug_dir=debug_dir,
    )
    print()
    print(f"=== {args.name} — Doğrulama Sonucu ===")
    print("Girdiler:")
    print(report.inputs.summary())
    print()
    print(report.as_table())
    print()
    print("=" * 44)
    print(report.verdict_summary())
    print("=" * 44)
    if debug_dir is not None:
        print(f"\n(kesilen crop'lar: {debug_dir})")


if __name__ == "__main__":
    main()
