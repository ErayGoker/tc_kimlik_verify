import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.preprocessing.card_pipeline import detect_and_rectify
from src.preprocessing.crop import crop_named
from src.preprocessing.layout import load_layout
from src.scoring import hologram_score, ovi_score

logger = logging.getLogger(__name__)


@dataclass
class DocumentInputs:
    front_image: Optional[Path] = None
    back_image: Optional[Path] = None
    front_video: Optional[Path] = None
    back_video: Optional[Path] = None

    def summary(self) -> str:
        def nm(p: Optional[Path]) -> str:
            return p.name if p else "— (yok)"
        return (
            f"  Ön foto  (Giyoş)     : {nm(self.front_image)}\n"
            f"  Arka foto(Mikro Yazı): {nm(self.back_image)}\n"
            f"  Ön video (Hologram)  : {nm(self.front_video)}\n"
            f"  Arka video(OVI)      : {nm(self.back_video)}"
        )


def _as_path(p: "str | Path | None") -> Optional[Path]:
    return Path(p) if p else None


@dataclass
class FeatureResult:
    name: str
    status: str              # "ok" | "no_input" | "no_detect" | "skipped" | "error"
    verdict: str = "uncertain"
    score: Optional[float] = None
    detail: str = ""


@dataclass
class VerificationReport:
    inputs: DocumentInputs
    guilloche: FeatureResult
    microprint: FeatureResult
    hologram: FeatureResult
    ovi: FeatureResult

    def as_table(self) -> str:
        rows = [self.guilloche, self.microprint, self.hologram, self.ovi]
        header = f"{'ÖZELLİK':12s} | {'SONUÇ':10s} | {'SKOR':>8s} | DETAY"
        lines = [header, "-" * len(header)]
        for r in rows:
            score_str = "-" if r.score is None else f"{r.score:.3f}"
            lines.append(f"{r.name:12s} | {r.verdict.upper():10s} | {score_str:>8s} | {r.detail}")
        return "\n".join(lines)

    def overall_verdict(self) -> str:
        """Fusion, security-first: any fake -> SAHTE; all genuine -> GERÇEK; else ŞÜPHELİ."""
        feats = [self.guilloche, self.microprint, self.hologram, self.ovi]
        scored = [f for f in feats if f.status == "ok"]
        verdicts = [f.verdict for f in scored]
        if any(v == "fake" for v in verdicts):
            return "SAHTE"
        if scored and all(v == "genuine" for v in verdicts):
            return "GERÇEK"
        return "ŞÜPHELİ"

    def verdict_summary(self) -> str:
        feats = [self.guilloche, self.microprint, self.hologram, self.ovi]
        n_gen = sum(f.verdict == "genuine" for f in feats if f.status == "ok")
        n_scored = sum(f.status == "ok" for f in feats)
        return (f"GENEL KARAR: {self.overall_verdict()}  "
                f"({n_gen}/{n_scored} özellik GENUINE, "
                f"doğrulanamayan: {n_scored - n_gen})")


def _save_debug(debug_dir: Optional[Path], name: str, img: np.ndarray) -> None:
    if debug_dir is None:
        return
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / name), img)


def _rectify_photo(image_path: Path,
                   out_size: tuple[int, int] = (1012, 638)) -> Optional[np.ndarray]:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    rf = detect_and_rectify(img, out_size)
    return None if rf is None else rf.image


def _score_guilloche_photo(
    image_path: Optional[Path],
    layout: dict,
    model_path: str,
    reference_path: str,
    genuine_th: float,
    debug_dir: Optional[Path] = None,
) -> FeatureResult:
    """Guilloche via Siamese similarity to a genuine reference (front photo)."""
    if image_path is None:
        return FeatureResult("Giyoş", "no_input", "n/a", detail="Ön foto verilmedi")
    if not Path(model_path).is_file():
        return FeatureResult("Giyoş", "skipped", "n/a", detail=f"Model yok: {model_path}")
    if not Path(reference_path).is_file():
        return FeatureResult("Giyoş", "error", detail=f"Referans yok: {reference_path}")

    card = _rectify_photo(image_path)
    if card is None:
        return FeatureResult("Giyoş", "no_detect", detail=f"Kart bulunamadı: {image_path.name}")
    try:
        crop = crop_named(card, layout, "guilloche")
    except (ValueError, KeyError) as e:
        return FeatureResult("Giyoş", "error", detail=f"Guilloche ROI kesilemedi: {e}")

    import torch
    from PIL import Image

    from src.ml.dataset import build_transform
    from src.ml.model import SiameseEmbedder
    from src.preprocessing.normalize import normalize_crop

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = SiameseEmbedder(embedding_dim=ckpt.get("embedding_dim", 128)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tf = build_transform(train=False)

    def embed(gray_crop: np.ndarray) -> "torch.Tensor":
        pil = Image.fromarray(gray_crop).convert("RGB")
        x = tf(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            return model(x).cpu().squeeze(0)

    ref_gray = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    norm_crop = normalize_crop(crop, out_size=(256, 256))
    sim = float(embed(ref_gray) @ embed(norm_crop))

    _save_debug(debug_dir, "guilloche_crop.png", crop)
    _save_debug(debug_dir, "guilloche_crop_norm.png", norm_crop)

    verdict = "genuine" if sim >= genuine_th else "fake"
    return FeatureResult(
        "Giyoş", "ok", verdict, sim,
        f"referansa benzerlik={sim:+.3f} (eşik={genuine_th:.2f}) — {image_path.name}",
    )


def _score_microprint_photo(
    image_path: Optional[Path],
    layout: dict,
    reference_path: str,
    run_vlm: bool,
    debug_dir: Optional[Path] = None,
) -> FeatureResult:
    """Microprint via reference-based VLM comparison (back photo)."""
    if image_path is None:
        return FeatureResult("Mikro Yazı", "no_input", "n/a", detail="Arka foto verilmedi")
    if not run_vlm:
        return FeatureResult("Mikro Yazı", "skipped", "n/a", detail="VLM adımı atlandı (--skip-microprint)")
    if not os.environ.get("HF_TOKEN"):
        return FeatureResult("Mikro Yazı", "skipped", "n/a", detail="HF_TOKEN ortam değişkeni yok")
    if not Path(reference_path).is_file():
        return FeatureResult("Mikro Yazı", "error", detail=f"Referans yok: {reference_path}")

    card = _rectify_photo(image_path)
    if card is None:
        return FeatureResult("Mikro Yazı", "no_detect", detail=f"Kart bulunamadı: {image_path.name}")
    try:
        crop = crop_named(card, layout, "microprint")
    except (ValueError, KeyError) as e:
        return FeatureResult("Mikro Yazı", "error", detail=f"Microprint ROI kesilemedi: {e}")

    _save_debug(debug_dir, "microprint_crop.png", crop)

    from src.scoring.microprint_vlm import score_against_reference

    reference = cv2.imread(str(reference_path))
    res = score_against_reference(crop, reference)
    if res.verdict == "error":
        return FeatureResult("Mikro Yazı", "error", detail=res.reason)

    pct = res.resemblance_percent
    return FeatureResult(
        "Mikro Yazı", "ok", res.verdict, float(pct) if pct is not None else None,
        f"benzerlik={pct}% ({image_path.name}) — {res.reason}",
    )


def _score_hologram_video(
    video_path: Optional[Path],
    layout: dict,
    genuine_th: float,
    frame_stride: int,
) -> FeatureResult:
    """Hologram via chroma incoherence over the front video."""
    if video_path is None:
        return FeatureResult("Hologram", "no_input", "n/a", detail="Ön video verilmedi")
    res = hologram_score.score_video(
        video_path, layout, region="hologram",
        frame_stride=frame_stride, genuine_th=genuine_th,
    )
    if res.n_frames_used == 0:
        return FeatureResult("Hologram", "no_detect", detail="Kart/ROI hiçbir karede bulunamadı")
    return FeatureResult(
        "Hologram", "ok", res.verdict, res.score,
        f"kroma-tutarsızlık={res.score:.3f} (eşik={genuine_th:.2f}, {res.n_frames_used} kare) — {video_path.name}",
    )


def _score_ovi_video(
    video_path: Optional[Path],
    layout: dict,
    genuine_th: float,
    frame_stride: int,
) -> FeatureResult:
    """OVI via center-band saturation over the back video."""
    if video_path is None:
        return FeatureResult("OVI", "no_input", "n/a", detail="Arka video verilmedi")
    res = ovi_score.score_video(
        video_path, layout, region="ovi",
        frame_stride=frame_stride, genuine_th=genuine_th,
    )
    if res.n_frames_used == 0:
        return FeatureResult("OVI", "no_detect", detail="Kart/ROI hiçbir karede bulunamadı")
    return FeatureResult(
        "OVI", "ok", res.verdict, res.score,
        f"OVI renklilik(doygunluk)={res.score:.1f} (eşik={genuine_th:.0f}, {res.n_frames_used} net kare) — {video_path.name}",
    )


def verify_document(
    *,
    front_image: "str | Path | None" = None,
    back_image: "str | Path | None" = None,
    front_video: "str | Path | None" = None,
    back_video: "str | Path | None" = None,
    layout_path: str | Path = "configs/layouts/tur.yaml",
    frame_stride: int = 2,
    guilloche_model_path: str = "models/guilloche_siamese.pt",
    guilloche_reference_path: str = "configs/references/guilloche_tur.png",
    guilloche_genuine_th: float = 0.55,
    microprint_reference_path: str = "configs/references/microprint_tur.png",
    run_microprint_vlm: bool = True,
    hologram_genuine_th: float = 0.15,
    ovi_genuine_th: float = 20.0,
    debug_dir: str | Path | None = None,
) -> VerificationReport:
    """Verify a document from explicit front/back photo + front/back video paths."""
    layout = load_layout(layout_path)
    inputs = DocumentInputs(
        front_image=_as_path(front_image),
        back_image=_as_path(back_image),
        front_video=_as_path(front_video),
        back_video=_as_path(back_video),
    )
    debug_path = Path(debug_dir) if debug_dir is not None else None

    logger.info("Girdi eşlemesi:\n%s", inputs.summary())

    guilloche = _score_guilloche_photo(
        inputs.front_image, layout, guilloche_model_path,
        guilloche_reference_path, guilloche_genuine_th, debug_path,
    )
    microprint = _score_microprint_photo(
        inputs.back_image, layout, microprint_reference_path,
        run_microprint_vlm, debug_path,
    )
    hologram = _score_hologram_video(
        inputs.front_video, layout, hologram_genuine_th, frame_stride,
    )
    ovi = _score_ovi_video(
        inputs.back_video, layout, ovi_genuine_th, frame_stride,
    )

    return VerificationReport(
        inputs=inputs, guilloche=guilloche, microprint=microprint,
        hologram=hologram, ovi=ovi,
    )
