from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Label is CLASS only (genuine=1, copy=0); country/session are metadata for splitting.
CLASS_LABEL = {"gerçek": 1, "gercek": 1, "fotokopi": 0}
ALL_COUNTRIES = ["alb", "aze", "esp", "fin", "lva", "svk"]


def build_transform(train: bool, size: int = 256) -> T.Compose:
    """Eval transform; train adds flips + brightness/contrast (no hue: color is signal)."""
    aug = []
    if train:
        aug = [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.2),
        ]
    return T.Compose(
        [T.Resize((size, size)), *aug, T.ToTensor(),
         T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )


@dataclass
class Sample:
    path: Path
    label: int
    country: str
    session: str


def scan_samples(root: str | Path, countries: Sequence[str]) -> list[Sample]:
    """Scan root/{class}/{country}/*.png; session = first token of the filename."""
    root = Path(root)
    out: list[Sample] = []
    for cls_dir in root.iterdir():
        if not cls_dir.is_dir():
            continue
        label = CLASS_LABEL.get(cls_dir.name)
        if label is None:
            continue
        for country in countries:
            cdir = cls_dir / country
            if not cdir.is_dir():
                continue
            for f in sorted(cdir.glob("*.png")):
                session = f.name.split("_")[0]
                out.append(Sample(f, label, country, session))
    return out


class GuillocheCrops(Dataset):
    """Guilloche crop dataset; __getitem__ -> (image_tensor, label)."""

    def __init__(self, root: str | Path, countries: Sequence[str],
                 train: bool = False, size: int = 256) -> None:
        self.samples = scan_samples(root, countries)
        if not self.samples:
            raise RuntimeError(f"Crop bulunamadı: root={root} countries={countries}")
        self.tf = build_transform(train, size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        return self.tf(img), s.label

    @property
    def labels(self) -> list[int]:
        return [s.label for s in self.samples]

    def summary(self) -> str:
        n_real = sum(s.label == 1 for s in self.samples)
        n_fake = len(self.samples) - n_real
        countries = sorted({s.country for s in self.samples})
        return f"{len(self.samples)} crop (gerçek={n_real} fotokopi={n_fake}) ülke={countries}"
