import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ml.dataset import ALL_COUNTRIES, GuillocheCrops
from src.ml.model import SiameseEmbedder


@torch.no_grad()
def _embed(model, loader, device):
    model.eval()
    embs, labels = [], []
    for x, y in loader:
        embs.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(embs), torch.cat(labels)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Giyoş modeli precision/recall/F1 değerlendirme")
    p.add_argument("--model", default="models/guilloche_siamese.pt")
    p.add_argument("--root", default="/home/eray/Desktop/crops")
    p.add_argument("--holdout", default=None, help="test ülkesi (varsayılan: ckpt'teki)")
    p.add_argument("--threshold", type=float, default=None,
                   help="sabit eşik; verilmezse en iyi F1 eşiği seçilir")
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    holdout = args.holdout or ckpt.get("holdout", "svk")
    dim = ckpt.get("embedding_dim", 128)
    train_countries = [c for c in ALL_COUNTRIES if c != holdout]

    model = SiameseEmbedder(embedding_dim=dim).to(device)
    model.load_state_dict(ckpt["model"])

    train_ds = GuillocheCrops(args.root, train_countries, train=False)
    test_ds = GuillocheCrops(args.root, [holdout], train=False)
    print(f"[proto] {train_ds.summary()}")
    print(f"[test ] holdout={holdout} | {test_ds.summary()}")

    tr_emb, tr_lbl = _embed(model, DataLoader(train_ds, batch_size=128,
                                              num_workers=args.num_workers), device)
    proto = tr_emb[tr_lbl == 1].mean(0)
    proto = proto / proto.norm()

    te_emb, te_lbl = _embed(model, DataLoader(test_ds, batch_size=128,
                                              num_workers=args.num_workers), device)
    sim = (te_emb @ proto).numpy()
    y = te_lbl.numpy()  # 1=gerçek, 0=fotokopi

    auc = roc_auc_score(y, sim) if len(np.unique(y)) > 1 else float("nan")

    if args.threshold is not None:
        thr = args.threshold
    else:
        thr, best_f1 = 0.0, -1.0
        for t in np.unique(sim):
            f1 = precision_recall_fscore_support(
                y, (sim >= t).astype(int), average="binary", zero_division=0)[2]
            if f1 > best_f1:
                best_f1, thr = f1, float(t)

    pred = (sim >= thr).astype(int)

    print(f"\n=== Giyoş modeli — holdout '{holdout}' değerlendirme ===")
    print(f"ROC-AUC        : {auc:.3f}")
    print(f"Seçilen eşik   : {thr:.4f} (benzerlik >= eşik -> gerçek)")
    print(f"Doğruluk       : {(pred == y).mean():.3f}")

    print("\nSınıflandırma raporu (0=fotokopi/sahte, 1=gerçek):")
    print(classification_report(y, pred, target_names=["fotokopi", "gerçek"],
                                digits=3, zero_division=0))

    print("Karışıklık matrisi (satır=gerçek etiket, sütun=tahmin):")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(f"                 tahmin=fotokopi  tahmin=gerçek")
    print(f"  gerçek=fotokopi   {cm[0,0]:>10d}    {cm[0,1]:>11d}")
    print(f"  gerçek=gerçek     {cm[1,0]:>10d}    {cm[1,1]:>11d}")

    # Sahtekâr yakalama (fotokopi=pozitif) perspektifi
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", pos_label=0, zero_division=0)
    print(f"\nFotokopi(sahte) yakalama: precision={p:.3f} recall={r:.3f} F1={f:.3f}")


if __name__ == "__main__":
    main()
