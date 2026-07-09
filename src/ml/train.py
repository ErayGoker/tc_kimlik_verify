import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from pytorch_metric_learning import losses, miners, samplers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ml.dataset import ALL_COUNTRIES, GuillocheCrops
from src.ml.model import SiameseEmbedder


@torch.no_grad()
def _embed(model: SiameseEmbedder, loader: DataLoader, device: str):
    model.eval()
    embs, labels = [], []
    for x, y in loader:
        embs.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(embs), torch.cat(labels)


def evaluate(model, train_eval_loader, test_loader, device) -> dict:
    """AUC + best-threshold accuracy on the holdout via a genuine-prototype distance."""
    tr_emb, tr_lbl = _embed(model, train_eval_loader, device)
    proto = tr_emb[tr_lbl == 1].mean(0)
    proto = proto / proto.norm()

    te_emb, te_lbl = _embed(model, test_loader, device)
    sim = (te_emb @ proto).numpy()
    y = te_lbl.numpy()

    auc = roc_auc_score(y, sim) if len(np.unique(y)) > 1 else float("nan")
    best_acc = 0.0
    for t in np.unique(sim):
        acc = ((sim >= t).astype(int) == y).mean()
        best_acc = max(best_acc, acc)
    return {"auc": float(auc), "acc": float(best_acc)}


def train(
    root: str | Path,
    holdout: str = "svk",
    epochs: int = 20,
    batch_size: int = 64,
    embedding_dim: int = 128,
    lr: float = 1e-3,
    num_workers: int = 4,
    out_path: str | Path = "models/guilloche_siamese.pt",
    device: str | None = None,
) -> dict:
    """Train the guilloche Siamese with country-based holdout; save the best-AUC model."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_countries = [c for c in ALL_COUNTRIES if c != holdout]

    train_ds = GuillocheCrops(root, train_countries, train=True)
    train_eval_ds = GuillocheCrops(root, train_countries, train=False)
    test_ds = GuillocheCrops(root, [holdout], train=False)
    print(f"[train] {train_ds.summary()}")
    print(f"[test ] {test_ds.summary()}")

    m_per_class = batch_size // 2
    sampler = samplers.MPerClassSampler(
        train_ds.labels, m=m_per_class, batch_size=batch_size,
        length_before_new_iter=len(train_ds),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, drop_last=True)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=128, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=128, num_workers=num_workers)

    model = SiameseEmbedder(embedding_dim=embedding_dim).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = losses.ContrastiveLoss()
    miner = miners.MultiSimilarityMiner()

    best = {"auc": -1.0, "acc": 0.0, "epoch": -1}
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            emb = model(x)
            pairs = miner(emb, y)
            loss = loss_fn(emb, y, pairs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()

        metrics = evaluate(model, train_eval_loader, test_loader, device)
        print(f"epoch {ep:02d} | loss {running/len(train_loader):.4f} "
              f"| holdout={holdout} AUC {metrics['auc']:.3f} acc {metrics['acc']:.3f}")

        if metrics["auc"] > best["auc"]:
            best = {**metrics, "epoch": ep}
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "embedding_dim": embedding_dim,
                        "holdout": holdout, "metrics": metrics}, out_path)

    print(f"[best] epoch {best['epoch']} AUC {best['auc']:.3f} acc {best['acc']:.3f} → {out_path}")
    return best


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Giyoş Siamese contrastive eğitim")
    p.add_argument("--root", required=True, help="crops kök klasörü")
    p.add_argument("--holdout", default="svk", help="test için ayrılacak ülke")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", default="models/guilloche_siamese.pt")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    train(
        root=args.root, holdout=args.holdout, epochs=args.epochs,
        batch_size=args.batch_size, embedding_dim=args.embedding_dim,
        lr=args.lr, num_workers=args.num_workers, out_path=args.out,
    )


if __name__ == "__main__":
    main()
