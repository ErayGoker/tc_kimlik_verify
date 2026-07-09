import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SiameseEmbedder(nn.Module):
    """Frozen ResNet18 backbone + small L2-normalized embedding head."""

    def __init__(self, embedding_dim: int = 128, freeze_backbone: bool = True,
                 pretrained: bool = True) -> None:
        super().__init__()
        self.freeze_backbone = freeze_backbone

        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embedding_dim),
        )

    def train(self, mode: bool = True) -> "SiameseEmbedder":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()  # keep frozen BN stats fixed
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self.backbone(x)
        else:
            feat = self.backbone(x)
        emb = self.head(feat)
        return F.normalize(emb, p=2, dim=1)
