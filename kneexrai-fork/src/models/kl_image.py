"""Image-only ConvNeXt classifier for KL grade prediction."""

import timm
import torch
import torch.nn as nn
from omegaconf import DictConfig


class ImageOnlyKLClassifier(nn.Module):
    """ConvNeXt image-only KL classifier.

    This keeps the ``image_encoder`` attribute name used by the SAE tooling while
    removing the handcrafted feature-fusion branch from the hybrid Path B model.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()

        self.image_encoder = timm.create_model(
            cfg.backbone,
            pretrained=cfg.pretrained,
            num_classes=0,
            in_chans=cfg.in_channels,
        )
        img_dim = self.image_encoder.num_features

        if cfg.get("gradient_checkpointing", False):
            self.image_encoder.set_grad_checkpointing(True)

        self.classifier = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(img_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    @property
    def backbone(self) -> nn.Module:
        """Expose a backbone alias for shared optimizer grouping helpers."""
        return self.image_encoder

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        img_feat = self.image_encoder(image)
        return self.classifier(img_feat)

    def freeze_backbone(self) -> None:
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = True
