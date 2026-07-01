"""PyTorch Lightning module for image-only KL classification."""

import numpy as np
import torch
from omegaconf import DictConfig

from src.losses.corn_loss import CORNLoss
from src.losses.soft_label import SoftLabelCELoss
from src.models.kl_image import ImageOnlyKLClassifier
from src.modules.base_module import BaseModule
from src.utils.metrics import quadratic_weighted_kappa


class KLImageModule(BaseModule):
    """Lightning module for an image-only ConvNeXt KL classifier."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.loss_type = str(cfg.model.get("loss_type", "soft_label")).lower()
        num_classes = int(cfg.model.num_classes)

        if self.loss_type == "corn":
            corn_cfg = cfg.model.copy()
            corn_cfg.num_classes = num_classes - 1
            self.model = ImageOnlyKLClassifier(corn_cfg)
            self.criterion = CORNLoss(num_classes=num_classes)
            self._num_classes = num_classes
        else:
            self.model = ImageOnlyKLClassifier(cfg.model)
            self.criterion = SoftLabelCELoss(num_classes=num_classes, sigma=0.5)
            self._num_classes = num_classes

        self.freeze_epochs = int(cfg.model.get("freeze_epochs", 10))
        self.val_preds: list[int] = []
        self.val_targets: list[int] = []

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)

    def _predict_from_logits(self, logits: torch.Tensor) -> np.ndarray:
        if self.loss_type == "corn":
            probs = torch.sigmoid(logits)
            return probs.round().sum(dim=1).long().clamp(0, self._num_classes - 1).cpu().numpy()
        return logits.argmax(dim=1).cpu().numpy()

    def on_fit_start(self) -> None:
        if self.freeze_epochs > 0:
            self.model.freeze_backbone()

    def on_train_epoch_start(self) -> None:
        if self.current_epoch == self.freeze_epochs:
            self.model.unfreeze_backbone()
            for param_group in self.trainer.optimizers[0].param_groups:
                param_group["lr"] = self.cfg.model.get("unfreeze_lr", self.cfg.training.learning_rate)

    def training_step(self, batch, batch_idx):
        images, labels, _paths = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels, _paths = batch
        logits = self(images)
        loss = self.criterion(logits, labels)

        preds = self._predict_from_logits(logits)
        targets = labels.cpu().numpy()
        self.val_preds.extend(preds.tolist())
        self.val_targets.extend(targets.tolist())

        self.log("val/loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        if self.val_preds:
            preds = np.array(self.val_preds)
            targets = np.array(self.val_targets)
            qwk = quadratic_weighted_kappa(targets, preds)
            acc = (preds == targets).mean()
            self.log("val/qwk", qwk, prog_bar=True)
            self.log("val/accuracy", acc, prog_bar=True)
            self.log("val_qwk", qwk, prog_bar=False)
            self.log("val_accuracy", acc, prog_bar=False)

        self.val_preds.clear()
        self.val_targets.clear()
        super().on_validation_epoch_end()
