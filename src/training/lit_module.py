"""The same custom CNN, wrapped for PyTorch Lightning.

Compare with vanilla_train.py. What disappeared from our code:
  - model.train() / model.eval() and torch.set_grad_enabled
  - .to(device) on the model and every batch
  - optimizer.zero_grad(), loss.backward(), optimizer.step(), scheduler.step()
  - accumulating predictions and averaging metrics across batches
  - "is this the best epoch? save it"
What stayed: the model, the loss, the optimiser choice. Lightning owns the
loop, we own the maths.
"""
from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassRecall

from src.models.custom_cnn import BrainTumorCNN


class LitClassifier(L.LightningModule):
    def __init__(
        self,
        num_classes: int = 4,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        dropout: float = 0.3,
        max_epochs: int = 30,
        class_weights: torch.Tensor | None = None,
        preprocess: dict | None = None,
    ):
        super().__init__()
        # `preprocess` is not used here; it is stored in hparams (and so in every
        # checkpoint) so evaluation and the API rebuild the same eval transform.
        self.save_hyperparameters(ignore=["class_weights"])  # goes into every checkpoint
        self.model = BrainTumorCNN(num_classes=num_classes, dropout=dropout)
        # A buffer moves to the GPU with the module but is not a trainable weight.
        # persistent=False keeps it out of checkpoints, so a checkpoint trained
        # with class weights still loads into a module built without them.
        self.register_buffer("class_weights", class_weights, persistent=False)

        metrics = MetricCollection({
            "acc": MulticlassAccuracy(num_classes, average="micro"),
            "macro_f1": MulticlassF1Score(num_classes, average="macro"),
            "macro_recall": MulticlassRecall(num_classes, average="macro"),
        })
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y, weight=self.class_weights)
        metrics = getattr(self, f"{stage}_metrics")
        metrics.update(logits, y)
        self.log(f"{stage}/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=x.size(0))
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=stage != "train")
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")  # Lightning calls backward() and step() on this

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
