"""Unified training engine for all smoke classification models."""

import logging
import os
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.metrics import ClassificationMetrics

logger = logging.getLogger(__name__)


class Trainer:
    """Train a model for a fixed number of epochs with periodic validation.

    Supports both single-stream models (CNN-LSTM) and dual-stream models
    (STCNet) transparently: if the batch input is a tuple ``(rgb, residual)``,
    both tensors are forwarded to the model; otherwise the single tensor is used.

    Args:
        model: PyTorch model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        optimizer: Optimiser (already constructed with model parameters).
        criterion: Loss function.
        device: Device string, e.g. ``"cuda"`` or ``"cpu"``.
        save_path: File path where the best checkpoint will be written.
        val_every: Validate every N epochs (default: 1).
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str,
        save_path: str,
        val_every: int = 1,
    ) -> None:
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.optimizer    = optimizer
        self.criterion    = criterion
        self.device       = device
        self.save_path    = save_path
        self.val_every    = val_every

        self._best_acc    = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, num_epochs: int) -> None:
        """Train for *num_epochs* epochs."""
        for epoch in range(1, num_epochs + 1):
            train_loss = self._train_epoch(epoch, num_epochs)
            if epoch % self.val_every == 0:
                metrics = self._validate()
                acc = metrics.compute()["accuracy"]
                logger.info(
                    "Epoch [%d/%d] | loss=%.4f | val_acc=%.4f\n%s",
                    epoch, num_epochs, train_loss, acc, metrics,
                )
                if acc > self._best_acc:
                    self._best_acc = acc
                    self._save_checkpoint(epoch)
            else:
                logger.info("Epoch [%d/%d] | loss=%.4f", epoch, num_epochs, train_loss)

        logger.info("Training complete. Best val accuracy: %.4f", self._best_acc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _forward(self, x) -> torch.Tensor:
        """Run the model forward pass, handling single- and dual-stream inputs."""
        if isinstance(x, (tuple, list)):
            frames, res = x
            return self.model(frames.to(self.device), res.to(self.device))
        return self.model(x.to(self.device))

    def _train_epoch(self, epoch: int, num_epochs: int) -> float:
        self.model.train()
        running_loss = 0.0
        loop = tqdm(self.train_loader, desc=f"Epoch [{epoch}/{num_epochs}] train", leave=False)
        for batch in loop:
            x, y = batch
            y = y.to(self.device)

            outputs = self._forward(x)
            loss = self.criterion(outputs, y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        return running_loss / len(self.train_loader)

    @torch.no_grad()
    def _validate(self) -> ClassificationMetrics:
        self.model.eval()
        metrics = ClassificationMetrics(num_classes=self._num_classes())
        loop = tqdm(self.val_loader, desc="Validating", leave=False)
        for batch in loop:
            x, y = batch
            y = y.to(self.device)
            outputs = self._forward(x)
            metrics.update(outputs, y)
        self.model.train()
        return metrics

    def _num_classes(self) -> int:
        # Infer number of classes from the last linear layer
        for m in reversed(list(self.model.modules())):
            if isinstance(m, nn.Linear):
                return m.out_features
        return 2

    def _save_checkpoint(self, epoch: int) -> None:
        os.makedirs(os.path.dirname(self.save_path) or ".", exist_ok=True)
        torch.save(self.model.state_dict(), self.save_path)
        logger.info("Saved best checkpoint → %s (epoch %d)", self.save_path, epoch)
