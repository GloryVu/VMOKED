"""Classification metrics for smoke detection evaluation."""

from dataclasses import dataclass, field
from typing import Dict

import torch


@dataclass
class ClassificationMetrics:
    """Accumulates per-batch TP/TN/FP/FN and exposes derived metrics.

    Usage::

        metrics = ClassificationMetrics(num_classes=2)
        for preds, labels in loader:
            metrics.update(preds, labels)
        report = metrics.compute()
        print(report)
    """

    num_classes: int = 2
    _tp: Dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _tn: Dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _fp: Dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _fn: Dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _correct: int = field(default=0, init=False, repr=False)
    _total:   int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self._tp = {c: 0 for c in range(self.num_classes)}
        self._tn = {c: 0 for c in range(self.num_classes)}
        self._fp = {c: 0 for c in range(self.num_classes)}
        self._fn = {c: 0 for c in range(self.num_classes)}
        self._correct = 0
        self._total   = 0

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """Update running counts from a batch.

        Args:
            logits: Raw model outputs of shape (B, num_classes).
            labels: Ground-truth class indices of shape (B,).
        """
        preds = logits.argmax(dim=1)
        self._correct += (preds == labels).sum().item()
        self._total   += labels.size(0)

        for c in range(self.num_classes):
            pred_pos  = preds  == c
            label_pos = labels == c
            self._tp[c] += (pred_pos  &  label_pos).sum().item()
            self._tn[c] += (~pred_pos & ~label_pos).sum().item()
            self._fp[c] += (pred_pos  & ~label_pos).sum().item()
            self._fn[c] += (~pred_pos &  label_pos).sum().item()

    def compute(self, eps: float = 1e-7) -> Dict[str, float]:
        """Return a dict with accuracy and per-class precision / recall / F1.

        Args:
            eps: Small constant to avoid division by zero.

        Returns:
            Dict with keys: accuracy, precision_<c>, recall_<c>, f1_<c>,
            and macro averages: macro_precision, macro_recall, macro_f1.
        """
        result: Dict[str, float] = {
            "accuracy": self._correct / (self._total + eps),
        }
        macro_p = macro_r = macro_f1 = 0.0
        for c in range(self.num_classes):
            tp, fp, fn = self._tp[c], self._fp[c], self._fn[c]
            p   = tp / (tp + fp + eps)
            r   = tp / (tp + fn + eps)
            f1  = 2 * p * r / (p + r + eps)
            result[f"precision_{c}"] = p
            result[f"recall_{c}"]    = r
            result[f"f1_{c}"]        = f1
            macro_p  += p
            macro_r  += r
            macro_f1 += f1

        n = self.num_classes
        result["macro_precision"] = macro_p  / n
        result["macro_recall"]    = macro_r  / n
        result["macro_f1"]        = macro_f1 / n
        return result

    def __str__(self) -> str:
        r = self.compute()
        lines = [f"Accuracy : {r['accuracy']:.4f}"]
        for c in range(self.num_classes):
            lines.append(
                f"  Class {c} | P={r[f'precision_{c}']:.4f} "
                f"R={r[f'recall_{c}']:.4f} F1={r[f'f1_{c}']:.4f}"
            )
        lines.append(
            f"  Macro   | P={r['macro_precision']:.4f} "
            f"R={r['macro_recall']:.4f} F1={r['macro_f1']:.4f}"
        )
        return "\n".join(lines)
