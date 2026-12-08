"""Extended inference helpers for error analysis.

ModelProbe runs a model over a dataset and collects:
- predictions, ground-truth labels, confidence scores
- feature embeddings (penultimate layer)
- frame paths per sample
- per-sample TP/FP/TN/FN status

All results are stored as numpy arrays for easy downstream use.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class ProbeResult:
    """Container for all inference results collected by ModelProbe."""

    # Core results (N samples)
    preds:        np.ndarray = field(default_factory=lambda: np.array([]))
    labels:       np.ndarray = field(default_factory=lambda: np.array([]))
    probs:        np.ndarray = field(default_factory=lambda: np.array([]))   # (N, C)
    embeddings:   np.ndarray = field(default_factory=lambda: np.array([]))   # (N, D)

    # Metadata
    frame_paths:  List[List[str]] = field(default_factory=list)   # N × T frame paths
    class_names:  List[str]       = field(default_factory=list)
    model_name:   str             = ""

    # Derived
    @property
    def n(self) -> int:
        return len(self.preds)

    @property
    def correct(self) -> np.ndarray:
        return self.preds == self.labels

    @property
    def confidence(self) -> np.ndarray:
        """Probability of the predicted class."""
        return self.probs[np.arange(self.n), self.preds]

    @property
    def true_class_prob(self) -> np.ndarray:
        """Probability assigned to the TRUE class."""
        return self.probs[np.arange(self.n), self.labels]

    def status(self, pos_class: int = 1) -> np.ndarray:
        """Return string status per sample: TP / FP / TN / FN."""
        statuses = []
        for p, l in zip(self.preds, self.labels):
            if l == pos_class:
                statuses.append("TP" if p == pos_class else "FN")
            else:
                statuses.append("FP" if p == pos_class else "TN")
        return np.array(statuses)


# ---------------------------------------------------------------------------
# Hook helper
# ---------------------------------------------------------------------------

class _FeatureHook:
    """Stores the output of a layer during the forward pass."""

    def __init__(self, layer: nn.Module) -> None:
        self.feature: Optional[torch.Tensor] = None
        self._hook   = layer.register_forward_hook(self._capture)

    def _capture(self, _m, _inp, output):
        self.feature = output.detach()

    def remove(self):
        self._hook.remove()


# ---------------------------------------------------------------------------
# ModelProbe
# ---------------------------------------------------------------------------

class ModelProbe:
    """Run a model over a DataLoader and collect rich per-sample results.

    Parameters
    ----------
    model : nn.Module
        Loaded and evaluated model.
    model_name : str
        Human-readable name for plots.
    device : str
        'cuda' or 'cpu'.
    embedding_layer : nn.Module or None
        Layer whose output is used as the embedding vector.
        If None, falls back to the penultimate layer heuristic.
    class_names : list[str]
        Class label names in label-index order (e.g. ['nonsmoke', 'smoke']).
    """

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        device: str = "cpu",
        embedding_layer: Optional[nn.Module] = None,
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.model       = model.to(device).eval()
        self.model_name  = model_name
        self.device      = device
        self.class_names = class_names or []

        # Set up embedding hook
        self._embed_hook: Optional[_FeatureHook] = None
        if embedding_layer is not None:
            self._embed_hook = _FeatureHook(embedding_layer)

    def run(self, loader: DataLoader) -> ProbeResult:
        """Collect predictions, probabilities, embeddings over loader."""
        all_preds:  List[int]               = []
        all_labels: List[int]               = []
        all_probs:  List[np.ndarray]        = []
        all_embeds: List[np.ndarray]        = []
        all_paths:  List[List[str]]         = []

        with torch.no_grad():
            for batch_data in loader:
                x, y = batch_data
                y_np = y.numpy() if not isinstance(y, np.ndarray) else y

                # Forward
                if isinstance(x, (list, tuple)):
                    rgb, res = x
                    logits = self.model(rgb.to(self.device), res.to(self.device))
                else:
                    logits = self.model(x.to(self.device))

                probs  = F.softmax(logits, dim=1).cpu().numpy()
                preds  = probs.argmax(axis=1)

                all_preds.extend(preds.tolist())
                all_labels.extend(y_np.tolist())
                all_probs.extend(probs)

                # Embedding
                if self._embed_hook is not None and self._embed_hook.feature is not None:
                    emb = self._embed_hook.feature.cpu().numpy()
                    # Flatten spatial dims if needed
                    if emb.ndim > 2:
                        emb = emb.reshape(emb.shape[0], -1)
                    all_embeds.extend(emb)

        result = ProbeResult(
            preds        = np.array(all_preds, dtype=int),
            labels       = np.array(all_labels, dtype=int),
            probs        = np.stack(all_probs),
            embeddings   = np.stack(all_embeds) if all_embeds else np.array([]),
            frame_paths  = all_paths,
            class_names  = self.class_names,
            model_name   = self.model_name,
        )
        logger.info(
            "%s | samples=%d | accuracy=%.4f",
            self.model_name, result.n,
            result.correct.mean(),
        )
        return result

    def remove_hooks(self):
        if self._embed_hook:
            self._embed_hook.remove()


# ---------------------------------------------------------------------------
# Temporal sliding-window probe
# ---------------------------------------------------------------------------

def temporal_confidence(
    model: nn.Module,
    clip_frames: List[str],           # all frame paths for one video
    sequence_length: int,
    transforms,                       # torchvision Compose applied to PIL images
    device: str = "cpu",
    is_dual_stream: bool = False,
    residual_alpha: float = 10.0,
    class_idx: int = 1,
    step: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute class confidence at every position in a clip.

    Slides a window of `sequence_length` frames over `clip_frames` with
    stride `step`, runs inference at each position.

    Returns
    -------
    positions : (K,) array of frame indices (start of each window)
    confidences : (K,) array of P(class_idx) at each position
    """
    from PIL import Image, ImageChops

    def load_frames(paths):
        imgs = [Image.open(p).convert("RGB") for p in paths]
        return imgs

    def frames_to_tensor(imgs):
        tensors = [transforms(img) for img in imgs]
        return torch.stack(tensors).unsqueeze(0)   # (1, T, C, H, W)

    def compute_residual(imgs, alpha):
        from torchvision import transforms as T_
        to_tensor = T_.ToTensor()
        result = []
        padded = imgs + [imgs[-1]]
        for i in range(len(imgs)):
            diff = ImageChops.difference(padded[i], padded[i + 1])
            scaled = diff.point(lambda x: min(255, int(x * alpha)))
            result.append(to_tensor(scaled))
        return torch.stack(result).unsqueeze(0)   # (1, T, C, H, W)

    model.eval()
    positions, confidences = [], []
    L = len(clip_frames)

    with torch.no_grad():
        for start in range(0, L - sequence_length + 1, step):
            window = clip_frames[start: start + sequence_length]
            imgs   = load_frames(window)

            if is_dual_stream:
                rgb_t = frames_to_tensor(imgs).to(device)
                res_t = compute_residual(imgs, residual_alpha).to(device)
                logits = model(rgb_t, res_t)
            else:
                clip_t = frames_to_tensor(imgs).to(device)
                logits  = model(clip_t)

            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            positions.append(start + sequence_length // 2)   # mid-point index
            confidences.append(float(probs[class_idx]))

    return np.array(positions), np.array(confidences)
