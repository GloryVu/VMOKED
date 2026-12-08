"""Dataset classes for video smoke classification.

Directory layout expected::

    root/
        <class_0>/          # e.g. "nonsmoke"
            <video_id>/
                frame_000.jpg
                frame_001.jpg
                ...
        <class_1>/          # e.g. "smoke"
            <video_id>/
                ...

Classes are sorted alphabetically; their index becomes the integer label.
"""

import logging
import os
import random
from typing import List, Optional

import torch
from PIL import Image, ImageChops, ImageEnhance
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


class _RandomChoice:
    """Apply one randomly-chosen transform from a Compose, then a mandatory transform."""

    def __init__(self, random_transforms: Optional[transforms.Compose], hard_transforms):
        self.choices = random_transforms.transforms if random_transforms is not None else None
        self.hard    = hard_transforms

    def __call__(self, imgs: List[Image.Image]) -> List[torch.Tensor]:
        if self.choices is not None:
            t = random.choice(self.choices)
            imgs = [t(img) for img in imgs]
        return [self.hard(img) for img in imgs]


class SmokeDataset(Dataset):
    """Video sequence dataset for single-stream classification (e.g. CNN-LSTM).

    Loads all frames into RAM at construction time to maximise training speed.

    Args:
        root: Root directory with one sub-folder per class.
        random_transforms: Optional torchvision Compose applied as a random augmentation.
        hard_transforms: Mandatory transforms applied after random ones (e.g. ToTensor + Normalize).
        sequence_length: Number of consecutive frames per sample.
    """

    def __init__(
        self,
        root: str,
        random_transforms: Optional[transforms.Compose] = None,
        hard_transforms: transforms.Compose = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
        ),
        sequence_length: int = 8,
    ) -> None:
        self.root = root
        self.transform = _RandomChoice(random_transforms, hard_transforms)
        self.images_cache: dict = {}
        self.x: List[List[str]] = []
        self.y: List[int] = []

        classes = sorted(os.listdir(root))
        logger.info("Classes: %s", classes)

        # Pre-load all frames into RAM
        for label_idx, cls in enumerate(classes):
            cls_path = os.path.join(root, cls)
            for vid_name in os.listdir(cls_path):
                vid_path = os.path.join(cls_path, vid_name)
                for fname in os.listdir(vid_path):
                    fpath = os.path.join(vid_path, fname)
                    self.images_cache[fpath] = (
                        Image.open(fpath).convert("RGB").resize((224, 224))
                    )

        # Build sliding-window sequence index
        for label_idx, cls in enumerate(classes):
            cls_path = os.path.join(root, cls)
            for vid_name in os.listdir(cls_path):
                vid_path = os.path.join(cls_path, vid_name)
                frames = sorted(os.listdir(vid_path))
                for j in range(len(frames) - sequence_length):
                    self.x.append(
                        [os.path.join(vid_path, frames[j + k]) for k in range(sequence_length)]
                    )
                    self.y.append(label_idx)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        imgs = [self.images_cache[p] for p in self.x[idx]]
        tensors = self.transform(imgs)
        clip = torch.stack(tensors)               # (T, C, H, W)
        return clip, torch.tensor(self.y[idx])


class STCNetDataset(SmokeDataset):
    """Dataset for dual-stream STCNet: returns (rgb_clip, residual_clip) pairs.

    The residual clip is computed as the abs-diff between consecutive frames,
    scaled by *alpha* and clipped to [0, 255].

    Args:
        alpha: Brightness multiplier applied to residual frames before normalization.
        (other args inherited from SmokeDataset)
    """

    def __init__(
        self,
        root: str,
        random_transforms: Optional[transforms.Compose] = None,
        hard_transforms: transforms.Compose = transforms.Compose([transforms.ToTensor()]),
        sequence_length: int = 8,
        alpha: float = 1.0,
    ) -> None:
        super().__init__(root, random_transforms, hard_transforms, sequence_length)
        self.alpha = alpha

    def _compute_residual(self, imgs: List[Image.Image]) -> torch.Tensor:
        """Compute frame-difference residual tensor.

        Args:
            imgs: List of T PIL images.

        Returns:
            Residual tensor of shape (T, C, H, W).
        """
        to_tensor = transforms.ToTensor()
        frames = imgs + [imgs[-1]]          # duplicate last frame to keep length T
        residuals = []
        for i in range(len(frames) - 1):
            diff = ImageChops.difference(frames[i], frames[i + 1])
            scaled = Image.eval(
                diff, lambda x: min(255, int(x * self.alpha))
            )
            residuals.append(to_tensor(scaled))
        return torch.stack(residuals)       # (T, C, H, W)

    def __getitem__(self, idx: int):
        imgs = [self.images_cache[p] for p in self.x[idx]]
        residual = self._compute_residual(list(imgs))   # before transform mutates list
        tensors  = self.transform(imgs)
        rgb_clip = torch.stack(tensors)                 # (T, C, H, W)
        return (rgb_clip, residual), torch.tensor(self.y[idx])
