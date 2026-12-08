"""STCNet with MobileNetV2 backbone for video smoke classification.

Spatio-Temporal Cross Network fuses RGB and residual (motion) streams
at multiple backbone stages via element-wise addition.
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import (
    ColorJitter,
    Compose,
    RandomHorizontalFlip,
    RandomPerspective,
    RandomResizedCrop,
)

logger = logging.getLogger(__name__)


class STCNetMobilenet(nn.Module):
    """Spatio-Temporal Cross Network with MobileNetV2 backbone.

    Args:
        num_class: Number of output classes.
        num_segments: Number of temporal segments (frames) per clip.
        dropout: Dropout probability before the classifier.
        partial_bn: Freeze all BN layers except the first one.
        print_spec: Log model configuration on init.
    """

    input_mean = [0.485, 0.456, 0.406]
    input_std  = [0.229, 0.224, 0.225]
    input_size = 224

    def __init__(
        self,
        num_class: int = 2,
        num_segments: int = 8,
        dropout: float = 0.5,
        partial_bn: bool = True,
        print_spec: bool = True,
    ) -> None:
        super().__init__()
        self.num_segments = num_segments
        self.dropout = dropout
        self._enable_pbn = partial_bn

        from src.models.stcnet.mobilenetv2_branch import mobilenetv2
        self.base_model   = mobilenetv2()
        self.branch_model = mobilenetv2()

        # Fuse last MobileNetV2 stage outputs (320 ch) → 256 ch
        self.conv_fuse = nn.Conv2d(320, 256, kernel_size=1, bias=True)

        # Classifier: (num_segments * 256) → 256 → num_class
        self.cls_module = nn.Sequential(
            nn.Conv2d(num_segments * 256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.dropout_layer = nn.Dropout(p=dropout)
        self.last_fc = nn.Linear(256, num_class)

        if partial_bn:
            self.partialBN(True)

        if print_spec:
            logger.info(
                "STCNetMobilenet | segments=%d | dropout=%.1f | partial_bn=%s",
                num_segments, dropout, partial_bn,
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, rgb: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            rgb: RGB clip tensor of shape (B, T, 3, H, W).
            res: Residual (motion) clip tensor of shape (B, T, 3, H, W).

        Returns:
            Class logits of shape (B, num_class).
        """
        B, T, C, H, W = rgb.shape
        # Flatten temporal dim into batch for CNN
        rgb_flat = rgb.view(B * T, C, H, W)
        res_flat = res.view(B * T, C, H, W)

        # Multi-stage cross-stream fusion
        f0 = self.base_model.feature_1(rgb_flat)
        r0 = self.base_model.feature_1(res_flat)
        f0, r0 = f0 + r0, r0 + f0

        f1 = self.base_model.feature_2(f0)
        r1 = self.base_model.feature_2(r0)
        f1, r1 = f1 + r1, r1 + f1

        f2 = self.base_model.feature_4(f1)
        r2 = self.base_model.feature_4(r1)
        f2, r2 = f2 + r2, r2 + f2

        f3 = self.base_model.feature_6(f2)
        r3 = self.branch_model.feature_6(r2)

        fused = F.relu(self.conv_fuse(f3 + r3), inplace=True)  # (B*T, 256, h, w)
        fused = fused.view(B, T * 256, *fused.shape[-2:])       # (B, T*256, h, w)

        out = self.cls_module(fused)                             # (B, 256, 1, 1)
        out = out.view(B, 256)
        out = self.dropout_layer(out)
        return self.last_fc(out)

    # ------------------------------------------------------------------
    # Training utilities
    # ------------------------------------------------------------------

    def train(self, mode: bool = True):
        super().train(mode)
        if self._enable_pbn and mode:
            count = 0
            for m in self.base_model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    count += 1
                    if count >= 2:
                        m.eval()
                        m.weight.requires_grad = False
                        m.bias.requires_grad = False

    def partialBN(self, enable: bool) -> None:
        self._enable_pbn = enable

    def get_optim_policies(self):
        """Return parameter groups with per-layer learning-rate multipliers."""
        first_conv_w, first_conv_b = [], []
        normal_w, normal_b = [], []
        bn_params = []
        transpose_params = []

        conv_cnt = 0
        bn_cnt = 0
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                ps = list(m.parameters())
                conv_cnt += 1
                if conv_cnt == 1:
                    first_conv_w.append(ps[0])
                    if len(ps) == 2:
                        first_conv_b.append(ps[1])
                else:
                    normal_w.append(ps[0])
                    if len(ps) == 2:
                        normal_b.append(ps[1])
            elif isinstance(m, nn.Linear):
                ps = list(m.parameters())
                normal_w.append(ps[0])
                if len(ps) == 2:
                    normal_b.append(ps[1])
            elif isinstance(m, nn.BatchNorm1d):
                bn_params.extend(m.parameters())
            elif isinstance(m, nn.BatchNorm2d):
                bn_cnt += 1
                if not self._enable_pbn or bn_cnt == 1:
                    bn_params.extend(m.parameters())
            elif isinstance(m, nn.ConvTranspose2d):
                transpose_params.extend(m.parameters())
            elif len(m._modules) == 0 and list(m.parameters()):
                raise ValueError(f"Unhandled module type: {type(m)}")

        return [
            {"params": first_conv_w, "lr_mult": 1,  "decay_mult": 1, "name": "first_conv_weight"},
            {"params": first_conv_b, "lr_mult": 2,  "decay_mult": 0, "name": "first_conv_bias"},
            {"params": normal_w,     "lr_mult": 1,  "decay_mult": 1, "name": "normal_weight"},
            {"params": normal_b,     "lr_mult": 2,  "decay_mult": 0, "name": "normal_bias"},
            {"params": bn_params,    "lr_mult": 1,  "decay_mult": 0, "name": "BN scale/shift"},
            {"params": transpose_params, "lr_mult": 1, "decay_mult": 0, "name": "conv_transpose"},
        ]

    @staticmethod
    def get_augmentation() -> Compose:
        # Note: RandomErasing requires a tensor and must be applied after ToTensor;
        # it is intentionally excluded here and should be added to hard_transforms.
        return Compose([
            ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=(-0.1, 0.1)),
            RandomResizedCrop(size=224, scale=(0.9, 1.0), ratio=(0.75, 1.333)),
            RandomPerspective(),
            RandomHorizontalFlip(p=0.5),
        ])
