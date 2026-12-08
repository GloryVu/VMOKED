import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class CNNLSTM(nn.Module):
    """CNN-LSTM model for video smoke classification.

    ResNet18 extracts per-frame spatial features; a bidirectional LSTM
    models temporal dependencies across the sequence.

    Args:
        num_classes: Number of output classes (default: 2 for smoke/non-smoke).
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.cnn = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.cnn.fc = nn.Linear(self.cnn.fc.in_features, 256)
        self.lstm = nn.LSTM(
            input_size=256, hidden_size=256, num_layers=2, bidirectional=True
        )
        self.fc1 = nn.Linear(512, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Video tensor of shape (B, T, C, H, W).

        Returns:
            Class logits of shape (B, num_classes).
        """
        out, hidden = None, None
        for t in range(x.size(1)):
            with torch.no_grad():
                feat = self.cnn(x[:, t])             # (B, 256)
            out, hidden = self.lstm(feat.unsqueeze(0), hidden)  # (1, B, 512)
        x = F.relu(self.fc1(out[-1]))                # (B, 128)
        return self.fc2(x)                           # (B, num_classes)
