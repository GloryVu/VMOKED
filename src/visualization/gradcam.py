"""Grad-CAM implementations for CNNLSTM and STCNet models.

Both implementations return a heatmap of shape (H, W) normalised to [0, 1]
that indicates which spatial regions most influenced the predicted class.

References
----------
Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization," ICCV 2017.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class GradCAM:
    """Generic Grad-CAM wrapper.

    Usage::

        cam = GradCAM(model, target_layer=model.layer4[-1])
        heatmap = cam(input_tensor, class_idx=1)   # (H, W) in [0,1]
        overlay = cam.overlay(original_pil_image, heatmap)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model       = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        self._fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    # -- hooks -----------------------------------------------------------------
    def _save_activations(self, _module, _input, output):
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    # -- public API ------------------------------------------------------------
    def __call__(
        self,
        input_tensor,           # single forward-pass input (any shape)
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Compute Grad-CAM heatmap (H, W) normalised to [0,1]."""
        self.model.eval()
        self._activations = None
        self._gradients   = None

        # Forward
        if isinstance(input_tensor, (tuple, list)):
            logits = self.model(*input_tensor)
        else:
            logits = self.model(input_tensor)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        # Backward from selected class score
        self.model.zero_grad()
        logits[0, class_idx].backward(retain_graph=True)

        return self._compute_cam()

    def _compute_cam(self) -> np.ndarray:
        """Pool gradients over spatial dimensions and weight activations."""
        grads = self._gradients   # (B, C, H, W) or (B*T, C, H, W)
        acts  = self._activations

        # Average pooled gradient weight per channel
        weights = grads.mean(dim=(-2, -1), keepdim=True)  # (B, C, 1, 1)
        cam     = (weights * acts).sum(dim=1)              # (B, H, W)
        cam     = F.relu(cam)[0]                           # take first batch item

        # Normalise to [0, 1]
        cam_np = cam.cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        return cam_np

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    @staticmethod
    def overlay(
        pil_image: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Overlay Grad-CAM heatmap on a PIL image, returning uint8 RGB array."""
        w, h = pil_image.size
        # Resize heatmap to image size
        heat_uint8 = (heatmap * 255).astype(np.uint8)
        heat_resized = cv2.resize(heat_uint8, (w, h), interpolation=cv2.INTER_LINEAR)
        colored     = cv2.applyColorMap(heat_resized, colormap)          # BGR
        colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

        img_np = np.array(pil_image.convert("RGB"), dtype=np.uint8)
        blended = (alpha * colored_rgb + (1 - alpha) * img_np).astype(np.uint8)
        return blended


# ---------------------------------------------------------------------------
# CNN-LSTM  (ResNet18 backbone with torch.no_grad in forward)
# ---------------------------------------------------------------------------

class GradCAMCNNLSTM(GradCAM):
    """Grad-CAM for CNNLSTM.

    Because the original forward wraps the CNN in ``torch.no_grad``,
    we temporarily replace the forward with a gradient-enabled version
    restricted to a single target frame, then restore the original.

    Target layer: ``model.cnn.layer4[-1]`` (last ResNet18 BasicBlock).

    Parameters
    ----------
    model : CNNLSTM
    frame_idx : int
        Which frame in the sequence to visualize (default: last frame).
    """

    def __init__(self, model: nn.Module, frame_idx: int = -1) -> None:
        target_layer = model.cnn.layer4[-1]
        super().__init__(model, target_layer)
        self.frame_idx = frame_idx

    def __call__(
        self,
        clip: torch.Tensor,         # (1, T, C, H, W)
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        clip : (1, T, C, H, W) — single-sample clip, T frames.
        """
        self.model.eval()
        self._activations = None
        self._gradients   = None

        T = clip.size(1)
        frame_idx = self.frame_idx % T  # support negative indexing

        # ---- patched forward: run CNN WITH gradients for the target frame,
        #      no_grad for all others ----------------------------------------
        out, hidden = None, None
        for t in range(T):
            if t == frame_idx:
                feat = self.model.cnn(clip[:, t])       # grads enabled
            else:
                with torch.no_grad():
                    feat = self.model.cnn(clip[:, t])
            out, hidden = self.model.lstm(feat.unsqueeze(0), hidden)

        x      = F.relu(self.model.fc1(out[-1]))
        logits = self.model.fc2(x)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward(retain_graph=True)

        return self._compute_cam()

    def run_all_frames(
        self,
        clip: torch.Tensor,         # (1, T, C, H, W)
        class_idx: Optional[int] = None,
    ) -> list[np.ndarray]:
        """Return a Grad-CAM heatmap for every frame in the clip."""
        T = clip.size(1)
        original_idx = self.frame_idx
        heatmaps = []
        for t in range(T):
            self.frame_idx = t
            hm = self(clip, class_idx=class_idx)
            heatmaps.append(hm)
        self.frame_idx = original_idx
        return heatmaps


# ---------------------------------------------------------------------------
# STCNet  (dual-stream conv, no no_grad)
# ---------------------------------------------------------------------------

class GradCAMSTCNet(GradCAM):
    """Grad-CAM for STCNetMobilenet.

    Target layer: ``model.conv_fuse`` (the 320→256 fusion conv after the
    last cross-addition stage).  The activations have shape
    (B*T, 256, h, w) before the temporal reshape.

    Parameters
    ----------
    model : STCNetMobilenet
    stream : {'rgb', 'residual', 'both'}
        Which stream's gradients to visualise.  'both' averages them.
    """

    def __init__(self, model: nn.Module, stream: str = "rgb") -> None:
        assert stream in ("rgb", "residual", "both")
        target_layer = model.conv_fuse
        super().__init__(model, target_layer)
        self.stream = stream

    def __call__(
        self,
        rgb: torch.Tensor,          # (1, T, 3, H, W)
        res: torch.Tensor,          # (1, T, 3, H, W)
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        self.model.eval()
        self._activations = None
        self._gradients   = None

        logits = self.model(rgb, res)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward(retain_graph=True)

        # activations: (B*T, 256, h, w) — average across temporal frames
        acts  = self._activations                  # (B*T, C, H, W)
        grads = self._gradients                    # (B*T, C, H, W)

        weights = grads.mean(dim=(-2, -1), keepdim=True)   # (B*T, C, 1, 1)
        cam     = (weights * acts).sum(dim=1)               # (B*T, H, W)
        cam     = F.relu(cam).mean(dim=0)                   # average over frames

        cam_np = cam.cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        return cam_np
