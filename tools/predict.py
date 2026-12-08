#!/usr/bin/env python
"""Single-video inference entry point.

Usage::

    # Classify a folder of video frames
    python tools/predict.py --config configs/cnnlstm.yaml \\
                            --checkpoint weight/cnnlstm/best.pth \\
                            --frames dataset/demo/classification/test/smoke/0-0-2019-01-11-6304-884-6807-1387-180-180-8539-1547239400-1547239575

    # Classify multiple frame folders
    python tools/predict.py --config configs/stcnet_mobilenet.yaml \\
                            --checkpoint weight/stcnet_mobilenet/best.pth \\
                            --frames path/to/vid1 path/to/vid2
"""

import argparse
import os
import sys
import warnings

import torch
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import build_model
from src.utils.logger import setup_logger

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description="Run inference on a folder of video frames")
    p.add_argument("--config",     required=True, help="YAML config file")
    p.add_argument("--checkpoint", required=True, help="Trained .pth checkpoint")
    p.add_argument("--frames", nargs="+", required=True,
                   help="One or more directories, each containing sorted frame images")
    p.add_argument("--class-names", nargs="+", default=None,
                   help="Human-readable class names in label-index order (default: 0, 1, ...)")
    return p.parse_args()


def load_clip(frame_dir: str, seq_len: int, img_size: int = 224):
    """Load *seq_len* evenly-spaced frames from *frame_dir* as a tensor.

    Returns:
        Tensor of shape (1, seq_len, 3, H, W) — batch dimension included.
    """
    paths = sorted([
        os.path.join(frame_dir, f)
        for f in os.listdir(frame_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if len(paths) == 0:
        raise ValueError(f"No image files found in {frame_dir!r}")

    # Sample seq_len frames evenly
    indices = [int(i * (len(paths) - 1) / max(seq_len - 1, 1)) for i in range(seq_len)]
    selected = [paths[i] for i in indices]

    to_tensor = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    frames = torch.stack([to_tensor(Image.open(p).convert("RGB")) for p in selected])
    return frames.unsqueeze(0)   # (1, T, C, H, W)


def load_clip_dual(frame_dir: str, seq_len: int, alpha: float = 10.0, img_size: int = 224):
    """Load a clip for dual-stream models (RGB + residual).

    Returns:
        Tuple of (rgb, residual), each shape (1, T, C, H, W).
    """
    from PIL import ImageChops, Image as _Image

    paths = sorted([
        os.path.join(frame_dir, f)
        for f in os.listdir(frame_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if len(paths) == 0:
        raise ValueError(f"No image files found in {frame_dir!r}")

    indices = [int(i * (len(paths) - 1) / max(seq_len - 1, 1)) for i in range(seq_len)]
    imgs = [Image.open(paths[i]).convert("RGB").resize((img_size, img_size)) for i in indices]

    to_tensor = transforms.ToTensor()
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    rgb      = torch.stack([norm(to_tensor(img)) for img in imgs]).unsqueeze(0)
    extended = imgs + [imgs[-1]]
    residuals = []
    for i in range(len(imgs)):
        diff   = ImageChops.difference(extended[i], extended[i + 1])
        scaled = Image.eval(diff, lambda x: min(255, int(x * alpha)))
        residuals.append(to_tensor(scaled))
    residual = torch.stack(residuals).unsqueeze(0)

    return rgb, residual


def main():
    args = parse_args()
    setup_logger("vsmoked")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = build_model(cfg["model"])
    state  = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    seq_len   = cfg["data"].get("sequence_length", 8)
    alpha     = cfg["data"].get("residual_alpha", 10)
    dual      = hasattr(model, "branch_model")
    num_cls   = cfg["model"].get("num_classes", 2)
    class_names = args.class_names or [str(i) for i in range(num_cls)]

    print(f"Model     : {cfg['model']['name']}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device    : {device}")
    print(f"Classes   : {class_names}")
    print("-" * 50)

    with torch.no_grad():
        for frame_dir in args.frames:
            try:
                if dual:
                    rgb, res = load_clip_dual(frame_dir, seq_len, alpha)
                    logits   = model(rgb.to(device), res.to(device))
                else:
                    clip   = load_clip(frame_dir, seq_len)
                    logits = model(clip.to(device))

                probs  = torch.softmax(logits, dim=1)[0]
                pred   = probs.argmax().item()
                label  = class_names[pred] if pred < len(class_names) else str(pred)
                conf   = probs[pred].item()

                print(f"{os.path.basename(frame_dir):50s}  =>  {label}  ({conf:.2%})")
            except Exception as e:
                print(f"{os.path.basename(frame_dir):50s}  =>  ERROR: {e}")


if __name__ == "__main__":
    main()
