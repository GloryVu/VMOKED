#!/usr/bin/env python
"""Unified evaluation entry point.

Usage::

    python tools/eval.py --config configs/stcnet_mobilenet.yaml
    python tools/eval.py --config configs/cnnlstm.yaml --checkpoint weight/cnnlstm/best.pth
"""

import argparse
import logging
import os
import sys
import time
import warnings

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.datasets import build_dataset
from src.models import build_model
from src.utils.logger import setup_logger
from src.utils.metrics import ClassificationMetrics

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a smoke detection model")
    parser.add_argument("--config",      required=True, help="Path to YAML config file")
    parser.add_argument("--checkpoint",  default=None,  help="Override eval.checkpoint from config")
    parser.add_argument("--data-root",   default=None,  help="Override data.root from config")
    parser.add_argument("--split",       default="test", choices=["train", "test"],
                        help="Dataset split to evaluate on (default: test)")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.data_root:
        cfg["data"]["root"] = args.data_root

    ckpt_path = args.checkpoint or cfg.get("eval", {}).get("checkpoint")
    if ckpt_path is None:
        raise ValueError(
            "No checkpoint specified. Pass --checkpoint or set eval.checkpoint in the config."
        )

    setup_logger("vsmoked")
    logger = logging.getLogger("vsmoked")
    logger.info("Config: %s", args.config)
    logger.info("Checkpoint: %s", ckpt_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    # Build model and load weights
    model = build_model(cfg["model"])
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    # Build dataset (reuse the val set regardless of split arg)
    _, val_set = build_dataset(cfg["data"], model)
    batch_size = cfg.get("eval", {}).get("batch_size", 1)
    loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, pin_memory=True)

    metrics   = ClassificationMetrics(num_classes=cfg["model"].get("num_classes", 2))
    total_lat = 0.0
    n_samples = 0

    def _forward(x):
        if isinstance(x, (tuple, list)):
            frames, res = x
            return model(frames.to(device), res.to(device))
        return model(x.to(device))

    with torch.no_grad():
        loop = tqdm(loader, desc="Evaluating", leave=True)
        for x, y in loop:
            y = y.to(device)
            t0 = time.perf_counter()
            logits = _forward(x)
            total_lat += time.perf_counter() - t0
            n_samples += y.size(0)
            metrics.update(logits, y)

    result = metrics.compute()
    avg_lat_ms = total_lat * 1000 / n_samples

    logger.info("=== Evaluation Results ===")
    logger.info("\n%s", metrics)
    logger.info("Avg latency: %.2f ms/sample", avg_lat_ms)

    return result


if __name__ == "__main__":
    main()
