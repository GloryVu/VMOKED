#!/usr/bin/env python
"""Unified training entry point.

Usage::

    python tools/train.py --config configs/stcnet_mobilenet.yaml
    python tools/train.py --config configs/cnnlstm.yaml --save-dir weight/my_run
"""

import argparse
import logging
import os
import random
import sys
import warnings

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

# Allow running from the project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.datasets import build_dataset
from src.engine import Trainer
from src.models import build_model
from src.utils.logger import setup_logger

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a smoke detection model")
    parser.add_argument("--config",   required=True,  help="Path to YAML config file")
    parser.add_argument("--data-root", default=None,  help="Override data.root from config")
    parser.add_argument("--save-dir",  default=None,  help="Override train.save_dir from config")
    parser.add_argument("--epochs",    type=int, default=None, help="Override train.epochs")
    parser.add_argument("--batch-size",type=int, default=None, help="Override train.batch_size")
    return parser.parse_args()


def build_optimizer(model: nn.Module, opt_cfg: dict) -> torch.optim.Optimizer:
    params = (
        model.get_optim_policies()
        if hasattr(model, "get_optim_policies")
        else model.parameters()
    )
    opt_type = opt_cfg["type"].lower()
    if opt_type == "sgd":
        return torch.optim.SGD(
            params,
            lr=opt_cfg["lr"],
            momentum=opt_cfg.get("momentum", 0.9),
            weight_decay=opt_cfg.get("weight_decay", 1e-4),
        )
    if opt_type == "adam":
        return torch.optim.Adam(params, lr=opt_cfg["lr"])
    raise ValueError(f"Unsupported optimizer type: {opt_cfg['type']}")


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.save_dir:
        cfg["train"]["save_dir"] = args.save_dir
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size

    log_dir  = cfg["train"].get("save_dir", "weight")
    log_file = os.path.join(log_dir, "train.log")
    setup_logger("vsmoked", log_file=log_file)
    logger = logging.getLogger("vsmoked")
    logger.info("Config: %s", args.config)

    # Reproducibility
    seed = cfg["train"].get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    # Build model
    model = build_model(cfg["model"]).to(device)

    # Build datasets
    train_set, val_set = build_dataset(cfg["data"], model)
    num_workers = cfg["train"].get("num_workers", 4)
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
    )

    optimizer = build_optimizer(model, cfg["train"]["optimizer"])
    criterion = nn.CrossEntropyLoss()

    save_path = os.path.join(
        cfg["train"]["save_dir"],
        cfg["train"].get("save_name", "best.pth"),
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        save_path=save_path,
    )
    trainer.run(cfg["train"]["epochs"])


if __name__ == "__main__":
    main()
