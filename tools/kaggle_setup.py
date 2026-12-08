"""Kaggle environment setup helpers for VSMOKED.

Usage in a Kaggle notebook::

    import sys
    sys.path.insert(0, "/kaggle/working/VSMOKED")
    from tools.kaggle_setup import install_deps, setup_env, train_model, eval_model

    install_deps()
    cfg = setup_env()
    train_model("configs/cnnlstm.yaml", epochs=10)
    eval_model("configs/cnnlstm.yaml")
"""

from __future__ import annotations

import logging
import os
import random
import subprocess
import sys
import time
import warnings
from typing import Optional

warnings.filterwarnings("ignore")

logger = logging.getLogger("vsmoked.kaggle")

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def install_deps(extras: bool = False) -> None:
    """Install Python packages required by this project.

    The core training/eval loop only needs packages already present on
    Kaggle (torch, torchvision, tqdm, pyyaml, pillow, numpy).  Pass
    ``extras=True`` to also install heavier optional packages used by the
    inference pipeline (super-gradients, segmentation-models-pytorch).

    Args:
        extras: Install optional inference-pipeline packages as well.
    """
    base_pkgs = [
        "pyyaml",
        "tqdm",
        "matplotlib",
        "albumentations",
    ]
    extra_pkgs = [
        "super-gradients==3.7.1",
        "segmentation-models-pytorch==0.3.4",
    ]
    pkgs = base_pkgs + (extra_pkgs if extras else [])
    print("[kaggle_setup] Installing:", pkgs)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs],
        stdout=subprocess.DEVNULL,
    )
    print("[kaggle_setup] Done.")


def setup_env(repo_root: Optional[str] = None) -> str:
    """Add the project root to sys.path and return it.

    Args:
        repo_root: Absolute path to the cloned VSMOKED directory.
                   Auto-detected from this file's location when omitted.

    Returns:
        Resolved project root path.
    """
    if repo_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    os.chdir(repo_root)
    print(f"[kaggle_setup] Project root: {repo_root}")
    return repo_root


# ---------------------------------------------------------------------------
# Training helper
# ---------------------------------------------------------------------------

def train_model(
    config: str = "configs/cnnlstm.yaml",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    data_root: Optional[str] = None,
    save_dir: Optional[str] = None,
) -> None:
    """Train a model using the unified training entry point.

    This is a thin wrapper around ``tools/train.py`` that works from inside
    a Jupyter notebook without spawning a subprocess.

    Args:
        config: Path to YAML config file (relative to project root).
        epochs: Override the number of training epochs.
        batch_size: Override the batch size.
        data_root: Override the data root directory.
        save_dir: Override the checkpoint save directory.
    """
    import yaml
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from src.datasets import build_dataset
    from src.engine import Trainer
    from src.models import build_model
    from src.utils.logger import setup_logger

    with open(config) as f:
        cfg = yaml.safe_load(f)

    if data_root:
        cfg["data"]["root"] = data_root
    if save_dir:
        cfg["train"]["save_dir"] = save_dir
    if epochs:
        cfg["train"]["epochs"] = epochs
    if batch_size:
        cfg["train"]["batch_size"] = batch_size

    log_dir = cfg["train"].get("save_dir", "weight")
    os.makedirs(log_dir, exist_ok=True)
    setup_logger("vsmoked", log_file=os.path.join(log_dir, "train.log"))
    log = logging.getLogger("vsmoked")
    log.info("Config: %s", config)

    seed = cfg["train"].get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)
    print(f"[kaggle_setup] Training on: {device}")

    model = build_model(cfg["model"]).to(device)
    train_set, val_set = build_dataset(cfg["data"], model)

    # num_workers=2 is safe on Kaggle notebooks; set to 0 if you hit DataLoader errors
    num_workers = cfg["train"].get("num_workers", 2)
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        pin_memory=(device == "cuda"),
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.get("eval", {}).get("batch_size", 1),
        shuffle=False,
        pin_memory=(device == "cuda"),
        num_workers=num_workers,
    )

    opt_cfg = cfg["train"]["optimizer"]
    opt_type = opt_cfg["type"].lower()
    params = model.get_optim_policies() if hasattr(model, "get_optim_policies") else model.parameters()
    if opt_type == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=opt_cfg["lr"],
            momentum=opt_cfg.get("momentum", 0.9),
            weight_decay=opt_cfg.get("weight_decay", 1e-4),
        )
    else:
        optimizer = torch.optim.Adam(params, lr=opt_cfg["lr"])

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
    t0 = time.time()
    trainer.run(cfg["train"]["epochs"])
    print(f"[kaggle_setup] Training finished in {(time.time()-t0)/60:.1f} min")
    print(f"[kaggle_setup] Best checkpoint saved to: {save_path}")


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def eval_model(
    config: str = "configs/cnnlstm.yaml",
    checkpoint: Optional[str] = None,
    data_root: Optional[str] = None,
) -> dict:
    """Evaluate a trained checkpoint and print a classification report.

    Args:
        config: Path to YAML config file (relative to project root).
        checkpoint: Path to the .pth checkpoint (falls back to eval.checkpoint
                    in the config when omitted).
        data_root: Override the data root directory.

    Returns:
        Dict with accuracy, precision, recall, F1 per class and macro averages.
    """
    import time

    import torch
    import yaml
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from src.datasets import build_dataset
    from src.models import build_model
    from src.utils.metrics import ClassificationMetrics

    with open(config) as f:
        cfg = yaml.safe_load(f)

    if data_root:
        cfg["data"]["root"] = data_root

    ckpt_path = checkpoint or cfg.get("eval", {}).get("checkpoint")
    if ckpt_path is None:
        raise ValueError("No checkpoint path. Pass --checkpoint or set eval.checkpoint in config.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[kaggle_setup] Evaluating on: {device}  |  checkpoint: {ckpt_path}")

    model = build_model(cfg["model"])
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    _, val_set = build_dataset(cfg["data"], model)
    loader = DataLoader(
        val_set,
        batch_size=cfg.get("eval", {}).get("batch_size", 1),
        shuffle=False,
    )

    metrics = ClassificationMetrics(num_classes=cfg["model"].get("num_classes", 2))
    total_lat = 0.0
    n_samples = 0

    def _forward(x):
        if isinstance(x, (tuple, list)):
            frames, res = x
            return model(frames.to(device), res.to(device))
        return model(x.to(device))

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Evaluating"):
            y = y.to(device)
            t0 = time.perf_counter()
            logits = _forward(x)
            total_lat += time.perf_counter() - t0
            n_samples += y.size(0)
            metrics.update(logits, y)

    result = metrics.compute()
    avg_lat = total_lat * 1000 / n_samples

    print("\n=== Evaluation Results ===")
    print(metrics)
    print(f"Avg latency: {avg_lat:.2f} ms/sample")
    return result
