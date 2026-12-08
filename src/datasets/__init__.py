from src.datasets.smoke_dataset import SmokeDataset, STCNetDataset


def build_dataset(cfg: dict, model):
    """Build train and validation datasets from config.

    Args:
        cfg: Data config dict with keys: root, sequence_length, residual_alpha.
        model: Model instance used to fetch augmentation transforms.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    import os
    from torchvision import transforms

    seq_len = cfg.get("sequence_length", 8)
    alpha   = cfg.get("residual_alpha", 10)

    hard_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            getattr(model, "input_mean", [0.5, 0.5, 0.5]),
            getattr(model, "input_std",  [0.5, 0.5, 0.5]),
        ),
    ])
    aug_transform = model.get_augmentation() if hasattr(model, "get_augmentation") else None

    use_residual = hasattr(model, "branch_model")
    DatasetCls = STCNetDataset if use_residual else SmokeDataset

    common = dict(
        random_transforms=aug_transform,
        hard_transforms=hard_transform,
        sequence_length=seq_len,
    )
    if use_residual:
        common["alpha"] = alpha

    train_set = DatasetCls(os.path.join(cfg["root"], "train"), **common)
    val_set   = DatasetCls(
        os.path.join(cfg["root"], "test"),
        random_transforms=None,
        hard_transforms=hard_transform,
        sequence_length=seq_len,
        **({} if not use_residual else {"alpha": alpha}),
    )
    return train_set, val_set
