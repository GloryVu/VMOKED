from src.models.cnnlstm import CNNLSTM
from src.models.stcnet.stcnet_mobilenet import STCNetMobilenet
from src.models.stcnet.stcnet_resnext import STCNetResNeXt


def build_model(cfg: dict):
    name = cfg["name"]
    if name == "cnnlstm":
        return CNNLSTM(num_classes=cfg.get("num_classes", 2))
    if name == "stcnet_mobilenet":
        return STCNetMobilenet(
            num_class=cfg.get("num_classes", 2),
            num_segments=cfg.get("num_segments", 8),
            dropout=cfg.get("dropout", 0.5),
        )
    if name == "stcnet_resnext":
        return STCNetResNeXt(
            num_class=cfg.get("num_classes", 2),
            num_segments=cfg.get("num_segments", 8),
            dropout=cfg.get("dropout", 0.5),
        )
    raise ValueError(f"Unknown model: {name}")
