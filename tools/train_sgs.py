"""Train the sky-ground segmentation (SGS) model and export it to ONNX.

FPN decoder + timm-mobilenetv3_small_minimal_100 encoder (ImageNet init),
sigmoid output, Dice loss, Adam 1e-4 -> 1e-5. Ported from
notebooks/sky_ground_seg.ipynb and notebooks/sgs_test_n_export.ipynb.

Dataset layout (SGSDataset, kaggle.com/datasets/gloryvu/sgs-dataset):
    <data>/train/*.jpg  <data>/trainannot/*.png   (mask: 255 = sky)   11310
    <data>/val/*.jpg    <data>/valannot/*.png                         2229  (model selection)
    <data>/test/*.jpg   <data>/testannot/*.png                        2251  (final IoU)

The exported ONNX takes [1, 3, S, S] float32 RGB normalised with ImageNet
mean/std and returns a [1, 1, S, S] sky probability map, which is what the
customised Frigate segmentor plugin expects.

Usage:
    python tools/train_sgs.py --data data/sgsdataset --size 640 --epochs 8 \
        --out deploy/models/sgs_fpn_mobilenetv3_640.onnx
"""
import argparse
import os
import time

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

ENCODER = "timm-mobilenetv3_small_minimal_100"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class SGSDataset(Dataset):
    def __init__(self, img_dir, mask_dir, aug, limit=None):
        self.ids = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png")))
        if limit:
            self.ids = self.ids[:limit]
        self.img_dir, self.mask_dir, self.aug = img_dir, mask_dir, aug

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(os.path.join(self.mask_dir, os.path.splitext(name)[0] + ".png"), 0)
        mask = (mask == 255).astype(np.float32)
        r = self.aug(image=img, mask=mask)
        img = (r["image"].astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1)), torch.from_numpy(r["mask"][None])


def augs(size, train):
    if not train:
        return A.Compose([A.Resize(size, size)])
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.RandomGamma(p=0.2),
        A.OneOf([A.MotionBlur(p=0.2), A.MedianBlur(blur_limit=3, p=0.1),
                 A.GaussianBlur(blur_limit=3, p=0.1)], p=0.2),
        A.Resize(size, size),
    ])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    inter = union = 0.0
    for x, y in loader:
        p = (model(x.to(device)) > 0.5).float()
        y = y.to(device)
        inter += (p * y).sum().item()
        union += ((p + y) > 0).float().sum().item()
    return inter / max(union, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="use only N training images (smoke test)")
    ap.add_argument("--ckpt", default="weight/sgs/sgs_fpn_mobilenetv3.pth")
    ap.add_argument("--out", required=True, help="ONNX output path")
    ap.add_argument("--export-only", action="store_true")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(os.path.abspath(a.ckpt)), exist_ok=True)

    if not a.export_only:
        model = smp.FPN(encoder_name=ENCODER, encoder_weights="imagenet", classes=1,
                        activation="sigmoid").to(device)
        tr = DataLoader(SGSDataset(f"{a.data}/train", f"{a.data}/trainannot", augs(a.size, True), a.limit),
                        batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True,
                        persistent_workers=a.workers > 0)
        # select on val/ when the dataset has it, keep test/ for the final number
        vsplit = "val" if os.path.isdir(f"{a.data}/val") else "test"
        va = DataLoader(SGSDataset(f"{a.data}/{vsplit}", f"{a.data}/{vsplit}annot", augs(a.size, False), a.limit),
                        batch_size=a.batch, num_workers=a.workers)
        loss_fn = smp.losses.DiceLoss(mode="binary", from_logits=False)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        best = -1.0
        for ep in range(a.epochs):
            if ep == int(a.epochs * 0.65):
                for g in opt.param_groups:
                    g["lr"] = 1e-5
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, y in tr:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                tot += loss.item() * len(x)
                n += len(x)
            iou = evaluate(model, va, device)
            print(f"epoch {ep + 1}/{a.epochs} dice_loss={tot / n:.4f} val_iou={iou:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if iou > best:
                best = iou
                torch.save(model.state_dict(), a.ckpt)
                print(f"  saved {a.ckpt}", flush=True)
        print(f"best {vsplit} IoU {best:.4f}")
        if vsplit == "val":
            model.load_state_dict(torch.load(a.ckpt, map_location=device))
            te = DataLoader(SGSDataset(f"{a.data}/test", f"{a.data}/testannot", augs(a.size, False), a.limit),
                            batch_size=a.batch, num_workers=a.workers)
            print(f"test IoU {evaluate(model, te, device):.4f}")

    model = smp.FPN(encoder_name=ENCODER, encoder_weights=None, classes=1, activation="sigmoid")
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.onnx.export(model, torch.randn(1, 3, a.size, a.size), a.out, opset_version=13,
                      input_names=["input"], output_names=["mask"])
    # The timm "same" padding in the encoder stem exports as dynamic Shape/Reshape
    # arithmetic, which TensorRT 8.4's parser rejects (IShuffleLayer on a shape
    # tensor). The input size is fixed, so fold it away.
    import onnx
    import onnxsim
    simplified, ok = onnxsim.simplify(onnx.load(a.out))
    assert ok, "onnxsim check failed"
    onnx.save(simplified, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
