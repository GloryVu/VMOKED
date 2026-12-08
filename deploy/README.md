# VMOKED deployment (customised Frigate)

`deploy/frigate/` is the customised Frigate 0.12.1 fork
([GloryVu/smoke_ptit](https://github.com/GloryVu/smoke_ptit)), imported with
`git subtree`. It adds the VMOKED stages to Frigate's processing loop:

- TensorRT detector for YOLO-NAS with the `EfficientNMS_TRT` head
  (`frigate/detectors/plugins/tensorrt.py`)
- sky-ground segmentor (`segmentor.py`): builds a `.trt` engine next to the
  ONNX on first start, then drops detections that sit on sky (`on_sky` > 0.8)
- motion measures over a sliding window (`windowsize`, `step`,
  `*_motion_threshold`) and preset-change detection (`preset_similarity`)

Because the processing loop is customised, the image **must be built from
`deploy/frigate`**. The official Frigate images do not include these stages.

## Layout

```
deploy/
  frigate/            customised Frigate source (subtree of smoke_ptit)
  models/             ONNX models (git-ignored); TensorRT engines are cached here
  demo/
    docker-compose.yml
    config/config.yml demo cameras replaying the clips below
    media/demo/*.mp4  demo clips (git-ignored, built by tools/make_demo_video.py)
```

## 1. Models

Use the Python env with torch 2.1 (cu118), super-gradients 3.7.1,
segmentation-models-pytorch 0.3.4, `numpy<1.24` and `setuptools<70`.

```bash
# YOLO-NAS L smoke detector -> ONNX (opset 13, EfficientNMS_TRT, 640x640)
python tools/export_yolonas_onnx.py \
    --ckpt weight/results/checkpoints/smoke_detection/RUN_20240421_063919_253885/ckpt_best.pth \
    --out deploy/models/yolonas_l_smoke_640.onnx

# Sky-ground segmentation: train on SGSDataset (kaggle gloryvu/sgs-dataset)
# and export (FPN + timm-mobilenetv3_small_minimal_100, 640x640)
kaggle datasets download gloryvu/sgs-dataset -p data/sgs-dataset --unzip
python tools/train_sgs.py --data data/sgs-dataset/data --size 640 --epochs 8 \
    --out deploy/models/sgs_fpn_mobilenetv3_640.onnx
```

## 2. Demo clips

```bash
python tools/make_demo_video.py \
    --root <wildfire_smoke_dataset>/classification/test \
    --seqs smoke/smoke_14_1 \
           forest_tower=smoke/smoke_01+smoke/smoke_02+smoke/smoke_08 \
           nonsmoke/non_smoke_75 \
    --out deploy/demo/media/demo --fps 5
```

## 3. Build and run

Requirements: an NVIDIA GPU and Docker with the NVIDIA runtime (Docker Desktop +
WSL2 on Windows). The image uses TensorRT 8.4, so it also runs on Pascal cards
such as the Quadro P2000.

```bash
docker compose -f deploy/demo/docker-compose.yml build    # ~30-60 min the first time
docker compose -f deploy/demo/docker-compose.yml up -d
docker logs -f vmoked-frigate                             # first start builds the .trt engines
```

Open the UI at http://localhost:5000.

## Patches made to build the 2023 fork in 2026

The fork as published no longer builds, because several upstream sources have
disappeared. These are the changes made in `deploy/frigate`:

| Problem | Fix |
|---|---|
| Debian 11 moved off the main mirrors | apt sources point to `archive.debian.org` (base, base_amd64, slim-base) |
| `get-pip.py` dropped Python 3.9 | use `bootstrap.pypa.io/pip/3.9/get-pip.py` |
| Coral apt repo returns 403; Debian-testing Intel VAAPI block | removed (not used here) |
| BtbN ffmpeg 5.1 autobuild deleted | same build from the `NickM-27/FFmpeg-Builds` mirror (as Frigate 0.13 does) |
| `kaltura/nginx-vod-module` and `nginx-secure-token-module` deleted | pinned the same upstream commits from the `dio-az` and `VIDIUN` mirrors |
| `nvidia-pyindex` no longer builds | `/etc/pip.conf` with `pypi.nvidia.com` and `pypi.ngc.nvidia.com` |
| unpinned `tensorrt` pulled TRT 10 (no Pascal, new API) | removed; `nvidia-tensorrt==8.4.3.1` from `requirements-tensorrt.txt` |
| `tflite_runtime` and numpy conflict | `tflite_runtime==2.10.0`, `onnxruntime-gpu==1.16.3` |
| npm timeouts | npm fetch retries and longer timeouts in the web-build stage |
