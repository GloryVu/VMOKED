"""Build demo MP4 clips from WSDataset test sequences (1280x720 frames) so the
Frigate deployment can replay them as fake RTSP/file cameras.

Each sub-folder of <root>/classification/test/{smoke,nonsmoke}/<seq> is one
video sequence of <label>_<frameno>_<camera...>.jpg files (sorted by the first number).

Usage:
    python tools/make_demo_video.py \
        --root <WSDataset>/classification/test \
        --seqs smoke/smoke_65 smoke/smoke_67 nonsmoke/nonsmoke_47 \
        --out deploy/demo/media --fps 5
"""
import argparse
import os
import re

import cv2


def frames(seq_dir):
    names = [f for f in os.listdir(seq_dir) if f.lower().endswith(".jpg")]
    return [os.path.join(seq_dir, f) for f in sorted(names, key=lambda s: int(re.findall(r"\d+", s)[0]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for seq in a.seqs:
        paths = frames(os.path.join(a.root, seq))
        first = cv2.imread(paths[0])
        h, w = first.shape[:2]
        dst = os.path.join(a.out, os.path.basename(seq) + ".mp4")
        vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
        for p in paths:
            img = cv2.imread(p)
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            vw.write(img)
        vw.release()
        print(f"{dst}: {len(paths)} frames {w}x{h} @ {a.fps} fps")


if __name__ == "__main__":
    main()
