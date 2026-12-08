"""Build demo MP4 clips from WSDataset test sequences so the Frigate deployment
can replay them as file cameras.

Each sub-folder of <root>/{smoke,nonsmoke}/<seq> is one video sequence of
<label>_<frameno>_<camera...>.jpg files (sorted by the first number).

A clip is either a single sequence, or several sequences from the same camera
joined in order with the syntax  name=seqA+seqB+...

Usage:
    python tools/make_demo_video.py \
        --root <WSDataset>/classification/test \
        --seqs smoke/smoke_14_1 \
               forest_tower=smoke/smoke_01+smoke/smoke_02+smoke/smoke_08 \
               nonsmoke/non_smoke_75 \
        --out deploy/demo/media/demo --fps 5
"""
import argparse
import os
import re

import cv2


def frames(seq_dir):
    names = [f for f in os.listdir(seq_dir) if f.lower().endswith(".jpg")]
    return [os.path.join(seq_dir, f) for f in sorted(names, key=lambda s: int(re.findall(r"\d+", s)[0]))]


def parse(spec):
    name, _, parts = spec.rpartition("=")
    parts = parts.split("+")
    return (name or os.path.basename(parts[0])), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for spec in a.seqs:
        name, parts = parse(spec)
        paths = [p for part in parts for p in frames(os.path.join(a.root, part))]
        h, w = cv2.imread(paths[0]).shape[:2]
        dst = os.path.join(a.out, name + ".mp4")
        vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
        for p in paths:
            img = cv2.imread(p)
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            vw.write(img)
        vw.release()
        print(f"{dst}: {len(paths)} frames {w}x{h} @ {a.fps} fps ({' + '.join(parts)})")


if __name__ == "__main__":
    main()
