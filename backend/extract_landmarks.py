"""Turn a folder-per-letter image dataset (e.g. Kaggle "ASL Alphabet") into a landmark CSV.

    python extract_landmarks.py path/to/asl_alphabet_train --out data/kaggle.csv [--per-class 300]

Expects path/A/*.jpg, path/B/*.jpg ... Images where MediaPipe finds no hand are skipped.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from hands import FEATURE_DIM, Hand, actual_side, normalize_landmarks
import numpy as np

LABELS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {"space"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "extracted.csv")
    ap.add_argument("--per-class", type=int, default=300)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    kept = skipped = 0
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "side", "hand_count", "condition", "session", *[f"f{i}" for i in range(FEATURE_DIM)]])
        for folder in sorted(p for p in args.root.iterdir() if p.is_dir() and p.name in LABELS):
            for i, img_path in enumerate(sorted(folder.glob("*"))[: args.per_class]):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w, _ = img.shape
                res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not res.multi_hand_landmarks:
                    skipped += 1
                    continue
                pts = np.array([[l.x, l.y, l.z] for l in res.multi_hand_landmarks[0].landmark], dtype=np.float32)
                label = res.multi_handedness[0].classification[0].label
                side = actual_side(label, frame_is_mirrored=False)
                feat = normalize_landmarks(pts, w, h, mirror=side == "Left")
                writer.writerow([folder.name, side, 1, "single", f"{folder.name}-{i // 100}", *[f"{v:.5f}" for v in feat]])
                kept += 1
    print(f"kept {kept} images, skipped {skipped} (no hand found) -> {args.out}")


if __name__ == "__main__":
    main()
