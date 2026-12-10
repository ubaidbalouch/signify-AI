"""Hand geometry helpers: hand selection, landmark normalisation and cropping.

Pure numpy/PIL (no MediaPipe import) so the logic is unit-testable.
Landmarks are MediaPipe-style: 21 points, x/y normalised to [0, 1], z relative to the wrist.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3


@dataclass
class Hand:
    pts: np.ndarray  # (21, 3) normalised image coordinates
    side: str  # the signer's actual hand: "Left" or "Right"
    score: float  # detector confidence for the handedness label

    @property
    def mean_y(self) -> float:
        return float(self.pts[:, 1].mean())

    def bbox(self, width: int, height: int, pad: float = 0.0) -> tuple[int, int, int, int]:
        xs = self.pts[:, 0] * width
        ys = self.pts[:, 1] * height
        px = (xs.max() - xs.min()) * pad
        py = (ys.max() - ys.min()) * pad
        return (
            max(0, int(xs.min() - px)),
            max(0, int(ys.min() - py)),
            min(width, int(xs.max() + px)),
            min(height, int(ys.max() + py)),
        )


def actual_side(mediapipe_label: str, frame_is_mirrored: bool) -> str:
    """MediaPipe assumes a mirrored (selfie) image. An un-mirrored webcam frame swaps the labels."""
    label = "Left" if mediapipe_label.lower().startswith("l") else "Right"
    if frame_is_mirrored:
        return label
    return "Right" if label == "Left" else "Left"


def select_hand(hands: Sequence[Hand], preference: str = "auto", sticky: Optional[str] = None) -> Optional[int]:
    """Choose which detected hand is doing the fingerspelling.

    - one hand in view: always use it (handedness labels are unreliable for a lone hand)
    - preference "left"/"right": use that hand if present, otherwise fall back to the best-scoring one
    - "auto": keep the previously used side while it is still visible; otherwise prefer the raised hand
    """
    if not hands:
        return None
    if len(hands) == 1:
        return 0

    pref = preference.lower()
    if pref in ("left", "right"):
        matches = [i for i, h in enumerate(hands) if h.side.lower() == pref]
        if matches:
            return max(matches, key=lambda i: hands[i].score)

    if sticky and pref == "auto":
        matches = [i for i, h in enumerate(hands) if h.side == sticky]
        if len(matches) == 1:
            return matches[0]

    # A resting hand sits lower in the frame than a signing hand.
    return max(range(len(hands)), key=lambda i: (1.0 - hands[i].mean_y) + 0.25 * hands[i].score)


def normalize_landmarks(pts: np.ndarray, width: int, height: int, mirror: bool = False) -> np.ndarray:
    """Translation-, scale- and handedness-invariant 63-dim feature vector.

    Points are moved into pixel space (so the aspect ratio does not distort the hand),
    centred on the wrist, divided by the hand's size and, for a left hand, mirrored
    so every hand looks like a right hand to the classifier.
    """
    p = np.asarray(pts, dtype=np.float32).reshape(NUM_LANDMARKS, 3).copy()
    p[:, 0] *= width
    p[:, 1] *= height
    p[:, 2] *= width
    p -= p[0]
    if mirror:
        p[:, 0] *= -1.0
    scale = float(np.linalg.norm(p[:, :2], axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    return (p / scale).reshape(-1)


def crop_hand(rgb: np.ndarray, hand: Hand, others: Sequence[Hand] = (), pad: float = 1.8) -> np.ndarray:
    """Square crop around ``hand`` with other hands blanked out and left hands mirrored."""
    h, w, _ = rgb.shape
    xs = hand.pts[:, 0] * w
    ys = hand.pts[:, 1] * h
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * pad / 2.0
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0

    x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
    x2, y2 = min(w, int(cx + half)), min(h, int(cy + half))
    if x2 - x1 < 8 or y2 - y1 < 8:
        x1, y1, x2, y2 = 0, 0, w, h
    crop = rgb[y1:y2, x1:x2].copy()

    own = hand.bbox(w, h, pad=0.05)
    for other in others:
        ox1, oy1, ox2, oy2 = other.bbox(w, h, pad=0.1)
        bx1, by1, bx2, by2 = max(ox1, x1), max(oy1, y1), min(ox2, x2), min(oy2, y2)
        if bx2 > bx1 and by2 > by1:
            crop[by1 - y1 : by2 - y1, bx1 - x1 : bx2 - x1] = 128
    if others:
        # Never blank pixels that belong to the signing hand, even where the hands overlap.
        rx1, ry1, rx2, ry2 = max(own[0], x1), max(own[1], y1), min(own[2], x2), min(own[3], y2)
        if rx2 > rx1 and ry2 > ry1:
            crop[ry1 - y1 : ry2 - y1, rx1 - x1 : rx2 - x1] = rgb[ry1:ry2, rx1:rx2]
    if hand.side == "Left":
        crop = np.ascontiguousarray(crop[:, ::-1])
    return crop
