"""Evaluate a trained landmark model on labelled landmark CSVs.

    python eval.py data/test.csv [--model models/letters.npz]

Prints overall, per-letter and per-condition (single / other_hand_visible / two_hand)
accuracy plus the most common confusions, so each change can be judged by numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import load_csvs
from landmark_model import LandmarkClassifier, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "models" / "letters.npz")
    args = ap.parse_args()

    model = LandmarkClassifier.load(args.model)
    if model is None:
        raise SystemExit(f"No model at {args.model}. Run train_landmarks.py first.")
    ds = load_csvs(args.csv)
    print(json.dumps(report(model, ds.x, ds.labels, ds.conditions), indent=2))


if __name__ == "__main__":
    main()
