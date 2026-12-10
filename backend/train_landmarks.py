"""Train the landmark classifier from one or more landmark CSVs.

    python train_landmarks.py data/samples.csv [more.csv ...] [--out models/letters.npz]

Rows come from the studio's "Record samples" panel (/sample endpoint) or from
extract_landmarks.py (public image datasets). Whole recording sessions are held
out for validation, so consecutive near-identical frames cannot inflate accuracy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dataset import load_csvs, split_by_session
from landmark_model import dump_json, report, train_mlp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "models" / "letters.npz")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_csvs(args.csv)
    classes = sorted(set(ds.labels))
    print(f"{len(ds.labels)} samples, {len(classes)} classes: {' '.join(classes)}")
    if len(ds.labels) < 10 * len(classes):
        print("warning: fewer than ~10 samples per class; expect weak results. Record more samples.")

    train_idx, val_idx = split_by_session(ds, args.val_fraction, args.seed)
    y = np.array([classes.index(l) for l in ds.labels])
    print(f"train {len(train_idx)} / validation {len(val_idx)}")

    model = train_mlp(ds.x[train_idx], y[train_idx], classes, epochs=args.epochs, seed=args.seed)
    if len(val_idx):
        rep = report(model, ds.x[val_idx], [ds.labels[i] for i in val_idx], [ds.conditions[i] for i in val_idx])
        print(f"validation accuracy: {rep['accuracy']:.1%}")
        print("worst letters:", sorted(rep["per_letter"].items(), key=lambda kv: kv[1])[:5])
        print("top confusions:", rep["top_confusions"])
        dump_json(rep, args.out.with_suffix(".metrics.json"))

    # Refit on everything for the shipped model.
    final = train_mlp(ds.x, y, classes, epochs=args.epochs, seed=args.seed)
    final.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
