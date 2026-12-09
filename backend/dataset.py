"""Landmark CSV loading shared by the training and evaluation scripts."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from hands import FEATURE_DIM


@dataclass
class Dataset:
    x: np.ndarray
    labels: list[str]
    conditions: list[str]
    sessions: list[str]


def load_csvs(paths: Sequence[Path]) -> Dataset:
    xs, labels, conds, sessions = [], [], [], []
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                feats = [float(row[f"f{i}"]) for i in range(FEATURE_DIM)]
                xs.append(feats)
                labels.append(row["label"])
                conds.append(row.get("condition") or "single")
                sessions.append(f"{Path(path).name}:{row.get('session') or 'default'}")
    if not xs:
        raise SystemExit("No samples found in the given CSV files")
    return Dataset(np.array(xs, dtype=np.float32), labels, conds, sessions)


def split_by_session(ds: Dataset, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole sessions when there are enough, else fall back to a random split."""
    rng = np.random.default_rng(seed)
    n = len(ds.labels)
    sessions = sorted(set(ds.sessions))
    if len(sessions) >= 5:
        held = set(rng.choice(sessions, size=max(1, int(len(sessions) * val_fraction)), replace=False))
        val = np.array([i for i, s in enumerate(ds.sessions) if s in held])
    else:
        print("note: fewer than 5 sessions, using a random split (accuracy may be optimistic)")
        val = rng.choice(n, size=int(n * val_fraction), replace=False)
    train = np.setdiff1d(np.arange(n), val)
    return train, val
