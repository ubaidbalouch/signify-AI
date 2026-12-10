"""Small numpy MLP that classifies a hand from its 21 MediaPipe landmarks.

Landmarks are independent of background, lighting and skin tone, which is what
the image-based ViT struggles with on webcam footage. Pure numpy so it trains in
seconds on a CPU and needs nothing beyond what the API already installs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from hands import FEATURE_DIM


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random small in-plane rotation, anisotropic scaling and jitter on normalised features."""
    n = len(x)
    p = x.reshape(n, -1, 3).copy()
    ang = rng.uniform(-0.26, 0.26, size=n)  # about +/-15 degrees
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    px, py = p[:, :, 0].copy(), p[:, :, 1].copy()
    p[:, :, 0] = c * px - s * py
    p[:, :, 1] = s * px + c * py
    p[:, :, 0] *= rng.uniform(0.9, 1.1, size=(n, 1))
    p[:, :, 1] *= rng.uniform(0.9, 1.1, size=(n, 1))
    p += rng.normal(0.0, 0.015, size=p.shape)
    return p.reshape(n, -1).astype(np.float32)


class LandmarkClassifier:
    def __init__(self, classes: Sequence[str], params: dict[str, np.ndarray]):
        self.classes = list(classes)
        self.params = params

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        a = (x - self.params["mean"]) / self.params["std"]
        a = np.maximum(a @ self.params["W1"] + self.params["b1"], 0.0)
        a = np.maximum(a @ self.params["W2"] + self.params["b2"], 0.0)
        return _softmax(a @ self.params["W3"] + self.params["b3"])

    def predict(self, x: np.ndarray) -> list[str]:
        return [self.classes[i] for i in self.predict_proba(x).argmax(axis=1)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, classes=np.array(self.classes), **self.params)

    @classmethod
    def load(cls, path: Path) -> Optional["LandmarkClassifier"]:
        path = Path(path)
        if not path.exists():
            return None
        data = np.load(path, allow_pickle=False)
        params = {k: data[k] for k in ("mean", "std", "W1", "b1", "W2", "b2", "W3", "b3")}
        if params["W1"].shape[0] != FEATURE_DIM:
            raise ValueError(f"{path} was trained for a different feature size")
        return cls([str(c) for c in data["classes"]], params)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_mlp(
    x: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str],
    hidden: tuple[int, int] = (128, 64),
    epochs: int = 80,
    lr: float = 3e-3,
    batch: int = 128,
    weight_decay: float = 1e-4,
    do_augment: bool = True,
    seed: int = 0,
) -> LandmarkClassifier:
    """Train with Adam on integer labels ``y`` (indices into ``classes``)."""
    rng = np.random.default_rng(seed)
    x = x.astype(np.float32)
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-3
    h1, h2 = hidden
    n_cls = len(classes)

    def init(i: int, o: int) -> np.ndarray:
        return (rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32)

    p = {
        "W1": init(FEATURE_DIM, h1), "b1": np.zeros(h1, np.float32),
        "W2": init(h1, h2), "b2": np.zeros(h2, np.float32),
        "W3": init(h2, n_cls), "b3": np.zeros(n_cls, np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(val) for k, val in p.items()}
    step = 0

    for epoch in range(epochs):
        order = rng.permutation(len(x))
        cur_lr = lr * (0.5 * (1 + np.cos(np.pi * epoch / epochs)))  # cosine decay
        for start in range(0, len(x), batch):
            idx = order[start : start + batch]
            xb = augment(x[idx], rng) if do_augment else x[idx]
            yb = y[idx]
            a0 = (xb - mean) / std
            z1 = a0 @ p["W1"] + p["b1"]
            a1 = np.maximum(z1, 0.0)
            z2 = a1 @ p["W2"] + p["b2"]
            a2 = np.maximum(z2, 0.0)
            probs = _softmax(a2 @ p["W3"] + p["b3"])

            d3 = probs
            d3[np.arange(len(idx)), yb] -= 1.0
            d3 /= len(idx)
            g = {"W3": a2.T @ d3, "b3": d3.sum(0)}
            d2 = (d3 @ p["W3"].T) * (z2 > 0)
            g["W2"], g["b2"] = a1.T @ d2, d2.sum(0)
            d1 = (d2 @ p["W2"].T) * (z1 > 0)
            g["W1"], g["b1"] = a0.T @ d1, d1.sum(0)

            step += 1
            for k in p:
                grad = g[k] + (weight_decay * p[k] if k.startswith("W") else 0.0)
                m[k] = 0.9 * m[k] + 0.1 * grad
                v[k] = 0.999 * v[k] + 0.001 * grad * grad
                mh, vh = m[k] / (1 - 0.9**step), v[k] / (1 - 0.999**step)
                p[k] = (p[k] - cur_lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    return LandmarkClassifier(classes, {"mean": mean, "std": std, **p})


def report(model: LandmarkClassifier, x: np.ndarray, labels: Sequence[str], conditions: Optional[Sequence[str]] = None) -> dict:
    """Overall, per-letter, per-condition accuracy and the most common confusions."""
    pred = model.predict(x)
    labels = list(labels)
    correct = np.array([a == b for a, b in zip(pred, labels)])
    out: dict = {"samples": len(labels), "accuracy": float(correct.mean()) if len(labels) else 0.0}
    out["per_letter"] = {
        c: round(float(correct[[l == c for l in labels]].mean()), 3) for c in sorted(set(labels))
    }
    if conditions is not None:
        conds = list(conditions)
        out["per_condition"] = {
            c: round(float(correct[[k == c for k in conds]].mean()), 3) for c in sorted(set(conds))
        }
    confusions: dict[str, int] = {}
    for t, p_ in zip(labels, pred):
        if t != p_:
            confusions[f"{t}->{p_}"] = confusions.get(f"{t}->{p_}", 0) + 1
    out["top_confusions"] = dict(sorted(confusions.items(), key=lambda kv: -kv[1])[:10])
    return out


def dump_json(obj: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
