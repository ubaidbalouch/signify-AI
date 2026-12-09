"""FastAPI ASL inference service.

Pipeline per frame:
  MediaPipe Hands (up to 2 hands) -> pick the signing hand -> landmark MLP (optional)
  + Vision Transformer on a clean single-hand crop -> blended letter probabilities.
"""
from __future__ import annotations

import base64
import csv
import os
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from hands import FEATURE_DIM, Hand, actual_side, crop_hand, normalize_landmarks, select_hand
from landmark_model import LandmarkClassifier

BASE_DIR = Path(__file__).parent
MODEL_ID = os.getenv("ASL_MODEL_ID", "dima806/asl_alphabet_image_detection")
LANDMARK_MODEL_PATH = Path(os.getenv("LANDMARK_MODEL_PATH", BASE_DIR / "models" / "letters.npz"))
SAMPLES_PATH = Path(os.getenv("SAMPLES_PATH", BASE_DIR / "data" / "samples.csv"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
CROP_PADDING = float(os.getenv("CROP_PADDING", "1.8"))
LANDMARK_WEIGHT = min(1.0, max(0.0, float(os.getenv("LANDMARK_WEIGHT", "0.65"))))
DETECTION_CONFIDENCE = float(os.getenv("DETECTION_CONFIDENCE", "0.5"))
ALLOW_SAMPLE_COLLECTION = os.getenv("ALLOW_SAMPLE_COLLECTION", "0").lower() in ("1", "true", "yes")
IGNORED_CLASSES = {"nothing", "del", ""}
SAMPLE_LABELS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {"space"}
CONDITIONS = {"single", "other_hand_visible", "two_hand"}

app = FastAPI(title="Signify AI inference", version="3.0.0")
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


class Frame(BaseModel):
    image: str
    hand: str = "auto"  # auto | left | right: which hand is fingerspelling
    sticky: Optional[str] = None  # side used on the previous frame ("Left"/"Right")
    mirrored: bool = False  # True when the client sent an already-mirrored (selfie) frame


class SampleFrame(Frame):
    label: str
    condition: str = "single"
    session: str = "default"


def _normalise_side(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return "Left" if value.lower().startswith("l") else "Right"


class Inference:
    def __init__(self) -> None:
        self.processor = None
        self.model = None
        self.hands = None
        self.landmark: Optional[LandmarkClassifier] = None
        self.error = ""
        self._hands_lock = threading.Lock()  # MediaPipe graphs are not thread-safe
        self._samples_lock = threading.Lock()
        self.load()

    def load(self) -> None:
        errors: list[str] = []
        try:
            import mediapipe as mp

            # static_image_mode keeps the server stateless so several users can share one tracker.
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=DETECTION_CONFIDENCE,
            )
        except Exception as exc:
            errors.append(f"MediaPipe unavailable: {exc}")

        try:
            self.landmark = LandmarkClassifier.load(LANDMARK_MODEL_PATH)
        except Exception as exc:
            errors.append(f"Landmark model could not be loaded: {exc}")

        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
            self.model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
            self.model.eval()
        except Exception as exc:
            self.model = None
            self.processor = None
            errors.append(f"Could not load ASL image model ({MODEL_ID}): {exc}")

        self.error = "; ".join(errors) if not self.ready else ""

    @property
    def ready(self) -> bool:
        return self.hands is not None and (self.landmark is not None or self.model is not None)

    # --- detection -----------------------------------------------------------------

    def detect(self, rgb: np.ndarray, mirrored: bool) -> list[Hand]:
        with self._hands_lock:
            result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return []
        detected: list[Hand] = []
        for lms, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
            cls = handed.classification[0]
            pts = np.array([[lm.x, lm.y, lm.z] for lm in lms.landmark], dtype=np.float32)
            detected.append(Hand(pts=pts, side=actual_side(cls.label, mirrored), score=float(cls.score)))
        return detected

    # --- classification ------------------------------------------------------------

    def _vit_probs(self, crop: np.ndarray) -> dict[str, float]:
        import torch

        inputs = self.processor(images=Image.fromarray(crop), return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self.model(**inputs).logits, dim=-1)[0]
        id2label = self.model.config.id2label
        return {str(id2label[i]): float(probs[i]) for i in range(len(probs))}

    def _landmark_probs(self, hand: Hand, width: int, height: int) -> dict[str, float]:
        feat = normalize_landmarks(hand.pts, width, height, mirror=hand.side == "Left")
        probs = self.landmark.predict_proba(feat)[0]
        return {c: float(p) for c, p in zip(self.landmark.classes, probs)}

    def classify(self, rgb: np.ndarray, hand: Hand, others: list[Hand]) -> tuple[dict[str, float], str, float]:
        """Return (letter probabilities, source, probability mass the image model put on 'nothing'/'del')."""
        h, w, _ = rgb.shape
        land = self._landmark_probs(hand, w, h) if self.landmark is not None else None
        vit = None
        if self.model is not None:
            vit = self._vit_probs(crop_hand(rgb, hand, others, pad=CROP_PADDING))

        vit_blank = sum(p for c, p in (vit or {}).items() if c in IGNORED_CLASSES)
        if vit is not None:
            vit = {c: p for c, p in vit.items() if c not in IGNORED_CLASSES}
            total = sum(vit.values()) or 1.0
            vit = {c: p / total for c, p in vit.items()}

        if land is not None and vit is not None:
            labels = set(land) | set(vit)
            probs = {c: LANDMARK_WEIGHT * land.get(c, 0.0) + (1 - LANDMARK_WEIGHT) * vit.get(c, 0.0) for c in labels}
            return probs, "ensemble", vit_blank
        if land is not None:
            return land, "landmark", 0.0
        return vit or {}, "vit", vit_blank

    # --- API entry points ----------------------------------------------------------

    def predict(self, frame: np.ndarray, req: Frame) -> dict:
        if not self.ready:
            raise RuntimeError(self.error or "Model is not ready")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = self.detect(rgb, req.mirrored)
        base = {"model_ready": True, "hand_count": len(hands), "top": [], "probs": {}, "hands": []}

        if not hands:
            return {**base, "label": "", "confidence": 0.0, "detected": False, "hand_present": False,
                    "message": "Position your hand in the guide"}

        chosen = select_hand(hands, req.hand, _normalise_side(req.sticky))
        hand = hands[chosen]
        others = [h for i, h in enumerate(hands) if i != chosen]
        base["selected_side"] = hand.side
        base["hands"] = [
            {"side": h.side, "selected": i == chosen,
             "landmarks": [[round(float(x), 4), round(float(y), 4)] for x, y, _ in h.pts]}
            for i, h in enumerate(hands)
        ]

        probs, source, vit_blank = self.classify(rgb, hand, others)
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        top = [{"label": " " if c == "space" else c, "p": round(p, 4)} for c, p in ranked[:3]]
        base.update(top=top, probs={t["label"]: t["p"] for t in ranked_top(ranked, 6)}, source=source)

        if not ranked:
            return {**base, "label": "", "confidence": 0.0, "detected": False, "hand_present": True,
                    "message": "Hold a clear ASL letter sign"}

        raw_label, confidence = ranked[0]
        # Only the image-only path may veto a frame as "no sign"; landmarks already prove a hand is there.
        if source == "vit" and vit_blank > confidence:
            return {**base, "label": "", "confidence": vit_blank, "detected": False, "hand_present": True,
                    "message": "Hold a clear ASL letter sign"}
        if confidence < CONFIDENCE_THRESHOLD:
            return {**base, "label": "", "confidence": confidence, "detected": False, "hand_present": True,
                    "message": f"Low confidence: {raw_label} ({confidence:.0%})"}

        return {**base, "label": " " if raw_label == "space" else raw_label, "confidence": confidence,
                "detected": True, "hand_present": True}

    def record(self, frame: np.ndarray, req: SampleFrame) -> dict:
        """Append the signing hand's normalised landmarks (never the image) to the training CSV."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = self.detect(rgb, req.mirrored)
        if not hands:
            return {"saved": False, "reason": "no hand detected"}
        hand = hands[select_hand(hands, req.hand, _normalise_side(req.sticky))]
        h, w, _ = rgb.shape
        feat = normalize_landmarks(hand.pts, w, h, mirror=hand.side == "Left")
        row = [req.label, hand.side, len(hands), req.condition, req.session[:48], *[f"{v:.5f}" for v in feat]]
        with self._samples_lock:
            SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
            new_file = not SAMPLES_PATH.exists()
            with SAMPLES_PATH.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if new_file:
                    writer.writerow(["label", "side", "hand_count", "condition", "session", *[f"f{i}" for i in range(FEATURE_DIM)]])
                writer.writerow(row)
            count = sum(1 for _ in SAMPLES_PATH.open(encoding="utf-8")) - 1
        return {"saved": True, "total_samples": count, "hand_count": len(hands)}


def ranked_top(ranked: list[tuple[str, float]], n: int) -> list[dict]:
    return [{"label": " " if c == "space" else c, "p": round(p, 4)} for c, p in ranked[:n]]


engine = Inference()


def _decode(image: str) -> np.ndarray:
    encoded = image.split(",", 1)[-1]
    raw = base64.b64decode(encoded, validate=True)
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("The supplied frame is not a readable image")
    return frame


@app.get("/health")
def health():
    return {
        "model_ready": engine.ready,
        "model_id": MODEL_ID,
        "image_model": engine.model is not None,
        "landmark_model": engine.landmark is not None,
        "collection_enabled": ALLOW_SAMPLE_COLLECTION,
        "message": "Model loaded" if engine.ready else engine.error,
    }


@app.post("/predict")
def predict(payload: Frame):
    if not engine.ready:
        raise HTTPException(status_code=503, detail=engine.error or "Model is not ready")
    try:
        return engine.predict(_decode(payload.image), payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Inference failed: {exc}") from exc


@app.post("/sample")
def sample(payload: SampleFrame):
    """Record a labelled landmark sample for training. Disabled unless ALLOW_SAMPLE_COLLECTION=1."""
    if not ALLOW_SAMPLE_COLLECTION:
        raise HTTPException(status_code=403, detail="Sample collection is disabled on this server")
    if payload.label not in SAMPLE_LABELS or payload.condition not in CONDITIONS:
        raise HTTPException(status_code=422, detail="Unknown label or condition")
    if not engine.ready:
        raise HTTPException(status_code=503, detail=engine.error or "Model is not ready")
    try:
        return engine.record(_decode(payload.image), payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not record sample: {exc}") from exc
