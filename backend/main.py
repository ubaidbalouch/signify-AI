"""FastAPI ASL inference service using MediaPipe Hands + a pre-trained Hugging Face ViT classifier."""
from __future__ import annotations

import base64
import os

import cv2
import mediapipe as mp
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = os.getenv("ASL_MODEL_ID", "dima806/asl_alphabet_image_detection")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))

app = FastAPI(title="Signify AI inference", version="2.0.0")
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


class Frame(BaseModel):
    image: str


class Inference:
    def __init__(self) -> None:
        self.processor = None
        self.model = None
        self.hands = None
        self.error = ""
        self.load()

    def load(self) -> None:
        try:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=1,
                min_detection_confidence=0.25,
                min_tracking_confidence=0.25,
            )
            self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
            self.model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
            self.model.eval()
            self.error = ""
        except Exception as exc:
            self.model = None
            self.processor = None
            self.error = f"Could not load ASL model ({MODEL_ID}): {exc}"

    @property
    def ready(self) -> bool:
        return self.model is not None and self.processor is not None and self.hands is not None

    def _crop_hand(self, rgb: np.ndarray, landmarks) -> Image.Image:
        h, w, _ = rgb.shape
        xs = [lm.x * w for lm in landmarks.landmark]
        ys = [lm.y * h for lm in landmarks.landmark]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        box_size = max(x_max - x_min, y_max - y_min) * 1.35
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        half = box_size / 2.0

        x1 = max(0, int(cx - half))
        y1 = max(0, int(cy - half))
        x2 = min(w, int(cx + half))
        y2 = min(h, int(cy + half))
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return Image.fromarray(rgb)
        return Image.fromarray(crop)

    def predict(self, frame: np.ndarray) -> dict:
        if not self.ready:
            raise RuntimeError(self.error or "Model is not ready")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            print("[predict] no hand detected", flush=True)
            return {
                "label": "",
                "confidence": 0.0,
                "detected": False,
                "hand_present": False,
                "model_ready": True,
                "message": "Position your hand in the guide",
            }

        hand_crop = self._crop_hand(rgb, result.multi_hand_landmarks[0])
        inputs = self.processor(images=hand_crop, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]

        class_id = int(torch.argmax(probs))
        confidence = float(probs[class_id])
        raw_label = str(self.model.config.id2label.get(class_id, ""))
        print(f"[predict] hand=True raw={raw_label} conf={confidence:.3f}", flush=True)

        if raw_label in ("nothing", "del", ""):
            return {
                "label": "",
                "confidence": confidence,
                "detected": False,
                "hand_present": True,
                "model_ready": True,
                "message": "Hold a clear ASL letter sign",
            }

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "label": "",
                "confidence": confidence,
                "detected": False,
                "hand_present": True,
                "model_ready": True,
                "message": f"Low confidence: {raw_label} ({confidence:.0%})",
            }

        label = " " if raw_label == "space" else raw_label
        return {
            "label": label,
            "confidence": confidence,
            "detected": True,
            "hand_present": True,
            "model_ready": True,
        }


engine = Inference()


@app.get("/health")
def health():
    return {
        "model_ready": engine.ready,
        "model_id": MODEL_ID,
        "message": "Model loaded" if engine.ready else engine.error,
    }


@app.post("/predict")
def predict(payload: Frame):
    if not engine.ready:
        raise HTTPException(status_code=503, detail=engine.error or "Model is not ready")
    try:
        encoded = payload.image.split(",", 1)[-1]
        raw = base64.b64decode(encoded, validate=True)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("The supplied frame is not a readable image")
        return engine.predict(frame)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Inference failed: {exc}") from exc
