# Signify AI — Deep Learning Based Real-Time ASL Recognition System

A deep learning–powered American Sign Language (ASL) fingerspelling recognition system that combines **Computer Vision (MediaPipe + OpenCV)** and a **Vision Transformer (ViT) Deep Neural Network** to translate live webcam handshapes into text and speech in real time.

---

## Importance

Communication barriers between Deaf or hard-of-hearing individuals who use sign language and non-signers remain a major everyday challenge across education, healthcare, customer service, and workplaces.

Deep learning makes it possible to bridge this gap without specialized hardware:
- **Camera-Only Accessibility:** Replaces expensive sensor gloves or depth cameras with a standard webcam and neural network inference.
- **Real-Time Learning Aid:** Gives ASL beginners instant visual feedback (predicted letter, neural network softmax confidence score, and steady-hold lock-in) to verify handshape accuracy.
- **Privacy-First Inference:** Runs locally in a containerized Python service with zero video or image storage on disk.

---

## Application

- **ASL Alphabet Learning & Practice:** Interactive studio for practicing `A`–`Z` fingerspelling with live confidence feedback.
- **Assistive Communication & Speech Synthesis:** Converts recognized handshapes into editable sentences with one-click **Copy** and **Text-to-Speech (`speechSynthesis`)**.
- **Accessible Service Desks & Kiosks:** Lightweight browser interface for spelling names, IDs, or short messages in public spaces.
- **Deep Learning & Computer Vision Showcase:** Demonstrates an end-to-end production architecture integrating a modern React/Next.js frontend with a PyTorch + Transformers inference API.

---

## Technologies & Deep Learning Stack

| Layer | Technology | Role in Project |
| :--- | :--- | :--- |
| **Deep Learning Model** | **Vision Transformer (`dima806/asl_alphabet_image_detection`)** | Fine-tuned ViT (`google/vit-base-patch16-224-in21k`) neural network that classifies cropped hand images into 29 ASL classes (`A`–`Z`, `space`, `del`, `nothing`) using patch-based self-attention. |
| **Deep Learning Framework** | **PyTorch (`2.5.1+cpu`) & Hugging Face `transformers` (`4.46.3`)** | Executes forward-pass tensor inference (`torch.no_grad()`) and softmax probability scoring on CPU. |
| **Hand Landmark Neural Pipeline** | **MediaPipe Hands (`0.10.21`)** | Two-stage ML pipeline (palm detector + 21-point 3D hand landmark regression) for real-time hand tracking (`static_image_mode=False`, `max_num_hands=1`). |
| **Computer Vision** | **OpenCV (`opencv-python-headless`) & Pillow** | Base64 JPEG decoding, BGR-to-RGB color conversion, and dynamic square ROI cropping around detected hand landmarks. |
| **Inference API** | **FastAPI & Uvicorn** | High-performance Python 3.10 REST API exposing `/health` and `/predict` with CORS support. |
| **Containerization** | **Docker (`python:3.10-slim`)** | Packages Python 3.10, CPU PyTorch, MediaPipe, and pre-cached ViT model weights into a reproducible container. |
| **Frontend Studio** | **Next.js 14, React 18, TypeScript, Tailwind CSS & shadcn/ui (Radix)** | Responsive 3-step user interface for live webcam capture, confidence thresholding, sentence building, and prediction history review. |

---

## Working

1. **Model Initialization:** On container startup, FastAPI ([backend/main.py](backend/main.py)) initializes the MediaPipe Hands tracker and loads the pre-trained Vision Transformer (`dima806/asl_alphabet_image_detection`) into memory. The frontend checks `GET /health` to verify `model_ready: true`.
2. **Live Frame Streaming:** When the user clicks **Start Camera** in [app/page.tsx](app/page.tsx), the browser captures webcam frames via `getUserMedia` (preserving the camera's natural aspect ratio, scaled up to `640px`) and sends base64 JPEG frames every `150ms` to `POST /predict`.
3. **Real-Time Neural Inference & Stabilization:**
   - If MediaPipe detects no hand, the backend returns `hand_present: false` and rearms character capture.
   - When a hand is detected, the backend crops the hand region and runs ViT forward inference, returning the predicted letter and softmax confidence.
   - The frontend averages letter probabilities over the last 5 frames and shows the live candidate, the top‑3 guesses, a confidence bar and **Steady Hold (`1/3` → `3/3`)** progress. Once the averaged confidence meets the user's **Required Confidence** threshold (`40%`–`90%`, default `50%`) and **3 recent frames agree**, the letter is appended to **Your Sentence** and recorded in **Recent Predictions**.
4. **Repeat & Edit Controls:** Lowering the hand or switching signs rearms capture for repeated letters. Users can also use **Space**, **Backspace**, **Clear**, **Copy**, and **Speak**.

---

## Methodology

The deep learning inference pipeline processes each webcam frame through five stages:

```text
Webcam Frame (JPEG)
   │
   ▼
[1. OpenCV Decoding] ──► Decode base64 JPEG & convert BGR → RGB
   │
   ▼
[2. MediaPipe Hands] ──► Palm detection + 21 3D hand landmarks (continuous tracking)
   │
   ▼
[3. Dynamic ROI Crop] ─► Square bounding box around landmarks (1.35× padding)
   │
   ▼
[4. Vision Transformer] ► Patch embedding + self-attention layers → Softmax logits
   │
   ▼
[5. Temporal Smoothing] ► Filter non-letters + 2-frame confidence lock-in
```

1. **Image Decoding & Color Normalization:** Frames are decoded with `cv2.imdecode` and converted to RGB.
2. **Neural Hand Tracking:** MediaPipe Hands runs with `static_image_mode=False`, `model_complexity=1`, `min_detection_confidence=0.25`, and `min_tracking_confidence=0.25` to maintain continuous landmark tracking across frames.
3. **Background-Reducing ROI Extraction:** From the 21 `(x, y)` landmarks, a square bounding box with `1.35×` padding is computed and cropped so the classifier focuses on the handshape rather than background clutter.
4. **Vision Transformer Classification:** `AutoImageProcessor` resizes and normalizes the hand crop (`224×224`) for the ViT model. Logits are converted to probabilities via `torch.softmax(logits, dim=-1)`.
5. **Post-Processing & Debouncing:** Classes `nothing` and `del` are filtered out, `space` is mapped to `" "`, and the frontend requires 2 consecutive frames above the configured threshold before committing a character.

---

## Limitations

- **Static Fingerspelling Only:** Recognizes isolated ASL alphabet handshapes (`A`–`Z` and `space`), not continuous ASL grammar, facial expressions, or dynamic motion signs (such as `J` and `Z` motion trajectories).
- **Single-Hand Support:** Configured for one hand at a time (`max_num_hands=1`).
- **Environmental Sensitivity:** Because the ViT model classifies cropped RGB pixels, dim lighting, motion blur, or cluttered backgrounds can lower prediction confidence.
- **Hardware & Browser Constraints:** Browser webcam access requires `localhost` or `HTTPS`, and CPU-based PyTorch + ViT inference benefits from adequate host RAM and CPU cores.

---

## Quick Start

### 1. Start the Deep Learning Backend (Docker)

```powershell
docker build -t signify-inference ./backend
docker run -d --name signify-inference -p 8000:8000 `
  -e CORS_ORIGINS=http://localhost:3000 `
  signify-inference
```

Verify model readiness at `http://localhost:8000/health`.

### 2. Start the Frontend Studio (Next.js)

```powershell
npm.cmd install
Copy-Item .env.example .env.local
npm.cmd run dev
```

Open `http://localhost:3000` and click **Start Camera**.


---

## Accuracy & Two-Hand Handling

- **Up to two hands are tracked.** The *signing hand* is chosen with the **Auto / Right / Left** control (Auto keeps the previously used hand, otherwise prefers the raised one). The other hand is drawn dashed in the overlay, blanked out of the image crop, and never reaches the classifier.
- **Left hands are mirrored** so they look like the right hands the image model was trained on; MediaPipe's handedness is corrected for the un-mirrored frames the browser sends.
- **Landmark classifier (optional, recommended).** A small numpy MLP over the 21 hand landmarks (wrist-centred, scale-normalised, left hands mirrored) ignores background, lighting and skin tone. When `backend/models/letters.npz` exists the API blends it with the ViT (`LANDMARK_WEIGHT`).
- **Stateless, thread-safe tracker.** `static_image_mode=True` plus a lock, so concurrent users no longer share tracking state.
- **Word suggestions.** Completions and one/two-edit corrections (`HELO` → `HELLO`, `THNAK` → `THANK`) appear under the sentence box.

### Training the landmark model

```bash
cd backend
# 1) Collect: set ALLOW_SAMPLE_COLLECTION=1, start the API + studio, open "Record Training Samples",
#    and record bursts per letter (include "other hand resting in view" and two-hand scenes).
#    Only landmarks are stored (data/samples.csv) — never images.
# 2) Optionally bootstrap from a public image dataset laid out as <root>/A/*.jpg, <root>/B/*.jpg ...
python extract_landmarks.py path/to/asl_alphabet_train --out data/kaggle.csv --per-class 300
# 3) Train (holds out whole recording sessions for validation) and evaluate
python train_landmarks.py data/samples.csv data/kaggle.csv
python eval.py data/samples.csv       # overall, per-letter, per-scene accuracy + top confusions
```

Run the tests with `python -m unittest discover -s tests` (backend) and `npm test` (frontend logic).

### Known limitations

- **J and Z** are signed with motion and cannot be recognised from a single frame.
- **Whole-word signs** (most two-hand ASL signs) are not supported yet: that needs a sequence model trained on a word dataset such as Google's ISLR (250 signs), plus browser-side tracking for the frame rate. The two-hand plumbing here is the groundwork for it.
- The shipped image model is trained on plain-background photos; real webcam accuracy improves mainly by recording your own samples and training the landmark model.
