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
| **Frontend Studio** | **Next.js 14, React 18, TypeScript** | Responsive 3-step user interface for live webcam capture, confidence thresholding, sentence building, and prediction history review. |

---

## Working

1. **Model Initialization:** On container startup, FastAPI ([backend/main.py](backend/main.py)) initializes the MediaPipe Hands tracker and loads the pre-trained Vision Transformer (`dima806/asl_alphabet_image_detection`) into memory. The frontend checks `GET /health` to verify `model_ready: true`.
2. **Live Frame Streaming:** When the user clicks **Start Camera** in [app/page.tsx](app/page.tsx), the browser captures webcam frames via `getUserMedia` (preserving the camera's natural aspect ratio, scaled up to `640px`) and sends base64 JPEG frames every `150ms` to `POST /predict`.
3. **Real-Time Neural Inference & Stabilization:**
   - If MediaPipe detects no hand, the backend returns `hand_present: false` and rearms character capture.
   - When a hand is detected, the backend crops the hand region and runs ViT forward inference, returning the predicted letter and softmax confidence.
   - The frontend displays the live candidate, confidence bar, and **Steady Hold (`1/2` → `2/2`)** progress. Once **2 consecutive frames** meet the user's **Required Confidence** threshold (`40%`–`90%`, default `50%`), the letter is appended to **Your Sentence** and recorded in **Recent Predictions**.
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
