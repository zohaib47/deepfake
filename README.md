# 🔍 VeriScan Forensics — Deepfake & Manipulation Detector

An end-to-end forensic deepfake detection system powered by a fine-tuned **Swin Transformer (Swin-Tiny)**, automated **YuNet face detection**, and **Explainable AI (Grad-CAM++)** for visual manipulation heatmaps. The system inspects both static portrait images and video files (sampling frames over time) to identify synthetic artifacts and deepfakes.

![Confusion Matrix](confusion_matrix.png)

---

## 🌟 Key Features

- **Dual Media Forensics**: Analyzes static portraits (`.jpg`, `.jpeg`, `.png`, `.webp`) and video clips (`.mp4`, `.avi`, `.mov`, `.mkv`).
- **High-Precision Face Localization**: Uses OpenCV's **YuNet** (`cv2.FaceDetectorYN`) deep learning detector with square-padded bounding box cropping (30% boundary margin) to isolate faces before inference.
- **Vision Transformer Backbone**: Powered by a fine-tuned **Swin-Tiny** (`microsoft/swin-tiny-patch4-window7-224`) model with shifted window self-attention for subtle synthetic artifact recognition.
- **Explainable AI (Swin Grad-CAM++)**: Bespoke Grad-CAM++ implementation adapted for Swin Transformer token layouts (`[B, N, C] → [B, H, W, C]`) generating high-resolution spatial heatmaps of manipulated facial zones.
- **Video Temporal Timeline**: Samples up to 12 evenly-spaced frames from uploaded videos, tracking frame-by-frame manipulation confidence and selecting the peak suspicious frame for visual audit.
- **Interactive Web Dashboard**:
  - Live webcam capture directly inside the browser.
  - Interactive **curtain / wipe slider** to compare original face crop with Grad-CAM++ overlay.
  - **Side-by-side** inspection mode.
  - Frame-by-frame manipulation bar chart for video uploads.
  - Downloadable JSON forensic audit report and full-resolution Grad-CAM++ heatmap.
  - In-session scan history table.
- **FastAPI REST API**: High-performance asynchronous backend with OpenAPI documentation (`/docs`).

---

## 🏗️ System Architecture

```text
Uploaded Image / Video Clip / Webcam Snapshot
                     │
                     ▼
  ┌──────────────────────────────────────┐
  │         OpenCV YuNet ONNX            │  Fast face detection
  │  (face_detection_yunet_2023mar.onnx) │  & square-padded crop
  └──────────────────┬───────────────────┘
                     │  224×224 normalized crop
                     ▼
  ┌──────────────────────────────────────┐
  │     Swin Transformer (Swin-Tiny)     │  Shifted-window self-attention
  │     Image Classification Head        │  Binary: FAKE vs REAL
  └──────────────────┬───────────────────┘
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
┌──────────────────┐  ┌───────────────────────────────────┐
│ Softmax Prob.    │  │       Swin Grad-CAM++             │
│ & Verdict Engine │  │ Target: swin.encoder.layers[-1]   │
│ (FAKE/REAL/WARN) │  │ Generates manipulation heatmaps   │
└─────────┬────────┘  └─────────────────┬─────────────────┘
          │                             │
          └──────────────┬──────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│              VeriScan Forensics Web UI                  │
│ • Curtain comparison slider                             │
│ • Video timeline bars                                   │
│ • JSON report & heatmap download                        │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```text
deepfake-identifier/
├── app.py                     # FastAPI application & inference endpoints
├── train.py                   # Model training, validation, & evaluation pipeline
├── face_utils.py              # YuNet face detector & video frame extraction
├── gradcam_utils.py           # Swin Transformer Grad-CAM++ implementation
├── requirements.txt           # Python package dependencies
├── confusion_matrix.png       # Test set evaluation confusion matrix
├── templates/
│   └── index.html             # Responsive single-page forensic dashboard
├── model/
│   ├── config.json            # Swin Transformer model configuration
│   ├── model.safetensors      # Fine-tuned model weights
│   ├── preprocessor_config.json # Feature extractor / image processor config
│   └── face_detection_yunet_2023mar.onnx # YuNet face detection ONNX weights
└── dataset/                   # Dataset splits (Train, Val, Test)
    ├── train/
    │   ├── FAKE/
    │   └── REAL/
    ├── val/
    │   ├── FAKE/
    │   └── REAL/
    └── test/
        ├── FAKE/
        └── REAL/
```

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10+ (Python 3.11 or 3.12 recommended)
- CUDA-compatible GPU (optional, runs on CPU by default if GPU is unavailable)

### 2. Installation

Clone or navigate to the project directory:

```bash
cd deepfake-identifier
```

Create and activate a virtual environment:

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note**: If `model/face_detection_yunet_2023mar.onnx` is not present, `face_utils.py` will automatically download it on first run from the official OpenCV Zoo.

### 3. Running the Web Application

Start the FastAPI server with Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser and navigate to:
```
http://localhost:8000
```

---

## 📡 API Reference

Interactive API documentation is automatically available at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc` (ReDoc).

### `GET /`
Returns the single-page forensic web application.

### `POST /analyze`
Accepts a multipart form upload containing an image or video file.

- **Request Body**:
  - `file`: Multipart file (`image/*` or `video/*`).
- **Supported Extensions**:
  - Images: `.jpg`, `.jpeg`, `.png`, `.webp`
  - Videos: `.mp4`, `.avi`, `.mov`, `.mkv`

#### Example Response (Image):
```json
{
  "media_type": "image",
  "verdict": "FAKE",
  "fake_probability": 94.62,
  "real_probability": 5.38,
  "cropped_face": "data:image/png;base64,...",
  "gradcam_heatmap": "data:image/png;base64,..."
}
```

#### Example Response (Video):
```json
{
  "media_type": "video",
  "verdict": "FAKE",
  "fake_probability": 87.45,
  "real_probability": 12.55,
  "frames_analyzed": 12,
  "cropped_face": "data:image/png;base64,...",
  "gradcam_heatmap": "data:image/png;base64,...",
  "timeline": [
    {
      "frame": 0,
      "timestamp_sec": 0.0,
      "verdict": "FAKE",
      "fake_probability": 82.1
    },
    {
      "frame": 24,
      "timestamp_sec": 1.0,
      "verdict": "FAKE",
      "fake_probability": 91.5
    }
  ]
}
```

#### Verdict Logic:
- `FAKE`: Fake probability $\ge 70\%$ (or $\ge 50\%$ average for video with confident signals).
- `REAL`: Real probability $\ge 70\%$.
- `INCONCLUSIVE / SUSPICIOUS`: When neither probability reaches $70\%$, indicating potential compression degradation or ambiguous facial geometry.

---

## 🧠 Model Training & Evaluation

The training script (`train.py`) fine-tunes `microsoft/swin-tiny-patch4-window7-224` on balanced face image datasets.

### Dataset Pipeline
1. Uses `kagglehub` to download the `manjilkarki/deepfake-and-real-images` dataset (or uses local images inside `dataset/`).
2. Splits data into **Train (70%)**, **Validation (15%)**, and **Test (15%)** sets.
3. Applies realistic data augmentations to prevent overfitting to clean synthetic artifacts:
   - Custom **JPEG compression artifacts** simulation (quality 55–95, $p=0.5$).
   - Random horizontal flips ($p=0.5$).
   - Color jitter (brightness & contrast).
   - Normalization using Swin feature processor statistics.

### Run Training

```bash
python train.py
```

### Loss & Optimization
- **Optimizer**: AdamW (`lr=2e-5`, `weight_decay=1e-2`)
- **Loss Function**: Cross-Entropy with label smoothing (`0.05`)
- **Metrics Computed**: Precision, Recall, F1-Score, ROC-AUC score, and confusion matrix visualization (`confusion_matrix.png`).

---

## 🔬 Explainable AI (Grad-CAM++)

Traditional Convolutional Neural Network Grad-CAM implementations fail on Swin Transformer outputs due to shifted window patch tokenization.

`gradcam_utils.py` solves this via:
1. Registering forward hooks on the final Swin stage (`model.swin.encoder.layers[-1]`).
2. Reshaping flattened patch tokens $B \times N \times C$ back into a 2D spatial grid $B \times \sqrt{N} \times \sqrt{N} \times C$.
3. Calculating Grad-CAM++ higher-order derivatives (2nd and 3rd gradient powers) to generate weighted activation maps.
4. Normalizing and blending the resulting jet colormap onto the original face crop for intuitive visual inspection of manipulated boundary regions.

---

## 🛡️ License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details if applicable.
