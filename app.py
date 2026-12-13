import base64
import io
import os
import tempfile
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

from face_utils import extract_face_crop, sample_video_frames
from gradcam_utils import SwinGradCAMPlusPlus

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
TEMPLATE_PATH = os.path.join(BASE_DIR, "templates", "index.html")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
model = AutoModelForImageClassification.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()

infer_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
])

app = FastAPI(title="Forensic Deepfake Identifier API")


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def analyze_single_face(face_img: Image.Image, generate_cam: bool = False):
    tensor = infer_tf(face_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(pixel_values=tensor).logits
        probs = torch.softmax(logits, dim=1)[0]

    fake_idx = model.config.label2id.get("FAKE", 0)
    real_idx = model.config.label2id.get("REAL", 1)

    fake_prob = round(float(probs[fake_idx]) * 100, 2)
    real_prob = round(float(probs[real_idx]) * 100, 2)

    if max(fake_prob, real_prob) < 70.0:
        verdict = "INCONCLUSIVE / SUSPICIOUS"
    else:
        verdict = "FAKE" if fake_prob >= real_prob else "REAL"

    cam_b64 = None
    if generate_cam:
        target_layer = model.swin.encoder.layers[-1]
        cam_engine = SwinGradCAMPlusPlus(model, target_layer)
        try:
            heatmap_img = cam_engine.generate(tensor, face_img, target_class=fake_idx)
            cam_b64 = pil_to_base64(heatmap_img)
        finally:
            cam_engine.close()

    return {
        "verdict": verdict,
        "fake_probability": fake_prob,
        "real_probability": real_prob,
        "cropped_face": pil_to_base64(face_img) if generate_cam else None,
        "gradcam_heatmap": cam_b64,
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.post("/analyze")
async def analyze_media(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    content = await file.read()

    if filename.endswith((".jpg", ".jpeg", ".png", ".webp")):
        try:
            pil_img = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        face_crop, bbox = extract_face_crop(pil_img)
        if face_crop is None:
            raise HTTPException(status_code=400, detail="No human face detected in the uploaded image.")

        result = analyze_single_face(face_crop, generate_cam=True)
        return {"media_type": "image", **result}

    if filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
        suffix = os.path.splitext(filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            frames = sample_video_frames(tmp_path, max_frames=12)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        if not frames:
            raise HTTPException(status_code=400, detail="Could not read frames from video.")

        frame_results = []
        peak_face = None
        peak_fake_prob = -1.0

        for frame_idx, ts_sec, frame_pil in frames:
            face_crop, _ = extract_face_crop(frame_pil)
            if face_crop is None:
                continue
            res = analyze_single_face(face_crop, generate_cam=False)
            frame_results.append({
                "frame": frame_idx,
                "timestamp_sec": ts_sec,
                "verdict": res["verdict"],
                "fake_probability": res["fake_probability"],
            })
            if res["fake_probability"] > peak_fake_prob:
                peak_fake_prob = res["fake_probability"]
                peak_face = face_crop

        if not frame_results:
            raise HTTPException(status_code=400, detail="No clear face detected in any sampled video frame.")

        avg_fake = round(sum(r["fake_probability"] for r in frame_results) / len(frame_results), 2)
        avg_real = round(100.0 - avg_fake, 2)
        peak_cam = analyze_single_face(peak_face, generate_cam=True)

        if max(avg_fake, avg_real) < 70.0:
            overall_verdict = "INCONCLUSIVE / SUSPICIOUS"
        else:
            overall_verdict = "FAKE" if avg_fake >= 50.0 else "REAL"

        return {
            "media_type": "video",
            "verdict": overall_verdict,
            "fake_probability": avg_fake,
            "real_probability": avg_real,
            "frames_analyzed": len(frame_results),
            "cropped_face": peak_cam["cropped_face"],
            "gradcam_heatmap": peak_cam["gradcam_heatmap"],
            "timeline": frame_results,
        }

    raise HTTPException(status_code=400, detail="Unsupported format. Upload JPG, PNG, WEBP, MP4, AVI, or MOV.")