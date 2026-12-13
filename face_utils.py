import os
import urllib.request
import cv2
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _valid_model():
    return os.path.exists(YUNET_PATH) and os.path.getsize(YUNET_PATH) > 100_000


def _get_yunet_path():
    if not _valid_model():
        os.makedirs(MODEL_DIR, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    if not _valid_model():
        raise RuntimeError("YuNet model download is incomplete. Download it manually.")
    return YUNET_PATH


def extract_face_crop(pil_image: Image.Image, margin_ratio: float = 0.30):
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    rgb = np.array(pil_image)
    img_h, img_w = rgb.shape[:2]

    # Detect on a smaller copy, then map the box back to the original
    scale = min(1.0, 640 / max(img_h, img_w))
    small = cv2.resize(rgb, (round(img_w * scale), round(img_h * scale)))
    detector = cv2.FaceDetectorYN.create(
        _get_yunet_path(), "", (small.shape[1], small.shape[0]), 0.6, 0.3, 5
    )
    _, faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None:
        return None, None

    best = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = (best[:4] / scale).astype(int)

    cx, cy = x + w // 2, y + h // 2
    half = int(max(w, h) * (0.5 + margin_ratio))
    x1, y1, x2, y2 = cx - half, cy - half, cx + half, cy + half

    # Pad instead of clipping, so the crop always stays square
    pad = max(0, -x1, -y1, x2 - img_w, y2 - img_h)
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = padded[y1 + pad:y2 + pad, x1 + pad:x2 + pad]
    if crop.size == 0:
        return None, None

    box = (int(max(0, x1)), int(max(0, y1)), int(min(img_w, x2)), int(min(img_h, y2)))
    return Image.fromarray(crop), box


def sample_video_frames(video_path: str, max_frames: int = 12):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total_frames - 1, num=min(max_frames, total_frames), dtype=int)
    sampled = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_sec = round(float(idx) / fps, 2)
        sampled.append((int(idx), timestamp_sec, Image.fromarray(rgb)))

    cap.release()
    return sampled