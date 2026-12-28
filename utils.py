"""Fungsi inti aplikasi: muat model, preprocessing, prediksi, dan Grad-CAM.

Dipisah dari app.py supaya mudah diuji tanpa Streamlit.
Preprocessing HARUS sama dengan notebook training:
  crop margin -> resize bilinear 224x224 -> nilai piksel 0-255 (normalisasi ada di dalam model).
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
IMG_SIZE = (224, 224)

MODEL_FILES = {
    "MobileNetV2": "MobileNetV2_final.keras",
    "ResNet50V2": "ResNet50V2_final.keras",
}


# ───────────── konfigurasi dan model ─────────────
def available_models():
    return [n for n, f in MODEL_FILES.items() if (MODEL_DIR / f).exists()]


def load_class_names():
    with open(MODEL_DIR / "class_names.json") as f:
        return json.load(f)


def load_config():
    p = MODEL_DIR / "config.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"use_crop": True}


def load_model(name):
    return keras.models.load_model(MODEL_DIR / MODEL_FILES[name], compile=False)


# ───────────── preprocessing ─────────────
def crop_brain(img_bgr, thr=45, pad=5):
    """Potong margin hitam di sekitar otak. Jika gagal, kembalikan gambar asli."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img_bgr
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    H, W = img_bgr.shape[:2]
    if w * h < 0.2 * H * W:
        return img_bgr
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
    return img_bgr[y0:y1, x0:x1]


def prepare_image(pil_img, use_crop=True):
    """PIL -> (gambar RGB hasil crop untuk ditampilkan, array float32 224x224x3 untuk model)."""
    rgb = np.array(pil_img.convert("RGB"))
    if use_crop:
        bgr = crop_brain(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    arr = tf.image.resize(rgb, IMG_SIZE, method="bilinear").numpy().astype("float32")
    return rgb, arr


# ───────────── prediksi ─────────────
def predict_probs(model, arr):
    return model(arr[None], training=False).numpy()[0]


def ensemble_probs(models, arr):
    return np.mean([predict_probs(m, arr) for m in models], axis=0)


# ───────────── Grad-CAM ─────────────
def gradcam(model, arr, class_idx=None):
    """Kembalikan (heatmap 0-1, indeks kelas, probabilitas)."""
    base_layer = [l for l in model.layers if isinstance(l, keras.Model)][0]
    rescale = model.get_layer("rescale")
    head = [model.get_layer(n) for n in ("gap", "drop", "pred")]

    x = tf.convert_to_tensor(arr[None], tf.float32)
    with tf.GradientTape() as tape:
        conv = base_layer(rescale(x), training=False)
        tape.watch(conv)
        y = conv
        for l in head:
            y = l(y, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(y[0]))
        score = y[:, class_idx]

    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_idx, y[0].numpy()


def overlay(img_uint8, cam, alpha=0.4):
    """Tumpuk heatmap di atas gambar (img_uint8: RGB, ukuran bebas)."""
    h, w = img_uint8.shape[:2]
    heat = cv2.resize(cam, (w, h))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img_uint8 + alpha * heat)
