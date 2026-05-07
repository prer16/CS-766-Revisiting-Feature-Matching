from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def apply_illumination(img: np.ndarray, alpha: float = 1.2, beta: float = 20.0) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def apply_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=0)


def apply_jpeg(img: np.ndarray, quality: int = 40) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if dec is None:
        raise RuntimeError("Failed to decode JPEG")
    return dec


def mild_scale(img: np.ndarray, scale: float = 0.9) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)


def save_transform_set(image_path: Path, out_dir: Path) -> None:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    transforms = {
        "illumination": apply_illumination(img),
        "blur": apply_blur(img),
        "jpeg": apply_jpeg(img),
        "scale": mild_scale(img),
    }

    for name, out_img in transforms.items():
        out_path = out_dir / f"{stem}_{name}.png"
        cv2.imwrite(str(out_path), out_img)
