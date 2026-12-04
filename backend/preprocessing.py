"""Shared inference/training input contract: RGB 224×224, MobileNetV2 [-1,1]."""
from io import BytesIO
import warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SIZE = (224, 224)
MAX_BYTES = 20 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000

def read_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose an image smaller than 20 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Use JPEG, PNG or WebP.")
                if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("Image is too large; resize it first.")
                source.load()
                return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("This file is not a valid supported image.") from exc

def resize_rgb(image: Image.Image) -> np.ndarray:
    # Training directly calls this same Pillow resize function.
    return np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32)

def preprocess(image: Image.Image) -> np.ndarray:
    return (resize_rgb(image) / 127.5 - 1.0)[None, ...]

def quality_warnings(image: Image.Image) -> list[str]:
    x = resize_rgb(image)
    gray = x.mean(axis=2)
    issues = []
    if min(image.size) < 224:
        issues.append("Low resolution: capture a sharper, larger leaf photograph.")
    if gray.mean() < 28 or gray.mean() > 232:
        issues.append("Lighting appears very dark or overexposed.")
    # This is a heuristic, not crop recognition.
    try:
        import cv2
        sharpness = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var()
    except ImportError:
        sharpness = np.diff(gray,axis=0).var() + np.diff(gray,axis=1).var()
    if sharpness < 12:
        issues.append("Low detail or possible blur. Retake the image in focus.")
    return issues

def channels(image: Image.Image):
    x = resize_rgb(image).astype(np.uint8)
    result = []
    for i in range(3):
        c = np.zeros_like(x)
        c[:,:,i] = x[:,:,i]
        result.append(c)
    return result
