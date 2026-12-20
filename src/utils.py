"""
Shared utility helpers for naming, hashing, image I/O, logging, and JSON serialization.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import IMAGE_EXTENSIONS


def setup_logging(name: str = "cricket_fr", level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def normalize_player_key(raw_name: str) -> str:
    """
    Convert any raw folder name or player name into a canonical slug key.

    Examples:
        "Virat Kohli"     -> "virat_kohli"
        "M. S. Dhoni"     -> "m_s_dhoni"
        "virat-kohli_01"  -> "virat_kohli_01"
        "MS  Dhoni "      -> "ms_dhoni"
    """
    text = unicodedata.normalize("NFKD", raw_name).encode("ascii", "ignore").decode("ascii")
    text = text.strip().lower()
    # Replace common separators and punctuation with spaces
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed_player"


def format_display_name(raw_or_key: str) -> str:
    """
    Convert a slug key or raw folder name into a clean human-readable display name.

    Preserves short uppercase cricket initials like "MS", "KL", "VVS", "RP", "Y".
    """
    cleaned = raw_or_key.replace("_", " ").replace("-", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "Unknown Player"

    known_acronyms = {"ms", "kl", "vvs", "rp", "dk", "rk", "ab", "jp", "aj"}
    parts: list[str] = []
    for token in cleaned.split(" "):
        low = token.lower()
        if low in known_acronyms or (len(token) <= 2 and token.isupper()):
            parts.append(token.upper())
        else:
            parts.append(token.capitalize())
    return " ".join(parts)


def is_image_file(path: Path) -> bool:
    """Return True if path points to a file with a supported image extension."""
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def iter_images(folder: Path, recursive: bool = True) -> list[Path]:
    """Return sorted list of image paths inside a folder."""
    if not folder.exists():
        return []
    iterator: Iterable[Path] = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in iterator if is_image_file(p))


def list_player_folders(root_dir: Path) -> list[Path]:
    """
    Dynamically discover all player identity folders inside root_dir.

    Ignores hidden folders (starting with '.' or '_').
    """
    if not root_dir.exists():
        return []
    return sorted(
        p
        for p in root_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and not p.name.startswith("_")
    )


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    """Convert PIL image to BGR uint8, compositing alpha transparency cleanly onto white."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")
    else:
        rgb = img.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def load_image_bgr(path: str | Path) -> np.ndarray:
    """
    Load an image from disk as a BGR uint8 numpy array.

    Uses Pillow first to respect EXIF orientation tags, composite transparent PNGs
    cleanly onto white, and reliably handle Unicode paths on Windows.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as img:
        return _pil_to_bgr(img)


def load_image_from_bytes_bgr(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes (Streamlit uploader) into a BGR uint8 array."""
    import io

    with Image.open(io.BytesIO(data)) as img:
        return _pil_to_bgr(img)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR numpy image to RGB."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_image_bgr(path: str | Path, image_bgr: np.ndarray, quality: int = 95) -> Path:
    """Save a BGR uint8 image to disk using Pillow (handles Unicode paths safely)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = bgr_to_rgb(image_bgr)
    img = Image.fromarray(rgb)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        img.save(path, format="JPEG", quality=quality, optimize=True)
    else:
        img.save(path)
    return path


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file for exact duplicate detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """
    Compute 64-bit perceptual difference hash (dHash) of an image.

    Images that are resized, slightly compressed, or lightly re-encoded
    produce dHashes with small Hamming distance (typically <= 4).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return the Hamming distance between two integer bit hashes."""
    return (hash_a ^ hash_b).bit_count()


def l2_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return L2-normalized copy of a 1D vector or 2D batch of vectors (rows)."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm < eps:
            return arr
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms


def save_json(path: str | Path, data: Any) -> Path:
    """Write data as pretty-printed UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def load_json(path: str | Path) -> Any:
    """Read UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_sharpness(image_bgr: np.ndarray) -> float:
    """Estimate image sharpness via variance of the Laplacian (higher = sharper)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
