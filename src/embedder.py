"""
Facial feature extraction supporting:
- `SFace` (128-d OpenCV Zoo ONNX model — ultra-fast CPU inference, ~38 MB, zero TensorFlow bloat!)
- `ArcFace`, `Facenet512`, `Facenet` (via DeepFace when installed)

All output embeddings are L2-normalized float32 vectors so cosine similarity
between any two faces is simply their dot product: `sim = np.dot(e1, e2)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from config import (
    DEFAULT_EMBEDDING_MODEL,
    SFACE_MODEL_PATH,
    SUPPORTED_EMBEDDING_MODELS,
)
from src.utils import l2_normalize, setup_logging

logger = setup_logging("embedder")


class FaceEmbedder:
    """
    Unified face embedder supporting both OpenCV SFace (ONNX) and DeepFace models.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        if model_name not in SUPPORTED_EMBEDDING_MODELS:
            logger.warning(
                "Model '%s' is outside the standard list %s; attempting anyway.",
                model_name,
                SUPPORTED_EMBEDDING_MODELS,
            )
        self.model_name = model_name
        self._warmed_up = False
        self._sface: Any | None = None

    @property
    def is_sface(self) -> bool:
        return self.model_name.lower() == "sface"

    def _get_sface(self) -> Any:
        if self._sface is None:
            if not SFACE_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"SFace model not found at {SFACE_MODEL_PATH}. "
                    "Download face_recognition_sface_2021dec.onnx from opencv/opencv_zoo."
                )
            self._sface = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
        return self._sface

    def _ensure_deepface(self):
        try:
            from deepface import DeepFace
        except ImportError as exc:
            raise ImportError(
                "DeepFace is not installed in this Python environment.\n"
                "Use model='SFace' (lightweight OpenCV ONNX) or install DeepFace with:\n"
                "    pip install deepface tf-keras tensorflow"
            ) from exc
        return DeepFace

    def warmup(self) -> None:
        """Pre-load model weights into memory once (avoids lag on first upload)."""
        if self._warmed_up:
            return
        if self.is_sface:
            self._get_sface()
            logger.info("Loaded OpenCV SFace embedding model (128-d ONNX).")
            self._warmed_up = True
            return

        DeepFace = self._ensure_deepface()
        logger.info("Loading DeepFace model '%s' (downloads weights on first run) ...", self.model_name)
        if hasattr(DeepFace, "build_model"):
            DeepFace.build_model(model_name=self.model_name)
        self._warmed_up = True

    def embed_detected_face(self, image_bgr: np.ndarray, face: Any) -> np.ndarray:
        """
        Best-quality embedding extraction using landmark alignment when available.
        """
        if self.is_sface:
            sface = self._get_sface()
            if getattr(face, "raw_detection", None) is not None:
                aligned = sface.alignCrop(image_bgr, face.raw_detection)
                feat = sface.feature(aligned)
                self._warmed_up = True
                return l2_normalize(feat.flatten().astype(np.float32))
            return self.embed_crop_bgr(face.crop_bgr)

        if getattr(face, "aligned_rgb", None) is not None:
            return self.embed_aligned_rgb(face.aligned_rgb)
        return self.embed_crop_bgr(face.crop_bgr)

    def embed_crop_bgr(self, face_crop_bgr: np.ndarray) -> np.ndarray:
        """Extract an L2-normalized embedding from a single cropped BGR face image."""
        if face_crop_bgr is None or face_crop_bgr.size == 0:
            raise ValueError("Received empty face crop for embedding.")

        if self.is_sface:
            sface = self._get_sface()
            resized = cv2.resize(face_crop_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
            feat = sface.feature(resized)
            self._warmed_up = True
            return l2_normalize(feat.flatten().astype(np.float32))

        DeepFace = self._ensure_deepface()
        reps = DeepFace.represent(
            img_path=face_crop_bgr,
            model_name=self.model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
        )
        if not reps:
            raise RuntimeError("DeepFace returned no embedding for the provided face crop.")
        vec = np.asarray(reps[0]["embedding"], dtype=np.float32)
        self._warmed_up = True
        return l2_normalize(vec)

    def embed_aligned_rgb(self, aligned_rgb: np.ndarray) -> np.ndarray:
        """Extract an L2-normalized embedding from an aligned RGB crop."""
        if aligned_rgb.dtype != np.uint8:
            if aligned_rgb.max() <= 1.0:
                aligned_rgb = np.clip(aligned_rgb * 255.0, 0, 255).astype(np.uint8)
            else:
                aligned_rgb = np.clip(aligned_rgb, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
        return self.embed_crop_bgr(bgr)

    def embed_image_with_detection(
        self,
        image_bgr: np.ndarray,
        detector_backend: str = "yunet",
        min_face_size: int = 40,
        min_confidence: float = 0.65,
        require_single_face: bool = False,
    ) -> list[tuple[np.ndarray, Any]]:
        """Detect faces and compute embeddings in one call."""
        from src.detector import FaceDetector

        detector = FaceDetector(
            backend=detector_backend,
            min_face_size=min_face_size,
            min_confidence=min_confidence,
        )
        faces = detector.detect(image_bgr)
        if not faces:
            return []
        if require_single_face and len(faces) != 1:
            return []

        results: list[tuple[np.ndarray, Any]] = []
        for face in faces:
            emb = self.embed_detected_face(image_bgr, face)
            results.append((emb, face))
        return results

    def embed_image_paths_batch(
        self,
        image_paths: Sequence[str | Path],
    ) -> tuple[list[np.ndarray], list[Path]]:
        """Extract embeddings for a sequence of pre-cropped face image paths."""
        from src.utils import load_image_bgr

        embeddings: list[np.ndarray] = []
        valid_paths: list[Path] = []
        for p in image_paths:
            path = Path(p)
            try:
                bgr = load_image_bgr(path)
                emb = self.embed_crop_bgr(bgr)
                embeddings.append(emb)
                valid_paths.append(path)
            except Exception as exc:
                logger.warning("Skipping embedding for %s: %s", path.name, exc)
        return embeddings, valid_paths
