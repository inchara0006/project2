"""
Unified multi-face detector supporting RetinaFace, MTCNN, SSD, and OpenCV Haar.

Always returns padded BGR crops plus original bounding boxes sorted left-to-right
so multi-player photographs are cleanly annotated and inspected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config import (
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_DETECTOR_BACKEND,
    FACE_PADDING_RATIO,
    MIN_FACE_SIZE,
    YUNET_MODEL_PATH,
)
from src.utils import setup_logging

logger = setup_logging("detector")


@dataclass
class DetectedFace:
    """Represents one detected face inside an image."""

    box: tuple[int, int, int, int]          # Tight (x, y, w, h) in original image coords
    padded_box: tuple[int, int, int, int]   # Padded (x, y, w, h) clamped to image bounds
    confidence: float
    crop_bgr: np.ndarray                    # Padded BGR crop for display & embedding
    aligned_rgb: np.ndarray | None = None   # Optional aligned face crop from DeepFace (float 0..1 or uint8)
    landmarks: dict[str, Any] = field(default_factory=dict)
    raw_detection: np.ndarray | None = None # Optional raw 15-float YuNet row for SFace landmark alignment


def _clamp_padded_box(
    x: int,
    y: int,
    w: int,
    h: int,
    img_w: int,
    img_h: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    """Expand bounding box by padding_ratio while keeping it inside image bounds."""
    pad_w = int(round(w * padding_ratio))
    pad_h = int(round(h * padding_ratio))
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def _compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Intersection over Union between two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-6)


def _nms_faces(faces: list[DetectedFace], iou_threshold: float = 0.45) -> list[DetectedFace]:
    """Remove heavily overlapping duplicate detections, keeping higher confidence."""
    ordered = sorted(faces, key=lambda f: f.confidence, reverse=True)
    kept: list[DetectedFace] = []
    for cand in ordered:
        if all(_compute_iou(cand.box, k.box) < iou_threshold for k in kept):
            kept.append(cand)
    return kept


class FaceDetector:
    """
    Wrapper around DeepFace detection backends (`retinaface`, `mtcnn`, `ssd`, `opencv`)
    with a zero-dependency OpenCV Haar Cascade path when needed.
    """

    def __init__(
        self,
        backend: str = DEFAULT_DETECTOR_BACKEND,
        min_face_size: int = MIN_FACE_SIZE,
        min_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
        allow_opencv_fallback: bool = True,
    ) -> None:
        self.backend = backend.lower().strip()
        self.min_face_size = min_face_size
        self.min_confidence = min_confidence
        self.allow_opencv_fallback = allow_opencv_fallback
        self._haar_cascade: cv2.CascadeClassifier | None = None
        self._yunet: Any | None = None

    def _get_yunet(self, img_w: int, img_h: int) -> Any:
        if not YUNET_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YuNet model not found at {YUNET_MODEL_PATH}. "
                "Download face_detection_yunet_2023mar.onnx from opencv/opencv_zoo."
            )
        if self._yunet is None:
            self._yunet = cv2.FaceDetectorYN.create(
                str(YUNET_MODEL_PATH),
                "",
                (img_w, img_h),
                score_threshold=float(self.min_confidence),
                nms_threshold=0.35,
                top_k=5000,
            )
        else:
            self._yunet.setInputSize((img_w, img_h))
            self._yunet.setScoreThreshold(float(self.min_confidence))
        return self._yunet

    def _detect_yunet(
        self,
        image_bgr: np.ndarray,
        padding_ratio: float,
    ) -> list[DetectedFace]:
        """Fast, accurate multi-face + 5-landmark detection using OpenCV YuNet ONNX."""
        img_h, img_w = image_bgr.shape[:2]
        # Downscale huge images for detection speed while mapping coordinates back cleanly
        max_side = 1280
        scale = 1.0
        det_img = image_bgr
        if max(img_w, img_h) > max_side:
            scale = max_side / float(max(img_w, img_h))
            det_img = cv2.resize(image_bgr, (int(round(img_w * scale)), int(round(img_h * scale))), interpolation=cv2.INTER_AREA)

        dh, dw = det_img.shape[:2]
        yunet = self._get_yunet(dw, dh)
        _, raw_faces = yunet.detect(det_img)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        faces: list[DetectedFace] = []
        inv = 1.0 / scale
        for row in raw_faces:
            scaled_row = row.astype(np.float32).copy()
            # Scale box (0..3) and 5 landmarks (4..13) back to original resolution
            scaled_row[:14] *= inv
            x, y, w, h = [int(round(float(v))) for v in scaled_row[:4]]
            conf = float(scaled_row[14])

            x = max(0, min(img_w - 1, x))
            y = max(0, min(img_h - 1, y))
            w = max(1, min(img_w - x, w))
            h = max(1, min(img_h - y, h))
            if w < self.min_face_size or h < self.min_face_size:
                continue

            px, py, pw, ph = _clamp_padded_box(x, y, w, h, img_w, img_h, padding_ratio)
            crop = image_bgr[py : py + ph, px : px + pw].copy()
            landmarks = {
                "right_eye": (float(scaled_row[4]), float(scaled_row[5])),
                "left_eye": (float(scaled_row[6]), float(scaled_row[7])),
                "nose": (float(scaled_row[8]), float(scaled_row[9])),
                "mouth_right": (float(scaled_row[10]), float(scaled_row[11])),
                "mouth_left": (float(scaled_row[12]), float(scaled_row[13])),
            }
            faces.append(
                DetectedFace(
                    box=(x, y, w, h),
                    padded_box=(px, py, pw, ph),
                    confidence=conf,
                    crop_bgr=crop,
                    landmarks=landmarks,
                    raw_detection=scaled_row,
                )
            )
        return faces

    def _get_haar_cascade(self) -> cv2.CascadeClassifier:
        if self._haar_cascade is None:
            if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
                raise RuntimeError(
                    f"Your installed OpenCV version ({cv2.__version__}) does not include "
                    "cv2.CascadeClassifier (removed in OpenCV 5.x).\n"
                    "Install OpenCV 4.x with: pip install \"opencv-python>=4.8.0,<5.0.0\"\n"
                    "Or use DeepFace's RetinaFace / MTCNN detector backend instead."
                )
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                raise RuntimeError(f"Failed to load OpenCV Haar cascade from {cascade_path}")
            self._haar_cascade = cascade
        return self._haar_cascade

    def _detect_opencv_haar(
        self,
        image_bgr: np.ndarray,
        padding_ratio: float,
    ) -> list[DetectedFace]:
        """Fast built-in OpenCV Haar Cascade multi-face detector."""
        img_h, img_w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        cascade = self._get_haar_cascade()
        raw_boxes = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )

        faces: list[DetectedFace] = []
        for (x, y, w, h) in raw_boxes:
            x, y, w, h = int(x), int(y), int(w), int(h)
            px, py, pw, ph = _clamp_padded_box(x, y, w, h, img_w, img_h, padding_ratio)
            crop = image_bgr[py : py + ph, px : px + pw].copy()
            faces.append(
                DetectedFace(
                    box=(x, y, w, h),
                    padded_box=(px, py, pw, ph),
                    confidence=1.0,  # Haar does not emit calibrated probabilities
                    crop_bgr=crop,
                )
            )
        return faces

    def _detect_deepface(
        self,
        image_bgr: np.ndarray,
        padding_ratio: float,
    ) -> list[DetectedFace]:
        """Detect and optionally align multiple faces using DeepFace backend."""
        from deepface import DeepFace

        img_h, img_w = image_bgr.shape[:2]
        extracted = DeepFace.extract_faces(
            img_path=image_bgr,
            detector_backend=self.backend,
            enforce_detection=False,
            align=True,
            normalize_face=False,
        )

        faces: list[DetectedFace] = []
        for item in extracted:
            conf = float(item.get("confidence", 0.0) or 0.0)
            # DeepFace returns a dummy full-image entry with confidence == 0 when no face is found
            if conf <= 0.0:
                continue
            if self.backend != "opencv" and conf < self.min_confidence:
                continue

            area = item.get("facial_area", {})
            x = max(0, int(area.get("x", 0)))
            y = max(0, int(area.get("y", 0)))
            w = max(1, int(area.get("w", 0)))
            h = max(1, int(area.get("h", 0)))

            # Skip tiny background faces or bogus full-frame dummy boxes
            if w < self.min_face_size or h < self.min_face_size:
                continue
            if w >= img_w * 0.98 and h >= img_h * 0.98 and conf < 0.5:
                continue

            px, py, pw, ph = _clamp_padded_box(x, y, w, h, img_w, img_h, padding_ratio)
            crop = image_bgr[py : py + ph, px : px + pw].copy()

            aligned_face = item.get("face")
            aligned_rgb: np.ndarray | None = None
            if aligned_face is not None:
                arr = np.asarray(aligned_face)
                if arr.dtype != np.uint8:
                    # Convert 0..1 float RGB to uint8 if needed
                    if arr.max() <= 1.0:
                        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                    else:
                        arr = np.clip(arr, 0, 255).astype(np.uint8)
                aligned_rgb = arr

            landmarks = {
                k: area[k]
                for k in ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")
                if k in area and area[k] is not None
            }

            faces.append(
                DetectedFace(
                    box=(x, y, w, h),
                    padded_box=(px, py, pw, ph),
                    confidence=conf,
                    crop_bgr=crop,
                    aligned_rgb=aligned_rgb,
                    landmarks=landmarks,
                )
            )
        return faces

    def detect(
        self,
        image_bgr: np.ndarray,
        padding_ratio: float = FACE_PADDING_RATIO,
    ) -> list[DetectedFace]:
        """
        Detect all faces in a BGR image and return them sorted left-to-right.
        """
        if image_bgr is None or image_bgr.size == 0:
            return []

        if self.backend == "yunet":
            try:
                faces = self._detect_yunet(image_bgr, padding_ratio=padding_ratio)
            except Exception as exc:
                if not self.allow_opencv_fallback:
                    raise
                logger.warning("YuNet detector failed (%s). Falling back to OpenCV Haar.", exc)
                faces = self._detect_opencv_haar(image_bgr, padding_ratio=padding_ratio)
        elif self.backend == "opencv":
            faces = self._detect_opencv_haar(image_bgr, padding_ratio=padding_ratio)
        else:
            try:
                faces = self._detect_deepface(image_bgr, padding_ratio=padding_ratio)
            except Exception as exc:
                if not self.allow_opencv_fallback:
                    raise
                logger.warning(
                    "Detector backend '%s' failed (%s). Falling back to OpenCV Haar.",
                    self.backend,
                    exc,
                )
                faces = self._detect_opencv_haar(image_bgr, padding_ratio=padding_ratio)

        faces = _nms_faces(faces, iou_threshold=0.45)
        faces.sort(key=lambda f: (f.box[0], f.box[1]))
        return faces
