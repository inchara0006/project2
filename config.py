"""
Central configuration for the Indian Cricket Players Face Recognition System.

All paths, model defaults, preprocessing parameters, and recognition thresholds
live here so every script and the Streamlit app stay consistent.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout (resolved relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
UNKNOWN_RAW_DIR: Path = DATA_DIR / "unknown_raw"  # Optional non-player photos for open-set calibration
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SPLITS_DIR: Path = DATA_DIR / "splits"
LICENSES_DIR: Path = DATA_DIR / "licenses"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# Database artifact paths
DEFAULT_DB_PATH: Path = MODELS_DIR / "face_db.npz"
DEFAULT_DB_META_PATH: Path = MODELS_DIR / "face_db_meta.json"
DEFAULT_PLAYERS_CSV_PATH: Path = MODELS_DIR / "players.csv"
DEFAULT_THRESHOLD_CONFIG_PATH: Path = MODELS_DIR / "threshold_config.json"
DEFAULT_CLASSIFIER_PATH: Path = MODELS_DIR / "classifier.joblib"

# Evaluation report paths
DEFAULT_EVAL_REPORT_PATH: Path = REPORTS_DIR / "evaluation_metrics.json"
DEFAULT_CONFUSION_MATRIX_PATH: Path = REPORTS_DIR / "confusion_matrix.png"
DEFAULT_THRESHOLD_CURVE_PATH: Path = REPORTS_DIR / "threshold_calibration.png"
DEFAULT_SIM_DIST_PATH: Path = REPORTS_DIR / "similarity_distribution.png"
DEFAULT_MANIFEST_PATH: Path = SPLITS_DIR / "manifest.csv"

# ---------------------------------------------------------------------------
# Supported image formats
# ---------------------------------------------------------------------------
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ---------------------------------------------------------------------------
# Face detection & embedding defaults
# ---------------------------------------------------------------------------
ONNX_MODELS_DIR: Path = MODELS_DIR / "onnx"
YUNET_MODEL_PATH: Path = ONNX_MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH: Path = ONNX_MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# Supported embedding models:
# - "SFace" (128-d ONNX via OpenCV — ultra-fast, lightweight ~38 MB, works on CPU without TensorFlow!)
# - "ArcFace" / "Facenet512" / "Facenet" (via DeepFace when installed)
DEFAULT_EMBEDDING_MODEL: str = "SFace"
SUPPORTED_EMBEDDING_MODELS: tuple[str, ...] = ("SFace", "ArcFace", "Facenet512", "Facenet")

# Supported detector backends:
# - "yunet" (fast & accurate ONNX multi-face + 5-point landmarks via OpenCV)
# - "retinaface", "mtcnn", "ssd" (via DeepFace when installed)
# - "opencv" (Haar Cascade fallback)
DEFAULT_DETECTOR_BACKEND: str = "yunet"
SUPPORTED_DETECTOR_BACKENDS: tuple[str, ...] = ("yunet", "retinaface", "mtcnn", "opencv", "ssd")

# ---------------------------------------------------------------------------
# Recognition & Unknown-person rejection defaults
# ---------------------------------------------------------------------------
# Initial fallback threshold before running calibration on your own dataset!
# Always run `python scripts/04_evaluate.py` to calibrate for your exact model & dataset.
DEFAULT_COSINE_THRESHOLDS: dict[str, float] = {
    "SFace": 0.46,       # Tuned for 691-player gallery (median nearest impostor ~0.449)
    "ArcFace": 0.45,
    "Facenet512": 0.55,
    "Facenet": 0.55,
}
DEFAULT_MARGIN: float = 0.04  # Minimum gap between top-1 and top-2 identity scores to avoid ambiguous matches
DEFAULT_MATCH_STRATEGY: str = "hybrid"  # "centroid", "topk", "max", or "hybrid"
DEFAULT_TOP_K: int = 3
DEFAULT_DETECTION_CONFIDENCE: float = 0.65

# ---------------------------------------------------------------------------
# Preprocessing & dataset splitting defaults
# ---------------------------------------------------------------------------
MIN_IMAGE_SIZE: int = 64        # Reject thumbnails smaller than 64x64 px
MIN_FACE_SIZE: int = 40         # Reject tiny background faces smaller than 40x40 px
FACE_PADDING_RATIO: float = 0.20  # Extra margin around detected face bounding box
DHASH_THRESHOLD: int = 4        # Hamming distance <= 4 treated as near-duplicate photo
MIN_IMAGES_PER_PLAYER: int = 3  # Minimum usable unique images to include a player in train/val/test

TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
UNKNOWN_IDENTITY_FRACTION: float = 0.15  # Hold out fraction of players strictly as "unknown" during open-set calibration
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Curated public Kaggle dataset slugs (verified public datasets)
# Users may add any additional Kaggle slugs via CLI flags.
# ---------------------------------------------------------------------------
RECOMMENDED_KAGGLE_DATASETS: list[dict[str, str]] = [
    {
        "slug": "hiteshsoneji/indian-cricketers-image-dataset",
        "description": "Indian Cricketer's Images (~600 images, 15 Indian players from 2019 World Cup)",
        "license_note": "Verify current license on Kaggle dataset page before redistribution.",
    },
    {
        "slug": "shilpeeprasad/indian-cricketers-image-dataset",
        "description": "Indian Cricketers Image Dataset (men & women Indian cricketers)",
        "license_note": "Verify current license on Kaggle dataset page before redistribution.",
    },
    {
        "slug": "shayanriyaz/cricket-legends-image-dataset",
        "description": "Cricket Legends Image Dataset (includes Indian legends such as Sachin, Kapil Dev, Dravid, Gavaskar, Dhoni, Kohli)",
        "license_note": "Contains international players too; filter or keep as needed. Verify license on Kaggle.",
    },
    {
        "slug": "nageshsingh/cricket-players-faces",
        "description": "Cricket Players Faces (~1,000 images across ~70 international cricketers, useful for Indian subset & unknown negatives)",
        "license_note": "Verify current license on Kaggle dataset page before redistribution.",
    },
]


def ensure_directories() -> None:
    """Create all project directories if they do not already exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        UNKNOWN_RAW_DIR,
        PROCESSED_DATA_DIR,
        SPLITS_DIR,
        LICENSES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
