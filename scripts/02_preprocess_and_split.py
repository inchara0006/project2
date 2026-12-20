"""
Step 2 CLI: Validate, deduplicate, optionally face-crop, and split dataset without leakage.

Examples:
  python scripts/02_preprocess_and_split.py
  python scripts/02_preprocess_and_split.py --crop-faces --detector retinaface --min-images 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DEFAULT_DETECTOR_BACKEND,
    DHASH_THRESHOLD,
    MIN_IMAGE_SIZE,
    MIN_IMAGES_PER_PLAYER,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    UNKNOWN_IDENTITY_FRACTION,
    VAL_RATIO,
    ensure_directories,
)
from src.preprocessing import create_clean_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, and create leakage-free train/val/test splits."
    )
    parser.add_argument("--min-size", type=int, default=MIN_IMAGE_SIZE, help="Minimum width/height in pixels.")
    parser.add_argument("--min-sharpness", type=float, default=0.0, help="Optional Laplacian variance blur filter.")
    parser.add_argument("--dhash-threshold", type=int, default=DHASH_THRESHOLD, help="Near-duplicate Hamming distance.")
    parser.add_argument("--min-images", type=int, default=MIN_IMAGES_PER_PLAYER, help="Minimum unique images per player.")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    parser.add_argument(
        "--unknown-holdout",
        type=float,
        default=UNKNOWN_IDENTITY_FRACTION,
        help="Fraction of players held out strictly as unknown for threshold calibration (0 to disable).",
    )
    parser.add_argument(
        "--crop-faces",
        action="store_true",
        help="Detect & crop single-face portraits during preprocessing (slower on first run, cleaner DB).",
    )
    parser.add_argument("--detector", type=str, default=DEFAULT_DETECTOR_BACKEND)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    ensure_directories()
    summary = create_clean_splits(
        min_image_size=args.min_size,
        min_sharpness=args.min_sharpness,
        dhash_threshold=args.dhash_threshold,
        min_images_per_player=args.min_images,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        unknown_identity_fraction=args.unknown_holdout,
        crop_single_faces=args.crop_faces,
        detector_backend=args.detector,
        seed=args.seed,
    )
    print("\nSplit Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
