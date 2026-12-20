"""
Step 3 CLI: Extract facial embeddings from training split and build the searchable face DB.

Examples:
  # Standard build from data/splits/train/ (recommended for evaluation!)
  python scripts/03_build_database.py --model ArcFace --detector retinaface

  # Quick incremental enrollment of a brand-new player into the existing DB
  python scripts/03_build_database.py --enroll-player "Shubman Gill" --enroll-folder path/to/photos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_DB_META_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_DETECTOR_BACKEND,
    DEFAULT_EMBEDDING_MODEL,
    MIN_FACE_SIZE,
    RAW_DATA_DIR,
    SPLITS_DIR,
    ensure_directories,
)
from src.database import FaceDatabase
from src.detector import FaceDetector
from src.embedder import FaceEmbedder
from src.recognizer import train_optional_classifier
from src.utils import iter_images, list_player_folders, load_image_bgr, setup_logging

logger = setup_logging("step3_build_db")


def build_from_folder(
    source_root: Path,
    model_name: str,
    detector_backend: str,
    min_face_size: int,
    min_confidence: float,
    skip_multi_face: bool = True,
) -> FaceDatabase:
    """Dynamically scan all player folders and build a fresh FaceDatabase."""
    player_folders = list_player_folders(source_root)
    if not player_folders:
        raise FileNotFoundError(
            f"No player folders found in {source_root}.\n"
            "Run `python scripts/02_preprocess_and_split.py` first or pass --source data/raw."
        )

    detector = FaceDetector(
        backend=detector_backend,
        min_face_size=min_face_size,
        min_confidence=min_confidence,
    )
    embedder = FaceEmbedder(model_name=model_name)
    embedder.warmup()

    db = FaceDatabase(model_name=model_name, detector_backend=detector_backend)

    # Load optional rich player profiles (from CSV import) to preserve exact display names
    profiles_path = DEFAULT_DB_META_PATH.parent / "player_profiles.json"
    profiles: dict[str, dict] = {}
    if profiles_path.exists():
        from src.utils import load_json
        profiles = load_json(profiles_path)

    total_skipped = 0
    for folder in tqdm(player_folders, desc="Players", unit="player"):
        image_paths = iter_images(folder, recursive=True)
        player_embs = []
        player_srcs = []

        for img_path in image_paths:
            try:
                bgr = load_image_bgr(img_path)
                faces = detector.detect(bgr)
                if len(faces) == 0:
                    total_skipped += 1
                    continue
                if skip_multi_face and len(faces) > 1:
                    # Skip ambiguous group shots during player enrollment so label purity stays high
                    total_skipped += 1
                    continue
                face = faces[0] if len(faces) == 1 else max(faces, key=lambda f: f.box[2] * f.box[3])
                emb = embedder.embed_detected_face(bgr, face)
                player_embs.append(emb)
                player_srcs.append(str(img_path))
            except Exception as exc:
                logger.debug("Skipped %s: %s", img_path.name, exc)
                total_skipped += 1

        if player_embs:
            db.add_embeddings(folder.name, player_embs, source_paths=player_srcs)
            if folder.name in profiles:
                db.display_names[folder.name] = profiles[folder.name]["display_name"]
        else:
            logger.warning("No usable single-face images extracted for '%s'.", folder.name)

    logger.info(
        "Extraction complete: %d players, %d embeddings (%d images skipped: no/multiple faces or unreadable).",
        db.num_players,
        db.num_embeddings,
        total_skipped,
    )
    return db


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or update the searchable face embedding database.")
    parser.add_argument("--source", type=str, default=str(SPLITS_DIR / "train"), help="Folder of player subfolders.")
    parser.add_argument("--use-all-raw", action="store_true", help="Build from data/raw (only for final deployment, NOT evaluation!).")
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL, help="ArcFace | Facenet512 | Facenet")
    parser.add_argument("--detector", type=str, default=DEFAULT_DETECTOR_BACKEND, help="retinaface | mtcnn | ssd | opencv")
    parser.add_argument("--min-face-size", type=int, default=MIN_FACE_SIZE)
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_DETECTION_CONFIDENCE)
    parser.add_argument("--allow-multi-face", action="store_true", help="Use largest face if a training image has >1 face.")
    parser.add_argument("--train-classifier", choices=["logreg", "svm"], default=None, help="Optionally fit a sklearn classifier.")
    # Incremental enrollment
    parser.add_argument("--enroll-player", type=str, default=None, help="Add/update a single player in existing DB.")
    parser.add_argument("--enroll-folder", type=str, default=None, help="Folder containing photos for --enroll-player.")
    args = parser.parse_args()

    ensure_directories()

    if args.enroll_player and args.enroll_folder:
        db = (
            FaceDatabase.load(DEFAULT_DB_PATH, DEFAULT_DB_META_PATH)
            if DEFAULT_DB_PATH.exists()
            else FaceDatabase(model_name=args.model, detector_backend=args.detector)
        )
        detector = FaceDetector(backend=db.detector_backend, min_face_size=args.min_face_size, min_confidence=args.min_confidence)
        embedder = FaceEmbedder(model_name=db.model_name)
        embedder.warmup()

        embs, srcs = [], []
        for img_path in iter_images(Path(args.enroll_folder), recursive=True):
            bgr = load_image_bgr(img_path)
            faces = detector.detect(bgr)
            if len(faces) != 1 and not args.allow_multi_face:
                continue
            if not faces:
                continue
            face = faces[0] if len(faces) == 1 else max(faces, key=lambda f: f.box[2] * f.box[3])
            emb = embedder.embed_aligned_rgb(face.aligned_rgb) if face.aligned_rgb is not None else embedder.embed_crop_bgr(face.crop_bgr)
            embs.append(emb)
            srcs.append(str(img_path))

        if not embs:
            raise RuntimeError(f"No valid single-face photos found in {args.enroll_folder}.")
        key = db.add_embeddings(args.enroll_player, embs, source_paths=srcs)
        db.save()
        logger.info("Enrolled %d new embeddings for '%s' (key='%s').", len(embs), args.enroll_player, key)
        return

    source_dir = RAW_DATA_DIR if args.use_all_raw else Path(args.source)
    db = build_from_folder(
        source_root=source_dir,
        model_name=args.model,
        detector_backend=args.detector,
        min_face_size=args.min_face_size,
        min_confidence=args.min_confidence,
        skip_multi_face=not args.allow_multi_face,
    )
    db.save()

    if args.train_classifier and db.num_players >= 2:
        train_optional_classifier(db, kind=args.train_classifier, save_path=DEFAULT_CLASSIFIER_PATH)


if __name__ == "__main__":
    main()
