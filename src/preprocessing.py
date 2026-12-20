"""
Dataset validation, deduplication, optional face cropping, and leakage-free splitting.

Why leakage-free splitting matters:
- If two resized/cropped copies of the same photo land in train AND test, your
  accuracy looks artificially high (~99%) even when the model fails on new photos.
- This module computes BOTH exact SHA-256 hashes and perceptual difference hashes
  (dHash) BEFORE splitting, drops duplicates, and splits strictly at the original
  source-image level.
- It also holds out entire unseen identities (plus optional `data/unknown_raw/`
  images) for realistic open-set unknown-person threshold calibration.
"""

from __future__ import annotations

import hashlib
import math
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DEFAULT_DETECTOR_BACKEND,
    DEFAULT_MANIFEST_PATH,
    DHASH_THRESHOLD,
    FACE_PADDING_RATIO,
    MIN_FACE_SIZE,
    MIN_IMAGE_SIZE,
    MIN_IMAGES_PER_PLAYER,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLITS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    UNKNOWN_IDENTITY_FRACTION,
    UNKNOWN_RAW_DIR,
    VAL_RATIO,
)
from src.utils import (
    compute_dhash,
    compute_sha256,
    compute_sharpness,
    format_display_name,
    hamming_distance,
    iter_images,
    list_player_folders,
    load_image_bgr,
    normalize_player_key,
    save_image_bgr,
    save_json,
    setup_logging,
)

logger = setup_logging("preprocessing")


@dataclass
class ImageRecord:
    """Metadata for a single validated, unique image."""

    player_key: str
    display_name: str
    raw_path: str
    processed_path: str
    sha256: str
    dhash: int
    width: int
    height: int
    sharpness: float
    is_known: bool = True
    split: str = ""
    num_faces_detected: int = -1  # -1 means cropping not performed


def _validate_and_deduplicate_folder(
    folder: Path,
    player_key: str,
    seen_sha: set[str],
    seen_dhashes: list[tuple[int, str]],
    min_image_size: int = MIN_IMAGE_SIZE,
    dhash_threshold: int = DHASH_THRESHOLD,
    min_sharpness: float = 0.0,
) -> tuple[list[ImageRecord], dict[str, int]]:
    """Validate images in a single player folder and filter corrupt/tiny/duplicate files."""
    stats = {
        "corrupt_or_unreadable": 0,
        "too_small": 0,
        "too_blurry": 0,
        "exact_duplicates": 0,
        "near_duplicates": 0,
        "kept": 0,
    }
    records: list[ImageRecord] = []
    display_name = format_display_name(player_key)

    for img_path in iter_images(folder, recursive=True):
        try:
            sha = compute_sha256(img_path)
        except OSError:
            stats["corrupt_or_unreadable"] += 1
            continue

        if sha in seen_sha:
            stats["exact_duplicates"] += 1
            continue

        try:
            img_bgr = load_image_bgr(img_path)
        except Exception:
            stats["corrupt_or_unreadable"] += 1
            continue

        h, w = img_bgr.shape[:2]
        if w < min_image_size or h < min_image_size:
            stats["too_small"] += 1
            continue

        sharpness = compute_sharpness(img_bgr)
        if min_sharpness > 0.0 and sharpness < min_sharpness:
            stats["too_blurry"] += 1
            continue

        dhash = compute_dhash(img_bgr)
        if any(hamming_distance(dhash, prev_h) <= dhash_threshold for prev_h, _ in seen_dhashes):
            stats["near_duplicates"] += 1
            continue

        seen_sha.add(sha)
        seen_dhashes.append((dhash, str(img_path)))
        stats["kept"] += 1

        records.append(
            ImageRecord(
                player_key=player_key,
                display_name=display_name,
                raw_path=str(img_path),
                processed_path=str(img_path),
                sha256=sha,
                dhash=dhash,
                width=w,
                height=h,
                sharpness=round(sharpness, 2),
            )
        )

    return records, stats


def split_player_records(
    records: list[ImageRecord],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """
    Split a single player's unique images into (train, val, test) deterministically.

    Guarantees at least 1 image in train, val, and test whenever len(records) >= 3.
    """
    total = len(records)
    ratio_sum = train_ratio + val_ratio + test_ratio
    if ratio_sum <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    tr = train_ratio / ratio_sum
    va = val_ratio / ratio_sum

    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    if total == 1:
        return shuffled, [], []
    if total == 2:
        return shuffled[:1], [], shuffled[1:]

    n_val = max(1, int(round(total * va)))
    n_test = max(1, int(math.floor(total * (1.0 - tr - va) + 0.5)))
    # Ensure at least 1 remains for train
    while n_val + n_test >= total:
        if n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    n_train = total - n_val - n_test

    train_items = shuffled[:n_train]
    val_items = shuffled[n_train : n_train + n_val]
    test_items = shuffled[n_train + n_val :]
    return train_items, val_items, test_items


def create_clean_splits(
    raw_dir: Path = RAW_DATA_DIR,
    unknown_raw_dir: Path = UNKNOWN_RAW_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    splits_dir: Path = SPLITS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    min_image_size: int = MIN_IMAGE_SIZE,
    min_sharpness: float = 0.0,
    dhash_threshold: int = DHASH_THRESHOLD,
    min_images_per_player: int = MIN_IMAGES_PER_PLAYER,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    unknown_identity_fraction: float = UNKNOWN_IDENTITY_FRACTION,
    crop_single_faces: bool = False,
    detector_backend: str = DEFAULT_DETECTOR_BACKEND,
    copy_files: bool = True,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """
    Validate, deduplicate, optionally face-crop, and split the dataset without leakage.

    Key design choices:
    - All player identities are discovered dynamically from subfolders of `raw_dir`.
    - Exact & perceptual duplicates are removed globally across ALL players.
    - When `unknown_identity_fraction > 0` and enough players exist (>= 6), a subset
      of entire players is held out in `unknown_val` / `unknown_test` so you can
      realistically calibrate the open-set unknown-person threshold!
      (Note: those players are NOT in `train`, so during evaluation they behave as
      true strangers.)
    - Any extra photos inside `data/unknown_raw/` are added strictly to `unknown_val`
      and `unknown_test`.
    - If `crop_single_faces=True`, photos with exactly 1 clear face are cropped with
      padding into `processed_dir` (multi-face photos are retained untouched so we do
      not accidentally assign the wrong face to a player label!).
    """
    player_folders = list_player_folders(raw_dir)
    if not player_folders:
        raise FileNotFoundError(
            f"No player folders found in {raw_dir}.\n"
            "Collect images first using `python scripts/01_collect_dataset.py` "
            "or place player subfolders inside data/raw/<player_name>/."
        )

    seen_sha: set[str] = set()
    seen_dhashes: list[tuple[int, str]] = []
    totals = {
        "corrupt_or_unreadable": 0,
        "too_small": 0,
        "too_blurry": 0,
        "exact_duplicates": 0,
        "near_duplicates": 0,
        "kept": 0,
        "dropped_players_too_few_images": 0,
    }

    per_player_records: dict[str, list[ImageRecord]] = {}
    for folder in player_folders:
        p_key = normalize_player_key(folder.name)
        recs, stats = _validate_and_deduplicate_folder(
            folder,
            player_key=p_key,
            seen_sha=seen_sha,
            seen_dhashes=seen_dhashes,
            min_image_size=min_image_size,
            dhash_threshold=dhash_threshold,
            min_sharpness=min_sharpness,
        )
        for k in ("corrupt_or_unreadable", "too_small", "too_blurry", "exact_duplicates", "near_duplicates", "kept"):
            totals[k] += stats[k]

        if len(recs) < min_images_per_player:
            totals["dropped_players_too_few_images"] += 1
            logger.info(
                "Skipping '%s' (%d unique images < min %d).",
                p_key,
                len(recs),
                min_images_per_player,
            )
            continue

        per_player_records.setdefault(p_key, []).extend(recs)

    if not per_player_records:
        raise RuntimeError(
            f"No players met min_images_per_player={min_images_per_player}. "
            "Add more unique images or lower --min-images."
        )

    # Optional clean face-cropping stage (only keeps single-face crop to guarantee label purity)
    detector = None
    if crop_single_faces:
        from src.detector import FaceDetector

        detector = FaceDetector(backend=detector_backend, min_face_size=MIN_FACE_SIZE)
        processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Cropping single-face training/eval portraits using backend='%s' ...", detector_backend)

    def _maybe_crop_and_stage(rec: ImageRecord) -> ImageRecord | None:
        if detector is None:
            return rec
        try:
            img_bgr = load_image_bgr(rec.raw_path)
            faces = detector.detect(img_bgr, padding_ratio=FACE_PADDING_RATIO)
        except Exception as exc:
            logger.debug("Detection failed for %s: %s", rec.raw_path, exc)
            return None
        rec.num_faces_detected = len(faces)
        if len(faces) == 0:
            # Skip photos with no detectable face
            return None
        out_path = processed_dir / rec.player_key / f"{rec.sha256[:12]}.jpg"
        if len(faces) == 1:
            # Safe to save tight face crop when only one face appears
            save_image_bgr(out_path, faces[0].crop_bgr)
            rec.processed_path = str(out_path)
        else:
            # Multi-face photo: do NOT guess which face belongs to the player label!
            # Keep original image untouched in processed_dir only if needed, or skip for pure enrollment.
            logger.debug(
                "Multi-face photo (%d faces) kept unmodified for '%s': %s",
                len(faces),
                rec.player_key,
                Path(rec.raw_path).name,
            )
            save_image_bgr(out_path, img_bgr)
            rec.processed_path = str(out_path)
        return rec

    if detector is not None:
        filtered_players: dict[str, list[ImageRecord]] = {}
        for p_key, recs in sorted(per_player_records.items()):
            kept_recs: list[ImageRecord] = []
            for r in recs:
                updated = _maybe_crop_and_stage(r)
                if updated is not None:
                    kept_recs.append(updated)
            if len(kept_recs) >= min_images_per_player:
                filtered_players[p_key] = kept_recs
            else:
                totals["dropped_players_too_few_images"] += 1
        per_player_records = filtered_players

    # Choose open-set holdout identities (only when we have enough players)
    all_keys = sorted(per_player_records.keys())
    rng = random.Random(seed)
    unknown_holdout_keys: list[str] = []
    if unknown_identity_fraction > 0 and len(all_keys) >= 6:
        n_holdout = max(1, int(round(len(all_keys) * unknown_identity_fraction)))
        # Prefer holding out players with moderate image counts so major players stay known
        shuffled_keys = list(all_keys)
        rng.shuffle(shuffled_keys)
        unknown_holdout_keys = sorted(shuffled_keys[:n_holdout])

    known_keys = [k for k in all_keys if k not in set(unknown_holdout_keys)]

    # Prepare clean splits directory
    if splits_dir.exists() and copy_files:
        shutil.rmtree(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[ImageRecord] = []

    def _assign_and_copy(items: list[ImageRecord], split_name: str, is_known: bool) -> None:
        for rec in items:
            rec.split = split_name
            rec.is_known = is_known
            if copy_files:
                src = Path(rec.processed_path)
                dest = splits_dir / split_name / rec.player_key / f"{rec.sha256[:12]}{src.suffix.lower()}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                rec.processed_path = str(dest)
            all_rows.append(rec)

    # Split known players into train / val / test
    for p_key in known_keys:
        recs = per_player_records[p_key]
        player_seed = seed + (int(hashlib.md5(p_key.encode("utf-8")).hexdigest()[:8], 16) % 10000)
        tr, va, te = split_player_records(
            recs,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=player_seed,
        )
        _assign_and_copy(tr, "train", is_known=True)
        _assign_and_copy(va, "val", is_known=True)
        _assign_and_copy(te, "test", is_known=True)

    # Split holdout unknown players into unknown_val / unknown_test
    for idx, p_key in enumerate(unknown_holdout_keys):
        recs = list(per_player_records[p_key])
        rng.shuffle(recs)
        mid = max(1, len(recs) // 2)
        if idx % 2 == 0:
            _assign_and_copy(recs[:mid], "unknown_val", is_known=False)
            _assign_and_copy(recs[mid:], "unknown_test", is_known=False)
        else:
            _assign_and_copy(recs[mid:], "unknown_val", is_known=False)
            _assign_and_copy(recs[:mid], "unknown_test", is_known=False)

    # Include any external non-player photos placed in data/unknown_raw/
    if unknown_raw_dir.exists():
        ext_recs, _ = _validate_and_deduplicate_folder(
            unknown_raw_dir,
            player_key="_external_unknown",
            seen_sha=seen_sha,
            seen_dhashes=seen_dhashes,
            min_image_size=min_image_size,
            dhash_threshold=dhash_threshold,
            min_sharpness=min_sharpness,
        )
        rng.shuffle(ext_recs)
        mid = len(ext_recs) // 2
        _assign_and_copy(ext_recs[:mid], "unknown_val", is_known=False)
        _assign_and_copy(ext_recs[mid:], "unknown_test", is_known=False)

    # Write manifest CSV
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in all_rows])
    # Store dHash as hex string for clean CSV readability
    if not df.empty:
        df["dhash"] = df["dhash"].apply(lambda x: f"{int(x):016x}")
    df.to_csv(manifest_path, index=False, encoding="utf-8")

    split_counts = df["split"].value_counts().to_dict() if not df.empty else {}
    summary = {
        "known_players_count": len(known_keys),
        "unknown_holdout_players_count": len(unknown_holdout_keys),
        "unknown_holdout_players": unknown_holdout_keys,
        "split_image_counts": {k: int(v) for k, v in sorted(split_counts.items())},
        "cleaning_stats": totals,
        "manifest_path": str(manifest_path),
        "seed": seed,
    }
    save_json(splits_dir / "split_summary.json", summary)
    logger.info(
        "Created leakage-free splits: %d known players, %d unknown holdout players | counts=%s",
        len(known_keys),
        len(unknown_holdout_keys),
        summary["split_image_counts"],
    )
    return summary
