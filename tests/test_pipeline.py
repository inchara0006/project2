"""
Unit tests for the Indian Cricket Players Face Recognition System.

Runs purely with numpy/opencv/pillow/scikit-learn/pandas (no internet or GPU or
DeepFace model weight download required).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import FaceDatabase
from src.dataset_collector import discover_identity_directories, organize_folder_into_raw
from src.detector import DetectedFace
from src.evaluate import calibrate_unknown_threshold
from src.preprocessing import create_clean_splits
from src.recognizer import FaceRecognizer, annotate_image_bgr
from src.utils import (
    compute_dhash,
    format_display_name,
    hamming_distance,
    l2_normalize,
    normalize_player_key,
    save_image_bgr,
)


def _make_distinct_image(seed: int, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Create a deterministic patterned image with a unique perceptual hash."""
    rng = np.random.default_rng(seed)
    base = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    # Draw distinct geometric gradients & blocks so dHash differs strongly across seeds
    for _ in range(10):
        x1, x2 = sorted(rng.integers(0, size[0], size=2).tolist())
        y1, y2 = sorted(rng.integers(0, size[1], size=2).tolist())
        color = rng.integers(20, 255, size=3).tolist()
        cv2.rectangle(base, (x1, y1), (x2, y2), color, -1)
    cv2.circle(
        base,
        (int(rng.integers(15, size[0] - 15)), int(rng.integers(15, size[1] - 15))),
        int(rng.integers(10, 28)),
        rng.integers(0, 255, size=3).tolist(),
        -1,
    )
    return base


def _make_identity_embeddings(rng: np.random.Generator, center: np.ndarray, count: int, noise: float = 0.06) -> np.ndarray:
    vecs = center[None, :] + rng.normal(0.0, noise, size=(count, center.shape[0]))
    return l2_normalize(vecs.astype(np.float32))


class TestNamingAndHashing(unittest.TestCase):
    def test_normalize_and_display_name(self) -> None:
        self.assertEqual(normalize_player_key("Virat Kohli"), "virat_kohli")
        self.assertEqual(normalize_player_key("  M.S.  Dhoni!! "), "m_s_dhoni")
        self.assertEqual(format_display_name("ms_dhoni"), "MS Dhoni")
        self.assertEqual(format_display_name("kl_rahul"), "KL Rahul")
        self.assertEqual(format_display_name("sachin_tendulkar"), "Sachin Tendulkar")

    def test_dhash_similarity_and_difference(self) -> None:
        img1 = _make_distinct_image(1)
        img1_resized = cv2.resize(img1, (96, 96))
        img2 = _make_distinct_image(999)
        h1 = compute_dhash(img1)
        h1_r = compute_dhash(img1_resized)
        h2 = compute_dhash(img2)
        self.assertLessEqual(hamming_distance(h1, h1_r), 4)
        self.assertGreater(hamming_distance(h1, h2), 4)


class TestDatasetOrganizationAndSplitting(unittest.TestCase):
    def test_nested_discovery_and_dedup_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "kaggle_extract" / "Dataset" / "train"
            raw = tmp_path / "raw"

            # Create 2 player folders with nested structure + 1 exact duplicate
            img_a = _make_distinct_image(10)
            img_b = _make_distinct_image(20)
            save_image_bgr(src / "Virat_Kohli_Images" / "v1.jpg", img_a)
            save_image_bgr(src / "Virat_Kohli_Images" / "v2.jpg", img_b)
            # Duplicate of v1 in a separate folder (same exact file bytes)
            src2 = tmp_path / "kaggle_extract_2" / "virat kohli"
            src2.mkdir(parents=True, exist_ok=True)
            (src2 / "dup.jpg").write_bytes((src / "Virat_Kohli_Images" / "v1.jpg").read_bytes())

            discovered = discover_identity_directories(tmp_path / "kaggle_extract")
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0][0], "virat_kohli")

            s1 = organize_folder_into_raw(tmp_path / "kaggle_extract", raw_dir=raw, source_tag="ds1")
            s2 = organize_folder_into_raw(tmp_path / "kaggle_extract_2", raw_dir=raw, source_tag="ds2")
            self.assertEqual(s1["images_copied"], 2)
            self.assertEqual(s2["images_copied"], 0)
            self.assertEqual(s2["duplicates_skipped"], 1)

    def test_leakage_free_split_with_unknown_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw = tmp_path / "raw"
            splits = tmp_path / "splits"
            manifest = splits / "manifest.csv"

            # 8 synthetic dynamic players, 5 unique images each + 1 duplicate copy
            seed = 100
            for p_idx in range(8):
                p_dir = raw / f"player_{p_idx}"
                for i in range(5):
                    save_image_bgr(p_dir / f"img_{i}.jpg", _make_distinct_image(seed))
                    seed += 1
                # Insert exact duplicate inside player_0 to confirm deduplication
                if p_idx == 0:
                    (p_dir / "img_dup.jpg").write_bytes((p_dir / "img_0.jpg").read_bytes())

            summary = create_clean_splits(
                raw_dir=raw,
                unknown_raw_dir=tmp_path / "unknown_raw",
                processed_dir=tmp_path / "processed",
                splits_dir=splits,
                manifest_path=manifest,
                min_images_per_player=3,
                unknown_identity_fraction=0.25,
                crop_single_faces=False,
                seed=42,
            )

            self.assertEqual(summary["known_players_count"], 6)
            self.assertEqual(summary["unknown_holdout_players_count"], 2)
            self.assertGreaterEqual(summary["cleaning_stats"]["exact_duplicates"], 1)

            import pandas as pd

            df = pd.read_csv(manifest)
            # Zero SHA-256 overlap across splits!
            sha_by_split = {
                s: set(df[df["split"] == s]["sha256"]) for s in df["split"].unique()
            }
            split_names = list(sha_by_split.keys())
            for i in range(len(split_names)):
                for j in range(i + 1, len(split_names)):
                    overlap = sha_by_split[split_names[i]] & sha_by_split[split_names[j]]
                    self.assertEqual(len(overlap), 0, f"Leakage between {split_names[i]} and {split_names[j]}")


class TestDatabaseRecognizerAndCalibration(unittest.TestCase):
    def test_dynamic_database_and_unknown_rejection(self) -> None:
        rng = np.random.default_rng(7)
        dim = 64
        # Create 5 orthogonal-ish random player centers
        centers = [l2_normalize(rng.normal(size=dim).astype(np.float32)) for _ in range(5)]
        names = ["Virat Kohli", "Rohit Sharma", "MS Dhoni", "Jasprit Bumrah", "Smriti Mandhana"]

        db = FaceDatabase(model_name="ArcFace", detector_backend="opencv")
        for name, c in zip(names, centers):
            db.add_embeddings(name, _make_identity_embeddings(rng, c, count=8, noise=0.05))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "face_db.npz"
            meta_path = tmp_path / "face_db_meta.json"
            csv_path = tmp_path / "players.csv"
            db.save(db_path=db_path, meta_path=meta_path, players_csv_path=csv_path)

            reloaded = FaceDatabase.load(db_path=db_path, meta_path=meta_path)
            self.assertEqual(reloaded.num_players, 5)
            self.assertEqual(reloaded.num_embeddings, 40)

            # Dynamically enroll a 6th player without retraining
            new_center = l2_normalize(rng.normal(size=dim).astype(np.float32))
            reloaded.add_embeddings("Yashasvi Jaiswal", _make_identity_embeddings(rng, new_center, count=5, noise=0.05))
            self.assertEqual(reloaded.num_players, 6)

            rec = FaceRecognizer(reloaded, cosine_threshold=0.55, margin=0.05, strategy="hybrid")

            # Known query should match accurately
            q_known = _make_identity_embeddings(rng, centers[2], count=1, noise=0.05)[0]
            res_known = rec.match_embedding(q_known)
            self.assertTrue(res_known.is_known)
            self.assertEqual(res_known.display_name, "MS Dhoni")

            # Newly enrolled player should immediately be recognized
            q_new = _make_identity_embeddings(rng, new_center, count=1, noise=0.05)[0]
            res_new = rec.match_embedding(q_new)
            self.assertTrue(res_new.is_known)
            self.assertEqual(res_new.display_name, "Yashasvi Jaiswal")

            # Stranger query should be rejected as Unknown Person
            q_stranger = l2_normalize(rng.normal(size=dim).astype(np.float32))
            res_unk = rec.match_embedding(q_stranger)
            self.assertFalse(res_unk.is_known)
            self.assertEqual(res_unk.display_name, "Unknown Person")

            # Remove player works cleanly
            removed = reloaded.remove_player("Yashasvi Jaiswal")
            self.assertEqual(removed, 5)
            self.assertEqual(reloaded.num_players, 5)

            # Annotation helper draws bounding boxes cleanly on multi-face photo
            canvas = _make_distinct_image(55, size=(400, 300))
            res_known.face = DetectedFace((20, 40, 80, 90), (10, 30, 100, 110), 0.99, canvas[30:140, 10:110])
            res_unk.face = DetectedFace((200, 40, 80, 90), (190, 30, 100, 110), 0.95, canvas[30:140, 190:290])
            annotated = annotate_image_bgr(canvas, [res_known, res_unk])
            self.assertEqual(annotated.shape, canvas.shape)
            self.assertFalse(np.array_equal(canvas, annotated))

    def test_threshold_calibration(self) -> None:
        rng = np.random.default_rng(123)
        known_scores = np.clip(rng.normal(0.76, 0.06, size=100), 0.0, 1.0)
        unknown_scores = np.clip(rng.normal(0.28, 0.08, size=100), 0.0, 1.0)
        cal = calibrate_unknown_threshold(known_scores, unknown_scores, strategy="hybrid", model_name="ArcFace")
        self.assertGreater(cal["cosine_threshold"], 0.40)
        self.assertLess(cal["cosine_threshold"], 0.65)
        self.assertGreater(cal["val_roc_auc"], 0.98)


if __name__ == "__main__":
    unittest.main()
