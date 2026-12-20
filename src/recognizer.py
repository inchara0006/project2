"""
Face recognition engine supporting:
- Multi-face detection + matching in a single photograph
- Dynamic comparison against ALL registered players in `FaceDatabase`
- Multiple matching strategies: `centroid`, `topk`, `max`, `hybrid` (default)
- Optional scikit-learn classifier (Logistic Regression / Linear SVM)
- Calibrated unknown-person rejection (threshold + ambiguity margin)
- Clean bounding-box & label annotation on photographs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from config import (
    DEFAULT_COSINE_THRESHOLDS,
    DEFAULT_MARGIN,
    DEFAULT_MATCH_STRATEGY,
    DEFAULT_THRESHOLD_CONFIG_PATH,
    DEFAULT_TOP_K,
)
from src.database import FaceDatabase
from src.detector import DetectedFace, FaceDetector
from src.embedder import FaceEmbedder
from src.utils import l2_normalize, load_json, setup_logging

logger = setup_logging("recognizer")


@dataclass
class RecognitionResult:
    """Recognition prediction for a single detected face."""

    face: DetectedFace | None
    player_key: str
    display_name: str
    is_known: bool
    similarity: float
    second_best_name: str
    second_best_similarity: float
    margin: float
    threshold_used: float
    reason: str
    top_matches: list[dict[str, Any]] = field(default_factory=list)


def load_calibrated_threshold(
    model_name: str,
    threshold_config_path: Path = DEFAULT_THRESHOLD_CONFIG_PATH,
) -> tuple[float, float, str]:
    """
    Load calibrated `(threshold, margin, strategy)` if available, otherwise return
    a sensible default for `model_name`.
    """
    if threshold_config_path.exists():
        try:
            cfg = load_json(threshold_config_path)
            if cfg.get("model_name") == model_name:
                return (
                    float(cfg.get("cosine_threshold", DEFAULT_COSINE_THRESHOLDS.get(model_name, 0.45))),
                    float(cfg.get("margin", DEFAULT_MARGIN)),
                    str(cfg.get("strategy", DEFAULT_MATCH_STRATEGY)),
                )
        except Exception as exc:
            logger.warning("Could not read threshold config (%s); using defaults.", exc)

    default_thr = float(DEFAULT_COSINE_THRESHOLDS.get(model_name, 0.45))
    return default_thr, DEFAULT_MARGIN, DEFAULT_MATCH_STRATEGY


class FaceRecognizer:
    """
    Matches facial embeddings against a dynamic `FaceDatabase` with unknown-person rejection.
    """

    def __init__(
        self,
        database: FaceDatabase,
        cosine_threshold: float | None = None,
        margin: float = DEFAULT_MARGIN,
        strategy: str = DEFAULT_MATCH_STRATEGY,
        top_k: int = DEFAULT_TOP_K,
        classifier: Any | None = None,
    ) -> None:
        self.database = database
        default_thr, default_margin, default_strategy = load_calibrated_threshold(database.model_name)
        self.cosine_threshold = float(default_thr if cosine_threshold is None else cosine_threshold)
        self.margin = float(margin if margin is not None else default_margin)
        self.strategy = (strategy or default_strategy).lower().strip()
        self.top_k = max(1, int(top_k))
        self.classifier = classifier

    def score_all_players(self, query_embedding: np.ndarray) -> list[tuple[str, float]]:
        """
        Compute cosine similarity against EVERY registered player in the database.

        Returns list of `(player_key, score)` sorted descending by score.
        """
        if self.database.num_players == 0:
            return []

        q = l2_normalize(query_embedding)
        centroid_keys, centroid_matrix = self.database.get_centroid_data()
        centroid_sims = centroid_matrix @ q  # (num_players,)

        scores: list[tuple[str, float]] = []
        if self.strategy == "centroid":
            for key, sim in zip(centroid_keys, centroid_sims.tolist()):
                scores.append((key, float(sim)))
        elif self.strategy == "max":
            all_sims = self.database.embeddings @ q
            for key in centroid_keys:
                idxs = self.database._player_indices[key]
                scores.append((key, float(np.max(all_sims[idxs]))))
        elif self.strategy == "topk":
            all_sims = self.database.embeddings @ q
            for key in centroid_keys:
                idxs = self.database._player_indices[key]
                p_sims = np.sort(all_sims[idxs])[::-1]
                k = min(self.top_k, len(p_sims))
                scores.append((key, float(np.mean(p_sims[:k]))))
        elif self.strategy == "hybrid":
            all_sims = self.database.embeddings @ q
            for key, c_sim in zip(centroid_keys, centroid_sims.tolist()):
                idxs = self.database._player_indices[key]
                p_sims = np.sort(all_sims[idxs])[::-1]
                k = min(self.top_k, len(p_sims))
                topk_sim = float(np.mean(p_sims[:k]))
                scores.append((key, 0.5 * float(c_sim) + 0.5 * topk_sim))
        elif self.strategy == "classifier" and self.classifier is not None:
            # Use classifier probability only for ranking among known classes,
            # while STILL gating unknown rejection via genuine cosine similarity!
            probs = self.classifier.predict_proba(q.reshape(1, -1))[0]
            classes = list(self.classifier.classes_)
            prob_map = {str(c): float(p) for c, p in zip(classes, probs)}
            sim_map = {k: float(s) for k, s in zip(centroid_keys, centroid_sims.tolist())}
            ranked = sorted(centroid_keys, key=lambda k: prob_map.get(k, 0.0), reverse=True)
            for key in ranked:
                scores.append((key, sim_map.get(key, 0.0)))
            return scores
        else:
            # Safe fallback to centroid
            for key, sim in zip(centroid_keys, centroid_sims.tolist()):
                scores.append((key, float(sim)))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def match_embedding(
        self,
        query_embedding: np.ndarray,
        face: DetectedFace | None = None,
        top_n: int = 5,
    ) -> RecognitionResult:
        """
        Match a single facial embedding against all registered players with
        unknown-person rejection.
        """
        if self.database.num_players == 0:
            return RecognitionResult(
                face=face,
                player_key="unknown",
                display_name="Unknown Person",
                is_known=False,
                similarity=0.0,
                second_best_name="N/A",
                second_best_similarity=0.0,
                margin=0.0,
                threshold_used=self.cosine_threshold,
                reason="Database is empty (no players registered yet).",
                top_matches=[],
            )

        ranked = self.score_all_players(query_embedding)
        best_key, best_sim = ranked[0]
        best_name = self.database.get_display_name(best_key)

        if len(ranked) > 1:
            second_key, second_sim = ranked[1]
            second_name = self.database.get_display_name(second_key)
        else:
            second_name, second_sim = "N/A", 0.0

        margin = best_sim - second_sim

        top_matches = [
            {
                "player_key": key,
                "display_name": self.database.get_display_name(key),
                "similarity": round(float(score), 4),
            }
            for key, score in ranked[:top_n]
        ]

        if best_sim < self.cosine_threshold:
            return RecognitionResult(
                face=face,
                player_key="unknown",
                display_name="Unknown Person",
                is_known=False,
                similarity=float(best_sim),
                second_best_name=second_name,
                second_best_similarity=float(second_sim),
                margin=float(margin),
                threshold_used=self.cosine_threshold,
                reason=(
                    f"Best similarity ({best_sim:.3f}) is below threshold ({self.cosine_threshold:.3f})."
                ),
                top_matches=top_matches,
            )

        if len(ranked) > 1 and self.margin > 0.0 and margin < self.margin:
            return RecognitionResult(
                face=face,
                player_key="unknown",
                display_name="Unknown Person",
                is_known=False,
                similarity=float(best_sim),
                second_best_name=second_name,
                second_best_similarity=float(second_sim),
                margin=float(margin),
                threshold_used=self.cosine_threshold,
                reason=(
                    f"Ambiguous match between {best_name} ({best_sim:.3f}) and "
                    f"{second_name} ({second_sim:.3f}); gap {margin:.3f} < margin {self.margin:.3f}."
                ),
                top_matches=top_matches,
            )

        return RecognitionResult(
            face=face,
            player_key=best_key,
            display_name=best_name,
            is_known=True,
            similarity=float(best_sim),
            second_best_name=second_name,
            second_best_similarity=float(second_sim),
            margin=float(margin),
            threshold_used=self.cosine_threshold,
            reason="Match passed similarity threshold and ambiguity margin.",
            top_matches=top_matches,
        )

    def recognize_image(
        self,
        image_bgr: np.ndarray,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        top_n: int = 5,
    ) -> tuple[list[RecognitionResult], np.ndarray]:
        """
        Detect ALL faces in an image, identify each face, and return `(results, annotated_bgr)`.
        """
        faces = detector.detect(image_bgr)
        results: list[RecognitionResult] = []
        for face in faces:
            emb = embedder.embed_detected_face(image_bgr, face)
            results.append(self.match_embedding(emb, face=face, top_n=top_n))

        annotated = annotate_image_bgr(image_bgr, results)
        return results, annotated


def annotate_image_bgr(
    image_bgr: np.ndarray,
    results: list[RecognitionResult],
) -> np.ndarray:
    """
    Draw crisp bounding boxes and readable name/score tags for every detected face.

    Color coding:
    - Emerald Green: Recognized registered Indian cricket player
    - Crimson Red: Unknown Person (below threshold or ambiguous)
    """
    canvas = image_bgr.copy()
    img_h, img_w = canvas.shape[:2]
    scale = max(0.5, min(1.3, max(img_w, img_h) / 1000.0))
    box_thickness = max(2, int(round(3 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, 0.52 * scale)
    text_thickness = max(1, int(round(1.5 * scale)))
    placed_pills: list[tuple[int, int, int, int]] = []

    def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    for res in results:
        if res.face is None:
            continue
        x, y, w, h = res.face.box
        color = (60, 190, 75) if res.is_known else (60, 65, 225)  # BGR

        # Bounding box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, box_thickness)

        # Label text: "Virat Kohli (0.78)" or "Unknown Person (0.31)"
        label = f"{res.display_name} ({res.similarity:.2f})"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        pad_x = int(7 * scale)
        pad_y = int(5 * scale)
        pill_w = tw + 2 * pad_x
        pill_h = th + baseline + 2 * pad_y

        # Place label pill above box when free; flip below if it would clip or collide with another pill
        tx1 = max(0, min(x, img_w - pill_w))
        above_y1 = y - pill_h - 4
        below_y1 = min(img_h - pill_h, y + h + 4)

        if above_y1 >= 0:
            ty1 = above_y1
            cand = (tx1, ty1, min(img_w, tx1 + pill_w), min(img_h, ty1 + pill_h))
            if any(_overlaps(cand, p) for p in placed_pills) and (below_y1 + pill_h <= img_h):
                ty1 = below_y1
        else:
            ty1 = below_y1

        tx2 = min(img_w, tx1 + pill_w)
        ty2 = min(img_h, ty1 + pill_h)
        placed_pills.append((tx1, ty1, tx2, ty2))

        cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), color, -1)
        text_y = ty2 - baseline - pad_y
        cv2.putText(
            canvas,
            label,
            (tx1 + pad_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            lineType=cv2.LINE_AA,
        )

    return canvas


def train_optional_classifier(
    database: FaceDatabase,
    kind: str = "logreg",
    save_path: Path | None = None,
) -> Any:
    """
    Optionally train a scikit-learn classifier (Logistic Regression or Linear SVM)
    on the database's normalized embeddings for comparative ML evaluation.

    Note: Cosine similarity works immediately and dynamically for new players;
    a classifier must be retrained whenever a new player is added.
    """
    if database.num_players < 2:
        raise ValueError("Need at least 2 registered players to train a classifier.")

    X = database.embeddings
    y = database.player_keys.astype(str)

    if kind == "svm":
        clf = SVC(kernel="linear", probability=True, class_weight="balanced", random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced", random_state=42)

    clf.fit(X, y)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, save_path)
        logger.info("Saved %s classifier to %s", kind, save_path)
    return clf
