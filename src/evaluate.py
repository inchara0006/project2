"""
Rigorous, leakage-free evaluation and unknown-person threshold calibration.

Measures both:
1. Closed-set identification (registered player vs. registered player):
   - Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, Confusion Matrix
2. Open-set verification & unknown-person rejection (registered vs. stranger):
   - Calibrates cosine similarity threshold on `val` + `unknown_val` ONLY (never test!)
   - Computes FAR (False Acceptance Rate), FRR (False Rejection Rate), EER, ROC AUC
   - Reports final unbiased open-set Accuracy / Precision / Recall / F1 on `test` + `unknown_test`

No metrics are ever fabricated; everything is computed directly from real embeddings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import (
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_EVAL_REPORT_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MARGIN,
    DEFAULT_MATCH_STRATEGY,
    DEFAULT_SIM_DIST_PATH,
    DEFAULT_THRESHOLD_CONFIG_PATH,
    DEFAULT_THRESHOLD_CURVE_PATH,
    DEFAULT_TOP_K,
)
from src.database import FaceDatabase
from src.recognizer import FaceRecognizer
from src.utils import save_json, setup_logging

logger = setup_logging("evaluate")


def calibrate_unknown_threshold(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    strategy: str = DEFAULT_MATCH_STRATEGY,
    model_name: str = "ArcFace",
    margin: float = DEFAULT_MARGIN,
) -> dict[str, Any]:
    """
    Find optimal cosine similarity threshold separating known vs. unknown faces.

    Uses validation scores ONLY to avoid overfitting the threshold to test data.
    Maximizes balanced accuracy (1 - 0.5 * (FAR + FRR)), which also sits very close
    to the Equal Error Rate (EER) intersection.
    """
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        raise ValueError("Both known_scores and unknown_scores must be non-empty for calibration.")

    thresholds = np.linspace(0.05, 0.95, 181)
    fars: list[float] = []
    frrs: list[float] = []
    bal_accs: list[float] = []

    for thr in thresholds:
        # Known face rejected as unknown (False Reject)
        frr = float(np.mean(known_scores < thr))
        # Unknown face accepted as known (False Accept)
        far = float(np.mean(unknown_scores >= thr))
        frrs.append(frr)
        fars.append(far)
        bal_accs.append(1.0 - 0.5 * (far + frr))

    fars_arr = np.array(fars)
    frrs_arr = np.array(frrs)
    bal_arr = np.array(bal_accs)

    best_idx = int(np.argmax(bal_arr))
    best_thr = float(thresholds[best_idx])

    eer_idx = int(np.argmin(np.abs(fars_arr - frrs_arr)))
    eer = float(0.5 * (fars_arr[eer_idx] + frrs_arr[eer_idx]))
    eer_thr = float(thresholds[eer_idx])

    y_true = np.concatenate([np.ones(len(known_scores)), np.zeros(len(unknown_scores))])
    y_score = np.concatenate([known_scores, unknown_scores])
    roc_auc = float(roc_auc_score(y_true, y_score))

    return {
        "model_name": model_name,
        "strategy": strategy,
        "cosine_threshold": round(best_thr, 4),
        "eer_threshold": round(eer_thr, 4),
        "margin": round(float(margin), 4),
        "val_far_at_threshold": round(float(fars_arr[best_idx]), 4),
        "val_frr_at_threshold": round(float(frrs_arr[best_idx]), 4),
        "val_balanced_accuracy": round(float(bal_arr[best_idx]), 4),
        "val_eer": round(eer, 4),
        "val_roc_auc": round(roc_auc, 4),
        "num_known_val": int(len(known_scores)),
        "num_unknown_val": int(len(unknown_scores)),
        "_curve": {
            "thresholds": thresholds.tolist(),
            "far": fars,
            "frr": frrs,
            "balanced_accuracy": bal_accs,
        },
    }


def _collect_scores_for_embeddings(
    recognizer: FaceRecognizer,
    embeddings: list[np.ndarray],
    true_labels: list[str],
    is_known_list: list[bool],
) -> tuple[np.ndarray, np.ndarray, list[str], list[float], list[str], list[str]]:
    """
    Evaluate a list of embeddings against `recognizer`.

    Returns:
        - known_best_scores: similarities of known queries (to calibrate genuine acceptance)
        - unknown_best_scores: max similarities of unknown queries (to calibrate rejection)
        - closed_preds: top-1 predicted player_key ignoring threshold
        - closed_scores: top-1 similarity scores
        - open_preds: predicted player_key or `"unknown"` WITH threshold & margin
        - open_true: ground-truth player_key or `"unknown"`
    """
    known_scores: list[float] = []
    unknown_scores: list[float] = []
    closed_preds: list[str] = []
    closed_scores: list[float] = []
    open_preds: list[str] = []
    open_true: list[str] = []

    for emb, true_key, is_known in zip(embeddings, true_labels, is_known_list):
        ranked = recognizer.score_all_players(emb)
        if not ranked:
            continue
        top_key, top_sim = ranked[0]
        res = recognizer.match_embedding(emb)

        if is_known:
            # Record genuine score (true identity similarity when ranked #1, else still top_sim for open-set rejection check)
            known_scores.append(float(top_sim))
            closed_preds.append(top_key)
            closed_scores.append(float(top_sim))
            open_true.append(true_key)
        else:
            unknown_scores.append(float(top_sim))
            open_true.append("unknown")

        open_preds.append(res.player_key)

    return (
        np.array(known_scores, dtype=np.float32),
        np.array(unknown_scores, dtype=np.float32),
        closed_preds,
        closed_scores,
        open_preds,
        open_true,
    )


def plot_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    display_map: dict[str, str],
    output_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    max_classes_to_plot: int = 30,
) -> Path:
    """Save a readable confusion matrix PNG (automatically limits labels if >30 players)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_labels = sorted(set(y_true) | set(y_pred))

    if len(all_labels) > max_classes_to_plot:
        # Plot top-N most frequent classes so the chart remains legible
        counts = pd.Series(y_true).value_counts()
        labels = sorted(counts.head(max_classes_to_plot).index.tolist())
        mask = [t in labels and p in labels for t, p in zip(y_true, y_pred)]
        y_t = [t for t, m in zip(y_true, mask) if m]
        y_p = [p for p, m in zip(y_pred, mask) if m]
        title = f"Confusion Matrix (Top {len(labels)} of {len(all_labels)} Classes)"
    else:
        labels = all_labels
        y_t, y_p = y_true, y_pred
        title = f"Confusion Matrix ({len(labels)} Classes)"

    cm = confusion_matrix(y_t, y_p, labels=labels)
    pretty_labels = [
        "Unknown Person" if l == "unknown" else display_map.get(l, l) for l in labels
    ]

    fig_size = max(7.0, min(18.0, 0.55 * len(labels) + 3.0))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=len(labels) <= 20,
        fmt="d",
        cmap="Blues",
        xticklabels=pretty_labels,
        yticklabels=pretty_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Identity", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Identity", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8 if len(labels) > 15 else 9)
    plt.yticks(rotation=0, fontsize=8 if len(labels) > 15 else 9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_threshold_calibration(
    calibration_info: dict[str, Any],
    output_path: Path = DEFAULT_THRESHOLD_CURVE_PATH,
) -> Path:
    """Plot FAR, FRR, and Balanced Accuracy across cosine similarity thresholds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    curve = calibration_info["_curve"]
    thr = np.array(curve["thresholds"])
    far = np.array(curve["far"])
    frr = np.array(curve["frr"])
    bal = np.array(curve["balanced_accuracy"])
    best_thr = calibration_info["cosine_threshold"]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(thr, far, label="FAR (Unknown accepted as Known)", color="#d62728", linewidth=2)
    ax.plot(thr, frr, label="FRR (Known rejected as Unknown)", color="#1f77b4", linewidth=2)
    ax.plot(thr, bal, label="Balanced Accuracy", color="#2ca02c", linewidth=2.2, linestyle="--")
    ax.axvline(best_thr, color="#111111", linestyle=":", linewidth=1.8, label=f"Selected Threshold ({best_thr:.3f})")
    ax.set_xlabel("Cosine Similarity Threshold", fontsize=11, fontweight="bold")
    ax.set_ylabel("Rate / Score", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Unknown-Person Threshold Calibration (AUC={calibration_info['val_roc_auc']:.3f}, EER={calibration_info['val_eer']:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_similarity_distribution(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    threshold: float,
    output_path: Path = DEFAULT_SIM_DIST_PATH,
    split_name: str = "Test",
) -> Path:
    """Plot cosine similarity histograms for Known vs Unknown queries."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bins = np.linspace(0.0, 1.0, 35)
    if len(known_scores) > 0:
        ax.hist(known_scores, bins=bins, alpha=0.65, color="#2ca02c", label=f"Known Players (n={len(known_scores)})", density=True)
    if len(unknown_scores) > 0:
        ax.hist(unknown_scores, bins=bins, alpha=0.65, color="#d62728", label=f"Unknown / Impostors (n={len(unknown_scores)})", density=True)
    ax.axvline(threshold, color="#111111", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.3f})")
    ax.set_xlabel("Top-1 Cosine Similarity Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax.set_title(f"{split_name} Similarity Score Distribution", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def evaluate_from_manifest(
    database: FaceDatabase,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    strategy: str = DEFAULT_MATCH_STRATEGY,
    top_k: int = DEFAULT_TOP_K,
    margin: float = DEFAULT_MARGIN,
    detector_backend: str | None = None,
    min_face_size: int = 40,
    min_confidence: float = 0.85,
    report_path: Path = DEFAULT_EVAL_REPORT_PATH,
    threshold_config_path: Path = DEFAULT_THRESHOLD_CONFIG_PATH,
) -> dict[str, Any]:
    """
    End-to-end validation calibration + unbiased test evaluation from `manifest.csv`.

    Expects `val`/`unknown_val` for threshold calibration and `test`/`unknown_test`
    for final reporting. Zero data leakage is guaranteed because `database` was
    built strictly from `train`.
    """
    from src.embedder import FaceEmbedder
    from src.utils import load_image_bgr

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_path}. Run scripts/02_preprocess_and_split.py first."
        )

    df = pd.read_csv(manifest_path)
    embedder = FaceEmbedder(model_name=database.model_name)
    det_backend = detector_backend or database.detector_backend

    def _embed_split(split_names: list[str]) -> tuple[list[np.ndarray], list[str], list[bool], int]:
        sub = df[df["split"].isin(split_names)]
        embs: list[np.ndarray] = []
        labels: list[str] = []
        known_flags: list[bool] = []
        skipped_no_face = 0

        for _, row in sub.iterrows():
            img_path = Path(str(row["processed_path"]))
            if not img_path.exists():
                continue
            try:
                bgr = load_image_bgr(img_path)
                found = embedder.embed_image_with_detection(
                    bgr,
                    detector_backend=det_backend,
                    min_face_size=min_face_size,
                    min_confidence=min_confidence,
                    require_single_face=True,
                )
                if not found:
                    # Try largest face if single-face filter rejected a photo with background spectator
                    found_any = embedder.embed_image_with_detection(
                        bgr,
                        detector_backend=det_backend,
                        min_face_size=min_face_size,
                        min_confidence=min_confidence,
                        require_single_face=False,
                    )
                    if not found_any:
                        skipped_no_face += 1
                        continue
                    found_any.sort(key=lambda item: item[1].box[2] * item[1].box[3], reverse=True)
                    emb = found_any[0][0]
                else:
                    emb = found[0][0]
            except Exception as exc:
                logger.warning("Skipping %s during evaluation: %s", img_path.name, exc)
                skipped_no_face += 1
                continue

            embs.append(emb)
            labels.append(str(row["player_key"]))
            known_flags.append(bool(row["is_known"]))
        return embs, labels, known_flags, skipped_no_face

    logger.info("Extracting validation embeddings (for threshold calibration) ...")
    val_embs, val_labels, val_known, val_skipped = _embed_split(["val", "unknown_val"])

    # Temporary recognizer with threshold=0 for collecting raw similarity scores
    raw_rec = FaceRecognizer(database=database, cosine_threshold=0.0, margin=0.0, strategy=strategy, top_k=top_k)
    val_k_scores, val_u_scores, _, _, _, _ = _collect_scores_for_embeddings(
        raw_rec, val_embs, val_labels, val_known
    )

    calibration_warning = None
    if len(val_u_scores) > 0 and len(val_k_scores) > 0:
        cal_info = calibrate_unknown_threshold(
            known_scores=val_k_scores,
            unknown_scores=val_u_scores,
            strategy=strategy,
            model_name=database.model_name,
            margin=margin,
        )
        calibrated_thr = cal_info["cosine_threshold"]
        plot_threshold_calibration(cal_info, output_path=DEFAULT_THRESHOLD_CURVE_PATH)
        cal_to_save = {k: v for k, v in cal_info.items() if k != "_curve"}
        save_json(threshold_config_path, cal_to_save)
    else:
        # Fallback if user has no unknown_val samples (e.g., <6 total players and empty unknown_raw)
        rec_default = FaceRecognizer(database=database, strategy=strategy, top_k=top_k, margin=margin)
        calibrated_thr = rec_default.cosine_threshold
        cal_to_save = {
            "model_name": database.model_name,
            "strategy": strategy,
            "cosine_threshold": calibrated_thr,
            "margin": margin,
            "note": "Default threshold used because unknown_val set was empty.",
        }
        calibration_warning = (
            "No unknown validation images were found (`unknown_val` is empty). "
            "Add non-player photos to `data/unknown_raw/` or use >=6 players so "
            "entire holdout identities calibrate the rejection threshold."
        )
        logger.warning(calibration_warning)

    logger.info("Extracting test embeddings (strictly unseen holdout split) ...")
    test_embs, test_labels, test_known, test_skipped = _embed_split(["test", "unknown_test"])
    if not test_embs:
        raise RuntimeError("No usable test images found for evaluation.")

    # Evaluate final recognizer on test using the validation-calibrated threshold
    final_rec = FaceRecognizer(
        database=database,
        cosine_threshold=calibrated_thr,
        margin=margin,
        strategy=strategy,
        top_k=top_k,
    )
    test_k_scores, test_u_scores, closed_preds, _, open_preds, open_true = _collect_scores_for_embeddings(
        final_rec, test_embs, test_labels, test_known
    )
    known_test_true = [lbl for lbl, is_k in zip(test_labels, test_known) if is_k]

    closed_metrics = {}
    if known_test_true:
        closed_metrics = {
            "num_samples": len(known_test_true),
            "accuracy": round(float(accuracy_score(known_test_true, closed_preds)), 4),
            "precision_macro": round(float(precision_score(known_test_true, closed_preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(known_test_true, closed_preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(known_test_true, closed_preds, average="macro", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(known_test_true, closed_preds, average="weighted", zero_division=0)), 4),
        }

    open_metrics = {
        "num_samples": len(open_true),
        "accuracy": round(float(accuracy_score(open_true, open_preds)), 4),
        "precision_macro": round(float(precision_score(open_true, open_preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(open_true, open_preds, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(open_true, open_preds, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(open_true, open_preds, average="weighted", zero_division=0)), 4),
    }

    if len(test_u_scores) > 0:
        open_metrics["test_far_unknown_accepted"] = round(float(np.mean(test_u_scores >= calibrated_thr)), 4)
    if len(test_k_scores) > 0:
        open_metrics["test_frr_known_rejected"] = round(float(np.mean(test_k_scores < calibrated_thr)), 4)

    # Save visual diagnostics
    display_map = dict(database.display_names)
    plot_confusion_matrix(open_true, open_preds, display_map, output_path=DEFAULT_CONFUSION_MATRIX_PATH)
    plot_similarity_distribution(
        test_k_scores, test_u_scores, calibrated_thr, output_path=DEFAULT_SIM_DIST_PATH, split_name="Test"
    )

    per_class_report = classification_report(
        open_true, open_preds, output_dict=True, zero_division=0
    )

    report: dict[str, Any] = {
        "model_name": database.model_name,
        "detector_backend": det_backend,
        "strategy": strategy,
        "registered_players": database.num_players,
        "train_embeddings": database.num_embeddings,
        "calibration": cal_to_save,
        "calibration_warning": calibration_warning,
        "skipped_no_face": {"val": val_skipped, "test": test_skipped},
        "closed_set_test_metrics": closed_metrics,
        "open_set_test_metrics": open_metrics,
        "per_class_report": per_class_report,
        "plots": {
            "confusion_matrix": str(DEFAULT_CONFUSION_MATRIX_PATH),
            "similarity_distribution": str(DEFAULT_SIM_DIST_PATH),
            "threshold_calibration": str(DEFAULT_THRESHOLD_CURVE_PATH)
            if DEFAULT_THRESHOLD_CURVE_PATH.exists()
            else None,
        },
    }
    save_json(report_path, report)
    logger.info(
        "Evaluation complete | Closed-set Acc=%s | Open-set Acc=%s | Threshold=%.3f",
        closed_metrics.get("accuracy"),
        open_metrics.get("accuracy"),
        calibrated_thr,
    )
    return report
