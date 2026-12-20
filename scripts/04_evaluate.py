"""
Step 4 CLI: Calibrate unknown-person threshold on val split and evaluate on test split.

Example:
  python scripts/04_evaluate.py --strategy hybrid --margin 0.05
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
    DEFAULT_DB_META_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MARGIN,
    DEFAULT_MATCH_STRATEGY,
    DEFAULT_TOP_K,
    ensure_directories,
)
from src.database import FaceDatabase
from src.evaluate import evaluate_from_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate face recognition accuracy and calibrate unknown threshold.")
    parser.add_argument("--strategy", choices=["hybrid", "centroid", "topk", "max"], default=DEFAULT_MATCH_STRATEGY)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--detector", type=str, default=None, help="Override detector backend from DB metadata.")
    args = parser.parse_args()

    ensure_directories()
    db = FaceDatabase.load(DEFAULT_DB_PATH, DEFAULT_DB_META_PATH)
    report = evaluate_from_manifest(
        database=db,
        manifest_path=DEFAULT_MANIFEST_PATH,
        strategy=args.strategy,
        top_k=args.top_k,
        margin=args.margin,
        detector_backend=args.detector,
    )

    # Print concise real results (without giant per-class dump)
    summary_view = {
        "model_name": report["model_name"],
        "strategy": report["strategy"],
        "registered_players": report["registered_players"],
        "calibration": report["calibration"],
        "closed_set_test_metrics": report["closed_set_test_metrics"],
        "open_set_test_metrics": report["open_set_test_metrics"],
        "plots": report["plots"],
    }
    print("\nEvaluation Summary (Real Computed Metrics):")
    print(json.dumps(summary_view, indent=2))
    if report.get("calibration_warning"):
        print(f"\nWARNING: {report['calibration_warning']}")


if __name__ == "__main__":
    main()
