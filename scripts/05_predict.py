"""
Step 5 CLI: Recognize one or more Indian cricket players in a photograph from the terminal.

Example:
  python scripts/05_predict.py --image path/to/team_photo.jpg --output outputs/result.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_DB_META_PATH, DEFAULT_DB_PATH, OUTPUTS_DIR, ensure_directories
from src.database import FaceDatabase
from src.detector import FaceDetector
from src.embedder import FaceEmbedder
from src.recognizer import FaceRecognizer
from src.utils import load_image_bgr, save_image_bgr


def main() -> None:
    parser = argparse.ArgumentParser(description="Identify cricket players in a photograph.")
    parser.add_argument("--image", required=True, help="Path to input photograph.")
    parser.add_argument("--output", default=None, help="Output annotated image path.")
    parser.add_argument("--threshold", type=float, default=None, help="Override cosine similarity threshold.")
    parser.add_argument("--margin", type=float, default=None, help="Override ambiguity margin.")
    parser.add_argument("--detector", type=str, default=None, help="Override detector backend.")
    args = parser.parse_args()

    ensure_directories()
    img_path = Path(args.image)
    db = FaceDatabase.load(DEFAULT_DB_PATH, DEFAULT_DB_META_PATH)
    detector = FaceDetector(backend=args.detector or db.detector_backend)
    embedder = FaceEmbedder(model_name=db.model_name)
    recognizer = FaceRecognizer(database=db, cosine_threshold=args.threshold, margin=args.margin)

    image_bgr = load_image_bgr(img_path)
    results, annotated = recognizer.recognize_image(image_bgr, detector=detector, embedder=embedder)

    out_path = Path(args.output) if args.output else OUTPUTS_DIR / f"pred_{img_path.name}"
    save_image_bgr(out_path, annotated)

    print(f"\nDetected {len(results)} face(s) in {img_path.name}:")
    for idx, res in enumerate(results, start=1):
        status = "MATCH" if res.is_known else "UNKNOWN"
        print(
            f"  [{idx}] {res.display_name:<24} | {status:<7} | "
            f"sim={res.similarity:.3f} (thr={res.threshold_used:.3f}) | {res.reason}"
        )
    print(f"\nAnnotated image saved to: {out_path}")


if __name__ == "__main__":
    main()
