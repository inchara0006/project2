"""
Step 1 CLI: Collect Indian cricket player images into data/raw/<player_key>/.

Examples:
  # List recommended Kaggle datasets
  python scripts/01_collect_dataset.py --list-kaggle

  # Download one or more Kaggle datasets (requires ~/.kaggle/kaggle.json)
  python scripts/01_collect_dataset.py --kaggle hiteshsoneji/indian-cricketers-image-dataset

  # Download ALL recommended Indian-specific Kaggle datasets
  python scripts/01_collect_dataset.py --kaggle-all

  # Dynamically collect openly licensed images from Wikidata + Wikimedia Commons
  python scripts/01_collect_dataset.py --wikimedia --max-players 100 --max-images 10

  # Organize an already-downloaded ZIP or folder from Google Dataset Search / local disk
  python scripts/01_collect_dataset.py --zip path/to/dataset.zip --tag google_search
  python scripts/01_collect_dataset.py --folder path/to/extracted_dataset --tag custom
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root or scripts/ folder
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import RAW_DATA_DIR, RECOMMENDED_KAGGLE_DATASETS, ensure_directories
from src.dataset_collector import (
    collect_from_wikimedia,
    download_kaggle_dataset,
    extract_and_organize_zip,
    organize_folder_into_raw,
)
from src.utils import normalize_player_key, setup_logging

logger = setup_logging("step1_collect")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect & organize Indian cricket player photos into data/raw/<player_name>/."
    )
    parser.add_argument("--list-kaggle", action="store_true", help="Show recommended Kaggle dataset slugs.")
    parser.add_argument("--kaggle", nargs="+", default=[], help="One or more Kaggle dataset slugs to download.")
    parser.add_argument(
        "--kaggle-all",
        action="store_true",
        help="Download the recommended Indian-focused Kaggle datasets.",
    )
    parser.add_argument(
        "--wikimedia",
        action="store_true",
        help="Dynamically query Wikidata + Wikimedia Commons for openly licensed Indian cricketer photos.",
    )
    parser.add_argument("--max-players", type=int, default=100, help="Max players for Wikimedia collection.")
    parser.add_argument("--max-images", type=int, default=10, help="Max images per player for Wikimedia collection.")
    parser.add_argument("--zip", dest="zip_path", type=str, default=None, help="Import a local dataset ZIP file.")
    parser.add_argument("--folder", type=str, default=None, help="Import a local folder of player subfolders.")
    parser.add_argument("--tag", type=str, default="local", help="Source tag prefix for local imports.")
    parser.add_argument(
        "--filter-players",
        nargs="*",
        default=None,
        help="Optional list of player names to keep when importing a mixed international dataset.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview --folder import without copying files.")
    args = parser.parse_args()

    ensure_directories()

    if args.list_kaggle:
        print("\nRecommended Public Kaggle Datasets:")
        print("-" * 70)
        for item in RECOMMENDED_KAGGLE_DATASETS:
            print(f"  Slug   : {item['slug']}")
            print(f"  About  : {item['description']}")
            print(f"  URL    : https://www.kaggle.com/datasets/{item['slug']}")
            print(f"  License: {item['license_note']}\n")
        return

    allowed = (
        {normalize_player_key(p) for p in args.filter_players}
        if args.filter_players
        else None
    )

    did_work = False

    kaggle_slugs = list(args.kaggle)
    if args.kaggle_all:
        # Include the two primary Indian-focused datasets by default
        kaggle_slugs.extend(
            [
                "hiteshsoneji/indian-cricketers-image-dataset",
                "shilpeeprasad/indian-cricketers-image-dataset",
                "shayanriyaz/cricket-legends-image-dataset",
            ]
        )

    for slug in dict.fromkeys(kaggle_slugs):
        try:
            summary = download_kaggle_dataset(slug, raw_dir=RAW_DATA_DIR, allowed_players=allowed)
            logger.info("Done: %s -> %d images across %d players.", slug, summary["images_copied"], summary["players_found"])
            did_work = True
        except Exception as exc:
            logger.error("Failed downloading Kaggle dataset '%s': %s", slug, exc)

    if args.wikimedia:
        try:
            summary = collect_from_wikimedia(
                raw_dir=RAW_DATA_DIR,
                max_players=args.max_players,
                max_images_per_player=args.max_images,
            )
            logger.info(
                "Wikimedia done: %d images across %d players (license log: %s).",
                summary["images_downloaded"],
                summary["players_downloaded"],
                summary["manifest_path"],
            )
            did_work = True
        except Exception as exc:
            logger.error("Wikimedia collection failed: %s", exc)

    if args.zip_path:
        summary = extract_and_organize_zip(
            args.zip_path, raw_dir=RAW_DATA_DIR, source_tag=args.tag, allowed_players=allowed
        )
        logger.info("ZIP import done: %d images across %d players.", summary["images_copied"], summary["players_found"])
        did_work = True

    if args.folder:
        summary = organize_folder_into_raw(
            args.folder,
            raw_dir=RAW_DATA_DIR,
            source_tag=args.tag,
            allowed_players=allowed,
            dry_run=args.dry_run,
        )
        logger.info("Folder import done: %d images across %d players.", summary["images_copied"], summary["players_found"])
        did_work = True

    if not did_work:
        parser.print_help()
        print("\nTip: start with `python scripts/01_collect_dataset.py --list-kaggle`")


if __name__ == "__main__":
    main()
