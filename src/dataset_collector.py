"""
Dataset collection and organization utilities.

Supports three clean, license-aware ways to build a comprehensive, dynamic
dataset of Indian cricket players (current, former, and legendary) WITHOUT
hardcoding a fixed list of players:

1. Kaggle datasets (`download_kaggle_dataset` + `organize_folder_into_raw`)
2. Wikidata + Wikimedia Commons dynamic query (`collect_from_wikimedia`)
   - Queries Wikidata SPARQL for Indian cricketers with openly licensed images.
   - Records license, artist/author, and source URL for every downloaded image.
3. Local ZIP archives or folders from Google Dataset Search / other public sources.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import requests

from config import (
    DATA_DIR,
    IMAGE_EXTENSIONS,
    LICENSES_DIR,
    RAW_DATA_DIR,
    RECOMMENDED_KAGGLE_DATASETS,
)
from src.utils import (
    compute_sha256,
    is_image_file,
    normalize_player_key,
    save_json,
    setup_logging,
)

logger = setup_logging("dataset_collector")

# Names of generic wrapper folders commonly found inside downloaded archives
IGNORED_FOLDER_NAMES = {
    "train",
    "test",
    "val",
    "valid",
    "validation",
    "images",
    "image",
    "imgs",
    "data",
    "dataset",
    "datasets",
    "cropped",
    "cropped_images",
    "raw",
    "processed",
    "indian_cricketers",
    "indian cricketers",
    "indian_cricket_players",
    "cricket_players",
    "cricketers",
    "faces",
    "photos",
    "__macosx",
}

WIKIMEDIA_USER_AGENT = (
    "IndianCricketFaceRecognitionEdu/1.0 "
    "(educational ML project; https://commons.wikimedia.org)"
)


def _strip_noise_suffixes(folder_name: str) -> str:
    """Clean common dataset folder suffixes like '_images', '_cropped', ' photos'."""
    cleaned = folder_name.strip()
    cleaned = re.sub(
        r"[\s_\-]*(images?|photos?|pics?|pictures?|faces?|cropped|dataset)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or folder_name.strip()


def discover_identity_directories(extract_root: Path) -> list[tuple[str, Path]]:
    """
    Automatically locate player identity folders inside an extracted dataset directory.

    Handles arbitrarily nested zip layouts (e.g., `archive/Dataset/train/Virat_Kohli/*.jpg`
    or `archive/Virat Kohli/*.png`) without hardcoding player names.

    Returns:
        List of `(player_key, directory_path)` pairs.
    """
    found: dict[str, list[Path]] = {}
    for directory in sorted(extract_root.rglob("*")):
        if not directory.is_dir():
            continue
        dir_low = directory.name.strip().lower()
        if dir_low.startswith(".") or dir_low.startswith("__"):
            continue

        direct_images = [p for p in directory.iterdir() if is_image_file(p)]
        if not direct_images:
            continue

        if dir_low in IGNORED_FOLDER_NAMES:
            # Skip generic buckets unless no cleaner parent exists; images directly in
            # `images/` or `raw/` without player subfolders are ambiguous.
            logger.debug("Skipping generic image bucket folder: %s", directory)
            continue

        player_key = normalize_player_key(_strip_noise_suffixes(directory.name))
        if not player_key or player_key in IGNORED_FOLDER_NAMES:
            continue
        found.setdefault(player_key, []).append(directory)

    result: list[tuple[str, Path]] = []
    for key, dirs in sorted(found.items()):
        for d in dirs:
            result.append((key, d))
    return result


def organize_folder_into_raw(
    source_dir: str | Path,
    raw_dir: Path = RAW_DATA_DIR,
    source_tag: str = "local",
    allowed_players: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Merge player folders from `source_dir` into `data/raw/<player_key>/`.

    Deduplicates exact identical files (by SHA-256) so combining multiple datasets
    never duplicates the same photo.

    Args:
        source_dir: Directory containing extracted dataset subfolders.
        raw_dir: Destination root (`data/raw`).
        source_tag: Short identifier prefixed to copied filenames for provenance.
        allowed_players: Optional set of normalized player keys to keep (for filtering
            mixed international datasets down to Indian cricketers only).
        dry_run: If True, report what would be copied without modifying disk.
    """
    source_dir = Path(source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_identity_directories(source_dir)

    if not discovered:
        logger.warning("No player identity folders discovered inside %s", source_dir)
        return {"players_found": 0, "images_copied": 0, "duplicates_skipped": 0, "players": {}}

    # Index existing hashes in raw_dir to prevent exact duplicates across datasets
    existing_hashes: set[str] = set()
    for p in raw_dir.rglob("*"):
        if is_image_file(p):
            try:
                existing_hashes.add(compute_sha256(p))
            except OSError:
                continue

    stats_per_player: dict[str, int] = {}
    copied = 0
    skipped_dup = 0
    skipped_filter = 0
    safe_tag = normalize_player_key(source_tag)

    for player_key, folder in discovered:
        if allowed_players is not None and player_key not in allowed_players:
            skipped_filter += sum(1 for p in folder.iterdir() if is_image_file(p))
            continue

        dest_folder = raw_dir / player_key
        if not dry_run:
            dest_folder.mkdir(parents=True, exist_ok=True)

        images = sorted(p for p in folder.iterdir() if is_image_file(p))
        for img_path in images:
            try:
                digest = compute_sha256(img_path)
            except OSError:
                continue

            if digest in existing_hashes:
                skipped_dup += 1
                continue
            existing_hashes.add(digest)

            ext = img_path.suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            dest_name = f"{safe_tag}_{digest[:12]}{ext}"
            dest_path = dest_folder / dest_name

            if not dry_run:
                shutil.copy2(img_path, dest_path)

            copied += 1
            stats_per_player[player_key] = stats_per_player.get(player_key, 0) + 1

    summary = {
        "source_dir": str(source_dir),
        "source_tag": safe_tag,
        "players_found": len(stats_per_player),
        "images_copied": copied,
        "duplicates_skipped": skipped_dup,
        "filtered_out": skipped_filter,
        "players": dict(sorted(stats_per_player.items())),
    }

    if not dry_run:
        LICENSES_DIR.mkdir(parents=True, exist_ok=True)
        save_json(LICENSES_DIR / f"import_{safe_tag}.json", summary)

    logger.info(
        "Organized '%s': %d players, %d images copied, %d duplicates skipped.",
        source_tag,
        len(stats_per_player),
        copied,
        skipped_dup,
    )
    return summary


def extract_and_organize_zip(
    zip_path: str | Path,
    raw_dir: Path = RAW_DATA_DIR,
    source_tag: str | None = None,
    allowed_players: set[str] | None = None,
) -> dict[str, Any]:
    """Extract a local ZIP archive to a temporary staging folder and merge into `data/raw/`."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    tag = source_tag or zip_path.stem
    staging_dir = DATA_DIR / "_staging" / normalize_player_key(tag)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Extracting %s ...", zip_path.name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(staging_dir)
        return organize_folder_into_raw(
            staging_dir,
            raw_dir=raw_dir,
            source_tag=tag,
            allowed_players=allowed_players,
        )
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def check_kaggle_credentials() -> bool:
    """Return True if Kaggle API credentials appear to be configured."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def download_kaggle_dataset(
    dataset_slug: str,
    raw_dir: Path = RAW_DATA_DIR,
    allowed_players: set[str] | None = None,
    keep_download: bool = False,
) -> dict[str, Any]:
    """
    Download a public Kaggle dataset via the official Kaggle API and organize into `data/raw/`.

    Requires Kaggle API credentials (`~/.kaggle/kaggle.json` or KAGGLE_USERNAME/KAGGLE_KEY).
    """
    if not check_kaggle_credentials():
        raise RuntimeError(
            "Kaggle API credentials not found.\n"
            "To set up Kaggle API:\n"
            "  1. Log in to https://www.kaggle.com -> Settings -> API -> Create New Token\n"
            "  2. Save the downloaded kaggle.json to: "
            f"{Path.home() / '.kaggle' / 'kaggle.json'}\n"
            "  3. Or set environment variables KAGGLE_USERNAME and KAGGLE_KEY."
        )

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ImportError(
            "The 'kaggle' package is not installed. Run: pip install kaggle"
        ) from exc

    slug_clean = normalize_player_key(dataset_slug.replace("/", "_"))
    staging_dir = DATA_DIR / "_staging" / slug_clean
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading Kaggle dataset '%s' ...", dataset_slug)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset_slug, path=str(staging_dir), unzip=True, quiet=False)

    try:
        summary = organize_folder_into_raw(
            staging_dir,
            raw_dir=raw_dir,
            source_tag=f"kaggle_{slug_clean}",
            allowed_players=allowed_players,
        )
        # Attach license reminder note
        rec = next((d for d in RECOMMENDED_KAGGLE_DATASETS if d["slug"] == dataset_slug), None)
        summary["kaggle_slug"] = dataset_slug
        summary["kaggle_url"] = f"https://www.kaggle.com/datasets/{dataset_slug}"
        summary["license_note"] = (
            rec["license_note"]
            if rec
            else "Verify the dataset's license terms directly on Kaggle before redistribution."
        )
        LICENSES_DIR.mkdir(parents=True, exist_ok=True)
        save_json(LICENSES_DIR / f"kaggle_{slug_clean}.json", summary)
        return summary
    finally:
        if not keep_download:
            shutil.rmtree(staging_dir, ignore_errors=True)


def query_indian_cricketers_wikidata(limit: int = 300) -> list[dict[str, str]]:
    """
    Dynamically query Wikidata for Indian cricketers (current, former, legendary,
    men & women) who have a Wikimedia Commons image (P18) or Commons category (P373).

    No player names are hardcoded; the list comes straight from structured open data.
    """
    endpoint = "https://query.wikidata.org/sparql"
    sparql = f"""
    SELECT DISTINCT ?personLabel ?image ?commonsCat WHERE {{
      ?person wdt:P31 wd:Q5 ;            # human
              wdt:P106 wd:Q12299841 ;    # occupation: cricketer
              wdt:P27 wd:Q668 .          # country of citizenship: India
      OPTIONAL {{ ?person wdt:P18 ?image . }}
      OPTIONAL {{ ?person wdt:P373 ?commonsCat . }}
      FILTER(BOUND(?image) || BOUND(?commonsCat))
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    LIMIT {int(limit)}
    """
    headers = {
        "Accept": "application/sparql-results+json",
        "User-Agent": WIKIMEDIA_USER_AGENT,
    }
    logger.info("Querying Wikidata for up to %d Indian cricketers with open media ...", limit)
    resp = requests.get(endpoint, params={"query": sparql}, headers=headers, timeout=45)
    resp.raise_for_status()
    bindings = resp.json().get("results", {}).get("bindings", [])

    players: dict[str, dict[str, str]] = {}
    for row in bindings:
        label = row.get("personLabel", {}).get("value", "").strip()
        # Skip unresolved Q-IDs
        if not label or re.fullmatch(r"Q\d+", label):
            continue
        key = normalize_player_key(label)
        entry = players.setdefault(
            key,
            {
                "player_key": key,
                "display_name": label,
                "image_url": "",
                "commons_category": "",
            },
        )
        if not entry["image_url"] and "image" in row:
            entry["image_url"] = row["image"]["value"]
        if not entry["commons_category"] and "commonsCat" in row:
            entry["commons_category"] = row["commonsCat"]["value"]

    result = sorted(players.values(), key=lambda x: x["display_name"])
    logger.info("Wikidata returned %d unique Indian cricketers.", len(result))
    return result


def _fetch_commons_category_images(
    category_name: str,
    max_images: int = 12,
) -> list[dict[str, str]]:
    """Fetch openly licensed image metadata from a Wikimedia Commons category."""
    api_url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": f"Category:{category_name}",
        "gcmtype": "file",
        "gcmlimit": min(max_images * 2, 50),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 640,
        "format": "json",
    }
    headers = {"User-Agent": WIKIMEDIA_USER_AGENT}
    resp = requests.get(api_url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})

    results: list[dict[str, str]] = []
    for page in pages.values():
        title = page.get("title", "")
        info_list = page.get("imageinfo", [])
        if not info_list:
            continue
        info = info_list[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        if info.get("width", 0) < 200 or info.get("height", 0) < 200:
            continue
        meta = info.get("extmetadata", {})
        license_name = meta.get("LicenseShortName", {}).get("value", "Unknown")
        artist = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
        url = info.get("thumburl") or info.get("url", "")
        if not url:
            continue
        results.append(
            {
                "title": title,
                "url": url,
                "page_url": info.get("descriptionurl", ""),
                "license": license_name,
                "artist": artist,
                "mime": mime,
            }
        )
        if len(results) >= max_images:
            break
    return results


def _download_image_file(url: str, dest_path: Path, timeout: int = 25) -> bool:
    """Download a single image URL safely with User-Agent header."""
    headers = {"User-Agent": WIKIMEDIA_USER_AGENT}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return False
        content_type = resp.headers.get("Content-Type", "")
        if "image" not in content_type.lower():
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(resp.content)
        return True
    except requests.RequestException:
        return False


def collect_from_wikimedia(
    raw_dir: Path = RAW_DATA_DIR,
    max_players: int = 100,
    max_images_per_player: int = 10,
    delay_seconds: float = 0.25,
) -> dict[str, Any]:
    """
    Collect openly licensed photos of Indian cricketers dynamically from
    Wikidata + Wikimedia Commons, saving full license attribution logs.

    Note: Wikimedia Commons is respectful of rate limits and attribution.
    Always keep the generated `data/licenses/wikimedia_manifest.csv` file.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    LICENSES_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = LICENSES_DIR / "wikimedia_manifest.csv"

    players = query_indian_cricketers_wikidata(limit=max_players)
    downloaded_total = 0
    players_with_images = 0

    write_header = not manifest_path.exists()
    with open(manifest_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(
                ["player_key", "display_name", "file_path", "source_url", "page_url", "license", "artist"]
            )

        for idx, player in enumerate(players, start=1):
            p_key = player["player_key"]
            p_name = player["display_name"]
            p_dir = raw_dir / p_key
            existing_count = len([p for p in p_dir.iterdir() if is_image_file(p)]) if p_dir.exists() else 0
            if existing_count >= max_images_per_player:
                continue

            needed = max_images_per_player - existing_count
            candidates: list[dict[str, str]] = []

            if player["commons_category"]:
                try:
                    candidates.extend(
                        _fetch_commons_category_images(
                            player["commons_category"], max_images=needed
                        )
                    )
                except requests.RequestException as exc:
                    logger.debug("Category lookup failed for %s: %s", p_name, exc)

            if not candidates and player["image_url"]:
                candidates.append(
                    {
                        "title": f"{p_name} (Wikidata P18)",
                        "url": player["image_url"],
                        "page_url": player["image_url"],
                        "license": "Wikimedia Commons (see page_url)",
                        "artist": "See Wikimedia file description",
                        "mime": "image/jpeg",
                    }
                )

            player_dl = 0
            for c_idx, item in enumerate(candidates, start=1):
                ext = ".png" if "png" in item["mime"] else ".webp" if "webp" in item["mime"] else ".jpg"
                dest = p_dir / f"wiki_{existing_count + c_idx:03d}{ext}"
                if dest.exists():
                    continue
                if _download_image_file(item["url"], dest):
                    player_dl += 1
                    downloaded_total += 1
                    writer.writerow(
                        [
                            p_key,
                            p_name,
                            str(dest.relative_to(DATA_DIR.parent)),
                            item["url"],
                            item["page_url"],
                            item["license"],
                            item["artist"],
                        ]
                    )
                time.sleep(delay_seconds)

            if player_dl > 0:
                players_with_images += 1
            if idx % 10 == 0 or idx == len(players):
                logger.info(
                    "Wikimedia progress: %d/%d players processed (%d images downloaded).",
                    idx,
                    len(players),
                    downloaded_total,
                )

    summary = {
        "source": "wikidata_wikimedia_commons",
        "players_queried": len(players),
        "players_downloaded": players_with_images,
        "images_downloaded": downloaded_total,
        "manifest_path": str(manifest_path),
    }
    save_json(LICENSES_DIR / "wikimedia_summary.json", summary)
    return summary
