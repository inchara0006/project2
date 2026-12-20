"""
Import Indian cricket players directly from a Sportmonks-style players CSV
(such as `players_data_with_all_info.csv`).

Features:
- Filters dynamically to `country_name == "India"` (or user-selected country)
- Skips placeholder URLs AND detects repeated generic silhouette images via SHA-256
- Downloads all real player portraits concurrently into `data/raw/<player_key>/`
- Saves player biographical metadata (`models/player_profiles.json`) and attribution
  log (`data/licenses/csv_import_manifest.csv`) so the Streamlit app can show rich
  cricket cards (Role, Batting/Bowling Style, DOB, Reference Portrait) automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import LICENSES_DIR, MODELS_DIR, RAW_DATA_DIR, ensure_directories
from src.utils import normalize_player_key, save_json, setup_logging

logger = setup_logging("csv_importer")


def _clean_val(val: Any) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def _download_one(row: dict[str, Any], raw_dir: Path, timeout: int = 15) -> dict[str, Any]:
    url = row["image_path"]
    player_key = row["player_key"]
    pid = row["id"]
    dest_dir = raw_dir / player_key
    dest_path = dest_dir / f"sportmonks_{pid}.png"

    headers = {"User-Agent": "Mozilla/5.0 (IndianCricketFaceRecognition/1.0)"}

    if dest_path.exists() and dest_path.stat().st_size > 1000:
        raw_bytes = dest_path.read_bytes()
        return {
            **row,
            "status": "cached",
            "local_path": str(dest_path),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
        }

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return {**row, "status": f"http_{resp.status_code}", "local_path": "", "sha256": "", "bytes": 0}
        content = resp.content
        if len(content) < 1000:
            return {**row, "status": "too_small", "local_path": "", "sha256": "", "bytes": len(content)}

        # Verify bytes decode as a valid image
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None or img.shape[0] < 40 or img.shape[1] < 40:
            return {**row, "status": "invalid_image", "local_path": "", "sha256": "", "bytes": len(content)}

        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(content)
        return {
            **row,
            "status": "downloaded",
            "local_path": str(dest_path),
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    except Exception as exc:
        return {**row, "status": f"error:{type(exc).__name__}", "local_path": "", "sha256": "", "bytes": 0}


def import_players_csv(
    csv_path: Path,
    country: str = "India",
    raw_dir: Path = RAW_DATA_DIR,
    workers: int = 16,
    max_players: int | None = None,
) -> dict[str, Any]:
    ensure_directories()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if country.lower() != "all" and "country_name" in df.columns:
        df = df[df["country_name"].fillna("").str.strip().str.lower() == country.strip().lower()].copy()

    df = df[df["image_path"].notna()].copy()
    # Filter obvious placeholder URLs
    df = df[~df["image_path"].astype(str).str.contains("placeholder", case=False, na=False)].copy()

    if max_players is not None and max_players > 0:
        df = df.head(max_players).copy()

    logger.info("Found %d %s players with non-placeholder image URLs.", len(df), country)

    # Build clean row records with collision-safe keys
    rows: list[dict[str, Any]] = []
    key_counts: Counter[str] = Counter()
    for _, r in df.iterrows():
        fullname = _clean_val(r.get("fullname")) or f"{_clean_val(r.get('firstname'))} {_clean_val(r.get('lastname'))}".strip()
        if not fullname:
            continue
        base_key = normalize_player_key(fullname)
        key_counts[base_key] += 1
        pid = _clean_val(r.get("id"))
        rows.append(
            {
                "id": pid,
                "base_key": base_key,
                "player_key": base_key,
                "fullname": fullname,
                "image_path": _clean_val(r.get("image_path")),
                "dateofbirth": _clean_val(r.get("dateofbirth")),
                "gender": _clean_val(r.get("gender")),
                "battingstyle": _clean_val(r.get("battingstyle")),
                "bowlingstyle": _clean_val(r.get("bowlingstyle")),
                "position": _clean_val(r.get("position")),
                "country_name": _clean_val(r.get("country_name")),
                "country_image_path": _clean_val(r.get("country_image_path")),
            }
        )

    # Disambiguate rare identical fullnames (e.g., two different domestic players sharing a name)
    dup_names = {k for k, v in key_counts.items() if v > 1}
    for row in rows:
        if row["base_key"] in dup_names and row["id"]:
            row["player_key"] = f"{row['base_key']}_{row['id']}"

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_download_one, row, raw_dir) for row in rows]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading portraits", unit="img"):
            results.append(fut.result())

    # Detect repeated generic silhouette images (same SHA-256 appearing >= 3 times)
    sha_counts = Counter(r["sha256"] for r in results if r["sha256"])
    repeated_shas = {sha for sha, c in sha_counts.items() if c >= 3}
    if repeated_shas:
        logger.warning("Detected %d repeated placeholder image hash(es); removing those files.", len(repeated_shas))
        for r in results:
            if r["sha256"] in repeated_shas and r["local_path"]:
                p = Path(r["local_path"])
                if p.exists():
                    p.unlink()
                r["status"] = "duplicate_placeholder"
                r["local_path"] = ""

    valid = [r for r in results if r["status"] in ("downloaded", "cached") and r["local_path"]]

    # Save rich metadata profiles for the Streamlit app
    profiles: dict[str, dict[str, Any]] = {}
    for r in valid:
        profiles[r["player_key"]] = {
            "id": r["id"],
            "player_key": r["player_key"],
            "display_name": r["fullname"],
            "country": r["country_name"],
            "dateofbirth": r["dateofbirth"],
            "gender": "Female" if r["gender"].lower() == "f" else "Male" if r["gender"].lower() == "m" else r["gender"],
            "position": r["position"],
            "battingstyle": r["battingstyle"],
            "bowlingstyle": r["bowlingstyle"],
            "image_url": r["image_path"],
            "local_image_path": r["local_path"],
            "country_flag_url": r["country_image_path"],
        }

    save_json(MODELS_DIR / "player_profiles.json", profiles)

    manifest_df = pd.DataFrame(results)
    manifest_path = LICENSES_DIR / "csv_import_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8")

    summary = {
        "csv_path": str(csv_path),
        "country": country,
        "candidates": len(rows),
        "valid_portraits": len(valid),
        "status_counts": dict(Counter(r["status"] for r in results)),
        "profiles_path": str(MODELS_DIR / "player_profiles.json"),
        "manifest_path": str(manifest_path),
    }
    save_json(LICENSES_DIR / "csv_import_summary.json", summary)
    logger.info("Done! %d valid %s portraits ready in %s.", len(valid), country, raw_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Import cricket player portraits and profiles from CSV.")
    parser.add_argument("--csv", required=True, help="Path to players_data_with_all_info.csv")
    parser.add_argument("--country", default="India", help="Country filter (default: India; use 'all' for all countries).")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-players", type=int, default=None)
    args = parser.parse_args()
    summary = import_players_csv(
        csv_path=Path(args.csv),
        country=args.country,
        workers=args.workers,
        max_players=args.max_players,
    )
    print(summary)


if __name__ == "__main__":
    main()
