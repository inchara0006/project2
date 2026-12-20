"""
Searchable, dynamic Face Embedding Database.

Stores normalized facial embeddings for EVERY registered player in a compact
NumPy `.npz` file plus human-readable JSON metadata and CSV summary.

Why this design works for ANY number of players:
- No hardcoded player list anywhere.
- Adding a new cricket player simply appends their embeddings and recomputes
  their centroid vector — zero retraining required!
- Removing a player cleanly filters out their vectors and updates metadata.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEFAULT_DB_META_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_DETECTOR_BACKEND,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_PLAYERS_CSV_PATH,
)
from src.utils import (
    format_display_name,
    l2_normalize,
    load_json,
    normalize_player_key,
    save_json,
    setup_logging,
)

logger = setup_logging("database")


class FaceDatabase:
    """In-memory and disk-persisted searchable database of facial embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        detector_backend: str = DEFAULT_DETECTOR_BACKEND,
    ) -> None:
        self.model_name: str = model_name
        self.detector_backend: str = detector_backend
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.created_at

        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.player_keys: np.ndarray = np.empty((0,), dtype=object)
        self.source_paths: np.ndarray = np.empty((0,), dtype=object)
        self.display_names: dict[str, str] = {}

        # Precomputed per-player normalized centroid cache
        self._centroid_keys: list[str] = []
        self._centroid_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._player_indices: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def num_embeddings(self) -> int:
        return int(self.embeddings.shape[0]) if self.embeddings.size else 0

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 and self.embeddings.size else 0

    @property
    def num_players(self) -> int:
        return len(self._centroid_keys)

    @property
    def registered_players(self) -> list[str]:
        """Sorted list of registered player keys."""
        return list(self._centroid_keys)

    def get_display_name(self, player_key: str) -> str:
        return self.display_names.get(player_key, format_display_name(player_key))

    def get_player_counts(self) -> dict[str, int]:
        return {k: int(len(v)) for k, v in self._player_indices.items()}

    def get_centroid_data(self) -> tuple[list[str], np.ndarray]:
        """Return `(sorted_player_keys, normalized_centroid_matrix)`."""
        return self._centroid_keys, self._centroid_matrix

    def get_player_embeddings(self, player_key: str) -> np.ndarray:
        """Return `(k, D)` normalized embeddings registered for `player_key`."""
        idxs = self._player_indices.get(player_key)
        if idxs is None or len(idxs) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        return self.embeddings[idxs]

    # ------------------------------------------------------------------
    # Mutation (dynamic enrollment & removal)
    # ------------------------------------------------------------------
    def _rebuild_indices(self) -> None:
        """Recompute per-player index lookup and L2-normalized centroid vectors."""
        if self.num_embeddings == 0:
            self._centroid_keys = []
            self._centroid_matrix = np.empty((0, 0), dtype=np.float32)
            self._player_indices = {}
            return

        unique_keys = sorted(set(str(k) for k in self.player_keys.tolist()))
        indices: dict[str, np.ndarray] = {}
        centroids: list[np.ndarray] = []

        keys_list = self.player_keys.tolist()
        for key in unique_keys:
            idx = np.array([i for i, k in enumerate(keys_list) if k == key], dtype=np.int64)
            indices[key] = idx
            mean_vec = self.embeddings[idx].mean(axis=0)
            centroids.append(l2_normalize(mean_vec))

        self._centroid_keys = unique_keys
        self._centroid_matrix = np.vstack(centroids).astype(np.float32)
        self._player_indices = indices

    def add_embeddings(
        self,
        player_name: str,
        new_embeddings: np.ndarray | list[np.ndarray],
        source_paths: list[str] | None = None,
    ) -> str:
        """
        Register one or more facial embeddings for a player (new or existing).

        Automatically normalizes every vector, normalizes the player key, stores
        a clean display name, and refreshes the centroid index.
        """
        arr = np.asarray(new_embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.size == 0:
            raise ValueError("No embeddings provided to add_embeddings.")
        arr = l2_normalize(arr)

        if self.num_embeddings > 0 and arr.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: database expects {self.embedding_dim}-d "
                f"({self.model_name}), got {arr.shape[1]}-d."
            )

        p_key = normalize_player_key(player_name)
        if p_key not in self.display_names:
            # Keep user's preferred casing if they entered a clean full name
            clean_label = player_name.strip()
            self.display_names[p_key] = (
                clean_label if (" " in clean_label and clean_label != clean_label.lower())
                else format_display_name(p_key)
            )

        n = arr.shape[0]
        new_keys = np.array([p_key] * n, dtype=object)
        if source_paths is not None and len(source_paths) == n:
            new_sources = np.array(source_paths, dtype=object)
        else:
            new_sources = np.array(["enrolled"] * n, dtype=object)

        if self.num_embeddings == 0:
            self.embeddings = arr
            self.player_keys = new_keys
            self.source_paths = new_sources
        else:
            self.embeddings = np.vstack([self.embeddings, arr]).astype(np.float32)
            self.player_keys = np.concatenate([self.player_keys, new_keys])
            self.source_paths = np.concatenate([self.source_paths, new_sources])

        self.updated_at = datetime.now(timezone.utc).isoformat()
        self._rebuild_indices()
        return p_key

    def remove_player(self, player_name_or_key: str) -> int:
        """
        Remove all embeddings belonging to a player.

        Returns the number of removed embeddings.
        """
        p_key = normalize_player_key(player_name_or_key)
        if self.num_embeddings == 0 or p_key not in self._player_indices:
            return 0

        keep_mask = np.array([str(k) != p_key for k in self.player_keys.tolist()], dtype=bool)
        removed = int((~keep_mask).sum())
        self.embeddings = self.embeddings[keep_mask]
        self.player_keys = self.player_keys[keep_mask]
        self.source_paths = self.source_paths[keep_mask]
        self.display_names.pop(p_key, None)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        self._rebuild_indices()
        return removed

    # ------------------------------------------------------------------
    # Summary & Persistence
    # ------------------------------------------------------------------
    def to_dataframe(self) -> pd.DataFrame:
        """Return a summary table of all registered players and embedding counts."""
        rows: list[dict[str, Any]] = []
        counts = self.get_player_counts()
        for key in self._centroid_keys:
            rows.append(
                {
                    "player_key": key,
                    "display_name": self.get_display_name(key),
                    "num_embeddings": counts.get(key, 0),
                }
            )
        return pd.DataFrame(rows)

    def save(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        meta_path: Path = DEFAULT_DB_META_PATH,
        players_csv_path: Path = DEFAULT_PLAYERS_CSV_PATH,
    ) -> dict[str, Path]:
        """Persist embeddings matrix, JSON metadata, and player summary CSV."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            db_path,
            embeddings=self.embeddings,
            player_keys=self.player_keys.astype(str),
            source_paths=self.source_paths.astype(str),
        )

        meta = {
            "model_name": self.model_name,
            "detector_backend": self.detector_backend,
            "embedding_dim": self.embedding_dim,
            "num_players": self.num_players,
            "num_embeddings": self.num_embeddings,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "display_names": self.display_names,
            "player_counts": self.get_player_counts(),
        }
        save_json(meta_path, meta)

        df = self.to_dataframe()
        df.to_csv(players_csv_path, index=False, encoding="utf-8")

        logger.info(
            "Saved FaceDatabase: %d players, %d embeddings (%d-d %s) -> %s",
            self.num_players,
            self.num_embeddings,
            self.embedding_dim,
            self.model_name,
            db_path,
        )
        return {"db_path": db_path, "meta_path": meta_path, "players_csv": players_csv_path}

    @classmethod
    def load(
        cls,
        db_path: Path = DEFAULT_DB_PATH,
        meta_path: Path = DEFAULT_DB_META_PATH,
    ) -> "FaceDatabase":
        """Load a previously saved FaceDatabase from disk."""
        if not db_path.exists():
            raise FileNotFoundError(
                f"Face database not found at {db_path}.\n"
                "Build it first using: python scripts/03_build_database.py"
            )

        data = np.load(db_path, allow_pickle=False)
        embeddings = data["embeddings"].astype(np.float32)
        player_keys = data["player_keys"].astype(object)
        source_paths = data["source_paths"].astype(object)

        meta = load_json(meta_path) if meta_path.exists() else {}
        db = cls(
            model_name=meta.get("model_name", DEFAULT_EMBEDDING_MODEL),
            detector_backend=meta.get("detector_backend", DEFAULT_DETECTOR_BACKEND),
        )
        db.created_at = meta.get("created_at", db.created_at)
        db.updated_at = meta.get("updated_at", db.updated_at)
        db.display_names = dict(meta.get("display_names", {}))
        db.embeddings = l2_normalize(embeddings) if embeddings.size else embeddings
        db.player_keys = player_keys
        db.source_paths = source_paths
        db._rebuild_indices()
        return db
