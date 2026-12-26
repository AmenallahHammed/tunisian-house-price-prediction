"""File persistence helpers for listings, datasets, DataFrames, and text reports."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import pandas as pd

from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.listing import Listing


class DataStorage:
    """UTF-8 CSV and text storage adhering to the strict 23-column listing schema."""

    @staticmethod
    def _ensure_parent(path: str | Path) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        return file_path

    @staticmethod
    def load_seen_ids(path: str | Path) -> set[str]:
        """Return the set of listing IDs already stored in a CSV file."""
        file_path = Path(path)
        if not file_path.exists():
            return set()
        seen: set[str] = set()
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                listing_id = (row.get("id") or "").strip()
                if listing_id:
                    seen.add(listing_id)
        return seen

    @classmethod
    def append_listing(cls, listing: Listing, path: str | Path) -> None:
        """Append a single validated listing to a CSV file."""
        cls.save_raw_listings([listing], path, mode="a")

    @classmethod
    def save_raw_listings(
        cls,
        listings: Iterable[Listing],
        path: str | Path,
        mode: str = "a",
    ) -> None:
        """Write listings using the strict 23-column schema with PII masked."""
        if mode not in ("a", "w"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'a' or 'w'")
        file_path = cls._ensure_parent(path)
        write_header = mode == "w" or not file_path.exists() or file_path.stat().st_size == 0
        columns = list(Listing.SCHEMA_COLUMNS)

        with file_path.open(mode, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            if write_header:
                writer.writeheader()
            for listing in listings:
                row = listing.to_dict(include_origin=False)
                writer.writerow({col: "" if row[col] is None else row[col] for col in columns})

    @classmethod
    def save_dataset_csv(
        cls,
        dataset: Dataset,
        path: str | Path,
        include_origin: bool = False,
    ) -> None:
        """Write a Dataset to a UTF-8 CSV file."""
        file_path = cls._ensure_parent(path)
        columns = list(Listing.SCHEMA_COLUMNS)
        if include_origin:
            columns.append("data_origin")

        with file_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for listing in dataset:
                row = listing.to_dict(include_origin=include_origin)
                writer.writerow({col: "" if row[col] is None else row[col] for col in columns})

    @classmethod
    def save_dataframe(cls, df: pd.DataFrame, path: str | Path) -> None:
        """Write a pandas DataFrame to UTF-8 CSV without index."""
        file_path = cls._ensure_parent(path)
        df.to_csv(file_path, index=False, encoding="utf-8")

    @staticmethod
    def load_dataframe(path: str | Path) -> pd.DataFrame:
        """Load a UTF-8 CSV file into a pandas DataFrame."""
        return pd.read_csv(Path(path), encoding="utf-8")

    @classmethod
    def save_text(cls, content: str, path: str | Path) -> None:
        """Write UTF-8 text content to path."""
        file_path = cls._ensure_parent(path)
        file_path.write_text(content, encoding="utf-8")
