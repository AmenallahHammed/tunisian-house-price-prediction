"""Collection wrapper around Listing objects supporting OOP operators."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, overload

import pandas as pd

from house_price_prediction.data.listing import Listing


class Dataset:
    """Iterable, sliceable, mergeable collection of validated Listing instances."""

    def __init__(self, items: Optional[Iterable[Listing]] = None) -> None:
        self._items: list[Listing] = list(items) if items is not None else []

    def add(self, listing: Listing) -> None:
        """Append a single listing."""
        self._items.append(listing)

    def extend(self, listings: Iterable[Listing]) -> None:
        """Append multiple listings."""
        self._items.extend(listings)

    def deduplicate(self) -> "Dataset":
        """Return a new Dataset deduplicated by id, then by non-null fallback_key."""
        seen_ids: set[str] = set()
        seen_fallback: set[tuple] = set()
        unique: list[Listing] = []

        for item in self._items:
            if item.id in seen_ids:
                continue
            fk = item.fallback_key()
            has_usable_fk = fk[3] is not None and fk[4] is not None
            if has_usable_fk and fk in seen_fallback:
                continue
            seen_ids.add(item.id)
            if has_usable_fk:
                seen_fallback.add(fk)
            unique.append(item)

        return Dataset(unique)

    def filter(self, predicate: Callable[[Listing], bool]) -> "Dataset":
        """Return a new Dataset containing listings matching predicate."""
        return Dataset(item for item in self._items if predicate(item))

    def to_dataframe(self, include_origin: bool = False) -> pd.DataFrame:
        """Convert listings to a pandas DataFrame with canonical column order."""
        columns = list(Listing.SCHEMA_COLUMNS)
        if include_origin:
            columns.append("data_origin")
        rows = [item.to_dict(include_origin=include_origin) for item in self._items]
        return pd.DataFrame(rows, columns=columns)

    @classmethod
    def from_csv(cls, path: str | Path, data_origin: str = "live") -> "Dataset":
        """Load listings from a UTF-8 CSV file."""
        file_path = Path(path)
        items: list[Listing] = []
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                items.append(Listing.from_dict(row, data_origin=data_origin))
        return cls(items)

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> Listing: ...

    @overload
    def __getitem__(self, index: slice) -> "Dataset": ...

    def __getitem__(self, index: int | slice) -> Listing | "Dataset":
        if isinstance(index, slice):
            return Dataset(self._items[index])
        return self._items[index]

    def __iter__(self) -> Iterator[Listing]:
        return iter(self._items)

    def __add__(self, other: object) -> "Dataset":
        if not isinstance(other, Dataset):
            return NotImplemented
        return Dataset(self._items + other._items)

    def __repr__(self) -> str:
        return f"Dataset(n={len(self._items)})"
