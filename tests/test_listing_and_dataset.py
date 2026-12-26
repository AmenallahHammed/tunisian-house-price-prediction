"""Unit tests for Listing, Dataset, and DataStorage."""

from pathlib import Path

import pytest

from house_price_prediction.data.data_storage import DataStorage
from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.exceptions import InvalidListingError
from house_price_prediction.data.listing import Listing


def _sample_listing(**overrides) -> Listing:
    base = {
        "id": "tayara-1",
        "source": "tayara",
        "url": "https://www.tayara.tn/item/1",
        "type_transaction": "vente",
        "type_bien": "appartement",
        "titre": "S+2 à Ariana tel 23 888 999",
        "gouvernorat": "Ariana",
        "ville": "Ennasr",
        "prix_dt": 300000,
        "surface_m2": 100,
        "nb_chambres": 2,
        "description_brute": "Contact agent@immo.tn pour visite",
    }
    base.update(overrides)
    return Listing(**base)


def test_listing_validation_and_encapsulation() -> None:
    listing = _sample_listing()
    assert listing.typologie == "S+2"
    assert listing.nb_pieces == 3
    assert listing.prix_m2 == 3000.0

    with pytest.raises(InvalidListingError):
        listing.prix_dt = -100
    with pytest.raises(InvalidListingError):
        listing.surface_m2 = 0
    with pytest.raises(InvalidListingError):
        _sample_listing(id=" ")
    with pytest.raises(InvalidListingError):
        _sample_listing(source="unknown")
    with pytest.raises(InvalidListingError):
        _sample_listing(type_transaction="echange")
    with pytest.raises(InvalidListingError):
        _sample_listing(type_bien="terrain")
    with pytest.raises(InvalidListingError):
        _sample_listing(nb_chambres=-1)
    with pytest.raises(InvalidListingError):
        _sample_listing(nb_pieces=0)
    with pytest.raises(InvalidListingError):
        _sample_listing(nb_salles_bain=-1)


def test_listing_from_dict_to_dict_and_dunders() -> None:
    row = {
        "id": "mub-10",
        "source": "MUBAWAB",
        "type_transaction": "vente",
        "type_bien": "maison_villa",
        "titre": "Villa S+3 23 888 999",
        "gouvernorat": "Tunis",
        "ville": "La Marsa",
        "prix_dt": "750000.0",
        "surface_m2": "250",
        "nb_chambres": "3",
        "nb_pieces": "",
        "nb_salles_bain": "nan",
        "ascenseur": "True",
        "parking": "0",
        "piscine": "None",
        "description_brute": "Mail: test@example.tn",
    }
    item = Listing.from_dict(row, data_origin="legacy")
    assert item.source == "mubawab"
    assert item.nb_pieces == 4
    assert item.nb_salles_bain is None
    assert item.ascenseur == 1
    assert item.parking == 0
    assert item.piscine is None

    serialized = item.to_dict(include_origin=False)
    assert tuple(serialized.keys()) == Listing.SCHEMA_COLUMNS
    assert "data_origin" not in serialized
    assert "23 888 999" not in serialized["titre"]
    assert "test@example.tn" not in serialized["description_brute"]

    with_origin = item.to_dict(include_origin=True)
    assert with_origin["data_origin"] == "legacy"

    same = _sample_listing(id="mub-10")
    assert item == same
    assert hash(item) == hash(same)


def test_dataset_dunders_and_deduplicate() -> None:
    l1 = _sample_listing(id="a1", prix_dt=300000, surface_m2=100)
    l2 = _sample_listing(id="a1", prix_dt=310000, surface_m2=100)
    l3 = _sample_listing(id="a2", prix_dt=300000, surface_m2=100)  # same fallback_key as l1
    l4 = _sample_listing(id="a3", prix_dt=420000, surface_m2=140)

    d1 = Dataset([l1, l2])
    d2 = Dataset([l3, l4])
    merged = d1 + d2

    assert len(merged) == 4
    assert merged[0] is l1
    assert isinstance(merged[:2], Dataset)
    assert len(merged[:2]) == 2

    deduped = merged.deduplicate()
    assert len(deduped) == 2
    assert [x.id for x in deduped] == ["a1", "a3"]

    filtered = deduped.filter(lambda x: (x.prix_dt or 0) > 350000)
    assert [x.id for x in filtered] == ["a3"]

    df = deduped.to_dataframe()
    assert list(df.columns) == list(Listing.SCHEMA_COLUMNS)
    assert len(df) == 2


def test_data_storage_round_trip(tmp_path: Path) -> None:
    csv_path = tmp_path / "nested" / "raw.csv"
    l1 = _sample_listing(id="r1")
    l2 = _sample_listing(id="r2", prix_dt=450000, surface_m2=120)

    DataStorage.save_raw_listings([l1], csv_path, mode="w")
    DataStorage.append_listing(l2, csv_path)

    seen = DataStorage.load_seen_ids(csv_path)
    assert seen == {"r1", "r2"}

    reloaded = Dataset.from_csv(csv_path)
    assert len(reloaded) == 2
    assert "23 888 999" not in (reloaded[0].titre or "")
    assert "agent@immo.tn" not in (reloaded[0].description_brute or "")

    dataset_csv = tmp_path / "dataset.csv"
    DataStorage.save_dataset_csv(reloaded, dataset_csv, include_origin=True)
    df = DataStorage.load_dataframe(dataset_csv)
    assert len(df) == 2
    assert "data_origin" in df.columns

    report_path = tmp_path / "reports" / "summary.md"
    DataStorage.save_text("# OK\n", report_path)
    assert report_path.read_text(encoding="utf-8") == "# OK\n"
