"""Offline unit tests for legacy adapter, data cleaner, and data processor."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from house_price_prediction.data.data_cleaner import DataCleaner
from house_price_prediction.data.data_processor import DataProcessor
from house_price_prediction.data.legacy_adapter import LegacyCsvAdapter


def test_legacy_adapter_yahyahouimdi_sn_conversion(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "id": "tayara_abc123",
                "source": "tayara",
                "url": "https://www.tayara.tn/item/abc123",
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": "S+2 à Ariana",
                "gouvernorat": "Ariana",
                "ville": "Ennasr",
                "prix_dt": 320000.0,
                "surface_m2": 110.0,
                "nb_pieces": 2,
                "nb_chambres": 2,
                "nb_salles_bain": 1,
                "etage": "2ème étage",
                "ascenseur": True,
                "parking": True,
                "piscine": False,
                "climatisation": True,
                "chauffage_central": True,
                "meuble": False,
                "description_brute": "Contact 22123456 ou test@example.com",
                "date_scraping": "2026-10-14T23:00:00",
                "date_publication": "2026-10-14T20:00:00Z",
            }
        ]
    )
    df.to_csv(tmp_path / "annonces_tayara.csv", index=False)

    ds = LegacyCsvAdapter().load_yahyahouimdi(tmp_path)
    assert len(ds) == 1
    out = ds.to_dataframe(include_origin=True)
    assert out.loc[0, "nb_chambres"] == 2
    assert out.loc[0, "nb_pieces"] == 3
    assert out.loc[0, "data_origin"] == "yahyahouimdi"
    assert "22123456" not in str(out.loc[0, "description_brute"])
    assert "test@example.com" not in str(out.loc[0, "description_brute"])


def test_legacy_adapter_chebil_ilef_pii_and_delegation(tmp_path: Path) -> None:
    mubawab = pd.DataFrame(
        [
            {
                "_id": "abcdef1234567890",
                "gouvernorat": "tunis",
                "delegation": "Les Jardins de Carthage à Le Kram",
                "prix": 450000,
                "superficie": 125,
                "nb_pieces": 3,
                "chambres": 2,
                "salle_de_bains": 1,
                "etat": "Nouveau",
                "etage": "2ème",
                "standing": "Haut standing",
                "description": "Appelez le +216 98 765 432 ou agence@immo.tn pour visiter.",
            }
        ]
    )
    mubawab.to_csv(tmp_path / "apartments_db.mubawab.csv", index=False)

    ds = LegacyCsvAdapter().load_chebil_ilef(tmp_path)
    assert len(ds) == 1
    row = ds[0].to_dict(include_origin=True)
    assert row["id"].startswith("mubawab_legacy_")
    assert row["ville"] == "Les Jardins de Carthage"
    assert row["nb_chambres"] == 2
    assert row["nb_pieces"] == 3
    assert row["data_origin"] == "chebil_ilef"
    assert "98 765 432" not in row["description_brute"]
    assert "agence@immo.tn" not in row["description_brute"]


def test_legacy_adapter_sanitize_raw_csv(tmp_path: Path) -> None:
    src = tmp_path / "raw.csv"
    dst = tmp_path / "clean.csv"
    pd.DataFrame(
        [
            {"id": "1", "desc": "Tel 55123456 email foo@bar.tn"},
            {"id": "2", "desc": "Appartement calme"},
        ]
    ).to_csv(src, index=False)

    count = LegacyCsvAdapter.sanitize_raw_csv(src, dst, ["desc"])
    assert count == 1
    sanitized = pd.read_csv(dst)
    assert "55123456" not in sanitized.loc[0, "desc"]
    assert "foo@bar.tn" not in sanitized.loc[0, "desc"]


def test_data_cleaner_filters_placeholders_pii_and_dedup() -> None:
    df = pd.DataFrame(
        [
            {
                "id": "r1",
                "source": "tayara",
                "data_origin": "yahyahouimdi",
                "url": "https://example.com/1",
                "type_transaction": "location",
                "type_bien": "appartement",
                "titre": "S+2 à louer",
                "gouvernorat": "Tunis",
                "ville": "Lac",
                "prix_dt": 1500,
                "surface_m2": 100,
                "nb_chambres": 2,
                "nb_pieces": 3,
                "nb_salles_bain": 1,
                "etage": "1er",
                "description_brute": "location",
                "date_publication": "2026-10-01",
            },
            {
                "id": "r2",
                "source": "tayara",
                "data_origin": "yahyahouimdi",
                "url": "https://example.com/2",
                "type_transaction": "vente",
                "type_bien": "immeuble",
                "titre": "Immeuble R+3 à vendre",
                "gouvernorat": "Tunis",
                "ville": "Bardo",
                "prix_dt": 900000,
                "surface_m2": 400,
                "nb_chambres": 6,
                "nb_pieces": 7,
                "nb_salles_bain": 3,
                "etage": None,
                "description_brute": "immeuble complet",
                "date_publication": "2026-10-01",
            },
            {
                "id": "r3",
                "source": "tayara",
                "data_origin": "yahyahouimdi",
                "url": "https://example.com/3",
                "type_transaction": "vente",
                "type_bien": "terrain",
                "titre": "Terrain à vendre 500m2",
                "gouvernorat": "Nabeul",
                "ville": "Hammamet",
                "prix_dt": 300000,
                "surface_m2": 500,
                "nb_chambres": None,
                "nb_pieces": None,
                "nb_salles_bain": None,
                "etage": None,
                "description_brute": "lot de terrain",
                "date_publication": "2026-10-01",
            },
            {
                "id": "r4",
                "source": "mubawab",
                "data_origin": "yahyahouimdi",
                "url": "https://example.com/4",
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": "S+2 neuf",
                "gouvernorat": "Ariana",
                "ville": "Ennasr",
                "prix_dt": 1234567,
                "surface_m2": 120,
                "nb_chambres": 2,
                "nb_pieces": 3,
                "nb_salles_bain": 1,
                "etage": "2ème",
                "description_brute": "prix factice",
                "date_publication": "2026-10-01",
            },
            {
                "id": "r5_legacy",
                "source": "mubawab",
                "data_origin": "chebil_ilef",
                "url": None,
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": None,
                "gouvernorat": "tunis",
                "ville": "El Aouina",
                "prix_dt": 300000,
                "surface_m2": 100,
                "nb_chambres": 2,
                "nb_pieces": 3,
                "nb_salles_bain": 1,
                "etage": None,
                "description_brute": "Tel 22 333 444 mail buyer@test.tn",
                "date_publication": None,
            },
            {
                "id": "r5_rich",
                "source": "tayara",
                "data_origin": "yahyahouimdi",
                "url": "https://example.com/5",
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": "S+2 El Aouina",
                "gouvernorat": "Tunis",
                "ville": "El Aouina",
                "prix_dt": 300000,
                "surface_m2": 100,
                "nb_chambres": 2,
                "nb_pieces": 3,
                "nb_salles_bain": 2,
                "etage": "3ème étage",
                "description_brute": "Appartement haut standing tel 50999888",
                "date_publication": "2026-10-12",
            },
        ]
    )

    cleaner = DataCleaner()
    cleaned = cleaner.clean_dataframe(df)

    # location, immeuble, terrain dropped; duplicate r5_legacy dropped in favor of r5_rich
    assert set(cleaned["id"]) == {"r4", "r5_rich"}
    assert pd.isna(cleaned.loc[cleaned["id"] == "r4", "prix_dt"].iloc[0])
    desc_r5 = cleaned.loc[cleaned["id"] == "r5_rich", "description_brute"].iloc[0]
    assert "50999888" not in desc_r5
    assert "outlier_prix_m2" in cleaned.columns
    assert cleaner.get_report()


def test_data_processor_locations_floors_and_sn() -> None:
    df = pd.DataFrame(
        [
            {
                "id": "p1",
                "source": "tayara",
                "data_origin": "yahyahouimdi",
                "type_bien": "appartement",
                "titre": "Bel appartement S+1 neuf haut standing",
                "gouvernorat": "tunis",
                "ville": "Cité El Aouina",
                "prix_dt": 240000.0,
                "surface_m2": 70.0,
                "nb_chambres": pd.NA,
                "nb_pieces": pd.NA,
                "etage": "RDC",
                "ascenseur": pd.NA,
                "parking": pd.NA,
                "piscine": pd.NA,
                "climatisation": pd.NA,
                "chauffage_central": pd.NA,
                "meuble": pd.NA,
                "description_brute": "S+1 avec terrasse et cuisine équipée, sans ascenseur",
            },
            {
                "id": "p2",
                "source": "mubawab",
                "data_origin": "chebil_ilef",
                "type_bien": "appartement",
                "titre": "",
                "gouvernorat": "Gabes",
                "ville": "Gabès Ville",
                "prix_dt": 210000.0,
                "surface_m2": 100.0,
                "nb_chambres": 2,
                "nb_pieces": 2,
                "etage": "2ème étage",
                "ascenseur": True,
                "parking": False,
                "piscine": False,
                "climatisation": True,
                "chauffage_central": False,
                "meuble": False,
                "description_brute": "Vue sur mer",
            },
            {
                "id": "p3",
                "source": "menzili",
                "data_origin": "chebil_ilef",
                "type_bien": "appartement",
                "titre": "",
                "gouvernorat": "La Manouba",
                "ville": "Oued Ellil",
                "prix_dt": 180000.0,
                "surface_m2": 85.0,
                "nb_chambres": 2,
                "nb_pieces": 3,
                "etage": 4,
                "ascenseur": None,
                "parking": None,
                "piscine": None,
                "climatisation": None,
                "chauffage_central": None,
                "meuble": None,
                "description_brute": "",
            },
        ]
    )

    # Use min counts = 1 to verify exact official governorate spelling and INS region mapping
    proc = DataProcessor(min_gouv_count=1, min_ville_count=1)
    out = proc.process(df)

    by_id = out.set_index("id")
    assert by_id.loc["p1", "gouvernorat"] == "Tunis"
    assert by_id.loc["p1", "region"] == "Grand Tunis"
    assert by_id.loc["p1", "etage"] == "ground_floor"
    assert by_id.loc["p1", "etage_num"] == 0
    assert by_id.loc["p1", "nb_chambres"] == 1
    assert by_id.loc["p1", "nb_pieces"] == 2
    assert by_id.loc["p1", "neuf_promoteur"] == 1
    assert by_id.loc["p1", "haut_standing"] == 1
    assert by_id.loc["p1", "terrasse"] == 1

    assert by_id.loc["p2", "gouvernorat"] == "Gabès"
    assert by_id.loc["p2", "region"] == "Sud-Est"
    assert by_id.loc["p2", "etage"] == "floor_2"
    assert by_id.loc["p2", "etage_num"] == 2
    assert by_id.loc["p2", "nb_chambres"] == 2
    assert by_id.loc["p2", "nb_pieces"] == 3
    assert by_id.loc["p2", "vue_mer"] == 1

    assert by_id.loc["p3", "gouvernorat"] == "Manouba"
    assert by_id.loc["p3", "region"] == "Grand Tunis"
    assert by_id.loc["p3", "etage"] == "floor_4"
    assert by_id.loc["p3", "etage_num"] == 4

    train_ready = proc.build_train_ready(out)
    assert len(train_ready) == 3
