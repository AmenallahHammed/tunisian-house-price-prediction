"""Unit and integration tests for features, models, predictor, and pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.listing import Listing
from house_price_prediction.features.feature_engineer import FeatureEngineer
from house_price_prediction.models.model_trainer import ModelTrainer
from house_price_prediction.models.price_predictor import PricePredictor
from house_price_prediction.pipeline.pipeline import Pipeline


def _make_synthetic_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = np.array(["appartement", "villa"])
    origins = np.array(["old", "new"])
    locations = [
        ("Grand Tunis", "Tunis", "La Marsa", 3400.0),
        ("Grand Tunis", "Ariana", "Ennasr", 2800.0),
        ("Sahel", "Sousse", "Hammam Sousse", 2400.0),
        ("Cap Bon", "Nabeul", "Hammamet", 2600.0),
    ]

    rows: list[dict] = []
    for i in range(n_rows):
        type_bien = str(types[i % 2])
        origin = str(origins[(i // 2) % 2])
        region, gouv, ville, base_rate = locations[i % len(locations)]
        surface = float(rng.integers(60, 180) if type_bien == "appartement" else rng.integers(180, 420))
        chambres = int(rng.integers(1, 5) if type_bien == "appartement" else rng.integers(3, 7))
        salles_bain = int(max(1, min(chambres, rng.integers(1, 4))))
        etage = float(rng.integers(0, 6)) if type_bien == "appartement" else np.nan
        drift = 1.0 if origin == "new" else 0.85
        noise = float(rng.normal(1.0, 0.08))
        prix = max(50000.0, round(surface * base_rate * drift * noise, -2))

        rows.append(
            {
                "id": f"syn_{i}",
                "source": "tayara",
                "data_origin": origin,
                "type_bien": type_bien,
                "region": region,
                "gouvernorat": gouv,
                "ville": ville,
                "surface_m2": surface,
                "surface_terrain_m2": surface * 1.5 if type_bien == "villa" else np.nan,
                "nb_chambres": chambres,
                "nb_pieces": chambres + 1,  # S+N convention: must be excluded from features.
                "nb_salles_bain": salles_bain,
                "etage_num": etage,
                "ascenseur": int(rng.choice([-1, 0, 1])),
                "parking": int(rng.choice([0, 1])),
                "piscine": int(type_bien == "villa" and rng.random() > 0.5),
                "climatisation": "oui" if rng.random() > 0.4 else "non",
                "chauffage_central": rng.choice([True, False, None]),
                "meuble": 0,
                "neuf_promoteur": -1,
                "haut_standing": 1 if base_rate >= 2800 else 0,
                "jardin": int(type_bien == "villa"),
                "vue_mer": -1,
                "terrasse": 1,
                "cuisine_equipee": 1,
                "a_renover": 0,
                "prix_dt": prix,
                "prix_m2": prix / surface,  # Target leakage: must never enter X!
                "prix_dt_original": prix,
                "outlier_prix_m2": False,
            }
        )
    return pd.DataFrame(rows)


def test_feature_engineer_blocks_leakage_and_nb_pieces() -> None:
    df = _make_synthetic_df(20)
    fe = FeatureEngineer()
    X, y = fe.select_features(df)

    for leaked in fe.LEAKAGE_COLS:
        assert leaked not in X.columns
    assert "prix_m2" not in X.columns
    assert "nb_pieces" not in X.columns
    assert "nb_chambres" in X.columns
    assert len(y) == 20
    assert X["climatisation"].isin([0.0, 1.0]).all()
    assert X["ascenseur"].dropna().isin([-1.0, 0.0, 1.0]).all()
    assert X["chauffage_central"].isna().any() or X["chauffage_central"].isin([0.0, 1.0]).all()

    with pytest.raises(ValueError, match="leakage"):
        fe.validate_features(["surface_m2", "prix_m2"])
    with pytest.raises(ValueError, match="nb_pieces"):
        fe.validate_features(["surface_m2", "nb_pieces"])

    pre_lin = fe.build_preprocessor("linear")
    pre_tree = fe.build_preprocessor("tree")
    assert pre_lin.fit_transform(X).shape[0] == 20
    assert pre_tree.fit_transform(X).shape[0] == 20


def test_model_trainer_compare_save_and_predict(tmp_path: Path) -> None:
    df = _make_synthetic_df(80)
    trainer = ModelTrainer(test_size=0.25, random_state=42, use_log_target=True)
    results = trainer.train_and_compare(df)

    expected_models = {
        "baseline_median_prix_m2",
        "linear_regression",
        "random_forest",
        "hist_gradient_boosting",
    }
    assert expected_models.issubset(results["metrics"].keys())
    assert results["split_info"]["stratify"] == "type_bien+data_origin"
    assert set(results["origin_breakdown"].keys()) == {"old", "new"}

    for metrics in results["metrics"].values():
        for key in ("mae", "rmse", "r2", "median_pct_error", "within_20_pct"):
            assert math.isfinite(metrics[key])
        assert metrics["n_samples"] > 0

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    trainer.save(model_path)
    trainer.save_metrics(metrics_path)

    assert model_path.exists()
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "best_pipeline" not in saved_metrics
    assert saved_metrics["best_model_name"] == results["best_model_name"]

    predictor = PricePredictor(model_path)
    sample = {
        "type_bien": "appartement",
        "region": "Grand Tunis",
        "gouvernorat": "Tunis",
        "ville": "La Marsa",
        "surface_m2": 110,
        "nb_chambres": 2,
        "nb_salles_bain": 1,
        "etage_num": 2,
        "ascenseur": 1,
        "parking": 1,
    }
    est = predictor.predict(sample)
    assert est > 0
    assert est % 100 == 0

    rng_out = predictor.predict_with_range(sample)
    assert rng_out["low_dt"] <= rng_out["estimated_price_dt"] <= rng_out["high_dt"]
    assert rng_out["model_name"] == results["best_model_name"]


def test_pipeline_composition_prepare_and_train(tmp_path: Path) -> None:
    df = _make_synthetic_df(64)
    listings = []
    for row in df.to_dict(orient="records"):
        type_bien = "maison_villa" if row["type_bien"] == "villa" else "appartement"
        listings.append(
            Listing(
                id=row["id"],
                source=row["source"],
                type_transaction="vente",
                type_bien=type_bien,
                titre=f"{type_bien} S+{row['nb_chambres']} {row['ville']}",
                gouvernorat=row["gouvernorat"],
                ville=row["ville"],
                prix_dt=float(row["prix_dt"]),
                surface_m2=float(row["surface_m2"]),
                nb_chambres=int(row["nb_chambres"]),
                nb_pieces=int(row["nb_pieces"]),
                nb_salles_bain=int(row["nb_salles_bain"]),
                etage=None if pd.isna(row["etage_num"]) else str(int(row["etage_num"])),
                ascenseur=None if row["ascenseur"] == -1 else int(row["ascenseur"]),
                parking=int(row["parking"]),
                piscine=int(row["piscine"]),
                climatisation=1 if row["climatisation"] == "oui" else 0,
                chauffage_central=None if row["chauffage_central"] is None else int(bool(row["chauffage_central"])),
                meuble=int(row["meuble"]),
                data_origin=row["data_origin"],
            )
        )
    synthetic_ds = Dataset(listings)

    config = {
        "data": {
            "new_data_path": str(tmp_path / "raw" / "new" / "scraped.csv"),
            "old_sources": {
                "national_dir": str(tmp_path / "raw" / "old" / "national"),
                "grand_tunis_dir": str(tmp_path / "raw" / "old" / "grand_tunis"),
            },
            "outputs": {
                "merged_23col": str(tmp_path / "processed" / "merged_23col.csv"),
                "clean_enriched": str(tmp_path / "processed" / "clean.csv"),
                "train_ready": str(tmp_path / "processed" / "train_ready.csv"),
                "cleaning_report": str(tmp_path / "processed" / "cleaning_report.md"),
            },
        },
        "cleaning": {"min_gouv_count": 2, "min_ville_count": 2},
        "model": {
            "test_size": 0.25,
            "random_state": 42,
            "use_log_target": True,
            "model_path": str(tmp_path / "models" / "model.joblib"),
            "metrics_path": str(tmp_path / "reports" / "metrics.json"),
        },
    }

    pipe = Pipeline(config)
    assert hasattr(pipe, "_storage")
    assert hasattr(pipe, "_adapter")
    assert hasattr(pipe, "_cleaner")
    assert hasattr(pipe, "_processor")
    assert hasattr(pipe, "_trainer")

    with patch.object(pipe._adapter, "load_all", return_value=synthetic_ds):
        enriched_df, train_ready_df = pipe.run_prepare_data()

    assert len(enriched_df) > 0
    assert len(train_ready_df) > 0
    assert Path(config["data"]["outputs"]["merged_23col"]).exists()
    assert Path(config["data"]["outputs"]["cleaning_report"]).exists()
    merged = pd.read_csv(config["data"]["outputs"]["merged_23col"])
    assert len(merged.columns) <= 23

    results = pipe.run_train()
    assert Path(config["model"]["model_path"]).exists()
    assert Path(config["model"]["metrics_path"]).exists()
    assert results["best_model_name"] in {
        "linear_regression",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost_gpu",
        "xgboost_cpu",
    }
    assert results["split_info"]["stratify"] == "group_shuffle(groupe_bien)"
