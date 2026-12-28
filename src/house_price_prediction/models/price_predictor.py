"""Inference wrapper for saved Tunisian house price prediction bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import joblib
import numpy as np
import pandas as pd

from house_price_prediction.data.listing import Listing
from house_price_prediction.features.feature_engineer import FeatureEngineer


def _round_to_100(value: float) -> float:
    return float(max(round(value / 100.0) * 100.0, 100.0))


class PricePredictor:
    """Loads a trained joblib bundle and serves point + interval predictions."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        bundle: dict[str, Any] = joblib.load(path)
        self._model = bundle["model"]
        self.model_name: str = str(bundle.get("model_name", "unknown"))
        self.metrics: dict[str, Any] = dict(bundle.get("metrics", {}))
        self.feature_columns: list[str] = list(bundle["feature_columns"])
        self.median_pct_error: float = float(
            bundle.get("median_pct_error", self.metrics.get("median_pct_error", 20.0))
        )
        self._feature_engineer = FeatureEngineer()

    def _to_frame(self, listing: Union[Listing, dict[str, Any]]) -> pd.DataFrame:
        data = listing.to_dict() if isinstance(listing, Listing) else dict(listing)
        raw_df = pd.DataFrame([data])
        X = self._feature_engineer.prepare_features(raw_df)
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = np.nan
        return X[self.feature_columns]

    def predict(self, listing: Union[Listing, dict[str, Any]]) -> float:
        """Predict property price in TND, rounded to the nearest 100 DT."""
        X = self._to_frame(listing)
        raw_pred = float(np.asarray(self._model.predict(X), dtype=float)[0])
        return _round_to_100(raw_pred)

    def predict_with_range(self, listing: Union[Listing, dict[str, Any]]) -> dict[str, Any]:
        """Predict price alongside a held-out median-error range."""
        estimate = self.predict(listing)
        margin_pct = max(self.median_pct_error, 0.0)
        factor = margin_pct / 100.0
        low_dt = _round_to_100(estimate * max(1.0 - factor, 0.05))
        high_dt = _round_to_100(estimate * (1.0 + factor))
        return {
            "estimated_price_dt": estimate,
            "low_dt": low_dt,
            "high_dt": high_dt,
            "margin_pct": round(margin_pct, 2),
            "model_name": self.model_name,
        }
