"""Feature selection, leakage prevention, and preprocessing for price prediction."""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_TRUE_TOKENS = {"1", "1.0", "true", "oui", "yes", "y", "t"}
_FALSE_TOKENS = {"0", "0.0", "false", "non", "no", "n", "f"}
_UNKNOWN_FLAG_TOKENS = {"-1", "-1.0"}
_MISSING_TEXT_TOKENS = {"", "nan", "none", "null", "inconnu", "n/a", "na"}


class FeatureEngineer:
    """Prepares leakage-free features and sklearn preprocessors.

    S+N convention note:
        In Tunisian real estate, ``S+1`` means ``nb_chambres = 1`` and
        ``nb_pieces = 2`` (1 bedroom + 1 salon). Because ``nb_pieces`` is
        linearly redundant with ``nb_chambres`` (``nb_pieces = nb_chambres + 1``),
        only ``nb_chambres`` is used as a model feature and ``nb_pieces`` is
        excluded to avoid exact collinearity.
    """

    TARGET_COL: str = "prix_dt"
    LEAKAGE_COLS: set[str] = {
        "prix_m2",
        "prix_dt",
        "prix_dt_original",
        "outlier_prix_m2",
    }
    EXCLUDED_REDUNDANT_COLS: set[str] = {"nb_pieces"}

    CATEGORICAL_FEATURES: list[str] = ["type_bien", "region", "gouvernorat", "ville"]
    NUMERIC_FEATURES: list[str] = [
        "surface_m2",
        "surface_terrain_m2",
        "nb_chambres",
        "nb_salles_bain",
        "etage_num",
    ]
    FLAG_FEATURES: list[str] = [
        "ascenseur",
        "parking",
        "piscine",
        "climatisation",
        "chauffage_central",
        "meuble",
        "neuf_promoteur",
        "haut_standing",
        "jardin",
        "vue_mer",
        "terrasse",
        "cuisine_equipee",
        "a_renover",
    ]

    @property
    def feature_columns(self) -> list[str]:
        """Ordered list of all safe input feature columns."""
        return self.NUMERIC_FEATURES + self.FLAG_FEATURES + self.CATEGORICAL_FEATURES

    def validate_features(self, columns: Iterable[str]) -> None:
        """Raise ValueError if any target-leakage or redundant column is present."""
        col_set = set(columns)
        leaked = sorted(col_set & self.LEAKAGE_COLS)
        if leaked:
            raise ValueError(f"Target leakage columns detected in features: {leaked}")
        redundant = sorted(col_set & self.EXCLUDED_REDUNDANT_COLS)
        if redundant:
            raise ValueError(
                f"Collinear redundant columns detected in features (use nb_chambres instead): {redundant}"
            )

    @staticmethod
    def _coerce_flag_value(value: object) -> float:
        if value is None:
            return np.nan
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float, np.number)):
            if pd.isna(value):
                return np.nan
            if value == -1:
                return -1.0
            if value in (0, 1):
                return float(value)
            return np.nan
        token = str(value).strip().lower()
        if token in _TRUE_TOKENS:
            return 1.0
        if token in _FALSE_TOKENS:
            return 0.0
        if token in _UNKNOWN_FLAG_TOKENS:
            return -1.0
        return np.nan

    @staticmethod
    def _clean_categorical_value(value: object) -> object:
        if value is None or pd.isna(value):
            return np.nan
        text = str(value).strip()
        if text.lower() in _MISSING_TEXT_TOKENS:
            return np.nan
        return text

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build a clean, aligned feature matrix ``X`` from raw/processed rows."""
        out = pd.DataFrame(index=df.index)

        for col in self.NUMERIC_FEATURES:
            if col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            else:
                out[col] = np.nan

        for col in self.FLAG_FEATURES:
            if col in df.columns:
                out[col] = df[col].map(self._coerce_flag_value).astype(float)
            else:
                out[col] = np.nan

        for col in self.CATEGORICAL_FEATURES:
            if col in df.columns:
                out[col] = df[col].map(self._clean_categorical_value).astype(object)
            else:
                out[col] = pd.Series(np.nan, index=df.index, dtype=object)

        self.validate_features(out.columns)
        return out

    def select_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Return ``(X, y)`` with strict leakage checks and dtype coercion."""
        if self.TARGET_COL not in df.columns:
            raise ValueError(f"Target column '{self.TARGET_COL}' not found in DataFrame.")
        X = self.prepare_features(df)
        y = pd.to_numeric(df[self.TARGET_COL], errors="coerce").astype(float)
        return X, y

    def build_preprocessor(self, model_kind: str = "linear") -> ColumnTransformer:
        """Build a ColumnTransformer tailored to linear or tree-based models."""
        num_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if model_kind == "linear":
            num_steps.append(("scaler", StandardScaler()))

        flag_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant", fill_value=-1.0, keep_empty_features=True
                    ),
                )
            ]
        )

        cat_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", Pipeline(steps=num_steps), self.NUMERIC_FEATURES),
                ("flag", flag_pipeline, self.FLAG_FEATURES),
                ("cat", cat_pipeline, self.CATEGORICAL_FEATURES),
            ],
            remainder="drop",
        )
