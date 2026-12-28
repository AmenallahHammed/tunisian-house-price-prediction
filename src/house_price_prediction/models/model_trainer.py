"""Model training, baseline comparison, drift evaluation, and artifact export."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

from house_price_prediction.features.feature_engineer import FeatureEngineer
from house_price_prediction.utils.logger import get_logger

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover - optional GPU dependency
    xgb = None

logger = get_logger(__name__)

_MIN_PRICE_DT = 1.0
_MAX_LOG_PRICE = 17.0  # expm1(17) ~= 24.15M DT; prevents overflow on linear extrapolation.


def _safe_expm1(y: np.ndarray) -> np.ndarray:
    """Inverse log1p transform clipped to a realistic positive price range."""
    arr = np.asarray(y, dtype=float)
    return np.maximum(np.expm1(np.clip(arr, 0.0, _MAX_LOG_PRICE)), _MIN_PRICE_DT)


class _MedianPrixM2Baseline:
    """Non-ML baseline predicting ``median_prix_m2 * surface_m2``."""

    def __init__(self) -> None:
        self._by_type_ville: dict[tuple[str, str], float] = {}
        self._by_type_gouv: dict[tuple[str, str], float] = {}
        self._by_type: dict[str, float] = {}
        self._global_prix_m2: float = 0.0
        self._global_price: float = 0.0

    @staticmethod
    def _norm(series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).str.strip().str.lower()

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "_MedianPrixM2Baseline":
        surface = pd.to_numeric(df["surface_m2"], errors="coerce")
        valid = surface.notna() & (surface > 0) & y.notna() & (y > 0)
        if not valid.any():
            raise ValueError("Cannot fit median prix_m2 baseline without positive prices and surfaces.")

        work = pd.DataFrame(
            {
                "type_bien": self._norm(df.loc[valid, "type_bien"])
                if "type_bien" in df.columns
                else "",
                "gouvernorat": self._norm(df.loc[valid, "gouvernorat"])
                if "gouvernorat" in df.columns
                else "",
                "ville": self._norm(df.loc[valid, "ville"]) if "ville" in df.columns else "",
                "prix_m2": y.loc[valid].astype(float) / surface.loc[valid].astype(float),
                "prix_dt": y.loc[valid].astype(float),
            }
        )

        self._global_prix_m2 = float(work["prix_m2"].median())
        self._global_price = float(work["prix_dt"].median())
        self._by_type = work.groupby("type_bien")["prix_m2"].median().to_dict()
        self._by_type_gouv = (
            work.groupby(["type_bien", "gouvernorat"])["prix_m2"].median().to_dict()
        )
        self._by_type_ville = work.groupby(["type_bien", "ville"])["prix_m2"].median().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        types = self._norm(df["type_bien"]) if "type_bien" in df.columns else pd.Series("", index=df.index)
        gouvs = self._norm(df["gouvernorat"]) if "gouvernorat" in df.columns else pd.Series("", index=df.index)
        villes = self._norm(df["ville"]) if "ville" in df.columns else pd.Series("", index=df.index)
        surfaces = pd.to_numeric(df["surface_m2"], errors="coerce")

        preds: list[float] = []
        for t, g, v, s in zip(types, gouvs, villes, surfaces):
            if pd.isna(s) or s <= 0:
                preds.append(self._global_price)
                continue
            rate = self._by_type_ville.get((t, v))
            if rate is None:
                rate = self._by_type_gouv.get((t, g))
            if rate is None:
                rate = self._by_type.get(t, self._global_prix_m2)
            preds.append(max(float(rate * s), _MIN_PRICE_DT))
        return np.asarray(preds, dtype=float)


class ModelTrainer:
    """Trains and compares regression models using composition with FeatureEngineer."""

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        use_log_target: bool = True,
    ) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.use_log_target = use_log_target
        self._feature_engineer = FeatureEngineer()

        self.best_model_: Optional[Any] = None
        self.best_model_name_: Optional[str] = None
        self.best_metrics_: Optional[dict[str, Any]] = None
        self.feature_columns_: list[str] = list(self._feature_engineer.feature_columns)
        self.results_: Optional[dict[str, Any]] = None

    @staticmethod
    def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, Any]:
        """Compute honest regression metrics in TND and relative percentage terms."""
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        valid = np.isfinite(yt) & np.isfinite(yp) & (yt > 0)
        yt = yt[valid]
        yp = np.maximum(yp[valid], _MIN_PRICE_DT)
        n = int(len(yt))
        if n == 0:
            return {
                "mae": float("nan"),
                "rmse": float("nan"),
                "r2": float("nan"),
                "median_pct_error": float("nan"),
                "within_20_pct": float("nan"),
                "n_samples": 0,
            }

        rel_err = np.abs(yt - yp) / yt
        return {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)) if n >= 2 else float("nan"),
            "median_pct_error": float(np.median(rel_err) * 100.0),
            "within_20_pct": float(np.mean(rel_err <= 0.20) * 100.0),
            "n_samples": n,
        }

    def _build_estimator(self, regressor: Any, model_kind: str) -> Any:
        pipe = Pipeline(
            steps=[
                ("preprocessor", self._feature_engineer.build_preprocessor(model_kind=model_kind)),
                ("regressor", regressor),
            ]
        )
        if not self.use_log_target:
            return pipe
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=_safe_expm1,
            check_inverse=False,
        )

    def _detect_xgb_device(self) -> str:
        """Return 'cuda' when XGBoost can train on NVIDIA GPU, else 'cpu'."""
        if xgb is None:
            return "cpu"
        try:
            probe_x = np.zeros((4, 2), dtype=np.float32)
            probe_y = np.zeros(4, dtype=np.float32)
            model = xgb.XGBRegressor(tree_method="hist", device="cuda", n_estimators=1)
            model.fit(probe_x, probe_y)
            return "cuda"
        except Exception as exc:
            logger.warning("XGBoost CUDA unavailable (%s); falling back to cpu.", exc)
            return "cpu"

    def _build_models(self) -> dict[str, tuple[Any, str]]:
        models: dict[str, tuple[Any, str]] = {
            "linear_regression": (
                self._build_estimator(LinearRegression(), model_kind="linear"),
                "cpu",
            ),
            "random_forest": (
                self._build_estimator(
                    RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=3,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                    model_kind="tree",
                ),
                "cpu",
            ),
            "hist_gradient_boosting": (
                self._build_estimator(
                    HistGradientBoostingRegressor(
                        max_depth=8,
                        learning_rate=0.06,
                        max_iter=250,
                        random_state=self.random_state,
                    ),
                    model_kind="tree",
                ),
                "cpu",
            ),
        }
        if xgb is not None:
            device = self._detect_xgb_device()
            models["xgboost_gpu" if device == "cuda" else "xgboost_cpu"] = (
                self._build_estimator(
                    xgb.XGBRegressor(
                        n_estimators=600,
                        max_depth=7,
                        learning_rate=0.04,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=5,
                        reg_lambda=2.0,
                        tree_method="hist",
                        device=device,
                        random_state=self.random_state,
                        verbosity=0,
                    ),
                    model_kind="tree",
                ),
                device,
            )
        return models

    def _stratified_split(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
        idx = np.arange(len(df))
        if "groupe_bien" in df.columns:
            groups = df["groupe_bien"].fillna(df["id"] if "id" in df.columns else df.index.astype(str)).astype(str)
            if groups.nunique() >= 5:
                gss = GroupShuffleSplit(
                    n_splits=1, test_size=self.test_size, random_state=self.random_state
                )
                tr, te = next(gss.split(idx, groups=groups))
                return tr, te, "group_shuffle(groupe_bien)"

        n_test = (
            int(np.ceil(len(df) * self.test_size))
            if isinstance(self.test_size, float)
            else int(self.test_size)
        )

        candidates: list[tuple[str, pd.Series]] = []
        if "type_bien" in df.columns and "data_origin" in df.columns:
            key = (
                df["type_bien"].fillna("unknown").astype(str)
                + "__"
                + df["data_origin"].fillna("unknown").astype(str)
            )
            candidates.append(("type_bien+data_origin", key))
        if "type_bien" in df.columns:
            candidates.append(("type_bien", df["type_bien"].fillna("unknown").astype(str)))

        for name, key in candidates:
            counts = key.value_counts()
            n_train = len(df) - n_test
            if counts.min() >= 2 and n_test >= len(counts) and n_train >= len(counts):
                tr, te = train_test_split(
                    idx,
                    test_size=self.test_size,
                    random_state=self.random_state,
                    stratify=key,
                )
                return tr, te, name

        tr, te = train_test_split(idx, test_size=self.test_size, random_state=self.random_state)
        return tr, te, "unstratified"

    def train_and_compare(self, df: pd.DataFrame) -> dict[str, Any]:
        """Train baseline and sklearn regressors, returning full & per-origin metrics."""
        X_all, y_all = self._feature_engineer.select_features(df)
        valid_mask = y_all.notna() & (y_all > 0)
        df_valid = df.loc[valid_mask].reset_index(drop=True)
        X = X_all.loc[valid_mask].reset_index(drop=True)
        y = y_all.loc[valid_mask].reset_index(drop=True)

        if len(df_valid) < 10:
            raise ValueError(f"Need at least 10 valid rows with prix_dt > 0, got {len(df_valid)}.")

        train_idx, test_idx, stratify_strategy = self._stratified_split(df_valid)
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        logger.info(
            "Split dataset: %d train / %d test (stratify=%s)",
            len(train_idx),
            len(test_idx),
            stratify_strategy,
        )

        metrics_table: dict[str, dict[str, Any]] = {}
        predictions: dict[str, np.ndarray] = {}

        # Non-ML baseline (fit on train split only).
        baseline = _MedianPrixM2Baseline().fit(X_train, y_train)
        base_pred = baseline.predict(X_test)
        metrics_table["baseline_median_prix_m2"] = self.compute_metrics(y_test, base_pred)
        predictions["baseline_median_prix_m2"] = base_pred

        fitted_models: dict[str, Any] = {}
        for name, (estimator, device) in self._build_models().items():
            t_start = time.perf_counter()
            estimator.fit(X_train, y_train)
            fit_time = time.perf_counter() - t_start
            pred = np.maximum(np.asarray(estimator.predict(X_test), dtype=float), _MIN_PRICE_DT)
            fitted_models[name] = estimator
            predictions[name] = pred
            m = self.compute_metrics(y_test, pred)
            m["device"] = device
            m["fit_time_sec"] = round(fit_time, 3)
            metrics_table[name] = m
            logger.info(
                "Model %-24s [%s] | MAE=%.0f DT | RMSE=%.0f DT | R2=%.3f | MedErr=%.1f%% | ±20%%=%.1f%% | fit=%.2fs",
                name,
                device,
                m["mae"],
                m["rmse"],
                m["r2"],
                m["median_pct_error"],
                m["within_20_pct"],
                fit_time,
            )

        best_model_name = min(
            fitted_models.keys(),
            key=lambda m: metrics_table[m]["median_pct_error"],
        )
        best_pipeline = fitted_models[best_model_name]
        best_pred = predictions[best_model_name]

        # Honest price-drift breakdown by data_origin.
        origin_breakdown: dict[str, dict[str, Any]] = {}
        if "data_origin" in df_valid.columns:
            test_origins = df_valid.iloc[test_idx]["data_origin"].fillna("unknown").astype(str)
            for origin in sorted(test_origins.unique()):
                mask = (test_origins == origin).to_numpy()
                origin_breakdown[origin] = self.compute_metrics(y_test.to_numpy()[mask], best_pred[mask])

        beats_baseline = bool(
            metrics_table[best_model_name]["median_pct_error"]
            < metrics_table["baseline_median_prix_m2"]["median_pct_error"]
        )

        self.best_model_ = best_pipeline
        self.best_model_name_ = best_model_name
        self.best_metrics_ = metrics_table[best_model_name]
        self.feature_columns_ = list(X.columns)

        self.results_ = {
            "best_model_name": best_model_name,
            "best_pipeline": best_pipeline,
            "feature_columns": list(X.columns),
            "metrics": metrics_table,
            "origin_breakdown": origin_breakdown,
            "beats_baseline": beats_baseline,
            "use_log_target": self.use_log_target,
            "split_info": {
                "n_total": int(len(df_valid)),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "test_size": self.test_size,
                "random_state": self.random_state,
                "stratify": stratify_strategy,
            },
        }
        return self.results_

    def save(self, path: str | Path) -> None:
        """Persist the winning model bundle with joblib."""
        if self.best_model_ is None or self.best_model_name_ is None or self.best_metrics_ is None:
            raise RuntimeError("No trained model available. Call train_and_compare() first.")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": self.best_model_,
            "model_name": self.best_model_name_,
            "metrics": self.best_metrics_,
            "feature_columns": self.feature_columns_,
            "median_pct_error": float(self.best_metrics_["median_pct_error"]),
            "use_log_target": self.use_log_target,
        }
        joblib.dump(bundle, target)
        logger.info("Saved model bundle (%s) to %s", self.best_model_name_, target)

    def save_metrics(self, path: str | Path) -> None:
        """Save the JSON metrics report (without non-serializable estimator objects)."""
        if self.results_ is None:
            raise RuntimeError("No training results available. Call train_and_compare() first.")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in self.results_.items() if k != "best_pipeline"}
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved metrics report to %s", target)
