"""Modelos Baseline (Mediana €/m² por zona) y Ridge Regression con cero data leakage."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.dataset_l3 import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COL,
)
from src.ml.metrics import compute_valuation_metrics


class ZoneMedianBaseline(BaseEstimator, RegressorMixin):
    """Modelo 1 (Baseline): mediana de €/m² por (municipio, tipología) × superficie_m2.

    Aprende las medianas EXCLUSIVAMENTE sobre el conjunto de entrenamiento (cero leakage)
    con respaldo jerárquico: (municipio, tipo) -> municipio -> segmento -> mediana global.
    """

    def __init__(self) -> None:
        self.muni_type_medians_: dict[tuple[str, str], float] = {}
        self.muni_medians_: dict[str, float] = {}
        self.segment_medians_: dict[str, float] = {}
        self.global_median_: float = 2000.0

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "ZoneMedianBaseline":
        train = X[["municipality_ine", "zone_segment", "property_type", "surface_m2"]].copy()
        train["eur_m2"] = np.asarray(y, dtype=float) / train["surface_m2"].to_numpy(dtype=float)

        self.global_median_ = float(train["eur_m2"].median())
        self.segment_medians_ = {
            str(k): float(v) for k, v in train.groupby("zone_segment")["eur_m2"].median().items()
        }
        self.muni_medians_ = {
            str(k): float(v)
            for k, v in train.groupby("municipality_ine")["eur_m2"].median().items()
        }
        self.muni_type_medians_ = {
            (str(k[0]), str(k[1])): float(v)
            for k, v in train.groupby(["municipality_ine", "property_type"])["eur_m2"]
            .median()
            .items()
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds: list[float] = []
        for row in X[
            ["municipality_ine", "zone_segment", "property_type", "surface_m2"]
        ].itertuples(index=False):
            muni, seg, ptype, surf = str(row[0]), str(row[1]), str(row[2]), float(row[3])
            eur_m2 = self.muni_type_medians_.get(
                (muni, ptype),
                self.muni_medians_.get(
                    muni,
                    self.segment_medians_.get(seg, self.global_median_),
                ),
            )
            preds.append(eur_m2 * surf)
        return np.asarray(preds, dtype=float)


def build_ridge_valuation_pipeline(alpha: float = 10.0) -> TransformedTargetRegressor:
    """Modelo 2: Ridge regularizado con objetivo logarítmico (`log1p`/`expm1`) y preprocesado seguro."""
    numeric_cols = list(NUMERIC_FEATURES) + list(BOOLEAN_FEATURES)
    categorical_cols = list(CATEGORICAL_FEATURES)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    inner_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=alpha)),
        ]
    )

    return TransformedTargetRegressor(
        regressor=inner_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


@dataclass(frozen=True)
class SpatialCVSummary:
    """Resumen de validación cruzada espacial (`GroupKFold` por código postal)."""

    n_splits: int
    mdape_mean_pct: float
    mdape_std_pct: float
    mape_mean_pct: float
    r2_mean: float


def run_spatial_cv(
    model_factory: Callable[[], BaseEstimator],
    train_df: pd.DataFrame,
    n_splits: int = 4,
) -> SpatialCVSummary:
    """Ejecuta Spatial CV agrupando por `postal_code` para evaluar generalización geográfica."""
    groups = train_df["postal_code"].astype(str)
    unique_groups = int(groups.nunique())
    effective_splits = min(n_splits, unique_groups)
    if effective_splits < 2:
        raise ValueError("Se necesitan al menos 2 códigos postales distintos para Spatial CV.")

    gkf = GroupKFold(n_splits=effective_splits)
    X_all = train_df[list(FEATURE_COLUMNS)]
    y_all = train_df[TARGET_COL].to_numpy(dtype=float)

    mdapes: list[float] = []
    mapes: list[float] = []
    r2s: list[float] = []

    for tr_idx, val_idx in gkf.split(X_all, y_all, groups=groups):
        model = model_factory()
        X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_val, y_val = X_all.iloc[val_idx], y_all[val_idx]
        surf_val = X_val["surface_m2"].to_numpy(dtype=float)

        model.fit(X_tr, y_tr)
        preds = np.asarray(model.predict(X_val), dtype=float)
        fold_metrics = compute_valuation_metrics(y_val, preds, surf_val)
        mdapes.append(fold_metrics.mdape_pct)
        mapes.append(fold_metrics.mape_pct)
        r2s.append(fold_metrics.r2)

    return SpatialCVSummary(
        n_splits=effective_splits,
        mdape_mean_pct=round(float(np.mean(mdapes)), 3),
        mdape_std_pct=round(float(np.std(mdapes)), 3),
        mape_mean_pct=round(float(np.mean(mapes)), 3),
        r2_mean=round(float(np.mean(r2s)), 4),
    )
