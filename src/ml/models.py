"""Escalera completa de modelos (RF, CatBoost, LightGBM) e intervalos al 80 % (CQR)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.ml.dataset_l3 import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)


def _build_tree_preprocessor() -> ColumnTransformer:
    """Preprocesador seguro para modelos basados en árboles (ajustado solo en train)."""
    numeric_cols = list(NUMERIC_FEATURES) + list(BOOLEAN_FEATURES)
    categorical_cols = list(CATEGORICAL_FEATURES)
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def build_random_forest_pipeline(
    n_estimators: int = 120,
    random_state: int = 42,
) -> TransformedTargetRegressor:
    """Modelo 3: Random Forest con objetivo logarítmico y preprocesado sin leakage."""
    inner = Pipeline(
        steps=[
            ("preprocessor", _build_tree_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)


def build_lightgbm_pipeline(
    n_estimators: int = 160,
    learning_rate: float = 0.05,
    random_state: int = 42,
) -> TransformedTargetRegressor:
    """Modelo 5 (Challenger): LightGBM con objetivo logarítmico y preprocesado seguro."""
    inner = Pipeline(
        steps=[
            ("preprocessor", _build_tree_preprocessor()),
            (
                "regressor",
                LGBMRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    num_leaves=23,
                    min_child_samples=10,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        ]
    )
    return TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)


def _prepare_catboost_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Prepara DataFrame con tipos limpios para manejo nativo de categóricas en CatBoost."""
    df = X[list(FEATURE_COLUMNS)].copy()
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("unknown").astype(str)
    for col in BOOLEAN_FEATURES:
        df[col] = df[col].fillna(False).astype(int)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


class CatBoostValuationRegressor(BaseEstimator, RegressorMixin):
    """Modelo 4 (Candidato principal): CatBoost con categóricas nativas y log-target."""

    def __init__(
        self,
        iterations: int = 350,
        learning_rate: float = 0.05,
        depth: int = 6,
        random_seed: int = 42,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_seed = random_seed
        self.model_: CatBoostRegressor | None = None
        self.cat_feature_names_: list[str] = list(CATEGORICAL_FEATURES)

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "CatBoostValuationRegressor":
        X_clean = _prepare_catboost_frame(X)
        y_log = np.log1p(np.asarray(y, dtype=float))
        pool = Pool(X_clean, label=y_log, cat_features=self.cat_feature_names_)

        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            loss_function="RMSE",
            random_seed=self.random_seed,
            verbose=False,
            allow_writing_files=False,
        )
        self.model_.fit(pool)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("El modelo CatBoost no ha sido entrenado todavía.")
        X_clean = _prepare_catboost_frame(X)
        pool = Pool(X_clean, cat_features=self.cat_feature_names_)
        pred_log = np.asarray(self.model_.predict(pool), dtype=float)
        return np.expm1(pred_log)

    def compute_shap_values_eur(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Calcula contribuciones locales exactas TreeSHAP traducidas a euros por variable.

        Usa la descomposición exacta de CatBoost en espacio logarítmico y proyecta
        proporcionalmente el desvío respecto al precio base en euros para explicación clara.
        """
        if self.model_ is None:
            raise RuntimeError("El modelo CatBoost no ha sido entrenado todavía.")
        X_clean = _prepare_catboost_frame(X)
        pool = Pool(X_clean, cat_features=self.cat_feature_names_)

        raw_shap = np.asarray(self.model_.get_feature_importance(pool, type="ShapValues"))
        # Última columna es el expected value (base_log)
        shap_log = raw_shap[:, :-1]
        base_log = raw_shap[:, -1]

        pred_log = base_log + shap_log.sum(axis=1)
        base_eur = np.expm1(base_log)
        pred_eur = np.expm1(pred_log)
        delta_eur = pred_eur - base_eur

        total_log_delta = shap_log.sum(axis=1, keepdims=True)
        safe_denom = np.where(np.abs(total_log_delta) < 1e-9, 1.0, total_log_delta)
        shap_eur = shap_log * (delta_eur[:, None] / safe_denom)
        return shap_eur, base_eur


@dataclass
class ConformalIntervalBounds:
    """Intervalos de predicción (objetivo 80 %) calibrados mediante Conformalized Quantile Reg."""

    low_eur: np.ndarray
    high_eur: np.ndarray


class CatBoostQuantileIntervalModel:
    """Estima bandas de incertidumbre al 80 % (α=0.10 / α=0.90) calibradas por CQR."""

    def __init__(
        self,
        alpha: float = 0.20,
        iterations: int = 250,
        depth: int = 5,
        random_seed: int = 42,
    ) -> None:
        self.alpha = alpha
        self.iterations = iterations
        self.depth = depth
        self.random_seed = random_seed
        self.low_model_: CatBoostRegressor | None = None
        self.high_model_: CatBoostRegressor | None = None
        self.conformal_q_log_: float = 0.0
        self.cat_feature_names_: list[str] = list(CATEGORICAL_FEATURES)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_calib: pd.DataFrame,
        y_calib: np.ndarray,
    ) -> "CatBoostQuantileIntervalModel":
        """Ajusta cuantiles 10 % y 90 % en train y calibra cobertura exacta en `calib`."""
        X_tr = _prepare_catboost_frame(X_train)
        y_tr_log = np.log1p(np.asarray(y_train, dtype=float))
        tr_pool = Pool(X_tr, label=y_tr_log, cat_features=self.cat_feature_names_)

        q_low = self.alpha / 2.0
        q_high = 1.0 - self.alpha / 2.0

        self.low_model_ = CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=0.05,
            depth=self.depth,
            loss_function=f"Quantile:alpha={q_low:.2f}",
            random_seed=self.random_seed,
            verbose=False,
            allow_writing_files=False,
        )
        self.high_model_ = CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=0.05,
            depth=self.depth,
            loss_function=f"Quantile:alpha={q_high:.2f}",
            random_seed=self.random_seed + 1,
            verbose=False,
            allow_writing_files=False,
        )
        self.low_model_.fit(tr_pool)
        self.high_model_.fit(tr_pool)

        # Calibración conformal (CQR) sobre el bloque de calibración cronológico (cero leakage)
        X_cal = _prepare_catboost_frame(X_calib)
        cal_pool = Pool(X_cal, cat_features=self.cat_feature_names_)
        cal_low_log = np.asarray(self.low_model_.predict(cal_pool), dtype=float)
        cal_high_log = np.asarray(self.high_model_.predict(cal_pool), dtype=float)
        y_cal_log = np.log1p(np.asarray(y_calib, dtype=float))

        scores = np.maximum(cal_low_log - y_cal_log, y_cal_log - cal_high_log)
        n_cal = len(scores)
        q_level = min(1.0, np.ceil((1.0 - self.alpha) * (n_cal + 1)) / n_cal)
        self.conformal_q_log_ = float(np.quantile(scores, q_level))
        return self

    def predict_intervals(
        self,
        X: pd.DataFrame,
        point_predictions_eur: np.ndarray | None = None,
    ) -> ConformalIntervalBounds:
        """Devuelve límites inferior y superior en euros garantizando `low <= pred <= high`."""
        if self.low_model_ is None or self.high_model_ is None:
            raise RuntimeError("El modelo de intervalos no ha sido entrenado todavía.")

        X_clean = _prepare_catboost_frame(X)
        pool = Pool(X_clean, cat_features=self.cat_feature_names_)

        low_log = np.asarray(self.low_model_.predict(pool), dtype=float) - self.conformal_q_log_
        high_log = np.asarray(self.high_model_.predict(pool), dtype=float) + self.conformal_q_log_

        low_eur = np.maximum(1_000.0, np.expm1(np.minimum(low_log, high_log)))
        high_eur = np.maximum(low_eur, np.expm1(np.maximum(low_log, high_log)))

        if point_predictions_eur is not None:
            pts = np.asarray(point_predictions_eur, dtype=float)
            low_eur = np.minimum(low_eur, pts)
            high_eur = np.maximum(high_eur, pts)

        return ConformalIntervalBounds(low_eur=low_eur, high_eur=high_eur)


def compute_interval_coverage(
    y_true: np.ndarray,
    low_eur: np.ndarray,
    high_eur: np.ndarray,
) -> float:
    """Calcula el porcentaje real de observaciones cubiertas dentro del intervalo [low, high]."""
    yt = np.asarray(y_true, dtype=float)
    covered = (yt >= low_eur) & (yt <= high_eur)
    return round(float(np.mean(covered) * 100.0), 2)
