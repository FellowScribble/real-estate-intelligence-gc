"""Motor explicable de valoración inmobiliaria (Modelo A) con SHAP e incertidumbre."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from src.ml.dataset_l3 import FEATURE_COLUMNS
from src.ml.models import CatBoostQuantileIntervalModel, CatBoostValuationRegressor


@dataclass(frozen=True)
class ShapFactor:
    """Contribución explicativa local de una variable traducida a euros."""

    feature: str
    value: Any
    impact_eur: float
    direction: str  # "up" | "down"


@dataclass(frozen=True)
class ValuationPrediction:
    """Contrato obligatorio de salida de valoración trazable (ml-valuation-lifecycle)."""

    predicted_price_eur: float
    predicted_price_per_m2: float
    prediction_interval_low: float
    prediction_interval_high: float
    uncertainty_score: float
    uncertainty_band: str  # "low" | "medium" | "high"
    asking_price_eur: float | None
    asking_vs_predicted_pct: float | None
    top_shap_factors: list[ShapFactor]
    model_name: str
    model_version: str
    dataset_version: str
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serializa la predicción a diccionario listo para FastAPI o JSON."""
        return asdict(self)


def _classify_uncertainty_band(uncertainty_score: float) -> str:
    """Traduce la semiamplitud relativa del intervalo a un nivel de incertidumbre legible."""
    if uncertainty_score <= 0.12:
        return "low"
    if uncertainty_score <= 0.22:
        return "medium"
    return "high"


class PropertyValuationEngine:
    """Empaqueta el Champion, intervalos al 80 %, explicabilidad SHAP y metadatos de versión."""

    def __init__(
        self,
        champion_model: BaseEstimator,
        interval_model: CatBoostQuantileIntervalModel,
        shap_explainer_model: CatBoostValuationRegressor,
        model_name: str,
        model_version: str,
        dataset_version: str,
    ) -> None:
        self.champion_model = champion_model
        self.interval_model = interval_model
        self.shap_explainer_model = shap_explainer_model
        self.model_name = model_name
        self.model_version = model_version
        self.dataset_version = dataset_version

    def _to_feature_frame(self, property_features: dict[str, Any]) -> pd.DataFrame:
        missing = [col for col in FEATURE_COLUMNS if col not in property_features]
        if missing:
            raise ValueError(f"Faltan variables obligatorias para valorar el inmueble: {missing}")
        row = {col: property_features[col] for col in FEATURE_COLUMNS}
        return pd.DataFrame([row])

    def valuate(
        self,
        property_features: dict[str, Any],
        asking_price_eur: float | None = None,
        top_k_shap: int = 5,
    ) -> ValuationPrediction:
        """Valora una vivienda individual devolviendo rango, incertidumbre y factores SHAP."""
        X_one = self._to_feature_frame(property_features)
        surface_m2 = float(property_features["surface_m2"])
        if surface_m2 <= 0:
            raise ValueError("`surface_m2` debe ser mayor que cero.")

        pred_arr = np.asarray(self.champion_model.predict(X_one), dtype=float)
        pred_eur = float(pred_arr[0])
        pred_m2 = pred_eur / surface_m2

        bounds = self.interval_model.predict_intervals(X_one, point_predictions_eur=pred_arr)
        low_eur = float(bounds.low_eur[0])
        high_eur = float(bounds.high_eur[0])

        # Indicador de incertidumbre: semiamplitud relativa del intervalo al 80 %
        half_width = max(0.0, (high_eur - low_eur) / 2.0)
        uncertainty_score = round(half_width / max(pred_eur, 1.0), 4)
        uncertainty_band = _classify_uncertainty_band(uncertainty_score)

        asking_diff_pct: float | None = None
        if asking_price_eur is not None:
            asking_diff_pct = round(((asking_price_eur - pred_eur) / pred_eur) * 100.0, 2)

        # Contribuciones SHAP locales exactas traducidas a euros
        shap_eur_mat, _ = self.shap_explainer_model.compute_shap_values_eur(X_one)
        shap_row = shap_eur_mat[0]
        ranked_indices = np.argsort(np.abs(shap_row))[::-1][:top_k_shap]

        factors: list[ShapFactor] = []
        for idx in ranked_indices:
            feat_name = FEATURE_COLUMNS[int(idx)]
            impact = round(float(shap_row[int(idx)]), 2)
            factors.append(
                ShapFactor(
                    feature=feat_name,
                    value=property_features[feat_name],
                    impact_eur=impact,
                    direction="up" if impact >= 0 else "down",
                )
            )

        return ValuationPrediction(
            predicted_price_eur=round(pred_eur, 2),
            predicted_price_per_m2=round(pred_m2, 2),
            prediction_interval_low=round(low_eur, 2),
            prediction_interval_high=round(high_eur, 2),
            uncertainty_score=uncertainty_score,
            uncertainty_band=uncertainty_band,
            asking_price_eur=round(float(asking_price_eur), 2)
            if asking_price_eur is not None
            else None,
            asking_vs_predicted_pct=asking_diff_pct,
            top_shap_factors=factors,
            model_name=self.model_name,
            model_version=self.model_version,
            dataset_version=self.dataset_version,
            evaluated_at=datetime.now(UTC).isoformat(),
        )

    def compute_global_shap_importance(self, X_sample: pd.DataFrame) -> dict[str, float]:
        """Calcula importancia global media absoluta (|SHAP| en euros) para auditoría MLflow."""
        shap_eur_mat, _ = self.shap_explainer_model.compute_shap_values_eur(X_sample)
        mean_abs = np.mean(np.abs(shap_eur_mat), axis=0)
        ranking = sorted(
            zip(FEATURE_COLUMNS, mean_abs, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return {name: round(float(val), 2) for name, val in ranking}

    def save(self, path: Path) -> Path:
        """Persiste el motor completo (Champion + intervalos + SHAP) mediante joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "PropertyValuationEngine":
        """Carga un motor de valoración previamente entrenado y versionado."""
        engine = joblib.load(path)
        if not isinstance(engine, cls):
            raise TypeError(f"El archivo '{path}' no contiene un PropertyValuationEngine válido.")
        return engine
