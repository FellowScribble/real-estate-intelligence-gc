"""Métricas de negocio globales y segmentadas por zonas territoriales de Gran Canaria."""

import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


@dataclass(frozen=True)
class ValuationMetrics:
    """Conjunto estándar de métricas obligatorias del proyecto (ml-valuation-lifecycle)."""

    n_samples: int
    mdape_pct: float
    mape_pct: float
    mae_eur: float
    mae_eur_m2: float
    rmse_eur: float
    r2: float

    def to_mlflow_dict(self, prefix: str = "") -> dict[str, float]:
        """Convierte las métricas a diccionario plano listo para `mlflow.log_metrics`."""
        p = f"{prefix}_" if prefix else ""
        return {
            f"{p}mdape_pct": self.mdape_pct,
            f"{p}mape_pct": self.mape_pct,
            f"{p}mae_eur": self.mae_eur,
            f"{p}mae_eur_m2": self.mae_eur_m2,
            f"{p}rmse_eur": self.rmse_eur,
            f"{p}r2": self.r2,
        }


def compute_valuation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    surface_m2: np.ndarray,
) -> ValuationMetrics:
    """Calcula MdAPE, MAPE, MAE (€), MAE (€/m²), RMSE y R²."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    surf = np.asarray(surface_m2, dtype=float)

    abs_pct_err = np.abs(yt - yp) / np.maximum(yt, 1.0) * 100.0
    mdape = float(np.median(abs_pct_err))
    mape = float(np.mean(abs_pct_err))
    mae_eur = float(mean_absolute_error(yt, yp))
    mae_m2 = float(mean_absolute_error(yt / surf, yp / surf))
    rmse_eur = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 else 0.0

    return ValuationMetrics(
        n_samples=len(yt),
        mdape_pct=round(mdape, 3),
        mape_pct=round(mape, 3),
        mae_eur=round(mae_eur, 2),
        mae_eur_m2=round(mae_m2, 2),
        rmse_eur=round(rmse_eur, 2),
        r2=round(r2, 4),
    )


def slugify_segment(name: str) -> str:
    """Convierte un segmento territorial en clave limpia para MLflow (`Sur Turístico` -> `sur_turistico`)."""
    nfkd = unicodedata.normalize("NFKD", name.strip().lower())
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return "_".join(ascii_only.replace("/", " ").split())


def evaluate_by_gc_segments(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, ValuationMetrics]:
    """Evalúa métricas desglosadas por segmento territorial de Gran Canaria."""
    results: dict[str, ValuationMetrics] = {}
    if "zone_segment" not in df_eval.columns:
        return results

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    surf = df_eval["surface_m2"].to_numpy(dtype=float)

    for segment in sorted(df_eval["zone_segment"].dropna().unique()):
        mask = (df_eval["zone_segment"] == segment).to_numpy()
        if int(mask.sum()) == 0:
            continue
        results[str(segment)] = compute_valuation_metrics(yt[mask], yp[mask], surf[mask])
    return results
