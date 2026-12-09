"""Modelo E — Monitorización de Mercado, Data Drift (PSI/KS) y política Champion vs. Challenger.

Principio MLOps clave (`AGENTS.md` / `ml-valuation-lifecycle`):
- La ingesta continua está DESACOPLADA del reentrenamiento.
- Cada lote nuevo actualiza L0–L2 y ejecuta este monitor de salud y drift.
- Solo se recomienda reentrenar ante drift significativo, degradación real de error o
  cadencia programada; y un Challenger solo reemplaza al Champion si gana out-of-time
  sin empeorar los segmentos clave de Gran Canaria.
"""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.ml.dataset_l3 import NUMERIC_FEATURES, generate_calibrated_gc_l3_dataset, split_out_of_time

CORE_GC_SEGMENTS: tuple[str, ...] = ("Las Palmas", "Sur Turístico", "Área Metropolitana")


@dataclass(frozen=True)
class FeatureDriftMetric:
    """Resultado estadístico de drift para una variable numérica."""

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: str  # "stable" | "moderate_drift" | "significant_drift"
    ref_missing_rate: float
    cur_missing_rate: float
    missingness_spike: bool


@dataclass(frozen=True)
class MarketTurnoverSnapshot:
    """Pulso operativo de entradas, retiradas y cambios de precio entre dos fotografías."""

    previous_active_count: int
    current_active_count: int
    new_listings_count: int
    removed_listings_count: int
    new_listings_rate: float
    removed_listings_rate: float
    price_changed_rate: float


@dataclass(frozen=True)
class PerformanceHealthSnapshot:
    """Comparativa de error realizado en observaciones recientes frente a la referencia Champion."""

    reference_mdape_pct: float
    realized_mdape_pct: float
    mdape_delta_pp: float
    realized_mape_pct: float
    realized_coverage_80_pct: float
    degraded: bool


@dataclass(frozen=True)
class MonitoringReport:
    """Informe auditable del Modelo E (nunca dispara reentrenamiento ciego)."""

    evaluated_at: str
    n_reference_rows: int
    n_current_rows: int
    feature_drift: list[FeatureDriftMetric]
    turnover: MarketTurnoverSnapshot | None
    performance: PerformanceHealthSnapshot | None
    retraining_recommended: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelCandidateMetrics:
    """Resumen de métricas out-of-time usado para decidir Champion vs. Challenger."""

    model_name: str
    model_version: str
    oot_mdape_pct: float
    oot_mape_pct: float
    interval_coverage_80_pct: float
    segment_mdape_pct: dict[str, float]


@dataclass(frozen=True)
class PromotionDecision:
    """Veredicto auditable de la política Champion vs. Challenger."""

    promote_challenger: bool
    winner_name: str
    winner_version: str
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calcula el Population Stability Index (PSI) con bins basados en cuantiles de referencia."""
    ref_clean = reference[~np.isnan(reference)]
    cur_clean = current[~np.isnan(current)]
    if len(ref_clean) < 5 or len(cur_clean) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(len(ref_clean), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_clean), 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def _classify_psi(psi: float) -> str:
    if psi >= 0.25:
        return "significant_drift"
    if psi >= 0.10:
        return "moderate_drift"
    return "stable"


def compute_market_turnover(
    prev_prices_by_entity: dict[str, float],
    curr_prices_by_entity: dict[str, float],
) -> MarketTurnoverSnapshot:
    """Mide entradas, retiradas y porcentaje de cambios de precio entre dos instantáneas."""
    prev_ids = set(prev_prices_by_entity)
    curr_ids = set(curr_prices_by_entity)
    common_ids = prev_ids & curr_ids

    new_count = len(curr_ids - prev_ids)
    removed_count = len(prev_ids - curr_ids)
    changed_count = sum(
        1
        for eid in common_ids
        if abs(curr_prices_by_entity[eid] - prev_prices_by_entity[eid]) > 1.0
    )

    prev_denom = max(len(prev_ids), 1)
    curr_denom = max(len(curr_ids), 1)
    common_denom = max(len(common_ids), 1)

    return MarketTurnoverSnapshot(
        previous_active_count=len(prev_ids),
        current_active_count=len(curr_ids),
        new_listings_count=new_count,
        removed_listings_count=removed_count,
        new_listings_rate=round(new_count / curr_denom, 4),
        removed_listings_rate=round(removed_count / prev_denom, 4),
        price_changed_rate=round(changed_count / common_denom, 4) if common_ids else 0.0,
    )


def evaluate_market_monitoring(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: tuple[str, ...] = NUMERIC_FEATURES,
    turnover: MarketTurnoverSnapshot | None = None,
    reference_mdape_pct: float | None = None,
    realized_mdape_pct: float | None = None,
    realized_mape_pct: float | None = None,
    realized_coverage_80_pct: float | None = None,
    psi_alert_threshold: float = 0.25,
    missingness_spike_threshold: float = 0.10,
    mdape_degradation_threshold_pp: float = 2.5,
    min_coverage_80_pct: float = 70.0,
) -> MonitoringReport:
    """Ejecuta el diagnóstico de drift, nulos, rotación de oferta y salud de error del Champion."""
    drift_metrics: list[FeatureDriftMetric] = []
    reasons: list[str] = []

    for col in features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_series = pd.to_numeric(reference_df[col], errors="coerce")
        cur_series = pd.to_numeric(current_df[col], errors="coerce")
        ref_miss = float(ref_series.isna().mean())
        cur_miss = float(cur_series.isna().mean())
        miss_spike = (cur_miss - ref_miss) >= missingness_spike_threshold

        ref_vals = ref_series.dropna().to_numpy(dtype=float)
        cur_vals = cur_series.dropna().to_numpy(dtype=float)

        psi = compute_psi(ref_vals, cur_vals)
        if len(ref_vals) >= 5 and len(cur_vals) >= 5:
            ks_res = ks_2samp(ref_vals, cur_vals)
            ks_stat = round(float(ks_res.statistic), 4)
            ks_pval = round(float(ks_res.pvalue), 4)
        else:
            ks_stat, ks_pval = 0.0, 1.0

        status = _classify_psi(psi)
        drift_metrics.append(
            FeatureDriftMetric(
                feature=col,
                psi=psi,
                ks_statistic=ks_stat,
                ks_pvalue=ks_pval,
                status=status,
                ref_missing_rate=round(ref_miss, 4),
                cur_missing_rate=round(cur_miss, 4),
                missingness_spike=miss_spike,
            )
        )

        if psi >= psi_alert_threshold:
            reasons.append(
                f"Data drift significativo en '{col}' (PSI={psi:.3f}, KS p={ks_pval:.4f})."
            )
        if miss_spike:
            reasons.append(
                f"Pico de valores nulos en '{col}' ({ref_miss * 100:.1f}% -> {cur_miss * 100:.1f}%)."
            )

    perf_snapshot: PerformanceHealthSnapshot | None = None
    if (
        reference_mdape_pct is not None
        and realized_mdape_pct is not None
        and realized_mape_pct is not None
        and realized_coverage_80_pct is not None
    ):
        delta_pp = round(realized_mdape_pct - reference_mdape_pct, 3)
        degraded = (
            delta_pp >= mdape_degradation_threshold_pp
            or realized_coverage_80_pct < min_coverage_80_pct
        )
        perf_snapshot = PerformanceHealthSnapshot(
            reference_mdape_pct=round(reference_mdape_pct, 3),
            realized_mdape_pct=round(realized_mdape_pct, 3),
            mdape_delta_pp=delta_pp,
            realized_mape_pct=round(realized_mape_pct, 3),
            realized_coverage_80_pct=round(realized_coverage_80_pct, 2),
            degraded=degraded,
        )
        if delta_pp >= mdape_degradation_threshold_pp:
            reasons.append(
                f"Degradación de error MdAPE (+{delta_pp:.2f} pp frente al Champion de referencia)."
            )
        if realized_coverage_80_pct < min_coverage_80_pct:
            reasons.append(
                f"Cobertura de intervalos al 80% caída al {realized_coverage_80_pct:.1f}%."
            )

    retraining_recommended = len(reasons) > 0
    if not reasons:
        reasons.append("Sin drift significativo ni degradación: se mantiene el Champion actual.")

    return MonitoringReport(
        evaluated_at=datetime.now(UTC).isoformat(),
        n_reference_rows=len(reference_df),
        n_current_rows=len(current_df),
        feature_drift=drift_metrics,
        turnover=turnover,
        performance=perf_snapshot,
        retraining_recommended=retraining_recommended,
        reasons=reasons,
    )


def evaluate_champion_vs_challenger(
    champion: ModelCandidateMetrics,
    challenger: ModelCandidateMetrics,
    min_mdape_improvement_pp: float = 0.20,
    max_mape_regression_pp: float = 0.30,
    min_coverage_80_pct: float = 72.0,
    max_core_segment_regression_pp: float = 2.0,
) -> PromotionDecision:
    """Decide objetivamente si un Challenger merece reemplazar al Champion en MLflow."""
    blockers: list[str] = []

    mdape_gain = round(champion.oot_mdape_pct - challenger.oot_mdape_pct, 3)
    if mdape_gain < min_mdape_improvement_pp:
        blockers.append(
            f"Mejora insuficiente en OOT MdAPE ({mdape_gain:+.2f} pp; mínimo requerido: "
            f"+{min_mdape_improvement_pp:.2f} pp)."
        )

    mape_regression = round(challenger.oot_mape_pct - champion.oot_mape_pct, 3)
    if mape_regression > max_mape_regression_pp:
        blockers.append(
            f"Regresión inaceptable en OOT MAPE (+{mape_regression:.2f} pp frente al Champion)."
        )

    if challenger.interval_coverage_80_pct < min_coverage_80_pct:
        blockers.append(
            f"Cobertura de intervalo al 80% insuficiente ({challenger.interval_coverage_80_pct:.1f}% "
            f"< {min_coverage_80_pct:.1f}%)."
        )

    for seg in CORE_GC_SEGMENTS:
        if seg in champion.segment_mdape_pct and seg in challenger.segment_mdape_pct:
            seg_diff = round(challenger.segment_mdape_pct[seg] - champion.segment_mdape_pct[seg], 3)
            if seg_diff > max_core_segment_regression_pp:
                blockers.append(f"Regresión en segmento clave '{seg}' (+{seg_diff:.2f} pp MdAPE).")

    if blockers:
        return PromotionDecision(
            promote_challenger=False,
            winner_name=champion.model_name,
            winner_version=champion.model_version,
            reasons=blockers,
        )

    return PromotionDecision(
        promote_challenger=True,
        winner_name=challenger.model_name,
        winner_version=challenger.model_version,
        reasons=[
            f"Challenger '{challenger.model_name}' supera al Champion en OOT MdAPE "
            f"(-{mdape_gain:.2f} pp), mantiene cobertura ({challenger.interval_coverage_80_pct:.1f}%) "
            "y no degrada ningún segmento clave de Gran Canaria."
        ],
    )


def format_monitoring_markdown(report: MonitoringReport) -> str:
    """Formatea el informe del Modelo E en Markdown claro."""
    status_label = (
        "REENTRENAMIENTO RECOMENDADO"
        if report.retraining_recommended
        else "ESTABLE (mantener Champion)"
    )
    lines = [
        f"# Monitorización de Mercado y Drift (Modelo E) — **{status_label}**",
        "",
        "| Variable | PSI | KS stat | KS p-valor | Estado | Nulos ref → actual |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for m in sorted(report.feature_drift, key=lambda x: x.psi, reverse=True):
        lines.append(
            f"| `{m.feature}` | {m.psi:.4f} | {m.ks_statistic:.4f} | {m.ks_pvalue:.4f} | "
            f"**{m.status}** | {m.ref_missing_rate * 100:.1f}% → {m.cur_missing_rate * 100:.1f}% |"
        )
    lines.append("")
    lines.append("## Diagnóstico")
    lines.extend(f"- {r}" for r in report.reasons)
    return "\n".join(lines)


def main() -> None:
    """CLI demo: compara ventana pasada vs. ventana reciente en Gran Canaria."""
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=480, seed=42)
    ref_df, cur_df = split_out_of_time(df, test_fraction=0.25)
    report = evaluate_market_monitoring(
        reference_df=ref_df,
        current_df=cur_df,
        reference_mdape_pct=6.2,
        realized_mdape_pct=6.5,
        realized_mape_pct=8.1,
        realized_coverage_80_pct=81.0,
    )
    print(format_monitoring_markdown(report))


if __name__ == "__main__":
    main()
