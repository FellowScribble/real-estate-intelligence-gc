"""Modelo D — Detector de Discrepancias Estadísticas y Señales de Mercado (Gran Canaria).

Política de negocio NO NEGOCIABLE (`AGENTS.md` / `ml-valuation-lifecycle`):
- NUNCA etiqueta automáticamente una vivienda como "ganga" ni recomienda compra.
- Reporta discrepancias estadísticas (precio por debajo o por encima de Modelo A y comparables,
  bajadas sucesivas de precio, permanencia prolongada) siempre acompañadas de banderas
  explícitas de confianza, calidad de datos y posibles causas reales (reforma, cargas,
  escasez de comparables o normativa turística de Canarias).
"""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from src.ml.comparables import (
    ComparableSearchResult,
    TargetPropertyQuery,
    find_comparables_in_memory,
    load_sample_candidates,
)
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE

MANDATORY_CAUTION_DISCLAIMER = (
    "Discrepancia estadística para revisión manual: NO constituye una etiqueta de 'ganga' ni "
    "recomendación de inversión. Verifica estado físico/reforma, cargas registrales, ocupación, "
    "orientación y normativa turística aplicable en Gran Canaria."
)


class DiscrepancySignal(StrEnum):
    """Tipos de señal estadística detectada (sin etiquetas comerciales subjetivas)."""

    BELOW_ESTIMATED_VALUE = "below_estimated_value"
    ABOVE_ESTIMATED_VALUE = "above_estimated_value"
    REPEATED_PRICE_DROPS = "repeated_price_drops"
    PROLONGED_DAYS_ON_MARKET = "prolonged_days_on_market"


@dataclass(frozen=True)
class OpportunityCandidateInput:
    """Datos combinados de L2 + Modelo A + Modelo B para evaluar una vivienda."""

    property_entity_id: str
    municipality_ine: str
    postal_code: str | None
    neighborhood: str | None
    asking_price_eur: float
    predicted_price_eur: float
    prediction_interval_low: float
    prediction_interval_high: float
    uncertainty_band: str  # "low" | "medium" | "high"
    days_on_market: int = 0
    price_drop_count: int = 0
    cumulative_price_change_pct: float = 0.0
    condition: str | None = None
    year_built: int | None = None
    vv_count_500m: int | None = None
    comparable_count: int = 0
    comparable_implied_price_eur: float | None = None
    comparable_flags: tuple[str, ...] = ()
    model_version: str = "unknown"
    dataset_version: str = "unknown"


@dataclass(frozen=True)
class DiscrepancyAlert:
    """Alerta estadística auditable con banderas obligatorias de confianza y cautela."""

    property_entity_id: str
    municipality_ine: str
    zone_segment: str
    postal_code: str | None
    neighborhood: str | None
    asking_price_eur: float
    predicted_price_eur: float
    residual_pct: float  # (asking - predicted) / predicted * 100
    comparable_gap_pct: float | None
    signals: list[str]
    discrepancy_score: float  # 0..100 (intensidad estadística para priorizar revisión manual)
    confidence_level: str  # "high" | "medium" | "low"
    quality_caveats: list[str]
    disclaimer: str = field(default=MANDATORY_CAUTION_DISCLAIMER)
    model_version: str = "unknown"
    dataset_version: str = "unknown"
    evaluated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_quality_caveats(item: OpportunityCandidateInput, zone_segment: str) -> list[str]:
    """Identifica razones de calidad o contexto que obligan a interpretar la señal con cautela."""
    caveats: list[str] = []

    if item.comparable_count < 3 or "low_comparable_count" in item.comparable_flags:
        caveats.append("low_comparable_count: menos de 3 comparables cercanos respaldan el precio")
    if "expanded_search_radius" in item.comparable_flags:
        caveats.append("expanded_search_radius: los comparables proceden de un radio ampliado")
    if item.uncertainty_band in ("medium", "high"):
        caveats.append(
            f"model_uncertainty_{item.uncertainty_band}: intervalo de predicción amplio en esta zona"
        )
    if item.condition is None:
        caveats.append("missing_condition: estado de conservación desconocido (posible reforma)")
    elif item.condition == "needs_renovation":
        caveats.append("needs_renovation: requiere reforma, lo que suele explicar precios menores")
    if item.year_built is None:
        caveats.append("missing_year_built: año de construcción no verificado en Catastro")
    if zone_segment == "Sur Turístico" or (
        item.vv_count_500m is not None and item.vv_count_500m >= 150
    ):
        caveats.append(
            "tourist_regulation_edge_case: zona con alta presión VV/turística en Gran Canaria; "
            "revisar uso residencial vs. explotación turística"
        )

    return caveats


def _compute_confidence_level(caveats: list[str], item: OpportunityCandidateInput) -> str:
    """Asigna nivel de confianza estadístico según comparables, incertidumbre y completitud."""
    penalty = 0
    if item.comparable_count < 3:
        penalty += 2
    if item.uncertainty_band == "high":
        penalty += 2
    elif item.uncertainty_band == "medium":
        penalty += 1
    if item.condition is None:
        penalty += 1
    if len(caveats) >= 4:
        penalty += 1

    if penalty <= 1:
        return "high"
    if penalty <= 3:
        return "medium"
    return "low"


def evaluate_property_discrepancy(
    item: OpportunityCandidateInput,
    negative_residual_threshold_pct: float = -10.0,
    positive_residual_threshold_pct: float = 15.0,
    prolonged_dom_days: int = 90,
) -> DiscrepancyAlert | None:
    """Evalúa una vivienda y devuelve una alerta estadística solo si supera umbrales relevantes."""
    if item.predicted_price_eur <= 0 or item.asking_price_eur <= 0:
        raise ValueError("`asking_price_eur` y `predicted_price_eur` deben ser positivos.")

    residual_pct = round(
        ((item.asking_price_eur - item.predicted_price_eur) / item.predicted_price_eur) * 100.0,
        2,
    )
    comparable_gap_pct: float | None = None
    if item.comparable_implied_price_eur is not None and item.comparable_implied_price_eur > 0:
        comparable_gap_pct = round(
            (
                (item.asking_price_eur - item.comparable_implied_price_eur)
                / item.comparable_implied_price_eur
            )
            * 100.0,
            2,
        )

    signals: list[str] = []
    score = 0.0

    # 1) Discrepancia negativa significativa frente a Modelo A (+ confirmación de intervalo/comparables)
    below_interval = item.asking_price_eur < item.prediction_interval_low
    if residual_pct <= negative_residual_threshold_pct or (below_interval and residual_pct <= -7.0):
        signals.append(DiscrepancySignal.BELOW_ESTIMATED_VALUE.value)
        score += min(45.0, abs(residual_pct) * 2.0)
        if below_interval:
            score += 10.0
        if comparable_gap_pct is not None and comparable_gap_pct <= -8.0:
            score += 10.0

    # 2) Discrepancia positiva significativa (posible sobrevaloración frente al mercado)
    above_interval = item.asking_price_eur > item.prediction_interval_high
    if residual_pct >= positive_residual_threshold_pct or (above_interval and residual_pct >= 10.0):
        signals.append(DiscrepancySignal.ABOVE_ESTIMATED_VALUE.value)
        score += min(40.0, residual_pct * 1.6)
        if above_interval:
            score += 10.0

    # 3) Bajadas sucesivas de precio o recorte acumulado fuerte
    if item.price_drop_count >= 2 or item.cumulative_price_change_pct <= -8.0:
        signals.append(DiscrepancySignal.REPEATED_PRICE_DROPS.value)
        score += min(
            20.0, item.price_drop_count * 7.0 + abs(min(0.0, item.cumulative_price_change_pct))
        )

    # 4) Permanencia prolongada en mercado
    if item.days_on_market >= prolonged_dom_days:
        signals.append(DiscrepancySignal.PROLONGED_DAYS_ON_MARKET.value)
        score += min(15.0, (item.days_on_market / prolonged_dom_days) * 8.0)

    if not signals:
        return None

    muni = MUNICIPALITIES_BY_INE.get(item.municipality_ine)
    zone_segment = muni.zone_segment if muni else "Desconocido"
    caveats = _compute_quality_caveats(item, zone_segment)
    confidence = _compute_confidence_level(caveats, item)

    return DiscrepancyAlert(
        property_entity_id=item.property_entity_id,
        municipality_ine=item.municipality_ine,
        zone_segment=zone_segment,
        postal_code=item.postal_code,
        neighborhood=item.neighborhood,
        asking_price_eur=round(item.asking_price_eur, 2),
        predicted_price_eur=round(item.predicted_price_eur, 2),
        residual_pct=residual_pct,
        comparable_gap_pct=comparable_gap_pct,
        signals=signals,
        discrepancy_score=round(min(100.0, score), 1),
        confidence_level=confidence,
        quality_caveats=caveats,
        model_version=item.model_version,
        dataset_version=item.dataset_version,
    )


def scan_discrepancies(
    items: list[OpportunityCandidateInput],
    signal_filter: str | None = None,
) -> list[DiscrepancyAlert]:
    """Escanea un lote de viviendas y devuelve alertas ordenadas por intensidad estadística."""
    alerts: list[DiscrepancyAlert] = []
    for item in items:
        alert = evaluate_property_discrepancy(item)
        if alert is None:
            continue
        if signal_filter and signal_filter not in alert.signals:
            continue
        alerts.append(alert)

    alerts.sort(key=lambda a: (-a.discrepancy_score, a.residual_pct))
    return alerts


def format_discrepancies_markdown(alerts: list[DiscrepancyAlert]) -> str:
    """Formatea alertas estadísticas junto con su nivel de confianza y cautelas."""
    if not alerts:
        return "_No se detectaron discrepancias estadísticas relevantes en el lote._"

    lines = [
        "| Inmueble | Barrio / CP | Anunciado | Estimado (Mod. A) | Residual | Señales | Confianza | Cautelas principales |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for a in alerts:
        zone = f"{a.neighborhood or 's/d'} ({a.postal_code or '-'})"
        sigs = ", ".join(a.signals)
        cavs = "; ".join(c.split(":")[0] for c in a.quality_caveats[:3]) or "ninguna"
        lines.append(
            f"| `{a.property_entity_id[:10]}` | {zone} | {a.asking_price_eur:,.0f} € | "
            f"{a.predicted_price_eur:,.0f} € | {a.residual_pct:+.1f}% | {sigs} | "
            f"**{a.confidence_level}** | {cavs} |"
        )
    lines.append("")
    lines.append(f"> **Nota metodológica:** {MANDATORY_CAUTION_DISCLAIMER}")
    return "\n".join(lines)


def build_demo_discrepancy_scan() -> list[DiscrepancyAlert]:
    """Demo offline integrando comparables (Modelo B) y señales estadísticas (Modelo D)."""
    candidates = load_sample_candidates()
    sale_candidates = [c for c in candidates if c.operation == "sale"]
    inputs: list[OpportunityCandidateInput] = []

    for idx, c in enumerate(sale_candidates):
        comp_res: ComparableSearchResult = find_comparables_in_memory(
            TargetPropertyQuery(
                latitude=c.latitude,
                longitude=c.longitude,
                municipality_ine=c.municipality_ine,
                operation=c.operation,
                property_type=c.property_type,
                surface_m2=c.surface_m2,
                rooms=c.rooms,
                condition=c.condition,
                year_built=c.year_built,
                asking_price_eur=c.asking_price_eur,
                reference_date=datetime(2026, 3, 15, tzinfo=UTC),
                exclude_entity_id=c.property_entity_id,
            ),
            sale_candidates,
            top_k=4,
        )
        # Simulación controlada de referencia Modelo A (para demo CLI sin requerir joblib previo)
        implied = comp_res.comparable_implied_price_eur or c.asking_price_eur
        # Introducimos una discrepancia de ejemplo en un par de filas para ilustrar la salida
        if idx == 0:
            est_price = c.asking_price_eur * 1.18
            dom, drops, cum_chg = 110, 2, -9.5
        elif idx == 1:
            est_price = c.asking_price_eur * 0.82
            dom, drops, cum_chg = 40, 0, 0.0
        else:
            est_price = implied
            dom, drops, cum_chg = 25, 0, 0.0

        inputs.append(
            OpportunityCandidateInput(
                property_entity_id=c.property_entity_id,
                municipality_ine=c.municipality_ine,
                postal_code=c.postal_code,
                neighborhood=c.neighborhood,
                asking_price_eur=c.asking_price_eur,
                predicted_price_eur=round(est_price, 2),
                prediction_interval_low=round(est_price * 0.90, 2),
                prediction_interval_high=round(est_price * 1.10, 2),
                uncertainty_band="low" if len(comp_res.comparables) >= 3 else "medium",
                days_on_market=dom,
                price_drop_count=drops,
                cumulative_price_change_pct=cum_chg,
                condition=c.condition,
                year_built=c.year_built,
                comparable_count=len(comp_res.comparables),
                comparable_implied_price_eur=comp_res.comparable_implied_price_eur,
                comparable_flags=tuple(comp_res.confidence_flags),
                model_version="demo-v1",
                dataset_version="sample_gc",
            )
        )

    return scan_discrepancies(inputs)


def main() -> None:
    """CLI: `python -m src.ml.opportunities`."""
    alerts = build_demo_discrepancy_scan()
    print("# Detector de Discrepancias Estadísticas — Gran Canaria (Modelo D)\n")
    print(format_discrepancies_markdown(alerts))


if __name__ == "__main__":
    main()
