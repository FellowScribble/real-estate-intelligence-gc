"""Modelo C — Motor de Tendencias de Mercado (Gran Canaria).

Calcula series temporales mensuales por municipio, código postal o segmento territorial:
- Mediana y cuartiles (P25/P75) del precio anunciado (€/m²).
- Dinámica de oferta: anuncios activos, altas nuevas, retiradas y % con rebaja de precio.
- Separación metodológica estricta entre:
    1) Precio anunciado (asking price)
    2) Precio real de cierre ante notario (Portal Estadístico del Notariado)
    3) Valor tasado oficial (ISTAC)
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import polars as pl

from src.ml.dataset_l3 import TARGET_COL, generate_calibrated_gc_l3_dataset
from src.warehouse.municipalities import MUNICIPALITIES_BY_INE

# Valores tasados trimestrales de referencia ISTAC (€/m², separados de precio anunciado y cierre)
DEFAULT_ISTAC_APPRAISED_BY_SEGMENT: dict[str, float] = {
    "Las Palmas": 2380.0,
    "Sur Turístico": 2590.0,
    "Área Metropolitana": 1610.0,
    "Sureste": 1460.0,
    "Medianías": 1240.0,
    "Norte / Noroeste": 1490.0,
    "Oeste": 1210.0,
}

_VALID_ZONE_TYPES: dict[str, str] = {
    "municipality": "municipality_ine",
    "postal_code": "postal_code",
    "zone_segment": "zone_segment",
    "neighborhood": "neighborhood",
}


@dataclass(frozen=True)
class ZoneTrendPoint:
    """Punto mensual trazable de una serie temporal de mercado."""

    zone_type: str
    zone_code: str
    period_date: str  # YYYY-MM-01
    active_listings_count: int
    new_listings_count: int
    withdrawn_listings_count: int
    median_asking_eur_m2: float
    p25_asking_eur_m2: float
    p75_asking_eur_m2: float
    price_cut_share: float
    notariado_closing_eur_m2: float | None
    istac_appraised_eur_m2: float | None
    asking_vs_notariado_spread_pct: float | None
    mom_asking_change_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ZoneTrendSummary:
    """Resumen de evolución temporal de una zona de Gran Canaria."""

    zone_type: str
    zone_code: str
    zone_label: str
    periods_analyzed: int
    latest_asking_eur_m2: float
    latest_notariado_closing_eur_m2: float | None
    latest_istac_appraised_eur_m2: float | None
    latest_spread_vs_notariado_pct: float | None
    cumulative_asking_change_pct: float | None
    trend_direction: str  # "rising" | "stable" | "falling"
    series: list[ZoneTrendPoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "series"},
            "series": [pt.to_dict() for pt in self.series],
        }


def _classify_trend(cumulative_change_pct: float | None) -> str:
    if cumulative_change_pct is None:
        return "stable"
    if cumulative_change_pct > 1.5:
        return "rising"
    if cumulative_change_pct < -1.5:
        return "falling"
    return "stable"


def _resolve_zone_label(zone_type: str, zone_code: str) -> str:
    if zone_type == "municipality" and zone_code in MUNICIPALITIES_BY_INE:
        return f"{MUNICIPALITIES_BY_INE[zone_code].name} ({zone_code})"
    return zone_code


def compute_market_trends(
    observations_df: pl.DataFrame,
    zone_type: str = "postal_code",
    notariado_by_zone: dict[str, float] | None = None,
    istac_by_zone: dict[str, float] | None = None,
) -> list[ZoneTrendSummary]:
    """Calcula series mensuales de precio anunciado, oferta y brecha frente a Notariado/ISTAC."""
    if zone_type not in _VALID_ZONE_TYPES:
        raise ValueError(f"zone_type inválido '{zone_type}'. Válidos: {sorted(_VALID_ZONE_TYPES)}")

    zone_col = _VALID_ZONE_TYPES[zone_type]
    if observations_df.height == 0 or zone_col not in observations_df.columns:
        return []

    notariado_map = notariado_by_zone or {}
    istac_map = istac_by_zone or {}

    df = observations_df.with_columns(
        pl.col(zone_col).cast(pl.Utf8).alias("_zone_code"),
        pl.col("observed_at").dt.truncate("1mo").dt.date().alias("_period_date"),
        (pl.col("asking_price_eur") / pl.col("surface_m2")).alias("_asking_eur_m2"),
    ).sort(["property_entity_id", "observed_at"])

    # Detectar rebajas de precio por entidad respecto a su observación inmediatamente anterior
    df = df.with_columns(
        pl.col("asking_price_eur").shift(1).over("property_entity_id").alias("_prev_price")
    ).with_columns(
        (
            pl.col("_prev_price").is_not_null()
            & (pl.col("asking_price_eur") < pl.col("_prev_price"))
        ).alias("_has_price_cut")
    )

    summaries: list[ZoneTrendSummary] = []
    zones = sorted(z for z in df["_zone_code"].unique().to_list() if z is not None)

    for z_code in zones:
        z_df = df.filter(pl.col("_zone_code") == z_code)
        periods = sorted(z_df["_period_date"].unique().to_list())

        seen_entities: set[str] = set()
        prev_active_entities: set[str] = set()
        prev_median: float | None = None
        points: list[ZoneTrendPoint] = []

        notariado_val = notariado_map.get(z_code)
        istac_val = istac_map.get(z_code)

        for per in periods:
            p_df = z_df.filter(pl.col("_period_date") == per)
            curr_entities = set(p_df["property_entity_id"].cast(pl.Utf8).to_list())

            new_count = len(curr_entities - seen_entities)
            withdrawn_count = (
                len(prev_active_entities - curr_entities) if prev_active_entities else 0
            )

            seen_entities.update(curr_entities)
            prev_active_entities = curr_entities

            med_m2 = round(float(p_df["_asking_eur_m2"].median()), 2)
            p25_m2 = round(float(p_df["_asking_eur_m2"].quantile(0.25)), 2)
            p75_m2 = round(float(p_df["_asking_eur_m2"].quantile(0.75)), 2)
            cut_share = round(float(p_df["_has_price_cut"].mean()), 4)

            mom_pct: float | None = None
            if prev_median is not None and prev_median > 0:
                mom_pct = round(((med_m2 - prev_median) / prev_median) * 100.0, 2)
            prev_median = med_m2

            spread_pct: float | None = None
            if notariado_val is not None and notariado_val > 0:
                spread_pct = round(((med_m2 - notariado_val) / notariado_val) * 100.0, 2)

            period_str = per.isoformat() if isinstance(per, date) else str(per)
            points.append(
                ZoneTrendPoint(
                    zone_type=zone_type,
                    zone_code=z_code,
                    period_date=period_str,
                    active_listings_count=len(curr_entities),
                    new_listings_count=new_count,
                    withdrawn_listings_count=withdrawn_count,
                    median_asking_eur_m2=med_m2,
                    p25_asking_eur_m2=p25_m2,
                    p75_asking_eur_m2=p75_m2,
                    price_cut_share=cut_share,
                    notariado_closing_eur_m2=notariado_val,
                    istac_appraised_eur_m2=istac_val,
                    asking_vs_notariado_spread_pct=spread_pct,
                    mom_asking_change_pct=mom_pct,
                )
            )

        if not points:
            continue

        first_med = points[0].median_asking_eur_m2
        last_pt = points[-1]
        cum_change: float | None = None
        if len(points) >= 2 and first_med > 0:
            cum_change = round(((last_pt.median_asking_eur_m2 - first_med) / first_med) * 100.0, 2)

        summaries.append(
            ZoneTrendSummary(
                zone_type=zone_type,
                zone_code=z_code,
                zone_label=_resolve_zone_label(zone_type, z_code),
                periods_analyzed=len(points),
                latest_asking_eur_m2=last_pt.median_asking_eur_m2,
                latest_notariado_closing_eur_m2=last_pt.notariado_closing_eur_m2,
                latest_istac_appraised_eur_m2=last_pt.istac_appraised_eur_m2,
                latest_spread_vs_notariado_pct=last_pt.asking_vs_notariado_spread_pct,
                cumulative_asking_change_pct=cum_change,
                trend_direction=_classify_trend(cum_change),
                series=points,
            )
        )

    summaries.sort(key=lambda s: s.latest_asking_eur_m2, reverse=True)
    return summaries


def persist_zone_metrics_to_postgis(
    conn: Any,
    summaries: list[ZoneTrendSummary],
    operation: str = "sale",
) -> int:
    """Guarda las series temporales de `l2_zone_metrics` en PostgreSQL manteniendo curvas separadas."""
    db_allowed_types = {"municipality", "postal_code", "neighborhood"}
    rows: list[tuple[Any, ...]] = []

    for summary in summaries:
        if summary.zone_type not in db_allowed_types:
            continue
        for pt in summary.series:
            rows.append(
                (
                    pt.zone_type,
                    pt.zone_code,
                    pt.period_date,
                    operation,
                    pt.active_listings_count,
                    pt.new_listings_count,
                    pt.withdrawn_listings_count,
                    pt.median_asking_eur_m2,
                    pt.p25_asking_eur_m2,
                    pt.p75_asking_eur_m2,
                    pt.price_cut_share,
                    pt.notariado_closing_eur_m2,
                    pt.istac_appraised_eur_m2,
                )
            )
    if not rows:
        return 0

    sql = """
        INSERT INTO l2_zone_metrics (
            zone_type, zone_code, period_date, operation,
            active_listings_count, new_listings_count, withdrawn_listings_count,
            median_asking_price_per_m2, p25_asking_price_per_m2, p75_asking_price_per_m2,
            price_cut_share, notariado_closing_price_per_m2, istac_appraised_price_per_m2
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (zone_type, zone_code, period_date, operation) DO UPDATE SET
            active_listings_count = EXCLUDED.active_listings_count,
            new_listings_count = EXCLUDED.new_listings_count,
            withdrawn_listings_count = EXCLUDED.withdrawn_listings_count,
            median_asking_price_per_m2 = EXCLUDED.median_asking_price_per_m2,
            p25_asking_price_per_m2 = EXCLUDED.p25_asking_price_per_m2,
            p75_asking_price_per_m2 = EXCLUDED.p75_asking_price_per_m2,
            price_cut_share = EXCLUDED.price_cut_share,
            notariado_closing_price_per_m2 = EXCLUDED.notariado_closing_price_per_m2,
            istac_appraised_price_per_m2 = EXCLUDED.istac_appraised_price_per_m2,
            computed_at = NOW();
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    return len(rows)


def build_demo_gran_canaria_trends(
    zone_type: str = "postal_code",
    n_samples: int = 480,
) -> list[ZoneTrendSummary]:
    """Construye tendencias de 6 meses de Gran Canaria separando oferta, Notariado e ISTAC."""
    pd_df, _ = generate_calibrated_gc_l3_dataset(n_samples=n_samples, seed=42)
    obs_df = pl.DataFrame(
        {
            "property_entity_id": pd_df["property_entity_id"].tolist(),
            "observed_at": pd_df["target_observed_at"].tolist(),
            "municipality_ine": pd_df["municipality_ine"].tolist(),
            "zone_segment": pd_df["zone_segment"].tolist(),
            "postal_code": pd_df["postal_code"].tolist(),
            "surface_m2": pd_df["surface_m2"].tolist(),
            "asking_price_eur": pd_df[TARGET_COL].tolist(),
        }
    )

    # Extraer referencias oficiales separadas (Notariado por CP / ISTAC por segmento)
    notariado_map: dict[str, float] = {}
    istac_map: dict[str, float] = {}
    if zone_type == "postal_code":
        for cp, grp in pd_df.groupby("postal_code"):
            notariado_map[str(cp)] = round(float(grp["notariado_closing_price_per_m2"].median()), 2)
            seg = str(grp["zone_segment"].iloc[0])
            istac_map[str(cp)] = DEFAULT_ISTAC_APPRAISED_BY_SEGMENT.get(seg, 1800.0)
    elif zone_type == "zone_segment":
        for seg, grp in pd_df.groupby("zone_segment"):
            notariado_map[str(seg)] = round(
                float(grp["notariado_closing_price_per_m2"].median()), 2
            )
            istac_map[str(seg)] = DEFAULT_ISTAC_APPRAISED_BY_SEGMENT.get(str(seg), 1800.0)
    elif zone_type == "municipality":
        for ine, grp in pd_df.groupby("municipality_ine"):
            notariado_map[str(ine)] = round(
                float(grp["notariado_closing_price_per_m2"].median()), 2
            )
            seg = str(grp["zone_segment"].iloc[0])
            istac_map[str(ine)] = DEFAULT_ISTAC_APPRAISED_BY_SEGMENT.get(seg, 1800.0)

    return compute_market_trends(
        observations_df=obs_df,
        zone_type=zone_type,
        notariado_by_zone=notariado_map,
        istac_by_zone=istac_map,
    )


def format_trends_markdown(summaries: list[ZoneTrendSummary]) -> str:
    """Formatea las tendencias separando siempre precio anunciado, Notariado e ISTAC."""
    lines = [
        "| Zona | Meses | Anunciado (€/m²) | Cierre Notariado (€/m²) | Tasación ISTAC (€/m²) | Brecha vs Notariado | Variación acum. | Tendencia |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for s in summaries:
        not_txt = (
            f"{s.latest_notariado_closing_eur_m2:,.0f}"
            if s.latest_notariado_closing_eur_m2 is not None
            else "-"
        )
        ist_txt = (
            f"{s.latest_istac_appraised_eur_m2:,.0f}"
            if s.latest_istac_appraised_eur_m2 is not None
            else "-"
        )
        spr_txt = (
            f"{s.latest_spread_vs_notariado_pct:+.1f}%"
            if s.latest_spread_vs_notariado_pct is not None
            else "-"
        )
        var_txt = (
            f"{s.cumulative_asking_change_pct:+.1f}%"
            if s.cumulative_asking_change_pct is not None
            else "-"
        )
        lines.append(
            f"| {s.zone_label} | {s.periods_analyzed} | {s.latest_asking_eur_m2:,.0f} | "
            f"{not_txt} | {ist_txt} | {spr_txt} | {var_txt} | **{s.trend_direction}** |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI: `python -m src.analytics.market_trends [--zone-type postal_code|municipality|zone_segment]`."""
    parser = argparse.ArgumentParser(description="Analiza tendencias de mercado en Gran Canaria.")
    parser.add_argument(
        "--zone-type",
        choices=["postal_code", "municipality", "zone_segment"],
        default="postal_code",
    )
    args = parser.parse_args()

    summaries = build_demo_gran_canaria_trends(zone_type=args.zone_type)
    print(f"# Tendencias de Mercado — Gran Canaria ({args.zone_type})\n")
    print(format_trends_markdown(summaries))


if __name__ == "__main__":
    main()
