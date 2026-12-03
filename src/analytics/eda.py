"""Análisis Exploratorio de Datos (EDA) reutilizable para el mercado de Gran Canaria."""

import argparse
from dataclasses import dataclass, field
from datetime import UTC, datetime

import polars as pl

from src.config import Settings, get_settings
from src.ingestion.listings.sample import SampleConnector
from src.ingestion.official.istac_vv import ISTACViviendasVacacionalesConnector
from src.warehouse.db import get_connection
from src.warehouse.loader import DEFAULT_NOTARIADO_SAMPLE_PATH, DEFAULT_VV_SAMPLE_PATH
from src.warehouse.municipalities import GRAN_CANARIA_MUNICIPALITIES
from src.warehouse.pipeline import build_l1_and_l2_frames


@dataclass
class EDASummary:
    """Resumen estructurado del EDA territorial de Gran Canaria."""

    segment_pricing: pl.DataFrame
    asking_vs_notariado: pl.DataFrame
    vv_pressure_by_municipality: pl.DataFrame
    sparsity_warnings: list[str] = field(default_factory=list)


def _municipalities_lookup_df() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "municipality_ine": m.ine_code,
                "municipality_name": m.name,
                "zone_segment": m.zone_segment,
            }
            for m in GRAN_CANARIA_MUNICIPALITIES
        ]
    )


def compute_gran_canaria_eda(
    l2_features: pl.DataFrame,
    vv_df: pl.DataFrame,
    notariado_df: pl.DataFrame,
    min_segment_samples: int = 3,
) -> EDASummary:
    """Calcula métricas de mercado por segmento, brecha vs. Notariado y presión VV."""
    muni_df = _municipalities_lookup_df()

    # 1) Precios anunciados (solo venta) segmentados por zona territorial de Gran Canaria
    sales_l2 = (
        l2_features.filter(pl.col("operation") == "sale").join(
            muni_df, on="municipality_ine", how="left"
        )
        if l2_features.height > 0
        else pl.DataFrame()
    )

    if sales_l2.height > 0:
        segment_pricing = (
            sales_l2.group_by("zone_segment")
            .agg(
                pl.len().alias("properties_count"),
                pl.col("asking_price_per_m2").median().round(1).alias("median_asking_eur_m2"),
                pl.col("asking_price_per_m2").min().round(1).alias("min_asking_eur_m2"),
                pl.col("asking_price_per_m2").max().round(1).alias("max_asking_eur_m2"),
                pl.col("days_on_market").mean().round(1).alias("mean_days_on_market"),
                (pl.col("price_drop_count") > 0).mean().round(3).alias("price_drop_share"),
                pl.col("vv_count_500m").mean().round(1).alias("mean_vv_500m"),
            )
            .sort("median_asking_eur_m2", descending=True)
        )
    else:
        segment_pricing = pl.DataFrame()

    # 2) Comparativa estrictamente separada: precio anunciado vs. cierre real del Notariado
    if sales_l2.height > 0 and notariado_df.height > 0:
        asking_by_cp = sales_l2.group_by("postal_code").agg(
            pl.len().alias("sample_listings"),
            pl.col("asking_price_per_m2").median().round(1).alias("median_asking_eur_m2"),
        )
        notariado_clean = notariado_df.with_columns(pl.col("postal_code").cast(pl.Utf8)).select(
            "postal_code",
            pl.col("closing_price_per_m2").cast(pl.Float64).alias("notariado_closing_eur_m2"),
            pl.col("sales_count").cast(pl.Int64).alias("notariado_sales_count"),
        )
        asking_vs_notariado = (
            asking_by_cp.join(notariado_clean, on="postal_code", how="inner")
            .with_columns(
                (
                    (
                        (pl.col("median_asking_eur_m2") - pl.col("notariado_closing_eur_m2"))
                        / pl.col("notariado_closing_eur_m2")
                    )
                    * 100.0
                )
                .round(2)
                .alias("asking_vs_closing_spread_pct")
            )
            .sort("asking_vs_closing_spread_pct", descending=True)
        )
    else:
        asking_vs_notariado = pl.DataFrame()

    # 3) Presión turística: Viviendas Vacacionales y plazas por municipio de Gran Canaria
    if vv_df.height > 0:
        vv_pressure = (
            vv_df.join(muni_df, on="municipality_ine", how="left")
            .group_by("municipality_ine", "municipality_name", "zone_segment")
            .agg(
                pl.len().alias("vv_count"),
                pl.col("bed_capacity").fill_null(0).sum().alias("total_beds"),
            )
            .sort("vv_count", descending=True)
        )
    else:
        vv_pressure = pl.DataFrame()

    # 4) Diagnóstico de escasez de muestra (clave para Spatial CV e incertidumbre en Medianías)
    warnings: list[str] = []
    if segment_pricing.height > 0:
        present_segments = set(segment_pricing["zone_segment"].to_list())
        for row in segment_pricing.to_dicts():
            if row["properties_count"] < min_segment_samples:
                warnings.append(
                    f"Muestra reducida en '{row['zone_segment']}' "
                    f"({row['properties_count']} inmuebles): exigir intervalos de incertidumbre amplios."
                )
        all_segments = {m.zone_segment for m in GRAN_CANARIA_MUNICIPALITIES}
        missing_segments = sorted(all_segments - present_segments)
        for seg in missing_segments:
            warnings.append(f"Sin observaciones de venta todavía en el segmento '{seg}'.")

    return EDASummary(
        segment_pricing=segment_pricing,
        asking_vs_notariado=asking_vs_notariado,
        vv_pressure_by_municipality=vv_pressure,
        sparsity_warnings=warnings,
    )


def _df_to_markdown(df: pl.DataFrame) -> str:
    if df.height == 0:
        return "_Sin datos disponibles._"
    cols = df.columns
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(":---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(row[c]) for c in cols) + " |" for row in df.to_dicts()]
    return "\n".join([header, sep, *body])


def render_eda_markdown(summary: EDASummary) -> str:
    """Genera un informe Markdown limpio con los hallazgos del EDA de Gran Canaria."""
    sections = [
        "# EDA — Mercado Inmobiliario de Gran Canaria",
        "",
        "## 1. Precios anunciados de venta (€/m²) por segmento territorial",
        _df_to_markdown(summary.segment_pricing),
        "",
        "## 2. Brecha: Precio Anunciado vs. Precio Real de Cierre (Notariado)",
        _df_to_markdown(summary.asking_vs_notariado),
        "",
        "## 3. Concentración de Vivienda Vacacional (ISTAC) por municipio",
        _df_to_markdown(summary.vv_pressure_by_municipality.head(10)),
        "",
        "## 4. Advertencias de escasez de muestra y validación espacial",
    ]
    if summary.sparsity_warnings:
        sections.extend(f"- {w}" for w in summary.sparsity_warnings)
    else:
        sections.append("- Todos los segmentos territoriales cuentan con muestra suficiente.")
    return "\n".join(sections)


def load_eda_inputs_from_db(
    settings: Settings | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Lee las tablas L2 y oficiales directamente desde PostgreSQL + PostGIS."""
    cfg = settings or get_settings()
    with get_connection(cfg) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT property_entity_id::text, as_of_date, operation, municipality_ine,
                   postal_code, neighborhood, asking_price_eur, asking_price_per_m2,
                   days_on_market, price_drop_count, cumulative_price_change_pct,
                   vv_count_250m, vv_count_500m
            FROM l2_property_features;
            """
        )
        l2_cols = [d.name for d in cur.description or []]
        l2_df = pl.DataFrame([dict(zip(l2_cols, row, strict=True)) for row in cur.fetchall()])

        cur.execute("SELECT vv_code, municipality_ine, bed_capacity FROM l1_vv_registry;")
        vv_cols = [d.name for d in cur.description or []]
        vv_df = pl.DataFrame([dict(zip(vv_cols, row, strict=True)) for row in cur.fetchall()])

        cur.execute(
            """
            SELECT postal_code, municipality_ine, reference_quarter,
                   closing_price_per_m2, sales_count, mean_surface_m2
            FROM l1_notariado_cp;
            """
        )
        not_cols = [d.name for d in cur.description or []]
        not_df = pl.DataFrame([dict(zip(not_cols, row, strict=True)) for row in cur.fetchall()])

    return l2_df, vv_df, not_df


def load_eda_inputs_offline() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Construye los inputs del EDA 100 % offline desde `data/sample/`."""
    sample_conn = SampleConnector()
    listings = sample_conn.normalize(sample_conn.fetch_raw(), default_observed_at=datetime.now(UTC))
    vv_conn = ISTACViviendasVacacionalesConnector()
    vv_text = DEFAULT_VV_SAMPLE_PATH.read_text(encoding="utf-8")
    vv_records = vv_conn.parse_gran_canaria_csv(vv_text)
    vv_df = vv_conn.run_from_csv_text(vv_text)
    frames = build_l1_and_l2_frames(listings, vv_records=vv_records)
    notariado_df = pl.read_csv(
        DEFAULT_NOTARIADO_SAMPLE_PATH, schema_overrides={"postal_code": pl.Utf8}
    )
    return frames.l2_property_features, vv_df, notariado_df


def main() -> None:
    """CLI: `python -m src.analytics.eda [--from-db]`."""
    parser = argparse.ArgumentParser(description="Ejecuta el EDA del mercado de Gran Canaria.")
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Lee las tablas L1/L2 directamente desde PostgreSQL + PostGIS.",
    )
    args = parser.parse_args()

    if args.from_db:
        l2_df, vv_df, not_df = load_eda_inputs_from_db()
    else:
        l2_df, vv_df, not_df = load_eda_inputs_offline()

    summary = compute_gran_canaria_eda(l2_df, vv_df, not_df)
    print(render_eda_markdown(summary))


if __name__ == "__main__":
    main()
