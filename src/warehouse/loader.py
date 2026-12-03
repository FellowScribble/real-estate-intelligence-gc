"""Cargador idempotente a PostgreSQL + PostGIS para capas L0, L1 y L2."""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, Settings, get_settings
from src.ingestion.base import IngestionResult, L0SnapshotStore
from src.ingestion.listings.sample import SampleConnector
from src.ingestion.official.istac_vv import ISTACViviendasVacacionalesConnector, VVRecord
from src.warehouse.db import get_connection
from src.warehouse.migrate import apply_migrations
from src.warehouse.pipeline import WarehouseFrames, build_l1_and_l2_frames

DEFAULT_VV_SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "vv_gc_sample.csv"
DEFAULT_NOTARIADO_SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "notariado_gc_sample.csv"


@dataclass(frozen=True)
class LoadSummary:
    """Resumen de filas persistidas en PostgreSQL + PostGIS."""

    batch_id: str
    l0_raw_rows: int
    l1_properties_rows: int
    l1_observations_rows: int
    l1_vv_rows: int
    l1_notariado_rows: int
    l2_features_rows: int


def load_vv_records_to_postgis(conn: Any, vv_records: list[VVRecord]) -> int:
    """Inserta o actualiza Viviendas Vacacionales con geometrías EPSG:4326 y EPSG:25828."""
    if not vv_records:
        return 0
    sql = """
        INSERT INTO l1_vv_registry (
            vv_code, municipality_ine, bed_capacity, property_modality,
            geom, geom_utm, observed_at
        )
        VALUES (
            %s, %s, %s, %s,
            ST_SetSRID(ST_MakePoint(%s, %s), 4326),
            ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828),
            %s
        )
        ON CONFLICT (vv_code) DO UPDATE SET
            bed_capacity = EXCLUDED.bed_capacity,
            property_modality = EXCLUDED.property_modality,
            geom = EXCLUDED.geom,
            geom_utm = EXCLUDED.geom_utm,
            observed_at = EXCLUDED.observed_at;
    """
    params = [
        (
            r.vv_code,
            r.municipality_ine,
            r.bed_capacity,
            r.property_modality,
            r.longitude,
            r.latitude,
            r.longitude,
            r.latitude,
            r.observed_at,
        )
        for r in vv_records
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


def load_notariado_csv_to_postgis(
    conn: Any,
    csv_path: Path = DEFAULT_NOTARIADO_SAMPLE_PATH,
    observed_at: datetime | None = None,
) -> int:
    """Carga precios reales de cierre del Notariado por código postal en `l1_notariado_cp`."""
    obs_dt = (observed_at or datetime.now(UTC)).astimezone(UTC)
    rows: list[tuple[Any, ...]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                (
                    row["postal_code"].strip(),
                    row["reference_quarter"].strip(),
                    row["housing_segment"].strip(),
                    row["municipality_ine"].strip(),
                    float(row["closing_price_per_m2"]),
                    int(row["sales_count"]),
                    float(row["mean_surface_m2"]),
                    obs_dt,
                )
            )
    if not rows:
        return 0

    sql = """
        INSERT INTO l1_notariado_cp (
            postal_code, reference_quarter, housing_segment, municipality_ine,
            closing_price_per_m2, sales_count, mean_surface_m2, observed_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (postal_code, reference_quarter, housing_segment) DO UPDATE SET
            closing_price_per_m2 = EXCLUDED.closing_price_per_m2,
            sales_count = EXCLUDED.sales_count,
            mean_surface_m2 = EXCLUDED.mean_surface_m2,
            observed_at = EXCLUDED.observed_at;
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    return len(rows)


def load_listings_to_postgis(
    conn: Any,
    ingestion_result: IngestionResult,
    frames: WarehouseFrames,
) -> tuple[int, int, int, int]:
    """Persiste L0 (auditoría), L1 (entidades + historial) y L2 enriquecido vía PostGIS."""
    meta = ingestion_result.metadata
    batch_id = str(meta.batch_id)

    with conn.cursor() as cur:
        # 1) L0 — Registro del lote inmutable
        cur.execute(
            """
            INSERT INTO l0_ingestion_batches (
                batch_id, source_name, source_type, started_at, finished_at,
                status, row_count, raw_snapshot_path
            )
            VALUES (%s, %s, %s, %s, %s, 'success', %s, %s)
            ON CONFLICT (batch_id) DO NOTHING;
            """,
            (
                batch_id,
                meta.source_name,
                meta.source_type,
                meta.observed_at,
                datetime.now(UTC),
                meta.row_count,
                meta.snapshot_path,
            ),
        )

        l0_rows = [
            (
                batch_id,
                item.source_name,
                item.source_listing_id,
                item.observed_at,
                json.dumps(item.model_dump(mode="json"), ensure_ascii=False),
            )
            for item in ingestion_result.listings
        ]
        cur.executemany(
            """
            INSERT INTO l0_raw_listings (
                batch_id, source_name, source_listing_id, observed_at, raw_payload
            )
            VALUES (%s, %s, %s, %s, %s::jsonb);
            """,
            l0_rows,
        )

        # 2) L1 — Propiedades deduplicadas
        prop_dicts = frames.l1_properties.to_dicts()
        cur.executemany(
            """
            INSERT INTO l1_properties (
                property_entity_id, municipality_ine, postal_code, neighborhood,
                property_type, surface_m2, rooms, bathrooms, year_built,
                geom, geom_utm, first_seen_at, last_seen_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                ST_SetSRID(ST_MakePoint(%s, %s), 4326),
                ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828),
                %s, %s
            )
            ON CONFLICT (property_entity_id) DO UPDATE SET
                last_seen_at = GREATEST(l1_properties.last_seen_at, EXCLUDED.last_seen_at),
                updated_at = NOW();
            """,
            [
                (
                    p["property_entity_id"],
                    p["municipality_ine"],
                    p["postal_code"],
                    p["neighborhood"],
                    p["property_type"],
                    p["surface_m2"],
                    p["rooms"],
                    p["bathrooms"],
                    p["year_built"],
                    p["longitude"],
                    p["latitude"],
                    p["longitude"],
                    p["latitude"],
                    p["first_seen_at"],
                    p["last_seen_at"],
                )
                for p in prop_dicts
            ],
        )

        # 3) L1 — Observaciones históricas (SCD)
        obs_dicts = frames.l1_observations.to_dicts()
        cur.executemany(
            """
            INSERT INTO l1_listing_observations (
                listing_uid, property_entity_id, batch_id, source_name, observed_at,
                operation, property_type, price_eur, surface_m2, rooms, bathrooms,
                floor, has_elevator, condition, year_built, municipality_ine,
                postal_code, neighborhood, is_active, geom, geom_utm
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s,
                ST_SetSRID(ST_MakePoint(%s, %s), 4326),
                ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828)
            )
            ON CONFLICT (listing_uid, observed_at) DO NOTHING;
            """,
            [
                (
                    o["listing_uid"],
                    o["property_entity_id"],
                    batch_id,
                    o["source_name"],
                    o["observed_at"],
                    o["operation"],
                    o["property_type"],
                    o["price_eur"],
                    o["surface_m2"],
                    o["rooms"],
                    o["bathrooms"],
                    o["floor"],
                    o["has_elevator"],
                    o["condition"],
                    o["year_built"],
                    o["municipality_ine"],
                    o["postal_code"],
                    o["neighborhood"],
                    o["is_active"],
                    o["longitude"],
                    o["latitude"],
                    o["longitude"],
                    o["latitude"],
                )
                for o in obs_dicts
            ],
        )

        # 4) L2 — Enriquecimiento analítico + conteo VV real en PostGIS (ST_DWithin en metros)
        l2_dicts = frames.l2_property_features.to_dicts()
        coords_by_entity = {
            p["property_entity_id"]: (p["longitude"], p["latitude"]) for p in prop_dicts
        }
        cur.executemany(
            """
            INSERT INTO l2_property_features (
                property_entity_id, as_of_date, operation, municipality_ine,
                postal_code, neighborhood, asking_price_eur, asking_price_per_m2,
                days_on_market, price_drop_count, cumulative_price_change_pct,
                is_active, dist_las_canteras_m, dist_triana_m, dist_maspalomas_m,
                dist_airport_lpa_m, vv_count_250m, vv_count_500m,
                notariado_closing_price_per_m2, asking_vs_notariado_spread_pct,
                geom_utm
            )
            VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                NULL, NULL,
                ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), 25828)
            )
            ON CONFLICT (property_entity_id, as_of_date, operation) DO UPDATE SET
                asking_price_eur = EXCLUDED.asking_price_eur,
                asking_price_per_m2 = EXCLUDED.asking_price_per_m2,
                days_on_market = EXCLUDED.days_on_market,
                price_drop_count = EXCLUDED.price_drop_count,
                cumulative_price_change_pct = EXCLUDED.cumulative_price_change_pct,
                computed_at = NOW();
            """,
            [
                (
                    f["property_entity_id"],
                    f["as_of_date"],
                    f["operation"],
                    f["municipality_ine"],
                    f["postal_code"],
                    f["neighborhood"],
                    f["asking_price_eur"],
                    f["asking_price_per_m2"],
                    f["days_on_market"],
                    f["price_drop_count"],
                    f["cumulative_price_change_pct"],
                    f["is_active"],
                    f["dist_las_canteras_m"],
                    f["dist_triana_m"],
                    f["dist_maspalomas_m"],
                    f["dist_airport_lpa_m"],
                    f["vv_count_250m"],
                    f["vv_count_500m"],
                    coords_by_entity[f["property_entity_id"]][0],
                    coords_by_entity[f["property_entity_id"]][1],
                )
                for f in l2_dicts
            ],
        )

        # Recálculo espacial real en PostGIS (EPSG:25828 con índices GIST) y cruce con Notariado
        cur.execute(
            """
            UPDATE l2_property_features AS f
            SET
                vv_count_250m = (
                    SELECT COUNT(*) FROM l1_vv_registry AS v
                    WHERE ST_DWithin(f.geom_utm, v.geom_utm, 250.0)
                ),
                vv_count_500m = (
                    SELECT COUNT(*) FROM l1_vv_registry AS v
                    WHERE ST_DWithin(f.geom_utm, v.geom_utm, 500.0)
                ),
                notariado_closing_price_per_m2 = n.closing_price_per_m2,
                asking_vs_notariado_spread_pct = CASE
                    WHEN f.operation = 'sale' AND n.closing_price_per_m2 > 0 THEN
                        ROUND(
                            (
                                ((f.asking_price_per_m2 - n.closing_price_per_m2)
                                / n.closing_price_per_m2) * 100.0
                            )::numeric,
                            2
                        )::double precision
                    ELSE NULL
                END
            FROM (
                SELECT DISTINCT ON (postal_code)
                    postal_code, closing_price_per_m2
                FROM l1_notariado_cp
                ORDER BY postal_code, reference_quarter DESC
            ) AS n
            WHERE f.postal_code = n.postal_code;
            """
        )

    return len(l0_rows), len(prop_dicts), len(obs_dicts), len(l2_dicts)


def run_warehouse_load(
    live_vv: bool = False,
    settings: Settings | None = None,
) -> LoadSummary:
    """Ejecuta migraciones, ingesta (offline o ISTAC VV real) y carga completa L0 -> L2."""
    cfg = settings or get_settings()
    apply_migrations(settings=cfg)

    store = L0SnapshotStore()
    ingestion_res = SampleConnector().run(snapshot_store=store)
    if not ingestion_res.quality_report.passed:
        raise RuntimeError(f"El lote de muestra falló calidad: {ingestion_res.quality_report}")

    vv_connector = ISTACViviendasVacacionalesConnector()
    if live_vv:
        csv_text = vv_connector.fetch_csv_text()
    else:
        csv_text = DEFAULT_VV_SAMPLE_PATH.read_text(encoding="utf-8")

    vv_records = vv_connector.parse_gran_canaria_csv(csv_text)
    vv_connector.run_from_csv_text(csv_text, snapshot_store=store)

    frames = build_l1_and_l2_frames(ingestion_res.listings, vv_records=vv_records)

    with get_connection(cfg) as conn:
        vv_count = load_vv_records_to_postgis(conn, vv_records)
        notariado_count = load_notariado_csv_to_postgis(conn)
        l0_n, prop_n, obs_n, l2_n = load_listings_to_postgis(conn, ingestion_res, frames)
        conn.commit()

    return LoadSummary(
        batch_id=str(ingestion_res.metadata.batch_id),
        l0_raw_rows=l0_n,
        l1_properties_rows=prop_n,
        l1_observations_rows=obs_n,
        l1_vv_rows=vv_count,
        l1_notariado_rows=notariado_count,
        l2_features_rows=l2_n,
    )


def main() -> None:
    """CLI: `python -m src.warehouse.loader [--live-vv]`."""
    parser = argparse.ArgumentParser(
        description="Carga datos de muestra y Viviendas Vacacionales (ISTAC) en PostgreSQL+PostGIS."
    )
    parser.add_argument(
        "--live-vv",
        action="store_true",
        help="Descarga en vivo el Registro oficial de Viviendas Vacacionales desde datos.canarias.es.",
    )
    args = parser.parse_args()

    summary = run_warehouse_load(live_vv=args.live_vv)
    print(
        f"Carga completada (batch={summary.batch_id}): "
        f"L0={summary.l0_raw_rows}, L1_props={summary.l1_properties_rows}, "
        f"L1_obs={summary.l1_observations_rows}, L1_VV={summary.l1_vv_rows}, "
        f"L1_Notariado={summary.l1_notariado_rows}, L2_features={summary.l2_features_rows}"
    )


if __name__ == "__main__":
    main()
