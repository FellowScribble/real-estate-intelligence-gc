"""Los 5 flows independientes de Prefect para Real Estate Intelligence — Gran Canaria.

Flows desacoplados según `re-gc-product-delivery`:
1. `ingest_official_sources_flow`: fuentes abiertas oficiales (ISTAC VV, etc.) -> L0.
2. `ingest_listings_flow`: conectores enchufables de anuncios -> L0 + Data Quality Engine.
3. `transform_l0_to_l2_flow`: Entity Resolution, SCD y enriquecimiento espacial L2.
4. `monitor_market_flow`: Modelo E (PSI/KS drift y salud) — NUNCA reentrena a ciegas.
5. `train_valuation_flow`: L3 sin leakage + benchmark 5 modelos en MLflow + Champion vs. Challenger.
"""

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prefect import flow, task

from src.config import PROJECT_ROOT
from src.ingestion.base import IngestionResult, L0SnapshotStore
from src.ingestion.listings.sample import SampleConnector
from src.ingestion.official.istac_vv import ISTACViviendasVacacionalesConnector, VVRecord
from src.ml.dataset_l3 import generate_calibrated_gc_l3_dataset, split_out_of_time
from src.ml.monitoring import (
    ModelCandidateMetrics,
    MonitoringReport,
    PromotionDecision,
    evaluate_champion_vs_challenger,
    evaluate_market_monitoring,
)
from src.ml.train_valuation import (
    DEFAULT_CHAMPION_PATH,
    DEFAULT_EXPERIMENT_NAME,
    run_full_valuation_benchmark,
)
from src.warehouse.loader import DEFAULT_VV_SAMPLE_PATH, run_warehouse_load
from src.warehouse.pipeline import WarehouseFrames, build_l1_and_l2_frames

DEFAULT_MONITORING_REPORT_PATH = (
    PROJECT_ROOT / "data" / "interim" / "monitoring" / "latest_monitoring_report.json"
)
DEFAULT_CHAMPION_METRICS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "models" / "champion_metrics.json"
)


# =============================================================================
# Tasks reutilizables con reintentos controlados
# =============================================================================


@task(name="fetch-istac-vv-task", retries=2, retry_delay_seconds=5)
def fetch_istac_vv_task(
    live: bool = False,
    snapshot_base_dir: Path | None = None,
) -> list[VVRecord]:
    """Descarga (o lee muestra offline) de Viviendas Vacacionales de Gran Canaria y guarda L0."""
    connector = ISTACViviendasVacacionalesConnector()
    csv_text = (
        connector.fetch_csv_text() if live else DEFAULT_VV_SAMPLE_PATH.read_text(encoding="utf-8")
    )
    store = L0SnapshotStore(base_dir=snapshot_base_dir)
    records = connector.parse_gran_canaria_csv(csv_text)
    connector.run_from_csv_text(csv_text, snapshot_store=store)
    return records


@task(name="ingest-listings-task", retries=2, retry_delay_seconds=5)
def ingest_listings_task(
    snapshot_base_dir: Path | None = None,
) -> IngestionResult:
    """Ejecuta el conector de anuncios, persiste L0 inmutable y valida con Data Quality Engine."""
    store = L0SnapshotStore(base_dir=snapshot_base_dir)
    result = SampleConnector().run(snapshot_store=store)
    if not result.quality_report.passed:
        raise RuntimeError(
            f"Ingesta abortada por Data Quality Engine: "
            f"errores={result.quality_report.errors}, pii={result.quality_report.pii_violations}"
        )
    return result


@task(name="transform-l0-to-l2-task")
def transform_l0_to_l2_task(
    ingestion_result: IngestionResult,
    vv_records: list[VVRecord],
) -> WarehouseFrames:
    """Ejecuta Entity Resolution multi-fuente, historial SCD y features espaciales L2."""
    return build_l1_and_l2_frames(ingestion_result.listings, vv_records=vv_records)


@task(name="run-drift-monitoring-task")
def run_drift_monitoring_task(
    n_samples: int = 480,
    seed: int = 42,
    report_path: Path = DEFAULT_MONITORING_REPORT_PATH,
) -> MonitoringReport:
    """Ejecuta el Modelo E (PSI/KS drift y salud) y guarda reporte JSON trazable."""
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=n_samples, seed=seed)
    ref_df, cur_df = split_out_of_time(df, test_fraction=0.25)
    report = evaluate_market_monitoring(
        reference_df=ref_df,
        current_df=cur_df,
        reference_mdape_pct=6.5,
        realized_mdape_pct=6.7,
        realized_mape_pct=8.2,
        realized_coverage_80_pct=80.0,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


@task(name="evaluate-and-promote-champion-task")
def evaluate_and_promote_champion_task(
    challenger_metrics: ModelCandidateMetrics,
    champion_metrics_path: Path = DEFAULT_CHAMPION_METRICS_PATH,
) -> PromotionDecision:
    """Aplica la política Champion vs. Challenger frente al campeón vigente registrado."""
    if not champion_metrics_path.exists():
        champion_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        champion_metrics_path.write_text(
            json.dumps(asdict(challenger_metrics), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return PromotionDecision(
            promote_challenger=True,
            winner_name=challenger_metrics.model_name,
            winner_version=challenger_metrics.model_version,
            reasons=["Primer Champion registrado en el sistema (sin campeón previo)."],
        )

    prev_raw = json.loads(champion_metrics_path.read_text(encoding="utf-8"))
    current_champion = ModelCandidateMetrics(**prev_raw)
    decision = evaluate_champion_vs_challenger(current_champion, challenger_metrics)

    if decision.promote_challenger:
        champion_metrics_path.write_text(
            json.dumps(asdict(challenger_metrics), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return decision


# =============================================================================
# Los 5 Flows independientes de Prefect
# =============================================================================


@flow(name="ingest_official_sources_flow")
def ingest_official_sources_flow(
    live_vv: bool = False,
    snapshot_base_dir: Path | None = None,
) -> dict[str, Any]:
    """Flow 1: Ingesta programada de fuentes oficiales abiertas (ISTAC VV, etc.) a L0."""
    vv_records = fetch_istac_vv_task(live=live_vv, snapshot_base_dir=snapshot_base_dir)
    return {
        "flow": "ingest_official_sources_flow",
        "executed_at": datetime.now(UTC).isoformat(),
        "live_vv": live_vv,
        "vv_records_count": len(vv_records),
    }


@flow(name="ingest_listings_flow")
def ingest_listings_flow(
    snapshot_base_dir: Path | None = None,
) -> dict[str, Any]:
    """Flow 2: Ingesta semanal de anuncios enchufables con validación RGPD y calidad."""
    res = ingest_listings_task(snapshot_base_dir=snapshot_base_dir)
    return {
        "flow": "ingest_listings_flow",
        "batch_id": str(res.metadata.batch_id),
        "row_count": res.metadata.row_count,
        "snapshot_path": res.metadata.snapshot_path,
        "quality_passed": res.quality_report.passed,
    }


@flow(name="transform_l0_to_l2_flow")
def transform_l0_to_l2_flow(
    persist_to_db: bool = False,
    live_vv: bool = False,
    snapshot_base_dir: Path | None = None,
) -> dict[str, Any]:
    """Flow 3: Limpieza L1, Entity Resolution, SCD y enriquecimiento espacial L2."""
    if persist_to_db:
        summary = run_warehouse_load(live_vv=live_vv)
        return {"flow": "transform_l0_to_l2_flow", "mode": "postgis", **asdict(summary)}

    vv_records = fetch_istac_vv_task(live=live_vv, snapshot_base_dir=snapshot_base_dir)
    ingestion_res = ingest_listings_task(snapshot_base_dir=snapshot_base_dir)
    frames = transform_l0_to_l2_task(ingestion_res, vv_records)
    return {
        "flow": "transform_l0_to_l2_flow",
        "mode": "offline_polars",
        "l1_observations_rows": frames.l1_observations.height,
        "l1_properties_rows": frames.l1_properties.height,
        "l2_features_rows": frames.l2_property_features.height,
    }


@flow(name="monitor_market_flow")
def monitor_market_flow(
    n_samples: int = 480,
    seed: int = 42,
    report_path: Path = DEFAULT_MONITORING_REPORT_PATH,
) -> dict[str, Any]:
    """Flow 4: Monitorización periódica de drift (Modelo E) — desacoplada del reentrenamiento."""
    report = run_drift_monitoring_task(
        n_samples=n_samples,
        seed=seed,
        report_path=report_path,
    )
    return {
        "flow": "monitor_market_flow",
        "evaluated_at": report.evaluated_at,
        "retraining_recommended": report.retraining_recommended,
        "reasons": report.reasons,
        "report_path": str(report_path),
    }


@flow(name="train_valuation_flow")
def train_valuation_flow(
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    n_samples: int = 480,
    seed: int = 42,
    l3_output_dir: Path | None = None,
    champion_output_path: Path = DEFAULT_CHAMPION_PATH,
    champion_metrics_path: Path = DEFAULT_CHAMPION_METRICS_PATH,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Flow 5: Reentrenamiento controlado (L3 -> MLflow 5 modelos -> Champion vs. Challenger)."""
    # Guardamos primero el Challenger en ruta temporal para no sobreescribir el Champion vigente sin ganar
    staging_path = champion_output_path.with_name(f"staging_{champion_output_path.name}")
    out = run_full_valuation_benchmark(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        n_samples=n_samples,
        seed=seed,
        l3_output_dir=l3_output_dir,
        champion_output_path=staging_path,
        fast_mode=fast_mode,
    )

    winner_run = next(r for r in out.results if r.model_name == out.champion_name)
    challenger_summary = ModelCandidateMetrics(
        model_name=winner_run.model_name,
        model_version=out.engine.model_version,
        oot_mdape_pct=winner_run.oot_metrics.mdape_pct,
        oot_mape_pct=winner_run.oot_metrics.mape_pct,
        interval_coverage_80_pct=winner_run.interval_coverage_80_pct,
        segment_mdape_pct={seg: m.mdape_pct for seg, m in winner_run.segmented_metrics.items()},
    )

    decision = evaluate_and_promote_champion_task(
        challenger_metrics=challenger_summary,
        champion_metrics_path=champion_metrics_path,
    )

    if decision.promote_challenger or not champion_output_path.exists():
        champion_output_path.parent.mkdir(parents=True, exist_ok=True)
        staging_path.replace(champion_output_path)
    elif staging_path.exists():
        staging_path.unlink()

    return {
        "flow": "train_valuation_flow",
        "dataset_version": out.dataset_version,
        "challenger_name": winner_run.model_name,
        "challenger_mdape_pct": winner_run.oot_metrics.mdape_pct,
        "promoted": decision.promote_challenger,
        "active_champion": decision.winner_name,
        "active_champion_version": decision.winner_version,
        "reasons": decision.reasons,
    }


def main() -> None:
    """CLI unificado para lanzar cualquiera de los 5 flows de Prefect."""
    parser = argparse.ArgumentParser(description="Ejecuta los flows de Prefect de Gran Canaria.")
    parser.add_argument(
        "--flow",
        choices=["official", "listings", "etl", "monitor", "train"],
        required=True,
    )
    parser.add_argument("--live-vv", action="store_true")
    parser.add_argument("--persist-db", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    if args.flow == "official":
        res = ingest_official_sources_flow(live_vv=args.live_vv)
    elif args.flow == "listings":
        res = ingest_listings_flow()
    elif args.flow == "etl":
        res = transform_l0_to_l2_flow(persist_to_db=args.persist_db, live_vv=args.live_vv)
    elif args.flow == "monitor":
        res = monitor_market_flow()
    else:
        res = train_valuation_flow(fast_mode=args.fast)

    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
