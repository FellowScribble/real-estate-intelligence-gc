"""Tests offline de los 5 flows de Prefect y sus calendarios desacoplados."""

from pathlib import Path

from prefect import Flow

from src.pipelines.flows import (
    evaluate_and_promote_champion_task,
    fetch_istac_vv_task,
    ingest_listings_flow,
    ingest_listings_task,
    ingest_official_sources_flow,
    monitor_market_flow,
    run_drift_monitoring_task,
    train_valuation_flow,
    transform_l0_to_l2_flow,
    transform_l0_to_l2_task,
)
from src.pipelines.schedules import PIPELINE_SCHEDULES


def test_all_five_prefect_flows_and_schedules_are_registered_and_decoupled() -> None:
    flows = (
        ingest_official_sources_flow,
        ingest_listings_flow,
        transform_l0_to_l2_flow,
        monitor_market_flow,
        train_valuation_flow,
    )
    assert all(isinstance(f, Flow) for f in flows)

    schedule_names = {s.flow_name for s in PIPELINE_SCHEDULES}
    assert schedule_names == {
        "ingest_official_sources_flow",
        "ingest_listings_flow",
        "transform_l0_to_l2_flow",
        "monitor_market_flow",
        "train_valuation_flow",
    }
    assert all(s.timezone == "Atlantic/Canary" for s in PIPELINE_SCHEDULES)
    # Ingesta, ETL y monitorización siempre desacoplados del reentrenamiento
    for spec in PIPELINE_SCHEDULES:
        if spec.flow_name != "train_valuation_flow":
            assert spec.decoupled_from_retraining is True


def test_ingestion_etl_and_monitoring_tasks_run_end_to_end_offline(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    vv_records = fetch_istac_vv_task.fn(live=False, snapshot_base_dir=raw_dir)
    assert len(vv_records) == 14

    listings_res = ingest_listings_task.fn(snapshot_base_dir=raw_dir)
    assert listings_res.quality_report.passed
    assert listings_res.metadata.row_count == 15

    frames = transform_l0_to_l2_task.fn(listings_res, vv_records)
    assert frames.l1_properties.height == 12
    assert frames.l2_property_features.height == 12

    report_path = tmp_path / "monitoring" / "latest.json"
    report = run_drift_monitoring_task.fn(n_samples=480, seed=42, report_path=report_path)
    assert report_path.exists()
    assert report.retraining_recommended is False


def test_champion_promotion_task_registers_first_and_protects_champion(tmp_path: Path) -> None:
    from src.ml.monitoring import ModelCandidateMetrics

    metrics_path = tmp_path / "models" / "champion_metrics.json"
    first = ModelCandidateMetrics(
        model_name="catboost",
        model_version="v1-001",
        oot_mdape_pct=6.2,
        oot_mape_pct=8.0,
        interval_coverage_80_pct=80.0,
        segment_mdape_pct={"Las Palmas": 5.5, "Sur Turístico": 6.1, "Área Metropolitana": 6.4},
    )
    decision1 = evaluate_and_promote_champion_task.fn(first, champion_metrics_path=metrics_path)
    assert decision1.promote_challenger is True
    assert metrics_path.exists()

    # Un Challenger igual o peor no debe reemplazar al Champion vigente
    worse = ModelCandidateMetrics(
        model_name="lightgbm",
        model_version="v1-002",
        oot_mdape_pct=6.5,
        oot_mape_pct=8.3,
        interval_coverage_80_pct=79.0,
        segment_mdape_pct={"Las Palmas": 5.8, "Sur Turístico": 6.3, "Área Metropolitana": 6.7},
    )
    decision2 = evaluate_and_promote_champion_task.fn(worse, champion_metrics_path=metrics_path)
    assert decision2.promote_challenger is False
    assert decision2.winner_version == "v1-001"
