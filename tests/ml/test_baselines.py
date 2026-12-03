"""Tests offline de los modelos Baseline (Mediana vs. Ridge) y registro en MLflow."""

from pathlib import Path

import mlflow
import pandas as pd

from src.ml.baselines import ZoneMedianBaseline
from src.ml.train_baseline import format_benchmark_table, run_baseline_benchmark


def test_zone_median_baseline_handles_unseen_municipality_fallback() -> None:
    train_X = pd.DataFrame(
        {
            "municipality_ine": ["35016", "35016", "35019"],
            "zone_segment": ["Las Palmas", "Las Palmas", "Sur Turístico"],
            "property_type": ["flat", "flat", "chalet"],
            "surface_m2": [100.0, 80.0, 200.0],
        }
    )
    train_y = [350_000.0, 280_000.0, 700_000.0]

    model = ZoneMedianBaseline().fit(train_X, train_y)

    # Municipio no visto en entrenamiento -> debe tirar de respaldo jerárquico sin fallar
    unseen_X = pd.DataFrame(
        {
            "municipality_ine": ["35025"],
            "zone_segment": ["Medianías"],
            "property_type": ["house"],
            "surface_m2": [100.0],
        }
    )
    preds = model.predict(unseen_X)
    assert len(preds) == 1
    assert preds[0] > 0


def test_baseline_benchmark_logs_to_mlflow_and_ridge_beats_median(tmp_path: Path) -> None:
    tracking_uri = (tmp_path / "mlruns").as_uri()
    l3_dir = tmp_path / "l3"

    results = run_baseline_benchmark(
        tracking_uri=tracking_uri,
        experiment_name="test-gc-valuation",
        n_samples=320,
        seed=42,
        l3_output_dir=l3_dir,
    )

    assert len(results) == 2
    by_name = {r.model_name: r for r in results}
    median_res = by_name["baseline_zone_median"]
    ridge_res = by_name["ridge_log_target"]

    # El modelo Ridge debe mejorar claramente al Baseline de mediana por zona en datos futuros (OOT)
    assert ridge_res.oot_metrics.mdape_pct < median_res.oot_metrics.mdape_pct
    assert ridge_res.oot_metrics.r2 > median_res.oot_metrics.r2
    assert ridge_res.oot_metrics.r2 > 0.80

    # Verificar que los parquets L3 y las corridas en MLflow realmente quedaron guardados
    assert len(list(l3_dir.glob("*.parquet"))) == 1
    mlflow.set_tracking_uri(tracking_uri)
    run_info = mlflow.get_run(ridge_res.run_id)
    assert "oot_mdape_pct" in run_info.data.metrics
    assert "spatial_cv_mdape_mean_pct" in run_info.data.metrics
    assert run_info.data.params["dataset_version"] == ridge_res.dataset_version

    table = format_benchmark_table(results)
    assert "baseline_zone_median" in table
    assert "ridge_log_target" in table
