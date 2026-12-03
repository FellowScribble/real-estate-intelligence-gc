"""Tests offline de la Fase 06: 5 modelos, intervalos 80 %, SHAP y persistencia del Champion."""

from pathlib import Path

import pytest

from src.ml.train_valuation import (
    format_full_benchmark_table,
    run_full_valuation_benchmark,
)
from src.ml.valuation_engine import PropertyValuationEngine


def test_full_5_model_benchmark_intervals_shap_and_save_load(tmp_path: Path) -> None:
    tracking_uri = (tmp_path / "mlruns").as_uri()
    l3_dir = tmp_path / "l3"
    champ_path = tmp_path / "models" / "champion.joblib"

    out = run_full_valuation_benchmark(
        tracking_uri=tracking_uri,
        experiment_name="test-gc-phase-06",
        n_samples=260,
        seed=42,
        l3_output_dir=l3_dir,
        champion_output_path=champ_path,
        fast_mode=True,
    )

    # 1) Los 5 modelos de la escalera están evaluados y registrados
    model_names = {r.model_name for r in out.results}
    assert model_names == {
        "baseline_zone_median",
        "ridge_log_target",
        "random_forest",
        "catboost",
        "lightgbm",
    }

    # 2) El Champion supera claramente al baseline de mediana por zona
    by_name = {r.model_name: r for r in out.results}
    assert (
        by_name[out.champion_name].oot_metrics.mdape_pct
        < by_name["baseline_zone_median"].oot_metrics.mdape_pct
    )
    assert 55.0 <= out.interval_coverage_80_pct <= 100.0
    assert champ_path.exists()

    # 3) Valoración individual trazable con intervalos y factores SHAP
    sample_home = {
        "surface_m2": 92.0,
        "rooms": 3,
        "bathrooms": 2,
        "floor": 3,
        "year_built": 2002,
        "dist_las_canteras_m": 250.0,
        "dist_triana_m": 3800.0,
        "dist_maspalomas_m": 47000.0,
        "dist_airport_lpa_m": 23000.0,
        "vv_count_500m": 480,
        "notariado_closing_price_per_m2": 3180.0,
        "has_elevator": True,
        "has_terrace": True,
        "has_garage": True,
        "has_pool": False,
        "has_sea_view": True,
        "municipality_ine": "35016",
        "zone_segment": "Las Palmas",
        "postal_code": "35007",
        "property_type": "flat",
        "condition": "good",
    }
    pred = out.engine.valuate(sample_home, asking_price_eur=380_000.0, top_k_shap=5)
    assert pred.prediction_interval_low <= pred.predicted_price_eur <= pred.prediction_interval_high
    assert pred.predicted_price_per_m2 > 0
    assert pred.uncertainty_band in ("low", "medium", "high")
    assert pred.asking_vs_predicted_pct is not None
    assert len(pred.top_shap_factors) == 5
    assert pred.model_name == out.champion_name
    assert pred.dataset_version == out.dataset_version

    # 4) Guardar y recargar el Champion produce exactamente la misma valoración
    reloaded = PropertyValuationEngine.load(champ_path)
    pred_reloaded = reloaded.valuate(sample_home, asking_price_eur=380_000.0)
    assert pred_reloaded.predicted_price_eur == pred.predicted_price_eur
    assert pred_reloaded.prediction_interval_low == pred.prediction_interval_low

    # 5) Falta una columna obligatoria -> error claro
    broken = dict(sample_home)
    broken.pop("surface_m2")
    with pytest.raises(ValueError, match="Faltan variables obligatorias"):
        reloaded.valuate(broken)

    # 6) Tabla comparativa legible
    table = format_full_benchmark_table(out.results)
    assert "catboost" in table
    assert "lightgbm" in table
    assert "random_forest" in table
