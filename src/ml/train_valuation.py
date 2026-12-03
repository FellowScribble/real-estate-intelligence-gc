"""Entrenamiento completo Fase 06 (Modelo A): 5 modelos, intervalos 80 %, SHAP y MLflow."""

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
from sklearn.base import BaseEstimator

from src.config import PROJECT_ROOT, get_settings
from src.ml.baselines import (
    SpatialCVSummary,
    ZoneMedianBaseline,
    build_ridge_valuation_pipeline,
    run_spatial_cv,
)
from src.ml.dataset_l3 import (
    FEATURE_COLUMNS,
    TARGET_COL,
    assert_no_data_leakage,
    generate_calibrated_gc_l3_dataset,
    save_l3_snapshot_parquet,
    split_out_of_time,
)
from src.ml.metrics import (
    ValuationMetrics,
    compute_valuation_metrics,
    evaluate_by_gc_segments,
    slugify_segment,
)
from src.ml.models import (
    CatBoostQuantileIntervalModel,
    CatBoostValuationRegressor,
    build_lightgbm_pipeline,
    build_random_forest_pipeline,
    compute_interval_coverage,
)
from src.ml.train_baseline import DEFAULT_EXPERIMENT_NAME
from src.ml.valuation_engine import PropertyValuationEngine

DEFAULT_CHAMPION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "models" / "champion_valuation_engine.joblib"
)


@dataclass(frozen=True)
class FullModelRunResult:
    """Resultado completo de cada modelo en la escalera de benchmark Fase 06."""

    model_name: str
    run_id: str
    dataset_version: str
    oot_metrics: ValuationMetrics
    spatial_cv: SpatialCVSummary
    interval_coverage_80_pct: float
    segmented_metrics: dict[str, ValuationMetrics]


@dataclass(frozen=True)
class ValuationBenchmarkOutput:
    """Salida consolidada del benchmark de los 5 modelos y el Champion seleccionado."""

    dataset_version: str
    champion_name: str
    champion_run_id: str
    champion_path: Path
    interval_coverage_80_pct: float
    results: list[FullModelRunResult]
    engine: PropertyValuationEngine
    global_shap_eur: dict[str, float]


def run_full_valuation_benchmark(
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    n_samples: int = 600,
    seed: int = 42,
    l3_output_dir: Path | None = None,
    champion_output_path: Path = DEFAULT_CHAMPION_PATH,
    fast_mode: bool = False,
) -> ValuationBenchmarkOutput:
    """Ejecuta el benchmark completo de los 5 modelos, calibra intervalos y guarda el Champion."""
    settings = get_settings()
    uri = tracking_uri or settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    df, meta = generate_calibrated_gc_l3_dataset(n_samples=n_samples, seed=seed)
    assert_no_data_leakage(df, FEATURE_COLUMNS)
    parquet_path = save_l3_snapshot_parquet(df, meta, output_dir=l3_output_dir)

    # Split temporal estricto: train_full (pasado 80 %) vs test_oot (futuro 20 %)
    train_full_df, test_oot_df = split_out_of_time(df, test_fraction=0.20)
    # Sub-split temporal dentro de train_full para calibración conformal (cero leakage de test_oot)
    train_fit_df, calib_df = split_out_of_time(train_full_df, test_fraction=0.20)

    X_train_full = train_full_df[list(FEATURE_COLUMNS)]
    y_train_full = train_full_df[TARGET_COL].to_numpy(dtype=float)
    X_test = test_oot_df[list(FEATURE_COLUMNS)]
    y_test = test_oot_df[TARGET_COL].to_numpy(dtype=float)
    surf_test = test_oot_df["surface_m2"].to_numpy(dtype=float)

    # Calibrar el modelo de intervalos 80 % (CQR) estrictamente sobre train_fit -> calib
    interval_iters = 80 if fast_mode else 240
    interval_model = CatBoostQuantileIntervalModel(
        alpha=0.20,
        iterations=interval_iters,
        depth=5,
        random_seed=seed,
    ).fit(
        train_fit_df[list(FEATURE_COLUMNS)],
        train_fit_df[TARGET_COL].to_numpy(dtype=float),
        calib_df[list(FEATURE_COLUMNS)],
        calib_df[TARGET_COL].to_numpy(dtype=float),
    )

    cb_iters = 100 if fast_mode else 350
    rf_trees = 40 if fast_mode else 140
    lgbm_trees = 60 if fast_mode else 180

    candidates: list[tuple[str, Callable[[], BaseEstimator], dict[str, object]]] = [
        ("baseline_zone_median", ZoneMedianBaseline, {"family": "baseline"}),
        (
            "ridge_log_target",
            lambda: build_ridge_valuation_pipeline(alpha=10.0),
            {"family": "linear", "alpha": 10.0},
        ),
        (
            "random_forest",
            lambda: build_random_forest_pipeline(n_estimators=rf_trees, random_state=seed),
            {"family": "bagging", "n_estimators": rf_trees},
        ),
        (
            "catboost",
            lambda: CatBoostValuationRegressor(
                iterations=cb_iters, learning_rate=0.05, depth=6, random_seed=seed
            ),
            {"family": "boosting_native_cat", "iterations": cb_iters, "depth": 6},
        ),
        (
            "lightgbm",
            lambda: build_lightgbm_pipeline(n_estimators=lgbm_trees, random_state=seed),
            {"family": "boosting_leafwise", "n_estimators": lgbm_trees},
        ),
    ]

    results: list[FullModelRunResult] = []
    fitted_models: dict[str, BaseEstimator] = {}

    # Entrenamos también CatBoost para explicabilidad SHAP global/local coherente
    for model_name, factory, extra_params in candidates:
        spatial_cv = run_spatial_cv(factory, train_full_df, n_splits=4)
        model = factory()
        model.fit(X_train_full, y_train_full)
        fitted_models[model_name] = model

        preds_oot = np.asarray(model.predict(X_test), dtype=float)
        oot_metrics = compute_valuation_metrics(y_test, preds_oot, surf_test)
        seg_metrics = evaluate_by_gc_segments(test_oot_df, y_test, preds_oot)

        bounds_oot = interval_model.predict_intervals(X_test, point_predictions_eur=preds_oot)
        coverage_80 = compute_interval_coverage(y_test, bounds_oot.low_eur, bounds_oot.high_eur)

        with mlflow.start_run(run_name=f"v1_{model_name}") as run:
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "phase": "06_property_valuation",
                    "dataset_version": meta.dataset_version,
                    "schema_hash": meta.schema_hash,
                    "git_sha": meta.git_sha,
                    "n_train": len(train_full_df),
                    "n_test_oot": len(test_oot_df),
                    "l3_parquet_path": str(parquet_path),
                    **extra_params,
                }
            )

            metrics_payload = {
                **oot_metrics.to_mlflow_dict(prefix="oot"),
                "interval_coverage_80_pct": coverage_80,
                "spatial_cv_mdape_mean_pct": spatial_cv.mdape_mean_pct,
                "spatial_cv_mdape_std_pct": spatial_cv.mdape_std_pct,
                "spatial_cv_mape_mean_pct": spatial_cv.mape_mean_pct,
                "spatial_cv_r2_mean": spatial_cv.r2_mean,
            }
            for seg_name, seg_val in seg_metrics.items():
                slug = slugify_segment(seg_name)
                metrics_payload[f"seg_{slug}_mdape_pct"] = seg_val.mdape_pct
                metrics_payload[f"seg_{slug}_mae_eur_m2"] = seg_val.mae_eur_m2

            mlflow.log_metrics(metrics_payload)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                seg_file = tmp_path / "segmented_metrics.json"
                seg_file.write_text(
                    json.dumps(
                        {k: asdict(v) for k, v in seg_metrics.items()},
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(seg_file), artifact_path="evaluation")

                if isinstance(model, CatBoostValuationRegressor):
                    shap_eur, _ = model.compute_shap_values_eur(X_test)
                    mean_abs = np.mean(np.abs(shap_eur), axis=0)
                    shap_summary = {
                        col: round(float(val), 2)
                        for col, val in sorted(
                            zip(FEATURE_COLUMNS, mean_abs, strict=True),
                            key=lambda pair: pair[1],
                            reverse=True,
                        )
                    }
                    shap_file = tmp_path / "shap_feature_importance.json"
                    shap_file.write_text(
                        json.dumps(shap_summary, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    mlflow.log_artifact(str(shap_file), artifact_path="explainability")

            results.append(
                FullModelRunResult(
                    model_name=model_name,
                    run_id=run.info.run_id,
                    dataset_version=meta.dataset_version,
                    oot_metrics=oot_metrics,
                    spatial_cv=spatial_cv,
                    interval_coverage_80_pct=coverage_80,
                    segmented_metrics=seg_metrics,
                )
            )

    # Selección objetiva del Champion en datos futuros no vistos (menor OOT MdAPE)
    winner = min(results, key=lambda r: r.oot_metrics.mdape_pct)
    baseline_res = next(r for r in results if r.model_name == "baseline_zone_median")
    if winner.oot_metrics.mdape_pct >= baseline_res.oot_metrics.mdape_pct:
        raise RuntimeError(
            "Ningún modelo superó al baseline_zone_median en out-of-time MdAPE. Abortando promoción."
        )

    shap_model = fitted_models["catboost"]
    assert isinstance(shap_model, CatBoostValuationRegressor)

    engine = PropertyValuationEngine(
        champion_model=fitted_models[winner.model_name],
        interval_model=interval_model,
        shap_explainer_model=shap_model,
        model_name=winner.model_name,
        model_version=f"v1-{winner.run_id[:8]}",
        dataset_version=meta.dataset_version,
    )
    saved_path = engine.save(champion_output_path)
    global_shap = engine.compute_global_shap_importance(X_test)

    return ValuationBenchmarkOutput(
        dataset_version=meta.dataset_version,
        champion_name=winner.model_name,
        champion_run_id=winner.run_id,
        champion_path=saved_path,
        interval_coverage_80_pct=winner.interval_coverage_80_pct,
        results=results,
        engine=engine,
        global_shap_eur=global_shap,
    )


def format_full_benchmark_table(results: list[FullModelRunResult]) -> str:
    """Formatea la escalera completa de los 5 modelos en Markdown."""
    lines = [
        "| Modelo | OOT MdAPE | OOT MAPE | OOT MAE (€) | OOT MAE (€/m²) | OOT R² | Cobertura 80% | Spatial CV MdAPE |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in sorted(results, key=lambda x: x.oot_metrics.mdape_pct):
        m = r.oot_metrics
        lines.append(
            f"| {r.model_name} | {m.mdape_pct:.2f}% | {m.mape_pct:.2f}% | "
            f"{m.mae_eur:,.0f} € | {m.mae_eur_m2:,.0f} €/m² | {m.r2:.4f} | "
            f"{r.interval_coverage_80_pct:.1f}% | "
            f"{r.spatial_cv.mdape_mean_pct:.2f}% (±{r.spatial_cv.mdape_std_pct:.2f}) |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI: `python -m src.ml.train_valuation [--tracking-uri ...]`."""
    parser = argparse.ArgumentParser(
        description="Ejecuta el benchmark completo de los 5 modelos (Fase 06) y guarda el Champion."
    )
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=600)
    args = parser.parse_args()

    out = run_full_valuation_benchmark(
        tracking_uri=args.tracking_uri,
        n_samples=args.n_samples,
    )

    print(f"\nDataset L3: {out.dataset_version}")
    print(format_full_benchmark_table(out.results))
    print(
        f"\n🏆 Champion seleccionado: {out.champion_name} "
        f"(run={out.champion_run_id[:8]}, cobertura 80%={out.interval_coverage_80_pct:.1f}%)"
    )
    print(f"Motor guardado en: {out.champion_path}")

    # Ejemplo concreto de valoración explicada con SHAP (piso en Las Canteras)
    sample_flat = {
        "surface_m2": 88.0,
        "rooms": 3,
        "bathrooms": 2,
        "floor": 4,
        "year_built": 1995,
        "dist_las_canteras_m": 180.0,
        "dist_triana_m": 3900.0,
        "dist_maspalomas_m": 47500.0,
        "dist_airport_lpa_m": 23500.0,
        "vv_count_500m": 510,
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
    pred = out.engine.valuate(sample_flat, asking_price_eur=395_000.0)
    print("\n--- Ejemplo de valoración explicable (Piso 88 m² en Las Canteras) ---")
    print(
        f"Precio estimado: {pred.predicted_price_eur:,.0f} € "
        f"({pred.predicted_price_per_m2:,.0f} €/m²)"
    )
    print(
        f"Rango de estimación (80%): [{pred.prediction_interval_low:,.0f} € — "
        f"{pred.prediction_interval_high:,.0f} €] | Incertidumbre: {pred.uncertainty_band} "
        f"(±{pred.uncertainty_score * 100:.1f}%)"
    )
    print(
        f"Precio anunciado: {pred.asking_price_eur:,.0f} € "
        f"(diferencial: {pred.asking_vs_predicted_pct:+.2f}%)"
    )
    print("Top 5 factores SHAP que explican este precio:")
    for f in pred.top_shap_factors:
        sign = "+" if f.impact_eur >= 0 else ""
        print(f"  - {f.feature}={f.value}: {sign}{f.impact_eur:,.0f} €")


if __name__ == "__main__":
    main()
