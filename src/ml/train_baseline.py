"""Entrenamiento reproducible de Baselines (Mediana por zona vs. Ridge) con MLflow."""

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
from sklearn.base import BaseEstimator

from src.config import get_settings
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

DEFAULT_EXPERIMENT_NAME = "gran-canaria-valuation-v1"


@dataclass(frozen=True)
class ModelRunResult:
    """Resultado completo de un experimento evaluado out-of-time y con Spatial CV."""

    model_name: str
    run_id: str
    dataset_version: str
    oot_metrics: ValuationMetrics
    spatial_cv: SpatialCVSummary
    segmented_metrics: dict[str, ValuationMetrics]


def run_baseline_benchmark(
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    n_samples: int = 480,
    seed: int = 42,
    l3_output_dir: Path | None = None,
) -> list[ModelRunResult]:
    """Ejecuta el benchmark Fase 05 (L3 sin leakage -> OOT + Spatial CV -> MLflow)."""
    settings = get_settings()
    uri = tracking_uri or settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    df, meta = generate_calibrated_gc_l3_dataset(n_samples=n_samples, seed=seed)
    assert_no_data_leakage(df, FEATURE_COLUMNS)
    parquet_path = save_l3_snapshot_parquet(df, meta, output_dir=l3_output_dir)

    train_df, test_oot_df = split_out_of_time(df, test_fraction=0.20)
    X_train = train_df[list(FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    X_test = test_oot_df[list(FEATURE_COLUMNS)]
    y_test = test_oot_df[TARGET_COL].to_numpy(dtype=float)
    surf_test = test_oot_df["surface_m2"].to_numpy(dtype=float)

    candidates: list[tuple[str, Callable[[], BaseEstimator], dict[str, object]]] = [
        ("baseline_zone_median", ZoneMedianBaseline, {"strategy": "median_eur_m2_by_zone"}),
        (
            "ridge_log_target",
            lambda: build_ridge_valuation_pipeline(alpha=10.0),
            {"alpha": 10.0, "target_transform": "log1p"},
        ),
    ]

    results: list[ModelRunResult] = []
    for model_name, factory, extra_params in candidates:
        spatial_cv = run_spatial_cv(factory, train_df, n_splits=4)
        model = factory()
        model.fit(X_train, y_train)
        preds_oot = np.asarray(model.predict(X_test), dtype=float)

        oot_metrics = compute_valuation_metrics(y_test, preds_oot, surf_test)
        seg_metrics = evaluate_by_gc_segments(test_oot_df, y_test, preds_oot)

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "dataset_version": meta.dataset_version,
                    "schema_hash": meta.schema_hash,
                    "git_sha": meta.git_sha,
                    "n_train": len(train_df),
                    "n_test_oot": len(test_oot_df),
                    "split_strategy": "out_of_time_80_20 + spatial_groupkfold_4",
                    "l3_parquet_path": str(parquet_path),
                    **extra_params,
                }
            )

            metrics_payload = {
                **oot_metrics.to_mlflow_dict(prefix="oot"),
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

            # Guardar artefactos ligeros de trazabilidad (esquema y métricas segmentadas)
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                schema_file = tmp_path / "feature_schema.json"
                schema_file.write_text(
                    json.dumps(
                        {
                            "dataset_version": meta.dataset_version,
                            "feature_columns": list(FEATURE_COLUMNS),
                            "target_column": TARGET_COL,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                seg_file = tmp_path / "segmented_metrics.json"
                seg_file.write_text(
                    json.dumps(
                        {k: asdict(v) for k, v in seg_metrics.items()},
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(schema_file), artifact_path="metadata")
                mlflow.log_artifact(str(seg_file), artifact_path="evaluation")

            results.append(
                ModelRunResult(
                    model_name=model_name,
                    run_id=run.info.run_id,
                    dataset_version=meta.dataset_version,
                    oot_metrics=oot_metrics,
                    spatial_cv=spatial_cv,
                    segmented_metrics=seg_metrics,
                )
            )

    return results


def format_benchmark_table(results: list[ModelRunResult]) -> str:
    """Formatea una tabla comparativa clara de los modelos entrenados."""
    lines = [
        "| Modelo | OOT MdAPE (%) | OOT MAPE (%) | OOT MAE (€) | OOT MAE (€/m²) | OOT R² | Spatial CV MdAPE (%) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in results:
        m = r.oot_metrics
        lines.append(
            f"| {r.model_name} | {m.mdape_pct:.2f}% | {m.mape_pct:.2f}% | "
            f"{m.mae_eur:,.0f} € | {m.mae_eur_m2:,.0f} €/m² | {m.r2:.4f} | "
            f"{r.spatial_cv.mdape_mean_pct:.2f}% (±{r.spatial_cv.mdape_std_pct:.2f}) |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI: `python -m src.ml.train_baseline [--tracking-uri ...]`."""
    parser = argparse.ArgumentParser(
        description="Entrena y registra en MLflow los modelos Baseline de valoración (Fase 05)."
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="URI de MLflow (por defecto toma MLFLOW_TRACKING_URI de .env: http://localhost:5000).",
    )
    parser.add_argument("--n-samples", type=int, default=480)
    args = parser.parse_args()

    results = run_baseline_benchmark(
        tracking_uri=args.tracking_uri,
        n_samples=args.n_samples,
    )
    print(f"Dataset L3 version: {results[0].dataset_version}")
    print(format_benchmark_table(results))
    print(
        f"\nExperimento registrado en MLflow ({args.tracking_uri or get_settings().mlflow_tracking_uri})."
    )


if __name__ == "__main__":
    main()
