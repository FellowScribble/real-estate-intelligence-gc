"""Tests del Modelo E — Monitorización de Drift (PSI/KS), rotación y Champion vs. Challenger."""

import numpy as np
import pandas as pd

from src.ml.dataset_l3 import generate_calibrated_gc_l3_dataset, split_out_of_time
from src.ml.monitoring import (
    ModelCandidateMetrics,
    compute_market_turnover,
    compute_psi,
    evaluate_champion_vs_challenger,
    evaluate_market_monitoring,
    format_monitoring_markdown,
)


def test_stable_batch_keeps_champion_without_retraining() -> None:
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=480, seed=42)
    ref_df, cur_df = split_out_of_time(df, test_fraction=0.25)

    report = evaluate_market_monitoring(
        reference_df=ref_df,
        current_df=cur_df,
        reference_mdape_pct=6.0,
        realized_mdape_pct=6.4,
        realized_mape_pct=8.0,
        realized_coverage_80_pct=80.5,
    )
    assert report.retraining_recommended is False
    assert report.performance is not None
    assert report.performance.degraded is False
    md = format_monitoring_markdown(report)
    assert "ESTABLE" in md


def test_detects_feature_drift_missingness_spike_and_error_degradation() -> None:
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame(
        {
            "surface_m2": rng.normal(90, 15, size=200),
            "year_built": rng.integers(1975, 2022, size=200).astype(float),
        }
    )
    # Lote actual desplazado fuertemente en superficie + 25% de nulos en year_built
    cur_df = pd.DataFrame(
        {
            "surface_m2": rng.normal(165, 20, size=200),
            "year_built": rng.integers(1975, 2022, size=200).astype(float),
        }
    )
    cur_df.loc[:49, "year_built"] = np.nan

    psi_surface = compute_psi(ref_df["surface_m2"].to_numpy(), cur_df["surface_m2"].to_numpy())
    assert psi_surface >= 0.25

    report = evaluate_market_monitoring(
        reference_df=ref_df,
        current_df=cur_df,
        features=("surface_m2", "year_built"),
        reference_mdape_pct=6.0,
        realized_mdape_pct=9.8,  # +3.8 pp de degradación
        realized_mape_pct=12.0,
        realized_coverage_80_pct=64.0,  # cobertura por debajo de 70%
    )
    assert report.retraining_recommended is True
    assert report.performance is not None
    assert report.performance.degraded is True

    by_feat = {m.feature: m for m in report.feature_drift}
    assert by_feat["surface_m2"].status == "significant_drift"
    assert by_feat["year_built"].missingness_spike is True
    assert len(report.reasons) >= 3


def test_market_turnover_counts_new_removed_and_price_changes() -> None:
    prev = {"a": 300_000.0, "b": 250_000.0, "c": 180_000.0}
    curr = {"a": 285_000.0, "b": 250_000.0, "d": 410_000.0}

    turnover = compute_market_turnover(prev, curr)
    assert turnover.new_listings_count == 1  # d
    assert turnover.removed_listings_count == 1  # c
    assert turnover.price_changed_rate == 0.5  # 1 de los 2 comunes (a) cambió de precio


def test_champion_vs_challenger_policy_promotes_and_blocks_core_regressions() -> None:
    champion = ModelCandidateMetrics(
        model_name="catboost",
        model_version="v1-champ",
        oot_mdape_pct=6.5,
        oot_mape_pct=8.2,
        interval_coverage_80_pct=80.0,
        segment_mdape_pct={
            "Las Palmas": 5.8,
            "Sur Turístico": 6.4,
            "Área Metropolitana": 6.9,
        },
    )

    good_challenger = ModelCandidateMetrics(
        model_name="lightgbm",
        model_version="v2-challenger",
        oot_mdape_pct=5.9,
        oot_mape_pct=7.8,
        interval_coverage_80_pct=81.0,
        segment_mdape_pct={
            "Las Palmas": 5.5,
            "Sur Turístico": 6.2,
            "Área Metropolitana": 6.5,
        },
    )
    decision_ok = evaluate_champion_vs_challenger(champion, good_challenger)
    assert decision_ok.promote_challenger is True
    assert decision_ok.winner_version == "v2-challenger"

    # Challenger que mejora en global pero empeora +3.0 pp en Las Palmas -> bloqueado
    regressive_challenger = ModelCandidateMetrics(
        model_name="lightgbm",
        model_version="v2-bad-seg",
        oot_mdape_pct=5.8,
        oot_mape_pct=8.0,
        interval_coverage_80_pct=79.0,
        segment_mdape_pct={
            "Las Palmas": 8.8,  # +3.0 pp de regresión en segmento clave
            "Sur Turístico": 5.0,
            "Área Metropolitana": 5.2,
        },
    )
    decision_blocked = evaluate_champion_vs_challenger(champion, regressive_challenger)
    assert decision_blocked.promote_challenger is False
    assert decision_blocked.winner_version == "v1-champ"
    assert any("Las Palmas" in reason for reason in decision_blocked.reasons)
