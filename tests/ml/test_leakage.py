"""Tests obligatorios anti-data leakage (temporal, de columnas y espacial)."""

from datetime import timedelta

import pytest
from sklearn.model_selection import GroupKFold

from src.ml.dataset_l3 import (
    FEATURE_COLUMNS,
    assert_no_data_leakage,
    generate_calibrated_gc_l3_dataset,
    split_out_of_time,
)


def test_l3_dataset_passes_anti_leakage_guards() -> None:
    df, meta = generate_calibrated_gc_l3_dataset(n_samples=200, seed=7)
    assert_no_data_leakage(df, FEATURE_COLUMNS)
    assert meta.row_count == 200
    assert meta.dataset_version.startswith("l3_")


def test_detects_future_timestamp_leakage() -> None:
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=50, seed=1)
    # Contaminamos 1 sola fila con una feature del futuro
    df.loc[0, "feature_as_of_date"] = df.loc[0, "target_observed_at"] + timedelta(days=5)

    with pytest.raises(ValueError, match="Data leakage temporal detectado"):
        assert_no_data_leakage(df, FEATURE_COLUMNS)


def test_detects_forbidden_target_column_in_features() -> None:
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=50, seed=2)
    leaky_features = (*FEATURE_COLUMNS, "asking_price_per_m2")

    with pytest.raises(ValueError, match="columnas prohibidas"):
        assert_no_data_leakage(df, leaky_features)


def test_out_of_time_split_has_zero_temporal_overlap() -> None:
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=200, seed=3)
    train_df, test_oot_df = split_out_of_time(df, test_fraction=0.20)

    assert len(train_df) > 0
    assert len(test_oot_df) > 0
    assert train_df["target_observed_at"].max() < test_oot_df["target_observed_at"].min()


def test_spatial_cv_groups_have_zero_postal_code_overlap() -> None:
    df, _ = generate_calibrated_gc_l3_dataset(n_samples=200, seed=4)
    gkf = GroupKFold(n_splits=4)
    groups = df["postal_code"].astype(str)

    for tr_idx, val_idx in gkf.split(df, groups=groups):
        train_cps = set(groups.iloc[tr_idx])
        val_cps = set(groups.iloc[val_idx])
        assert train_cps.isdisjoint(val_cps)
